"""NTHU-DDD external analysis: the glasses effect, and PERCLOS against a human annotator.

Pre-registered in `PROJECT_TRACKER.md`, decision row 2026-12-05, committed before any
statistic here was computed. Read that row first; this module implements it and adds
nothing to it.

Two questions, with units of analysis chosen so neither counts a person twice.

ANALYSIS 1, the glasses effect, paired WITHIN subject. Phase 1's glasses axis compares
9 subjects against 48, so it cannot separate glasses from the people who wear them.
NTHU records the same 18 subjects with and without, which turns a between-subject
contrast into a paired one. Unit: the person. n = 18 differences, glasses minus
noglasses.

ANALYSIS 2, external validation. The PERCLOS features were built and checked inside
UTA-RLDD, against the labels they were tuned on. NTHU supplies an independent human
annotator on independent footage, so windowed PERCLOS can be scored against a label it
never saw. Unit: the person-scenario unit. n = 36.

WHAT NTHU'S LABELS ARE, and this governs how the result may be read. The `drowsiness`
channel records a human judgement that the driver looked drowsy; the `eye` channel that
their eyes looked sleepy. Neither is a measurement of physical eye closure, and this
dataset contains no closure ground truth. A positive correlation therefore validates
PERCLOS as a DROWSINESS INDICATOR against an independent annotator. It does NOT
validate PERCLOS as a measure of closure, and this module's output says so in words.

TRACKING GOVERNS EVERYTHING ELSE. NTHU is active infrared; the MediaPipe landmarker was
validated here only on colour. Detection rate is printed before any correlation, and if
the median unit detection rate falls below `config.MIN_DETECTION_RATE` the whole of
Analysis 2 is labelled unreliable rather than reported as a validation. Poor IR
tracking is a finding in itself and a confound for every number below it.

LICENCE. Only aggregates leave this module: per-video features, per-unit summaries and
statistics. No frames and no annotation characters are written anywhere.
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import aggregate, config, detector, nthu_manifest

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO / "results"
BOOTSTRAP_SEED = 20261205
N_BOOT = 10_000
# Analysis 1 runs six paired tests. The count travels with every p value; see the
# pre-registration, which fixes that no single p is read as confirmatory and that no
# multiplicity correction is applied.
N_PAIRED_TESTS = 6
LABEL_CHANNELS = ("drowsiness", "eye")

VIDEO_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "baseline_unit",
                 "video_id", "person_id", "scenario", "video_name", "class",
                 "n_frames", "duration_s", "fps", "detection_rate",
                 "ear_open_baseline", "ear_closed_baseline", "ear_span",
                 "mean_openness", "perclos80_mean", "perclos80_max", "perclos70_mean",
                 "n_blinks", "blink_rate_per_min", "n_long_closures", "n_microsleeps",
                 "mar_mean", "mar_p95", "pitch_std",
                 "pitch_confounded", "nose_y_drift",
                 "drowsiness_frac", "eye_frac", "head_nod_frac", "head_aside_frac",
                 "mouth_talk_frac", "mouth_yawn_frac"]

TRACKING_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "baseline_unit",
                    "analysis", "pre_registered", "population", "n_videos",
                    "predictor", "spearman_rho", "p_value", "note"]

UNIT_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "baseline_unit",
                "unit_id", "person_id", "scenario", "n_videos",
                "detection_rate", "ear_span",
                "perclos80_alert", "perclos80_drowsy", "perclos80_contrast",
                "n_windows", "n_windows_dropped",
                "rho_drowsiness", "rho_eye", "notes"]

PAIRED_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "baseline_unit",
                  "analysis", "outcome", "window_s", "n_pairs", "n_tests_in_family",
                  "mean_noglasses", "mean_glasses",
                  "mean_diff", "median_diff", "ci_lo", "ci_hi",
                  "wilcoxon_stat", "p_value", "n_positive", "n_negative", "n_zero",
                  "dropped_persons", "n_boot", "seed", "note"]

VALID_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "baseline_unit",
                 "analysis", "channel", "window_s", "stride_s", "level", "n_units",
                 "median_rho", "mean_rho", "ci_lo", "ci_hi",
                 "wilcoxon_stat", "p_value", "n_positive", "n_negative",
                 "pooled_rho", "pooled_p", "n_windows",
                 "median_detection_rate", "tracking_reliable", "n_boot", "seed",
                 "interpretation"]

INTERPRETATION = (
    "NTHU drowsiness and eye labels are human judgements of state, not measurements "
    "of physical eye closure; this validates PERCLOS as a drowsiness indicator, not "
    "as a closure measure"
)


# --------------------------------------------------------------------- annotations
def load_labels(train_root: Path, row: pd.Series) -> dict[str, np.ndarray]:
    """Per-frame 0/1 arrays for the two label channels of one video.

    Read here and never written out. Alignment with the parquet was already asserted
    by `nthu_manifest.scan`; it is asserted again against the frame table, because the
    two were produced by separate runs and a silent re-extraction at a different
    stride would slide one against the other.
    """
    path = Path(train_root) / row["relpath"]
    subject, name = row["person_id"], row["video_name"]
    out = {}
    for channel in LABEL_CHANNELS + ("head", "mouth"):
        text = nthu_manifest.read_annotation(
            nthu_manifest.annotation_path(path, subject, name, channel), channel)
        out[channel] = np.frombuffer(text.encode("ascii"), dtype=np.uint8) - ord("0")
    return out


def label_fraction(labels: np.ndarray, frames: np.ndarray, value: int = 1) -> float:
    """Share of the window's frames carrying `value`.

    The denominator is EVERY frame in the window, not only the tracked ones: the human
    annotation exists whether or not the landmarker found the face. PERCLOS, computed
    by the unchanged pipeline, excludes untracked frames. The asymmetry is deliberate
    and pre-registered; it is what makes a low detection rate a confound rather than a
    cancellation.
    """
    if not frames.size:
        return float("nan")
    return float((labels[frames] == value).mean())


# ------------------------------------------------------------------------- windows
def window_frame_indices(frames: pd.DataFrame, start_s: float, window_s: float
                         ) -> np.ndarray:
    """The `frame` values that `aggregate.window_features` put in this window.

    The mask repeats aggregate's own expression on the same column, rather than
    rebuilding the window from fps, so a window label cannot be joined to a window
    PERCLOS computed over a different set of frames.
    """
    t = frames["t_s"].to_numpy(dtype=float)
    mask = (t >= start_s) & (t < start_s + window_s)
    return frames["frame"].to_numpy(dtype=int)[mask]


def attach_window_labels(windows: pd.DataFrame, manifest: pd.DataFrame,
                         frames_dir: Path, train_root: Path) -> pd.DataFrame:
    """Add each window's label fraction, joined on parquet frame indices."""
    manifest = manifest.set_index("video_id")
    out = []
    for video_id, group in windows.groupby("video_id", sort=True):
        row = manifest.loc[video_id]
        frames = aggregate.load_frames(frames_dir, video_id)
        if frames is None:
            raise FileNotFoundError(f"no frame table for {video_id}")
        labels = load_labels(train_root, row)
        n_declared = int(row["n_frames_decoded"])
        if len(frames) != n_declared:
            raise AssertionError(
                f"{video_id}: frame table has {len(frames)} rows but the manifest "
                f"recorded {n_declared} decoded frames; re-extract before analysing")
        for channel, arr in labels.items():
            if len(arr) != len(frames):
                raise AssertionError(
                    f"{video_id}: {channel} annotation has {len(arr)} characters "
                    f"against {len(frames)} frames")
        group = group.copy()
        idx = [window_frame_indices(frames, s, w)
               for s, w in zip(group["window_start_s"], group["window_s"])]
        group["n_label_frames"] = [len(i) for i in idx]
        for channel in LABEL_CHANNELS:
            group[f"{channel}_frac"] = [label_fraction(labels[channel], i) for i in idx]
        group["person_id"] = row["person_id"]
        group["scenario"] = row["scenario"]
        group["video_name"] = row["video_name"]
        out.append(group)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------- statistics
def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Spearman rho, p and n over pairs where both are finite. NaN if either is flat."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    n = int(keep.sum())
    if n < 3 or np.ptp(x[keep]) == 0 or np.ptp(y[keep]) == 0:
        return float("nan"), float("nan"), n
    result = stats.spearmanr(x[keep], y[keep])
    return float(result.statistic), float(result.pvalue), n


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = N_BOOT,
                      seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Percentile CI for the mean, resampling the UNITS themselves."""
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon(diffs: np.ndarray) -> tuple[float, float]:
    """Two-sided signed-rank statistic and p. NaN when every difference is zero."""
    diffs = np.asarray([d for d in diffs if np.isfinite(d)], dtype=float)
    if diffs.size < 1 or np.all(diffs == 0):
        return float("nan"), float("nan")
    result = stats.wilcoxon(diffs, alternative="two-sided",
                            zero_method="wilcox", method="auto")
    return float(result.statistic), float(result.pvalue)


def paired_test(units: pd.DataFrame, column: str) -> dict:
    """One paired glasses-minus-noglasses test over persons.

    A person is in the test only if both their units carry a finite value. Dropped
    persons are named in the row, never removed quietly.
    """
    wide = units.pivot(index="person_id", columns="scenario", values=column)
    for scenario in nthu_manifest.SCENARIOS:
        if scenario not in wide.columns:
            wide[scenario] = np.nan
    complete = wide.dropna(subset=list(nthu_manifest.SCENARIOS))
    dropped = sorted(set(wide.index) - set(complete.index))
    diffs = (complete["glasses"] - complete["noglasses"]).to_numpy(dtype=float)
    stat, p = wilcoxon(diffs)
    lo, hi = bootstrap_mean_ci(diffs)
    return {
        "outcome": column,
        "n_pairs": int(len(complete)),
        "n_tests_in_family": N_PAIRED_TESTS,
        "mean_noglasses": float(complete["noglasses"].mean()) if len(complete) else float("nan"),
        "mean_glasses": float(complete["glasses"].mean()) if len(complete) else float("nan"),
        "mean_diff": float(diffs.mean()) if diffs.size else float("nan"),
        "median_diff": float(np.median(diffs)) if diffs.size else float("nan"),
        "ci_lo": lo, "ci_hi": hi,
        "wilcoxon_stat": stat, "p_value": p,
        "n_positive": int((diffs > 0).sum()),
        "n_negative": int((diffs < 0).sum()),
        "n_zero": int((diffs == 0).sum()),
        "dropped_persons": ";".join(dropped),
        "n_boot": N_BOOT, "seed": BOOTSTRAP_SEED,
    }


# ------------------------------------------------------------------------- building
def build_video_table(features: pd.DataFrame, manifest: pd.DataFrame,
                      train_root: Path) -> pd.DataFrame:
    """Per-video aggregate features, joined to the per-video label shares."""
    meta = manifest.set_index("video_id")
    df = features.merge(
        meta[["person_id", "scenario", "video_name", "relpath", "n_frames_decoded"]],
        left_on="video_id", right_index=True, how="left")
    df["ear_span"] = df["ear_open_baseline"] - df["ear_closed_baseline"]

    shares = []
    for row in df.to_dict("records"):
        labels = load_labels(train_root, pd.Series(row))
        shares.append({
            "drowsiness_frac": float((labels["drowsiness"] == 1).mean()),
            "eye_frac": float((labels["eye"] == 1).mean()),
            "head_nod_frac": float((labels["head"] == 1).mean()),
            "head_aside_frac": float((labels["head"] == 2).mean()),
            # NTHU's README: mouth 1 is Yawning, 2 is Talking & Laughing, which is
            # the opposite of what the other channels suggest by analogy.
            "mouth_yawn_frac": float((labels["mouth"] == 1).mean()),
            "mouth_talk_frac": float((labels["mouth"] == 2).mean()),
        })
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(shares)], axis=1)


def build_unit_table(videos: pd.DataFrame, labelled: pd.DataFrame,
                     window_meta: dict) -> pd.DataFrame:
    """One row per person-scenario unit: the unit of Analysis 2 and the half of a pair.

    Detection rate is frame-weighted over the unit's videos, so a long video is not
    given the same weight as a short one.
    """
    rows = []
    for (person, scenario), group in videos.groupby(["person_id", "scenario"]):
        unit = f"{person}_{scenario}"
        frames = group["n_frames"].to_numpy(dtype=float)
        detected = (group["detection_rate"].to_numpy(dtype=float) * frames).sum()
        per_class = group.set_index("class")["perclos80_mean"]
        spans = group["ear_span"].dropna().unique()

        win = labelled[(labelled["person_id"] == person)
                       & (labelled["scenario"] == scenario)]
        rho = {}
        for channel in LABEL_CHANNELS:
            r, _, _ = spearman(win["perclos80_mean"], win[f"{channel}_frac"])
            rho[channel] = r

        notes = []
        if len(spans) > 1:
            notes.append("several ear spans in one unit")
        if not len(win):
            notes.append("no surviving window")
        rows.append({
            "unit_id": unit, "person_id": person, "scenario": scenario,
            "n_videos": int(len(group)),
            "detection_rate": float(detected / frames.sum()) if frames.sum() else float("nan"),
            "ear_span": float(spans[0]) if len(spans) else float("nan"),
            "perclos80_alert": float(per_class.get("alert", np.nan)),
            "perclos80_drowsy": float(per_class.get("drowsy", np.nan)),
            "perclos80_contrast": float(per_class.get("drowsy", np.nan)
                                        - per_class.get("alert", np.nan)),
            "n_windows": int(len(win)),
            "n_windows_dropped": int(window_meta.get(unit, 0)),
            "rho_drowsiness": rho["drowsiness"], "rho_eye": rho["eye"],
            "notes": ";".join(notes),
        })
    return pd.DataFrame(rows)


def dropped_windows_by_unit(meta_path: Path, manifest: pd.DataFrame) -> dict[str, int]:
    """Low-coverage window counts per unit, from aggregate's own meta JSON."""
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text())
    by_subject = meta.get("dropped_by_subject", {})
    lookup = manifest.set_index("subject_id")[["person_id", "scenario"]]
    out: dict[str, int] = {}
    for subject, entry in by_subject.items():
        if subject not in lookup.index:
            continue
        hit = lookup.loc[subject]
        hit = hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit
        unit = f"{hit['person_id']}_{hit['scenario']}"
        out[unit] = out.get(unit, 0) + int(entry.get("dropped", 0))
    return out


# ------------------------------------------------------------------------- analyses
def analysis_1(units: pd.DataFrame, window_s: float) -> list[dict]:
    """The six pre-registered paired tests, in the pre-registered order."""
    outcomes = ["detection_rate", "ear_span", "perclos80_alert", "perclos80_drowsy",
                "perclos80_contrast", "rho_drowsiness"]
    rows = []
    for column in outcomes:
        row = paired_test(units, column)
        row.update({"analysis": "glasses_paired", "window_s": window_s})
        row["note"] = ("correlation outcome, windowed" if column == "rho_drowsiness"
                       else "per-video outcome" if column.startswith("perclos")
                       else "unit-level outcome")
        rows.append(row)
    return rows


def analysis_2(units: pd.DataFrame, labelled: pd.DataFrame, window_s: float,
               stride_s: float, tracking_reliable: bool,
               median_detection: float) -> list[dict]:
    """PERCLOS against the human labels: within-unit primary, person and pooled beside it."""
    rows = []
    for channel in LABEL_CHANNELS:
        column = f"rho_{channel}"

        # PRIMARY: one rho per unit, tested over units.
        per_unit = units[column].to_numpy(dtype=float)
        finite = per_unit[np.isfinite(per_unit)]
        stat, p = wilcoxon(finite)
        lo, hi = bootstrap_mean_ci(finite)
        rows.append({
            "analysis": "perclos_validation", "channel": channel, "level": "unit",
            "window_s": window_s, "stride_s": stride_s, "n_units": int(finite.size),
            "median_rho": float(np.median(finite)) if finite.size else float("nan"),
            "mean_rho": float(finite.mean()) if finite.size else float("nan"),
            "ci_lo": lo, "ci_hi": hi, "wilcoxon_stat": stat, "p_value": p,
            "n_positive": int((finite > 0).sum()), "n_negative": int((finite < 0).sum()),
            "pooled_rho": float("nan"), "pooled_p": float("nan"),
            "n_windows": int(units["n_windows"].sum()),
            "median_detection_rate": median_detection,
            "tracking_reliable": tracking_reliable,
            "n_boot": N_BOOT, "seed": BOOTSTRAP_SEED,
            "interpretation": INTERPRETATION,
        })

        # Person level: the mean of a person's two units, so no person counts twice.
        per_person = units.groupby("person_id")[column].mean().to_numpy(dtype=float)
        finite_p = per_person[np.isfinite(per_person)]
        stat_p, pp = wilcoxon(finite_p)
        lo_p, hi_p = bootstrap_mean_ci(finite_p)
        pooled_rho, pooled_p, n_pooled = spearman(labelled["perclos80_mean"],
                                                  labelled[f"{channel}_frac"])
        rows.append({
            "analysis": "perclos_validation", "channel": channel, "level": "person",
            "window_s": window_s, "stride_s": stride_s, "n_units": int(finite_p.size),
            "median_rho": float(np.median(finite_p)) if finite_p.size else float("nan"),
            "mean_rho": float(finite_p.mean()) if finite_p.size else float("nan"),
            "ci_lo": lo_p, "ci_hi": hi_p, "wilcoxon_stat": stat_p, "p_value": pp,
            "n_positive": int((finite_p > 0).sum()),
            "n_negative": int((finite_p < 0).sum()),
            "pooled_rho": float("nan"), "pooled_p": float("nan"),
            "n_windows": int(units["n_windows"].sum()),
            "median_detection_rate": median_detection,
            "tracking_reliable": tracking_reliable,
            "n_boot": N_BOOT, "seed": BOOTSTRAP_SEED,
            "interpretation": INTERPRETATION,
        })

        # Pooled: context only. Between-unit variance inflates it, and the windows
        # are not independent, so it decides nothing. Pre-registered as such.
        rows.append({
            "analysis": "perclos_validation", "channel": channel, "level": "pooled",
            "window_s": window_s, "stride_s": stride_s, "n_units": int(len(units)),
            "median_rho": float("nan"), "mean_rho": float("nan"),
            "ci_lo": float("nan"), "ci_hi": float("nan"),
            "wilcoxon_stat": float("nan"), "p_value": float("nan"),
            "n_positive": 0, "n_negative": 0,
            "pooled_rho": pooled_rho, "pooled_p": pooled_p, "n_windows": n_pooled,
            "median_detection_rate": median_detection,
            "tracking_reliable": tracking_reliable,
            "n_boot": N_BOOT, "seed": BOOTSTRAP_SEED,
            "interpretation": INTERPRETATION + "; pooled over windows, inflated by "
                              "between-unit variance, not used to decide",
        })
    return rows


# ----------------------------------------------------------- exploratory, labelled
# NOT pre-registered. It exists because the pre-registered tracking report turned up
# an asymmetry that changes how that report must be read: detection is far higher on
# NTHU's drowsy videos than on its non-drowsy ones. Read naively that says the
# landmarker tracks drowsy drivers better, which would be a strange and important
# claim. The likelier explanation is a scripted behaviour. NTHU puts "looking aside",
# where the driver turns their head left and right, only in nonsleepyCombination, and
# a head turned to near-profile is exactly what a frontal face landmarker loses.
#
# This is a confound check on an observed asymmetry, so it is descriptive. It is
# reported as exploratory, it decides nothing, and no p value here is confirmatory.
TRACKING_PREDICTORS = ("head_aside_frac", "head_nod_frac", "mouth_talk_frac",
                       "mouth_yawn_frac", "drowsiness_frac")


def exploratory_tracking(videos: pd.DataFrame) -> list[dict]:
    """Does a scripted behaviour, not drowsiness, predict where tracking fails?

    Run over all 72 videos and then within the 36 non-drowsy ones alone, where
    `head_aside_frac` varies and the class label does not, so the class cannot be
    doing the work.
    """
    rows = []
    populations = [("all_videos", videos),
                   ("alert_videos_only", videos[videos["class"] == "alert"]),
                   ("drowsy_videos_only", videos[videos["class"] == "drowsy"])]
    for name, group in populations:
        for predictor in TRACKING_PREDICTORS:
            rho, p, n = spearman(group[predictor], group["detection_rate"])
            rows.append({
                "analysis": "exploratory_tracking", "pre_registered": False,
                "population": name, "n_videos": n, "predictor": predictor,
                "spearman_rho": rho, "p_value": p,
                "note": "descriptive confound check on the observed alert-vs-drowsy "
                        "detection asymmetry; decides nothing",
            })
    return rows


# ------------------------------------------------------------------------- the run
def run(manifest_path: Path, features_path: Path, windows_dir: Path, frames_dir: Path,
        train_root: Path, results_dir: Path = DEFAULT_RESULTS,
        baseline_unit: str = "scenario", window_lengths=(10.0, 30.0),
        log: bool = True) -> dict:
    manifest = pd.read_csv(manifest_path, dtype={"person_id": str, "subject_id": str})
    features = pd.read_csv(features_path, dtype={"subject_id": str, "video_id": str})
    if len(features) != len(manifest):
        print(f"WARNING {len(manifest) - len(features)} of {len(manifest)} videos have "
              f"no aggregated features")

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    stamp = {"batch_id": batch_id,
             "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "git_commit": detector._git_commit(), "baseline_unit": baseline_unit}

    videos = build_video_table(features, manifest, train_root)

    # ---- tracking first, because it governs how everything below may be read
    frames_total = videos["n_frames"].to_numpy(dtype=float)
    overall = float((videos["detection_rate"].to_numpy(dtype=float)
                     * frames_total).sum() / frames_total.sum())
    print("=" * 78)
    print("FACE DETECTION ON NTHU-DDD INFRARED FOOTAGE, reported before any correlation")
    print("=" * 78)
    print(f"overall, frame-weighted over {int(frames_total.sum())} frames: {overall:.1%}")
    print(videos.groupby(["scenario", "class"])["detection_rate"]
          .agg(["count", "mean", "median", "min", "max"]).round(3).to_string())
    low = videos[videos["detection_rate"] < config.MIN_DETECTION_RATE]
    print(f"\nvideos below the {config.MIN_DETECTION_RATE:.0%} flag: {len(low)} of "
          f"{len(videos)}")
    if len(low):
        print("  " + ", ".join(sorted(low["video_id"])))
    print("The pipeline was validated on colour video only. Poor IR tracking is a "
          "finding in itself\nand a confound for every analysis below.")

    summary: dict = {**stamp, "overall_detection_rate": overall,
                     "n_videos": int(len(videos)),
                     "videos_below_detection_flag": sorted(low["video_id"]),
                     "windows": {}}
    video_rows, unit_rows, paired_rows, valid_rows = [], [], [], []
    tracking_rows = [{**stamp, **r} for r in exploratory_tracking(videos)]

    print("\nEXPLORATORY, not pre-registered: what predicts where tracking fails?")
    print(pd.DataFrame(tracking_rows)[["population", "predictor", "n_videos",
                                       "spearman_rho", "p_value"]]
          .round(4).to_string(index=False))
    print("NTHU scripts 'looking aside' into nonsleepyCombination only, so the "
          "detection gap between\nits non-drowsy and drowsy videos is confounded "
          "with a behaviour, not with drowsiness.")

    for window_s in window_lengths:
        stride_s = window_s / 2.0
        path = aggregate.window_output_path(windows_dir, window_s, stride_s)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found; run `src.aggregate --window-s {window_s:g}` first")
        windows = pd.read_csv(path, dtype={"subject_id": str, "video_id": str})
        labelled = attach_window_labels(windows, manifest, frames_dir, train_root)
        dropped = dropped_windows_by_unit(path.with_suffix(".meta.json"), manifest)
        units = build_unit_table(videos, labelled, dropped)

        median_detection = float(units["detection_rate"].median())
        reliable = bool(median_detection >= config.MIN_DETECTION_RATE)

        print("\n" + "=" * 78)
        print(f"WINDOWS {window_s:g}s / stride {stride_s:g}s: {len(labelled)} windows, "
              f"{units['n_windows_dropped'].sum()} dropped below "
              f"{config.MIN_WINDOW_COVERAGE:.0%} coverage")
        print(f"median unit detection rate {median_detection:.1%} -> "
              f"{'RELIABLE' if reliable else 'UNRELIABLE'} as external validation")
        if not reliable:
            print("Per the pre-registration, Analysis 2 below is conditional on the "
                  "tracked subset\nand is NOT reported as a validation that succeeded "
                  "or failed.")

        a1 = analysis_1(units, window_s)
        a2 = analysis_2(units, labelled, window_s, stride_s, reliable, median_detection)
        paired_rows += [{**stamp, **r} for r in a1]
        valid_rows += [{**stamp, **r} for r in a2]
        if window_s == window_lengths[0]:
            unit_rows = [{**stamp, **r} for r in units.to_dict("records")]
            video_rows = [{**stamp, **r} for r in videos.to_dict("records")]

        print(f"\nANALYSIS 1  glasses minus noglasses, paired over persons "
              f"({N_PAIRED_TESTS} tests, no correction)")
        print(pd.DataFrame(a1)[["outcome", "n_pairs", "mean_noglasses", "mean_glasses",
                                "mean_diff", "ci_lo", "ci_hi", "p_value"]]
              .round(4).to_string(index=False))
        print(f"\nANALYSIS 2  windowed PERCLOS80 against the human label")
        print(pd.DataFrame(a2)[["channel", "level", "n_units", "median_rho", "mean_rho",
                                "ci_lo", "ci_hi", "p_value", "pooled_rho"]]
              .round(4).to_string(index=False))
        print(f"\n{INTERPRETATION}.")

        summary["windows"][f"{window_s:g}s"] = {
            "stride_s": stride_s, "n_windows": int(len(labelled)),
            "n_dropped": int(units["n_windows_dropped"].sum()),
            "median_unit_detection_rate": median_detection,
            "tracking_reliable": reliable,
            "analysis_1": a1, "analysis_2": a2,
        }

    if log:
        results_dir = Path(results_dir)
        for rows, columns, name in (
            (video_rows, VIDEO_COLUMNS, "nthu_video_features.csv"),
            (unit_rows, UNIT_COLUMNS, "nthu_unit_summary.csv"),
            (paired_rows, PAIRED_COLUMNS, "nthu_glasses_paired.csv"),
            (valid_rows, VALID_COLUMNS, "nthu_perclos_validation.csv"),
            (tracking_rows, TRACKING_COLUMNS, "nthu_exploratory_tracking.csv"),
        ):
            run_ids = [f"{batch_id}-{i:03d}" for i in range(len(rows))]
            for row, rid in zip(rows, run_ids):
                row["run_id"] = rid
            detector.append_csv(results_dir / name, rows, columns)
            print(f"appended {len(rows)} rows to {results_dir / name}")
        path = results_dir / f"nthu_analysis_{baseline_unit}.json"
        path.write_text(json.dumps(summary, indent=2, default=float))
        print(f"wrote {path}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description="NTHU-DDD glasses effect and PERCLOS external validation.")
    ap.add_argument("--manifest", type=Path, default=Path("data/nthu_manifest.csv"))
    ap.add_argument("--features", type=Path,
                    default=Path("data/nthu_scenario/video_features.csv"))
    ap.add_argument("--windows-dir", type=Path, default=Path("data/nthu_scenario"))
    ap.add_argument("--frames", type=Path, default=Path("data/nthu_frames"))
    ap.add_argument("--nthu-root", type=Path, required=True,
                    help="the 'Training Dataset' folder, or any parent of it")
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--baseline-unit", choices=nthu_manifest.BASELINE_UNITS,
                    default="scenario")
    ap.add_argument("--window-s", type=float, nargs="+", default=[10.0, 30.0])
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    run(args.manifest, args.features, args.windows_dir, args.frames,
        nthu_manifest.training_root(args.nthu_root), args.results,
        args.baseline_unit, tuple(args.window_s), log=not args.no_log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
