"""Experiment 0 follow-up, Step 3: 60 s window features on the PTS axis vs the existing ones.

Pre-registered in PROJECT_TRACKER.md (commit 77e47ab). Nothing in blinks.py, aggregate.py,
extract.py or video.py is modified. Variants, all matched to the existing
data/window_features_w60_s30.csv on (video_id, window_start_s):

  V0-repro      ORIGINAL parquet through the unchanged aggregate.window_features. Must equal
                the committed CSV; proves the baselines and code path are the ones in use.
  V-landmark    NEW parquet on its NOMINAL axis, unchanged code: landmark change alone.
  V-membership  NEW parquet on the PTS axis, unchanged code: only window membership moves,
                because blinks.summarise takes a scalar fps.
  V-time        PRIMARY. PTS axis for membership AND every duration (summarise_t below).

Baselines: each subject's ORIGINAL alert-video baseline (aggregate.build_baselines on
data/frames). Outputs (aggregate only, no per-frame data):
  results/vfr_followup_windows.csv     per window, per variant, old and new values
  results/vfr_followup_per_video.csv   per video, per variant, per feature relative change
  results/vfr_followup_summary.csv     median / max over videos, per variant and feature
  results/vfr_followup_frames.csv      per video: frame counts, drift, ear agreement

Usage:  python -m src.vfr_compare
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregate, blinks, config, detector

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"
RES = HERE / "results"
WINDOW_S, STRIDE_S = 60.0, 30.0

TIME_FEATURES = ("mean_reopening_speed", "mean_closing_speed", "mean_blink_duration_s",
                 "blink_rate_per_min", "total_closure_s_per_min", "n_microsleeps_per_min",
                 "n_long_closures_per_min", "duration_s")
LEVEL_FEATURES = ("perclos80_mean", "perclos80_max", "perclos70_mean", "mean_openness")
COMPARED = TIME_FEATURES + LEVEL_FEATURES


# --------------------------------------------------------------- time-aware summary

def _dt_after(t: np.ndarray, i: int) -> float:
    """The frame's own interval: to the next frame, or the median interval for the last."""
    if i + 1 < len(t):
        return float(t[i + 1] - t[i])
    return float(np.median(np.diff(t))) if len(t) > 1 else float("nan")


def detect_closures_t(open_series: np.ndarray, t: np.ndarray,
                      enter: float = config.EVENT_ENTER, exit_: float = config.EVENT_EXIT,
                      min_frames: int = config.MIN_EVENT_FRAMES,
                      min_depth: float = config.EVENT_MIN_DEPTH) -> list[blinks.ClosureEvent]:
    """blinks.detect_closures with every duration taken from timestamps instead of idx / fps.

    Same hysteresis, same frame-count minimum, same truncation rule. On t = i / fps it
    returns exactly what blinks.detect_closures returns (tested).
    """
    events: list[blinks.ClosureEvent] = []
    in_event = False
    start = 0
    truncated = False

    def close_event(end: int) -> None:
        nonlocal in_event, truncated
        in_event = False
        seg = open_series[start:end + 1]
        finite = seg[np.isfinite(seg)]
        if end - start + 1 < min_frames or finite.size == 0:
            truncated = False
            return
        rel_min = int(np.nanargmin(seg))
        min_val = float(seg[rel_min])
        if min_val >= min_depth:
            truncated = False
            return
        # Rounded so a summed span lands on the same side of the 0.4 s / 1.0 s class
        # boundaries as idx / fps would; IEEE sums put exact ties 1 ulp off.
        duration_s = round(float(t[end] - t[start]) + _dt_after(t, end), 9)
        i_min = start + rel_min
        closing = ((float(seg[0]) - min_val) / float(t[i_min] - t[start])
                   if rel_min > 0 else float("nan"))
        tail = len(seg) - 1 - rel_min
        reopening = ((float(seg[-1]) - min_val) / float(t[end] - t[i_min])
                     if tail > 0 else float("nan"))
        events.append(blinks.ClosureEvent(
            start_frame=start, end_frame=end, start_s=float(t[start] - t[0]),
            duration_s=duration_s, min_openness=min_val, closing_speed=closing,
            reopening_speed=reopening, kind=blinks._classify(duration_s), truncated=truncated))
        truncated = False

    for i, v in enumerate(open_series):
        if not np.isfinite(v):
            if in_event:
                truncated = True
                close_event(i - 1)
            continue
        if not in_event and v < enter:
            in_event = True
            start = i
            truncated = False
        elif in_event and v > exit_:
            close_event(i - 1)
    if in_event:
        truncated = True
        close_event(len(open_series) - 1)
    return events


def summarise_t(open_series, mar, pitch, t, fps, baseline) -> dict:
    """blinks.summarise, then every time-dependent key recomputed from timestamps.

    Level features (PERCLOS, openness, MAR, pitch) come from blinks.summarise unchanged.
    """
    out = blinks.summarise(open_series, mar, pitch, fps, baseline)
    n = len(open_series)
    # t may carry one borrowed next-frame timestamp (window path); the span ends at frame
    # n-1 plus its own interval either way, never t[-1] plus another interval.
    duration = float(t[n - 1] - t[0]) + _dt_after(t, n - 1) if n else 0.0
    ev = detect_closures_t(open_series, t)
    bl = [e for e in ev if e.kind == "blink"]

    def _mean(vals):
        arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
        return float(arr.mean()) if arr.size else float("nan")

    minutes = duration / 60.0 if duration > 0 else float("nan")
    out.update({
        "duration_s": duration,
        "fps": n / duration if duration > 0 else float("nan"),
        "n_blinks": len(bl),
        "blink_rate_per_min": len(bl) / minutes if minutes and minutes > 0 else float("nan"),
        "mean_blink_duration_s": _mean([e.duration_s for e in bl]),
        "mean_reopening_speed": _mean([e.reopening_speed for e in bl]),
        "mean_closing_speed": _mean([e.closing_speed for e in bl]),
        "n_long_closures": sum(e.kind == "long_closure" for e in ev),
        "n_microsleeps": sum(e.kind == "microsleep" for e in ev),
        "total_closure_s": float(sum(e.duration_s for e in ev)),
    })
    return out


def window_features_t(df, baseline, window_s=WINDOW_S, stride_s=STRIDE_S, use_corrected=True,
                      min_coverage=config.MIN_WINDOW_COVERAGE):
    """aggregate.window_features with summarise_t; membership by df.t_s, as there."""
    fps = aggregate.video_fps(df)
    t = df["t_s"].to_numpy(dtype=float)
    frame_dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / fps
    duration = float(t[-1]) + frame_dt if len(t) else 0.0
    rows, dropped = [], 0
    for start in aggregate.window_starts(duration, window_s, stride_s):
        mask = (t >= start) & (t < start + window_s)
        seg = df[mask]
        if seg.empty:
            dropped += 1
            continue
        open_series = blinks.openness(aggregate.ear_column(seg, use_corrected), baseline)
        coverage = float(np.isfinite(open_series).mean())
        if coverage < min_coverage:
            dropped += 1
            continue
        # A window's last frame keeps its true interval (to the next frame in the video).
        idx = np.flatnonzero(mask)
        t_seg = t[idx[0]: idx[-1] + 2] if idx[-1] + 1 < len(t) else t[idx[0]: idx[-1] + 1]
        summary = summarise_t(open_series, seg["mar"].to_numpy(float),
                              seg["pitch"].to_numpy(float), t_seg, fps, baseline)
        if len(t_seg) > len(seg):  # drop the borrowed next-frame timestamp's effect on n
            summary["fps"] = len(seg) / summary["duration_s"]
        summary.update(aggregate.framing_features(seg))
        summary.update({"window_start_s": float(start), "window_s": window_s,
                        "stride_s": stride_s, "coverage": coverage})
        rows.append(summary)
    return rows, dropped


# -------------------------------------------------------------------------- driver

def _features(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    X = detector.build_features(df, detector.FEATURES)
    X["duration_s"] = df["duration_s"].astype(float)
    X["window_start_s"] = df["window_start_s"].to_numpy()
    return X


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-frames", type=Path, default=DATA / "frames_posmsec")
    ap.add_argument("--ids", type=Path, default=DATA / "vfr_ids.txt")
    args = ap.parse_args()

    ids = [s.strip() for s in args.ids.read_text().split() if s.strip()]
    man = pd.read_csv(DATA / "manifest.csv", dtype=str)
    old_csv = pd.read_csv(DATA / "window_features_w60_s30.csv", dtype={"video_id": str,
                                                                        "subject_id": str})
    baselines, problems = aggregate.build_baselines(man, DATA / "frames", True)
    if problems:
        print("baseline problems:", problems)
    audit = pd.read_csv(RES / "framerate_audit.csv", dtype={"video_id": str}).set_index("video_id")
    vinfo = man.set_index("video_id")

    win_rows, frame_rows = [], []
    for vid in ids:
        subj = vinfo.at[vid, "subject_id"]
        old = pd.read_parquet(DATA / "frames" / f"{vid}.parquet")
        new = pd.read_parquet(args.new_frames / f"{vid}.parquet")
        ec_o, ec_n = old["ear_corrected"].to_numpy(float), new["ear_corrected"].to_numpy(float)
        n = min(len(old), len(new))
        both = np.isfinite(ec_o[:n]) & np.isfinite(ec_n[:n])
        frame_rows.append({
            "video_id": vid, "subject_id": subj, "class": vinfo.at[vid, "class"],
            "n_frames_old": len(old), "n_frames_new": len(new),
            "max_abs_drift_s": float((new.t_s_nominal - new.t_s).abs().max()),
            "audit_max_abs_drift_s": float(audit.at[vid, "max_abs_drift_s"]),
            "nominal_axis_equal": bool(np.allclose(new.t_s_nominal.to_numpy()[:n],
                                                   old.t_s.to_numpy()[:n])),
            "detected_agree": float((old.detected.to_numpy()[:n] == new.detected.to_numpy()[:n]).mean()),
            "ear_identical_frac": float((ec_o[:n][both] == ec_n[:n][both]).mean()) if both.any() else np.nan,
            "ear_abs_diff_median": float(np.median(np.abs(ec_o[:n][both] - ec_n[:n][both]))) if both.any() else np.nan,
            "ear_abs_diff_p99": float(np.percentile(np.abs(ec_o[:n][both] - ec_n[:n][both]), 99)) if both.any() else np.nan,
        })
        b = baselines[subj]
        variants = {
            "V0-repro": aggregate.window_features(old, b, WINDOW_S, STRIDE_S)[0],
            "V-landmark": aggregate.window_features(new.assign(t_s=new.t_s_nominal), b, WINDOW_S, STRIDE_S)[0],
            "V-membership": aggregate.window_features(new, b, WINDOW_S, STRIDE_S)[0],
            "V-time": window_features_t(new, b)[0],
        }
        ref = old_csv[old_csv.video_id == vid].set_index("window_start_s")
        Xref = detector.build_features(ref.reset_index(), detector.FEATURES)
        Xref["duration_s"] = ref["duration_s"].to_numpy()
        Xref.index = ref.index
        for name, rows in variants.items():
            X = _features(rows).set_index("window_start_s") if rows else pd.DataFrame()
            keys = sorted(set(Xref.index) | set(X.index))
            for k in keys:
                r = {"video_id": vid, "subject_id": subj, "class": vinfo.at[vid, "class"],
                     "variant": name, "window_start_s": k,
                     "in_old": k in Xref.index, "in_new": k in X.index}
                for f in COMPARED:
                    r[f"old_{f}"] = Xref.at[k, f] if k in Xref.index else np.nan
                    r[f"new_{f}"] = X.at[k, f] if k in X.index else np.nan
                win_rows.append(r)
        print(f"{vid}: done", flush=True)

    W = pd.DataFrame(win_rows)
    F = pd.DataFrame(frame_rows)
    RES.mkdir(exist_ok=True)
    W.to_csv(RES / "vfr_followup_windows.csv", index=False)
    F.to_csv(RES / "vfr_followup_frames.csv", index=False)

    # Per video: PRIMARY = relative change of the window mean; SECONDARY = max per-window.
    pv = []
    for (vid, var), g in W[W.in_old & W.in_new].groupby(["video_id", "variant"]):
        r = {"video_id": vid, "variant": var, "class": g["class"].iloc[0],
             "subject_id": g["subject_id"].iloc[0], "n_matched": len(g),
             "n_old_only": int(((W.video_id == vid) & (W.variant == var) & W.in_old & ~W.in_new).sum()),
             "n_new_only": int(((W.video_id == vid) & (W.variant == var) & ~W.in_old & W.in_new).sum())}
        for f in COMPARED:
            o, nn = g[f"old_{f}"].astype(float), g[f"new_{f}"].astype(float)
            ok = np.isfinite(o) & np.isfinite(nn)
            mo, mn = o[ok].mean(), nn[ok].mean()
            r[f"rel_{f}"] = abs(mn - mo) / abs(mo) if ok.any() and mo != 0 else np.nan
            okw = ok & (o != 0)
            r[f"maxwin_rel_{f}"] = float((np.abs(nn[okw] - o[okw]) / np.abs(o[okw])).max()) if okw.any() else np.nan
            r[f"nan_mismatch_{f}"] = int((np.isfinite(o) != np.isfinite(nn)).sum())
        pv.append(r)
    PV = pd.DataFrame(pv)
    PV.to_csv(RES / "vfr_followup_per_video.csv", index=False)

    summ = []
    for var, g in PV.groupby("variant"):
        for f in COMPARED:
            summ.append({"variant": var, "feature": f, "n_videos": int(g[f"rel_{f}"].notna().sum()),
                         "median_rel": g[f"rel_{f}"].median(), "max_rel": g[f"rel_{f}"].max(),
                         "argmax_video": g.loc[g[f"rel_{f}"].idxmax(), "video_id"] if g[f"rel_{f}"].notna().any() else "",
                         "median_maxwin_rel": g[f"maxwin_rel_{f}"].median(),
                         "max_maxwin_rel": g[f"maxwin_rel_{f}"].max()})
    S = pd.DataFrame(summ)
    S.to_csv(RES / "vfr_followup_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(F.to_string(index=False))
    print(S.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
