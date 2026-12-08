"""Static Space: deploy/space/features.js (under node) reproduces the Python feature pipeline.

Both sides get the SAME per-frame landmarker output, so only the feature arithmetic is compared.

1. Generated clips. Three generated clips (synthetic identities, kept outside the repo, see EX) are decoded once by the
   Python extractor (vfr_reextract.process_video_pts, the code that built data/frames_pts, with the
   same face_landmarker.task the Space bundles). The calibration clip's EAR gives the baseline
   (blinks.estimate_baseline in Python, baselineFrom in JS) and each clip is scored as one stretch,
   as the upload tab scores it (vfr_compare.summarise_t, fps = aggregate.video_fps).
   Input is UNCORRECTED `ear`, as in the browser.

2. Training-table rows. For 15 UTA-RLDD videos (one per class per fold) every 60 s window is rebuilt
   by features.js from the per-frame parquets, with `ear_corrected`, the subject's alert baseline and
   the borrowed next-frame timestamp, and compared with the committed-analysis table
   data/window_features_w60_s30_pts.csv. This shows the port reproduces the numbers the model was
   trained on, not just a re-run of the Python code. Server only; nothing per-frame is written to
   the repo.

TOLERANCE: relative 1e-9 (absolute 1e-12 near zero) on every feature, and identical NaN pattern.
The inputs are identical, so the only legitimate differences are floating-point summation order
(numpy's pairwise sums vs JS left-to-right, ~1e-15 relative over ~1800 frames) and the rounding of
event durations to 1e-9 s that both sides apply before the 0.40 s / 1.00 s class boundaries.
Anything larger is a porting error. The separate question, what uncorrected EAR costs against the
trained (corrected) pipeline, is measured by src/space_uncorrected_ear.py and printed in (1).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SPACE = REPO.parent / "deploy" / "space"
# The clips are generated faces animated with motion from UTA-RLDD drivers, so they are not
# committed or shipped; they live outside the repo (CLAUDE.md: nothing participant-derived).
EX = Path(os.environ.get("SPACE_PARITY_CLIPS",
                         Path.home() / "aaryan_drowsy_private" / "space_parity_clips"))
HARNESS = Path(__file__).with_name("js") / "features_parity.mjs"
CLIPS = {"calibration": "syn02_calibration_alert.mp4", "alert": "syn02_score_alert.mp4",
         "drowsy": "syn02_score_drowsy.mp4"}
REL, ABS = 1e-9, 1e-12
PIN = os.environ.get("OMP_NUM_THREADS") == "1" and os.environ.get("PYTHONNOUSERSITE") == "1"


def node_bin():
    for c in (os.environ.get("NODE"), shutil.which("node"),
              str(Path.home() / "miniconda3" / "envs" / "spacenode" / "bin" / "node")):
        if c and Path(c).exists():
            return c
    return None


def run_js(cases, tmp):
    node = node_bin()
    if node is None:
        pytest.skip("node not found (set NODE=/path/to/node)")
    clean = lambda a: [None if not np.isfinite(v) else float(v) for v in a]
    for c in cases:
        c["ear"], c["t"] = clean(c["ear"]), [float(v) for v in c["t"]]
        if c.get("calib") is not None:
            c["calib"] = clean(c["calib"])
    # per-frame values (UTA-RLDD-derived in the table test): written only for node, deleted after
    try:
        (tmp / "in.json").write_text(json.dumps({"cases": cases}))
        subprocess.run([node, str(HARNESS), str(SPACE / "features.js"), str(tmp / "in.json"),
                        str(tmp / "out.json")], check=True, timeout=600)
        return {o["id"]: o for o in json.loads((tmp / "out.json").read_text())}
    finally:
        for f in ("in.json", "out.json"):
            (tmp / f).unlink(missing_ok=True)


def compare(py: dict, js: dict, feats) -> pd.DataFrame:
    rows = []
    for f in feats:
        a = float(py[f]); b = js[f]
        b = float("nan") if b is None else float(b)
        if np.isnan(a) or np.isnan(b):
            rows.append({"feature": f, "python": a, "js": b, "rel_diff": 0.0 if np.isnan(a) and np.isnan(b) else np.inf})
            continue
        d = abs(a - b)
        rows.append({"feature": f, "python": a, "js": b, "rel_diff": 0.0 if d <= ABS else d / max(abs(a), ABS)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def det():
    if not PIN:
        pytest.skip("needs PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 (CLAUDE.md, Environment)")
    from src import detector
    return detector


@pytest.fixture(scope="module")
def clip_frames(tmp_path_factory):
    """Per-frame tables of the three example clips, decoded once by the Python extractor."""
    if not all((EX / f).exists() for f in CLIPS.values()):
        pytest.skip("example clips missing")
    pytest.importorskip("mediapipe")
    from src import landmarks, vfr_reextract
    task = SPACE / "face_landmarker.task"
    out = {}
    for k, f in CLIPS.items():  # a fresh VIDEO-mode landmarker per clip: timestamps restart at 0
        with landmarks.FaceLandmarker(model_path=task if task.exists() else None) as lm:
            out[k], meta = vfr_reextract.process_video_pts(EX / f, lm)
        assert meta["n_nonincreasing_pts"] == 0
    return out


def test_example_clips(det, clip_frames, tmp_path):
    from src import aggregate, blinks, config
    from src.vfr_compare import summarise_t
    feats = det.FEATURE_SETS["no_head"]
    cal = clip_frames["calibration"]
    cases, py, py_corr = [], {}, {}
    b_raw = blinks.estimate_baseline(cal["ear"].to_numpy(float))
    b_cor = blinks.estimate_baseline(cal["ear_corrected"].to_numpy(float))
    for k, df in clip_frames.items():
        t = df["t_s"].to_numpy(float)
        assert t[0] == 0.0
        fps = aggregate.video_fps(df)
        for col, b, store in (("ear", b_raw, py), ("ear_corrected", b_cor, py_corr)):
            o = blinks.openness(df[col].to_numpy(float), b)
            s = summarise_t(o, df["mar"].to_numpy(float), df["pitch"].to_numpy(float), t, fps, b)
            assert np.isfinite(o).mean() >= config.MIN_WINDOW_COVERAGE
            store[k] = det.build_features(pd.DataFrame([{**s, "video_id": k, "nose_y_drift": 0,
                                                         "face_scale_drift": 0, "pitch_centered_std": 0}]),
                                          feats).iloc[0].to_dict()
        cases.append({"id": k, "ear": df["ear"].to_numpy(float), "t": t,
                      "calib": cal["ear"].to_numpy(float), "base": None, "fps": None, "tNext": None})
    js = run_js(cases, tmp_path)

    lines = []
    for k in CLIPS:
        jb = js[k]["base"]
        assert abs(jb["open"] - b_raw.ear_open) <= 1e-12 and abs(jb["closed"] - b_raw.ear_closed) <= 1e-12
        assert js[k]["features"] is not None, f"{k}: features.js dropped the clip"
        c = compare(py[k], js[k]["features"], feats)
        y = compare(py_corr[k], js[k]["features"], feats)
        c["rel_diff_vs_corrected"] = y["rel_diff"].to_numpy()
        c.insert(0, "clip", k)
        lines.append(c)
    tbl = pd.concat(lines)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print("\n" + tbl.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    bad = tbl[tbl.rel_diff > REL]
    assert bad.empty, f"features.js disagrees with Python on identical input:\n{bad}"


def test_training_table_rows(det, tmp_path):
    from src import aggregate, blinks
    from src.vfr_rerun import PTS, WIN_NEW, manifest
    if not WIN_NEW.exists() or not PTS.exists():
        pytest.skip("training table or per-frame parquets not present (server only)")
    feats = det.FEATURE_SETS["no_head"]
    W = pd.read_csv(WIN_NEW, dtype={"video_id": str, "subject_id": str})
    man = manifest()
    pick = man.groupby(["fold", "class"]).head(1)
    assert len(pick) == 15
    subj = man[man.subject_id.isin(pick.subject_id)]
    base, problems = aggregate.build_baselines(subj, PTS, True)
    assert not problems, problems

    cases, expected = [], {}
    for r in pick.to_dict("records"):
        df = aggregate.load_frames(PTS, r["video_id"])
        t = df["t_s"].to_numpy(float)
        fps = aggregate.video_fps(df)
        b = base[r["subject_id"]]
        rows = W[W.video_id == r["video_id"]]
        X = det.build_features(rows.reset_index(drop=True), feats)
        for (_, row), (_, x) in zip(rows.iterrows(), X.iterrows()):
            s = float(row.window_start_s)
            idx = np.flatnonzero((t >= s) & (t < s + 60.0))
            cid = f"{r['video_id']}@{s:g}"
            expected[cid] = x.to_dict()
            cases.append({"id": cid, "ear": df["ear_corrected"].to_numpy(float)[idx], "t": t[idx],
                          "base": {"open": b.ear_open, "closed": b.ear_closed, "span": b.span},
                          "calib": None, "fps": fps,
                          "tNext": float(t[idx[-1] + 1]) if idx[-1] + 1 < len(t) else None})
    js = run_js(cases, tmp_path)
    tbl = pd.concat([compare(expected[k], js[k]["features"], feats).assign(window=k) for k in expected])
    worst = tbl.groupby("feature").rel_diff.max()
    print(f"\ntraining-table parity: {len(expected)} windows from 15 videos; max relative diff per feature:\n"
          + worst.to_string(float_format=lambda v: f"{v:.2e}"))
    assert all(js[k]["features"] is not None for k in expected), "features.js dropped a window the table kept"
    bad = tbl[tbl.rel_diff > REL]
    assert bad.empty, f"features.js disagrees with the training table:\n{bad.head(20)}"
