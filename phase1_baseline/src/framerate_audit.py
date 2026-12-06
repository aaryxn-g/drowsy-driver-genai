"""Experiment 0 (docs/next_experiments.md): variable-frame-rate audit of UTA-RLDD.

The extraction pipeline builds its time axis as ``frame_index / CAP_PROP_FPS``
(extract.py, video.py). This module measures, per video, how far that constant-FPS
assumption is from the real presentation timestamps. It reads only; it changes nothing
in the pipeline.

Per video:
  * nominal FPS and declared frame count from the container header (OpenCV)
  * per-frame presentation time from ``CAP_PROP_POS_MSEC`` after every ``grab()``
  * mean / SD / extremes of the inter-frame delta
  * true duration = last PTS - first PTS + median delta (the last frame's own span)
  * nominal duration = declared frame count / nominal FPS
  * discrepancy_pct = 100 * (true - nominal) / nominal   <- the pre-registered quantity
  * max drift of the pipeline's t_s = i / fps against the true PTS timeline
  * an independent ffprobe cross-check (packet PTS, r_frame_rate, avg_frame_rate), so a
    build where POS_MSEC is itself synthesised from i / fps cannot pass silently

Usage:
    python -m src.framerate_audit --root /home/Shivang/data/UTA-RLDD --workers 24
"""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = HERE / "data" / "manifest.csv"
DEFAULT_OUT = HERE / "results" / "framerate_audit.csv"
THRESHOLD_PCT = 2.0
MAX_VIDEOS_OVER = 10


def _frac(s: str) -> float:
    try:
        f = Fraction(s)
        return float(f) if f.denominator else float("nan")
    except (ValueError, ZeroDivisionError):
        return float("nan")


def _delta_stats(ts_ms: np.ndarray, nominal_fps: float, prefix: str) -> dict:
    out: dict = {}
    if len(ts_ms) < 2:
        return out
    d = np.diff(ts_ms)
    med = float(np.median(d))
    true_dur = (ts_ms[-1] - ts_ms[0] + med) / 1000.0
    nominal_dt = 1000.0 / nominal_fps if nominal_fps > 0 else float("nan")
    out.update({
        f"{prefix}n_frames": int(len(ts_ms)),
        f"{prefix}delta_mean_ms": float(d.mean()),
        f"{prefix}delta_sd_ms": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        f"{prefix}delta_median_ms": med,
        f"{prefix}delta_min_ms": float(d.min()),
        f"{prefix}delta_max_ms": float(d.max()),
        f"{prefix}n_nonincreasing": int((d <= 0).sum()),
        f"{prefix}frac_delta_off10pct": float((np.abs(d - nominal_dt) > 0.1 * nominal_dt).mean()),
        f"{prefix}true_fps": (len(ts_ms) - 1) / ((ts_ms[-1] - ts_ms[0]) / 1000.0)
        if ts_ms[-1] > ts_ms[0] else float("nan"),
        f"{prefix}true_duration_s": float(true_dur),
    })
    # Drift of the pipeline's t_s = i / fps against the real timeline.
    if nominal_fps > 0:
        i = np.arange(len(ts_ms))
        drift = i / nominal_fps - (ts_ms - ts_ms[0]) / 1000.0
        out[f"{prefix}max_abs_drift_s"] = float(np.abs(drift).max())
    return out


def _ffprobe(path: Path) -> dict:
    out: dict = {}
    try:
        meta = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=r_frame_rate,avg_frame_rate,nb_frames,time_base,duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, check=True, timeout=600).stdout)
        s = meta["streams"][0]
        out["ffp_r_frame_rate"] = _frac(s.get("r_frame_rate", "0/0"))
        out["ffp_avg_frame_rate"] = _frac(s.get("avg_frame_rate", "0/0"))
        out["ffp_nb_frames"] = int(s["nb_frames"]) if s.get("nb_frames", "").isdigit() else -1
        out["ffp_stream_duration_s"] = float(s.get("duration", "nan"))
        pk = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "packet=pts_time", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True, timeout=1200).stdout
        pts = np.array(sorted(float(x) for x in pk.split() if x not in ("", "N/A"))) * 1000.0
        out["_ffp_pts_ms"] = pts
    except Exception as exc:  # recorded, not swallowed
        out["ffp_error"] = repr(exc)[:200]
    return out


def audit_one(video_id: str, path: str) -> dict:
    import cv2
    cv2.setNumThreads(1)
    p = Path(path)
    row: dict = {"video_id": video_id, "relpath": path}
    # Cap decoder threads: this is a shared machine.
    cap = cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
    if not cap.isOpened():
        row["error"] = "cannot open"
        return row
    nominal_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    row["nominal_fps"] = nominal_fps
    row["pipeline_fps_fallback"] = bool(nominal_fps <= 0 or nominal_fps > 240)
    row["n_frames_declared"] = declared
    row["nominal_duration_s"] = declared / nominal_fps if nominal_fps > 0 else float("nan")

    ts = []
    while cap.grab():
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    ts_ms = np.asarray(ts, dtype=float)
    row.update(_delta_stats(ts_ms, nominal_fps, ""))
    if "true_duration_s" in row and row["nominal_duration_s"] > 0:
        row["discrepancy_pct"] = 100.0 * (row["true_duration_s"] - row["nominal_duration_s"]) \
            / row["nominal_duration_s"]
        row["abs_discrepancy_pct"] = abs(row["discrepancy_pct"])

    ff = _ffprobe(p)
    pts = ff.pop("_ffp_pts_ms", None)
    row.update(ff)
    if pts is not None and len(pts) > 1:
        row.update(_delta_stats(pts, nominal_fps, "ffp_"))
        row["ffp_discrepancy_pct"] = 100.0 * (row["ffp_true_duration_s"] - row["nominal_duration_s"]) \
            / row["nominal_duration_s"]
        # Is POS_MSEC a real timestamp? Compare against ffprobe's packet PTS frame by frame.
        n = min(len(pts), len(ts_ms))
        if n > 1:
            row["posmsec_vs_ffp_max_abs_ms"] = float(np.abs(
                (ts_ms[:n] - ts_ms[0]) - (pts[:n] - pts[0])).max())
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest, dtype={"video_id": str, "subject_id": str})
    missing = [r for r in man.relpath if not (args.root / r).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} videos missing under {args.root}; refusing to audit a subset")

    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(audit_one, r.video_id, str(args.root / r.relpath)): r.video_id
                for r in man.itertuples()}
        for k, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            print(f"[{k}/{len(futs)}] {futs[f]}", flush=True)

    df = pd.DataFrame(rows)
    df["relpath"] = df["relpath"].map(lambda s: str(Path(s).relative_to(args.root)))
    df = man[["video_id", "subject_id", "fold", "class"]].merge(df, on="video_id", how="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    a = df["abs_discrepancy_pct"]
    print(f"\nwrote {args.out} ({len(df)} rows)")
    print(f"median |discrepancy| = {a.median():.4f}%  (criterion: < {THRESHOLD_PCT}%)")
    print(f"videos over {THRESHOLD_PCT}% = {(a > THRESHOLD_PCT).sum()}  (trigger: > {MAX_VIDEOS_OVER})")


if __name__ == "__main__":
    main()
