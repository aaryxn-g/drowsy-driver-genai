"""Experiment 0c, decision (4): log-independent screen for frames corrupted at decode.

Pre-registered in PROJECT_TRACKER.md (row "FOUR DECISIONS", commit a518e03). Per video:

  (i)   lead_undetected   leading run of detected == False at the start of the parquet
        face_right_after  detection rate over the 30 frames after that run (a real empty start
                          is usually followed by more misses; a corrupted one by a clean face)
  (ii)  first_geom_z      max robust z (|x - median| / (1.4826 MAD), whole video, detected frames)
                          of the first detected frame over ear_corrected, nose_y_norm, pitch,
                          face_scale
  (iii) all-black frames  a parquet stores no pixels; their footprint is (i). The replay below
                          counts black frames in a CLEAN decode, which must be 0.
  (iv)  PREFIX REPLAY     the first N frames re-decoded under the fixed configuration (pinned
                          worker, stderr guard), re-landmarked with the extraction's own
                          timestamps, compared bit for bit with the parquet. The landmarker is
                          deterministic on identical frames (392/392 probes), so a mismatch means
                          the extraction saw different frames. POSITIVE TEST; covers the start only.

    python -m src.corruption_screen --frames data/frames --ts committed --tag committed
    python -m src.corruption_screen --frames data/frames_pts --ts ts_ms --tag corrected

Writes results/corruption_screen_{tag}.csv (aggregate per-video flags; no landmarks).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .vfr_reextract import STDERR_FATAL, _pin_worker

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"
RES = HERE / "results"
ROOT = Path(os.environ.get("RLDD_ROOT", "/home/Shivang/data/UTA-RLDD"))
N_PREFIX = 90
CMP = ["ear_corrected", "mar", "pitch", "nose_y_norm", "face_scale", "yaw", "roll"]
GEOM = ["ear_corrected", "nose_y_norm", "pitch", "face_scale"]


def signatures(df: pd.DataFrame) -> dict:
    det = df.detected.to_numpy(bool)
    lead = int(np.argmax(det)) if det.any() else len(det)
    after = det[lead:lead + 30]
    out = {"n_frames": len(df), "detection_rate": float(det.mean()), "lead_undetected": lead,
           "face_right_after": float(after.mean()) if len(after) else np.nan}
    zs = {}
    if det.any():
        d = df[det]
        first = df.iloc[lead]
        for c in GEOM:
            x = d[c].to_numpy(float)
            med = np.nanmedian(x)
            mad = 1.4826 * np.nanmedian(np.abs(x - med))
            zs[c] = abs(first[c] - med) / mad if mad > 0 else np.nan
    out["first_geom_z"] = float(np.nanmax(list(zs.values()))) if zs else np.nan
    out["first_geom_z_feature"] = max(zs, key=lambda k: -np.inf if np.isnan(zs[k]) else zs[k]) if zs else ""
    return out


def _replay(args) -> dict:
    """Fresh decode + landmarks of the first N frames, guarded; returns per-frame arrays."""
    vid, path, ts = args
    import tempfile
    import cv2
    cv2.setNumThreads(1)
    from . import geometry, video
    from .landmarks import FaceLandmarker
    rows, black = [], 0
    with tempfile.TemporaryFile(mode="w+b") as err:
        saved = os.dup(2)
        os.dup2(err.fileno(), 2)
        try:
            with FaceLandmarker() as fl, video.OrientedVideo(Path(path)) as src:
                for t in ts:
                    f = src.read()
                    if f is None:
                        break
                    black += int(not f.any())
                    f = video.downscale(f, 640)
                    pts = fl(f, int(t))
                    r = {"detected": pts is not None}
                    if pts is not None:
                        g = geometry.frame_features(pts, f.shape[1], f.shape[0])
                        r.update({c: g.get(c, np.nan) for c in CMP})
                    else:
                        r.update({c: np.nan for c in CMP})
                    rows.append(r)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        err.seek(0)
        fatal = [ln for ln in err.read().decode("utf-8", "replace").splitlines()
                 if any(m in ln for m in STDERR_FATAL)]
    return {"video_id": vid, "rows": rows, "replay_black_frames": black, "replay_decoder_errors": len(fatal)}


def compare(parq: pd.DataFrame, rep: list[dict]) -> dict:
    n = min(len(rep), len(parq))
    R = pd.DataFrame(rep).iloc[:n]
    P = parq.iloc[:n]
    diff = ~(R.detected.to_numpy() == P.detected.to_numpy(bool))
    for c in CMP:
        if c in P:
            a, b = R[c].to_numpy(float), P[c].to_numpy(float)
            diff |= ~((a == b) | (np.isnan(a) & np.isnan(b)))
    first = int(np.argmax(diff)) if diff.any() else -1
    return {"replay_frames": n, "prefix_identical": bool(not diff.any()), "first_mismatch_frame": first,
            "n_mismatch_frames": int(diff.sum()),
            "lead_undetected_replay": int(np.argmax(R.detected.to_numpy())) if R.detected.any() else n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--ts", choices=["ts_ms", "committed"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args(argv)
    man = pd.read_csv(DATA / "manifest.csv", dtype=str).set_index("video_id")
    ids = ([s for s in a.ids.read_text().split() if s] if a.ids
           else sorted(p.stem for p in a.frames.glob("*.parquet")))
    sig, jobs = {}, []
    for v in ids:
        df = pd.read_parquet(a.frames / f"{v}.parquet")
        sig[v] = (signatures(df), df.iloc[:N_PREFIX])
        if a.ts == "ts_ms":
            ts = df.ts_ms.to_numpy()[:N_PREFIX]
        else:
            fps = float(man.at[v, "fps"])
            ts = np.round(1000.0 * np.arange(min(N_PREFIX, len(df))) / fps).astype(np.int64)
        jobs.append((v, str(ROOT / man.at[v, "relpath"]), ts))
    counter = mp.Value("i", 0)
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_pin_worker, initargs=(counter, 4)) as ex:
        for k, r in enumerate(ex.map(_replay, jobs), 1):
            v = r["video_id"]
            s, head = sig[v]
            row = {"video_id": v, "subject_id": man.at[v, "subject_id"], "class": man.at[v, "class"],
                   "baseline_source": man.at[v, "class"] == "alert", **s,
                   "replay_black_frames": r["replay_black_frames"],
                   "replay_decoder_errors": r["replay_decoder_errors"], **compare(head, r["rows"])}
            row["heuristic_flag"] = bool((row["lead_undetected"] > 0 and row["face_right_after"] >= 0.9)
                                         or row["first_geom_z"] > 6)
            row["replay_valid"] = row["replay_black_frames"] == 0 and row["replay_decoder_errors"] == 0
            row["CORRUPTED"] = bool(row["replay_valid"] and not row["prefix_identical"])
            rows.append(row)
            if k % 20 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    T = pd.DataFrame(rows)
    T.insert(0, "extraction", a.tag)
    T.insert(1, "frames_dir", str(a.frames))
    out = RES / f"corruption_screen_{a.tag}.csv"
    T.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(f"{len(T)} videos; replay valid {int(T.replay_valid.sum())}; prefix identical "
          f"{int(T.prefix_identical.sum())}; CORRUPTED {int(T.CORRUPTED.sum())} "
          f"(baseline sources {int((T.CORRUPTED & T.baseline_source).sum())}); heuristic flags "
          f"{int(T.heuristic_flag.sum())}")
    cols = ["video_id", "class", "lead_undetected", "lead_undetected_replay", "face_right_after", "first_geom_z",
            "first_mismatch_frame", "n_mismatch_frames", "heuristic_flag", "CORRUPTED"]
    print(T[T.CORRUPTED | T.heuristic_flag | ~T.replay_valid][cols].round(2).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
