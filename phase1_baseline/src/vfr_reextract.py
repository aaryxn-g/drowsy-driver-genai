"""Experiment 0 follow-up, Step 2: re-extract the variable-frame-rate videos on a PTS time axis.

Pre-registered in PROJECT_TRACKER.md (commit 77e47ab). extract.py and video.py are NOT
modified: this module reuses OrientedVideo, downscale, the same landmarker and
geometry.frame_features unchanged, and differs from extract.process_video in one thing only,
the time axis:

  * t_s          = (CAP_PROP_POS_MSEC of this frame - that of frame 0) / 1000
  * t_s_nominal  = idx / fps, the axis extract.py writes, kept beside it for the diff
  * the landmarker receives the PTS-based timestamp (forced strictly increasing; every forced
    step is counted), because MediaPipe VIDEO mode tracks and smooths on timestamps
  * ts_ms, the integer timestamp actually given to the landmarker, is stored per frame

--jitter-ms J (noise-floor runs, tracker row 2026-12-06 "Experiment 0c") adds uniform noise in
[-J, +J] ms to the LANDMARKER timestamp only, before rounding; t_s stays the true PTS, so the
re-run differs from the unjittered one in the tracker's input alone. The generator is seeded per
video from (--seed, crc32(video_id)), so a jittered run is reproducible.

Output goes to data/frames_posmsec/, so data/frames/ is untouched and the two can be diffed.

DECODE INTEGRITY (Experiment 0c diagnosis, 2026-12-06). This container caps tasks (threads
included) at cgroup pids.max = 2048. Unpinned, one worker uses ~92 threads (FFmpeg decode and
swscale pools sized to 64 CPUs, plus XNNPACK) and up to ~250 during the 180-degree pixel check;
at 14 workers that reaches the cap, swscale then fails to build its conversion graph ("Failed
initializing scaling graph (Resource temporarily unavailable)") and OpenCV returns an all-black
frame WITHOUT raising. That, not the landmarker, made 06_0, 13_0 and 26_5 differ between runs.
Two guards, both default on: --cpus-per-worker pins each worker to its own CPU block before any
pool is created (FFmpeg, swscale and XNNPACK size their pools from the affinity mask; landmarks
are invariant to it), and every worker's stderr is captured per video: any swscaler or
resource-exhaustion line, or any all-black frame, FAILS the video instead of writing it.

Usage:
    python -m src.vfr_reextract --root /home/Shivang/data/UTA-RLDD --ids ids.txt --workers 12
"""
from __future__ import annotations

import os

# Before numpy is imported: OpenBLAS sizes its pool at import time (64 threads on this machine).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
STDERR_FATAL = ("swscaler", "Resource temporarily unavailable", "pthread_create failed")


class DecodeIntegrityError(RuntimeError):
    """A frame reached the landmarker that the decoder did not produce correctly."""


def _pids() -> str:
    try:
        return (Path("/sys/fs/cgroup/pids.current").read_text().strip() + "/"
                + Path("/sys/fs/cgroup/pids.max").read_text().strip())
    except OSError:
        return "n/a"


_BLOCK = None


def _pin_worker(counter, cpus_per_worker: int) -> None:
    """Pool initializer: pin this worker to its own block of CPUs before any thread pool exists."""
    global _BLOCK
    if cpus_per_worker <= 0:
        return
    with counter.get_lock():
        k = counter.value
        counter.value += 1
    cpus = sorted(os.sched_getaffinity(0))
    n_blocks = max(1, len(cpus) // cpus_per_worker)
    b = k % n_blocks
    _BLOCK = set(cpus[b * cpus_per_worker:(b + 1) * cpus_per_worker])
    os.sched_setaffinity(0, _BLOCK)
DEFAULT_OUT = HERE / "data" / "frames_posmsec"
DEFAULT_MANIFEST = HERE / "data" / "manifest.csv"


def next_timestamp(rel_ms: float, last_ts: int, rng=None, jitter_ms: float = 0.0) -> tuple[int, bool]:
    """The landmarker timestamp for a frame at rel_ms: optionally jittered, rounded to an int,
    forced strictly above last_ts. Returns (ts, forced)."""
    x = rel_ms + (rng.uniform(-jitter_ms, jitter_ms) if jitter_ms > 0 else 0.0)
    ts = int(round(x))
    if ts <= last_ts:
        return last_ts + 1, True
    return ts, False


def process_video_pts(path: Path, landmarker, max_width: int = 640, jitter_ms: float = 0.0,
                      rng=None, landmarker_ts: str = "pts") -> tuple[pd.DataFrame, dict]:
    import cv2
    from . import geometry, video
    from .extract import FEATURE_COLUMNS

    cols = FEATURE_COLUMNS[:2] + ["t_s_nominal", "pos_msec", "ts_ms"] + FEATURE_COLUMNS[2:]
    rows: list[dict] = []
    idx = 0
    t0_ms = None
    last_ts = -1
    forced = 0
    black = 0
    with video.OrientedVideo(path) as source:
        fps = source.info.fps
        cap = source._cap  # read-only access to the capture OrientedVideo already owns
        while True:
            frame = source.read()
            if frame is None:
                break
            pos = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if t0_ms is None:
                t0_ms = pos
            rel_ms = pos - t0_ms
            # "nominal" replays the committed extractor's timestamps, round(1000 idx / fps)
            ts_src = rel_ms if landmarker_ts == "pts" else 1000.0 * idx / fps
            ts, was_forced = next_timestamp(ts_src, last_ts, rng, jitter_ms)
            forced += was_forced
            last_ts = ts

            if not frame.any():
                black += 1  # an exactly-zero frame is what a failed swscale conversion returns
            frame = video.downscale(frame, max_width)
            fh, fw = frame.shape[:2]
            pts = landmarker(frame, ts)
            row = {"frame": idx, "t_s": rel_ms / 1000.0, "t_s_nominal": idx / fps,
                   "pos_msec": pos, "ts_ms": ts, "detected": pts is not None}
            if pts is None:
                row.update({c: float("nan") for c in FEATURE_COLUMNS[3:]})
            else:
                row.update(geometry.frame_features(pts, fw, fh))
            rows.append(row)
            idx += 1
    df = pd.DataFrame(rows, columns=cols)
    drift = (df.t_s_nominal - df.t_s).abs()
    meta = {"fps": fps, "n_frames": len(df), "forced_monotonic_steps": forced, "jitter_ms": jitter_ms,
            "n_black_frames": black,
            "max_abs_drift_s": float(drift.max()) if len(df) else float("nan"),
            "detection_rate": float(df.detected.mean()) if len(df) else 0.0,
            "n_nonincreasing_pts": int((np.diff(df.t_s.to_numpy()) <= 0).sum())}
    return df, meta


def run_one(video_id: str, path: str, out_dir: str, jitter_ms: float = 0.0, seed: int = 0,
            landmarker_ts: str = "pts") -> dict:
    import cv2
    import zlib
    cv2.setNumThreads(1)
    from .landmarks import FaceLandmarker
    t = time.time()
    out = Path(out_dir) / f"{video_id}.parquet"
    rng = np.random.default_rng([seed, zlib.crc32(video_id.encode())]) if jitter_ms > 0 else None
    import tempfile
    pids_start = _pids()
    # Capture this worker's C-level stderr (FFmpeg logs there) for the duration of the video.
    with tempfile.TemporaryFile(mode="w+b") as err:
        saved = os.dup(2)
        os.dup2(err.fileno(), 2)
        try:
            with FaceLandmarker() as fl:
                df, meta = process_video_pts(Path(path), fl, jitter_ms=jitter_ms, rng=rng,
                                             landmarker_ts=landmarker_ts)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        err.seek(0)
        lines = err.read().decode("utf-8", "replace").splitlines()
    fatal = [ln for ln in lines if any(m in ln for m in STDERR_FATAL)]
    if fatal or meta["n_black_frames"]:
        raise DecodeIntegrityError(f"{video_id}: {len(fatal)} decoder/resource errors, "
                                   f"{meta['n_black_frames']} all-black frames, pids at start {pids_start}; "
                                   f"first: {fatal[:1]}")
    df.to_parquet(out, index=False)
    meta.update({"video_id": video_id, "seed": seed, "seconds_elapsed": round(time.time() - t, 1),
                 "backend": fl.backend, "pids_at_start": pids_start,
                 "cpus": sorted(_BLOCK) if _BLOCK else "all", "n_stderr_lines": len(lines)})
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--ids", required=True, type=Path, help="one video_id per line")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--jitter-ms", type=float, default=0.0,
                    help="uniform +/- jitter on the landmarker timestamp only (noise-floor runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--landmarker-ts", choices=["pts", "nominal"], default="pts",
                    help="nominal = round(1000 idx/fps), the committed extract.py timestamps")
    ap.add_argument("--cpus-per-worker", type=int, default=4,
                    help="pin each worker to its own CPU block (0 = unpinned, the pre-fix behaviour)")
    args = ap.parse_args()

    ids = [s.strip() for s in args.ids.read_text().split() if s.strip()]
    man = pd.read_csv(args.manifest, dtype=str).set_index("video_id")
    missing = [i for i in ids if i not in man.index or not (args.root / man.at[i, "relpath"]).exists()]
    if missing:
        raise SystemExit(f"videos missing: {missing}")
    if args.out.resolve() == (HERE / "data" / "frames").resolve():
        raise SystemExit("refusing to write into data/frames")
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (args.out / f"{i}.parquet").exists()]
    # Longest first, so the pool does not end waiting on one long video.
    todo.sort(key=lambda i: -(args.root / man.at[i, "relpath"]).stat().st_size)
    print(f"{len(ids)} requested, {len(todo)} to do", flush=True)

    log = args.out / "_reextract_log.jsonl"
    import multiprocessing as mp
    if args.cpus_per_worker * args.workers > len(os.sched_getaffinity(0)):
        raise SystemExit("workers x cpus-per-worker exceeds the CPUs available")
    counter = mp.Value("i", 0)
    with ProcessPoolExecutor(args.workers, initializer=_pin_worker,
                             initargs=(counter, args.cpus_per_worker)) as ex:
        futs = {ex.submit(run_one, i, str(args.root / man.at[i, "relpath"]), str(args.out),
                          args.jitter_ms, args.seed, args.landmarker_ts): i
                for i in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                meta = f.result()
            except Exception as exc:
                print(f"[{k}/{len(todo)}] {futs[f]} FAILED {exc!r}", flush=True)
                continue
            with log.open("a") as fh:
                fh.write(json.dumps(meta) + "\n")
            print(f"[{k}/{len(todo)}] {meta['video_id']} {meta['n_frames']} frames "
                  f"drift {meta['max_abs_drift_s']:.3f}s forced {meta['forced_monotonic_steps']} "
                  f"{meta['seconds_elapsed']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
