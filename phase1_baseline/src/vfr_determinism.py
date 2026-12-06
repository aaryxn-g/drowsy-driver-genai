"""Experiment 0c, amendment (3): why do identical-input re-runs diverge (06_0, 13_0, 04_0, 04_10)?

Diagnostic only; writes aggregate outcome counts to results/exp0c_determinism.csv. Frame caches and
decode hashes stay under data/determinism/ (git-ignored; derived from faces, never committed).

    python -m src.vfr_determinism decode           # full-video decode reproducibility, frame by frame
    python -m src.vfr_determinism probe            # landmarker start-up outcome under each condition
    python -m src.vfr_determinism starve           # CAUSAL test: decode with the cgroup task limit nearly used

RESULT (2026-12-06): the landmarker is deterministic (probe: one outcome per video under every
condition). The divergences come from DECODE under task exhaustion: this container's cgroup caps
tasks at pids.max 2048, threads included; near the cap swscale cannot build its conversion graph and
OpenCV returns an all-black frame without raising (starve). The `decode` and `decode-start` runs of
the first attempt were killed: they hit the cap themselves, so they measured nothing.

Outcome of one probe run = the per-frame `detected` flags and ear_corrected of the first K frames,
fed with the main run's landmarker timestamps. It is classified against the two extractions that
disagreed for that video: "new" = data/frames_pts, "ref" = frames_posmsec (06_0, 13_0) or the committed
data/frames (04_0, 04_10).
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"
CACHE = DATA / "determinism"
RES = HERE / "results"
VIDS = {"06_0": "frames_posmsec", "13_0": "frames_posmsec", "04_0": "frames", "04_10": "frames"}
OTHER = "06_10"  # a different video, run first in the same process for the reuse condition
K = 12
ROOT = Path(os.environ.get("RLDD_ROOT", "/home/Shivang/data/UTA-RLDD"))


def _paths() -> dict:
    m = pd.read_csv(DATA / "manifest.csv", dtype=str).set_index("video_id")
    return {v: str(ROOT / m.at[v, "relpath"]) for v in list(VIDS) + [OTHER]}


def _frames(path: str, n: int | None):
    """Exactly what process_video_pts gives the landmarker: oriented, downscaled frames."""
    import cv2
    from . import video
    with video.OrientedVideo(Path(path)) as src:
        cap = src._cap
        i = 0
        while n is None or i < n:
            f = src.read()
            if f is None:
                return
            yield i, float(cap.get(cv2.CAP_PROP_POS_MSEC)), video.downscale(f, 640)
            i += 1


def _decode_hashes(vid_path_threads):
    vid, path, threads = vid_path_threads
    import cv2
    cv2.setNumThreads(threads)
    h = [(i, pos, hashlib.md5(f.tobytes()).hexdigest()) for i, pos, f in _frames(path, None)]
    return vid, threads, h


def _burn(stop_at: float) -> None:
    x = 0
    while time.time() < stop_at:
        x += 1


def stress(n: int, seconds: float) -> list:
    stop = time.time() + seconds
    ps = [mp.Process(target=_burn, args=(stop,), daemon=True) for _ in range(n)]
    for p in ps:
        p.start()
    return ps


def run_decode() -> pd.DataFrame:
    """Each video decoded 4 times: idle 1 thread, idle default threads, and both again under load."""
    P = _paths()
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for load in (False, True):
        ps = stress(48, 900) if load else []
        with mp.get_context("spawn").Pool(8) as pool:
            jobs = [(v, P[v], t) for v in VIDS for t in (1, 0)]
            for vid, threads, h in pool.imap_unordered(_decode_hashes, jobs):
                out[(vid, threads, load)] = h
        for p in ps:
            p.terminate()
    rows = []
    for vid in VIDS:
        runs = {k: v for k, v in out.items() if k[0] == vid}
        ref = next(iter(runs.values()))
        same = all(len(h) == len(ref) and all(a[2] == b[2] and a[1] == b[1] for a, b in zip(h, ref))
                   for h in runs.values())
        n_ts = len(pd.read_parquet(DATA / "frames_pts" / f"{vid}.parquet", columns=["frame"]))
        rows.append({"check": "decode", "video_id": vid, "condition": "4 decodes: 1/default threads x idle/load",
                     "n_runs": len(runs), "n_frames": len(ref), "n_frames_match_parquet": len(ref) == n_ts,
                     "n_distinct_outcomes": 1 if same else 2, "outcomes": "all frames bit-identical" if same
                     else "frame hashes differ"})
    return pd.DataFrame(rows)


def _start_hashes(args):
    """Fresh process, as run_one: cv2 threads 1, open, first K frames hashed."""
    vid, path = args
    import cv2
    cv2.setNumThreads(1)
    from . import video
    try:
        return vid, tuple(hashlib.md5(f.tobytes()).hexdigest() for _, _, f in _frames(path, K)), ""
    except video.RotationCheckError as e:
        return vid, (), type(e).__name__


def run_decode_start(reps: int) -> pd.DataFrame:
    """Every video opened `reps` times in fresh processes, 14 concurrent, 48 busy: are the first K frames stable?"""
    P = _paths()
    P["26_5"] = str(ROOT / pd.read_csv(DATA / "manifest.csv", dtype=str).set_index("video_id").at["26_5", "relpath"])
    vids = list(VIDS) + ["26_5"]
    rows = []
    for name, n_stress in (("fresh process, 14 concurrent, 48 busy", 48), ("fresh process, 14 concurrent, idle", 0)):
        ps = stress(n_stress, 3600) if n_stress else []
        with mp.get_context("spawn").Pool(14, maxtasksperchild=1) as pool:
            res = pool.map(_start_hashes, [(v, P[v]) for _ in range(reps) for v in vids], chunksize=1)
        for p in ps:
            p.terminate()
        for v in vids:
            r = [x for x in res if x[0] == v]
            ok = [h for _, h, e in r if not e]
            sigs = sorted(set(ok), key=ok.count, reverse=True)
            diff_frames = sorted({i for s in sigs[1:] for i in range(K) if s[i] != sigs[0][i]})
            rows.append({"check": "decode, first frames", "video_id": v, "condition": name, "n_runs": len(r),
                         "n_distinct_outcomes": len(sigs) + (1 if len(ok) < len(r) else 0),
                         "outcomes": f"{len(ok)} decoded, {len(r) - len(ok)} RotationCheckError; "
                                     f"modal {ok.count(sigs[0]) if sigs else 0}",
                         "first_detected_frames": "frames differing from modal: "
                                                  + (" ".join(map(str, diff_frames)) or "none")})
        print(pd.DataFrame(rows[-len(vids):]).to_string(index=False), flush=True)
    return pd.DataFrame(rows)


def _decode_first(path: str, n: int = 8) -> tuple:
    import subprocess, sys
    code = ("import sys, hashlib; sys.path.insert(0, %r); import cv2; cv2.setNumThreads(1); "
            "from src.vfr_determinism import _frames; "
            "print(' '.join(hashlib.md5(f.tobytes()).hexdigest() for _, _, f in _frames(%r, %d)))"
            % (str(HERE), path, n))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    errs = [ln for ln in r.stderr.splitlines() if "swscaler" in ln or "Resource temporarily" in ln]
    return tuple(r.stdout.split()), len(errs)


def _ballast(free: int, life: float, ready) -> None:
    import threading
    mx = int(Path("/sys/fs/cgroup/pids.max").read_text())
    cur = int(Path("/sys/fs/cgroup/pids.current").read_text())
    ev = threading.Event()
    for _ in range(max(mx - cur - free, 0)):
        threading.Thread(target=ev.wait, args=(life,), daemon=True).start()
    ready.set()
    time.sleep(life)


def run_starve() -> pd.DataFrame:
    """Decode the first 8 frames clean, with all but 40 cgroup tasks held by idle threads, and clean again."""
    zero = hashlib.md5(np.zeros((360, 640, 3), np.uint8).tobytes()).hexdigest()
    P = _paths()
    rows = []
    for v in ("06_0", "13_0"):
        clean1, e1 = _decode_first(P[v])
        ready = mp.Event()
        b = mp.Process(target=_ballast, args=(40, 40.0, ready))
        b.start()
        ready.wait()
        starved, e2 = _decode_first(P[v])
        b.join()
        clean2, e3 = _decode_first(P[v])
        n_black = sum(h == zero for h in starved)
        rows.append({"check": "decode with cgroup tasks exhausted (40 free)", "video_id": v,
                     "condition": "clean / starved / clean, first 8 frames", "n_runs": 3,
                     "n_distinct_outcomes": len({clean1, starved, clean2}),
                     "outcomes": f"clean runs identical {clean1 == clean2}; starved == clean {starved == clean1}; "
                                 f"starved all-black frames {n_black}/8; swscaler errors {e1}/{e2}/{e3}",
                     "first_detected_frames": ""})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def _cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    P = _paths()
    for v, p in P.items():
        f = CACHE / f"{v}_first{K}.npz"
        if not f.exists():
            fr = [x for _, _, x in _frames(p, K)]
            ts = pd.read_parquet(DATA / "frames_pts" / f"{v}.parquet", columns=["ts_ms"]).ts_ms.to_numpy()[:K]
            np.savez(f, frames=np.stack(fr), ts=ts)


def _probe_one(args):
    """Fresh process. Returns per-frame detected flags and ear_corrected for the first K frames."""
    vid, cpus, reuse = args
    if cpus is not None:
        os.sched_setaffinity(0, cpus)
    import cv2
    cv2.setNumThreads(1)
    from . import geometry
    from .landmarks import FaceLandmarker
    if reuse:
        z = np.load(CACHE / f"{OTHER}_first{K}.npz")
        with FaceLandmarker() as fl:
            for fr, t in zip(z["frames"], z["ts"]):
                fl(fr, int(t))
    z = np.load(CACHE / f"{vid}_first{K}.npz")
    det, ear = [], []
    with FaceLandmarker() as fl:
        for fr, t in zip(z["frames"], z["ts"]):
            pts = fl(fr, int(t))
            det.append(pts is not None)
            ear.append(geometry.frame_features(pts, fr.shape[1], fr.shape[0])["ear_corrected"]
                       if pts is not None else np.nan)
    return vid, np.array(det), np.array(ear, float)


def _classify(vid, det, ear, refs) -> str:
    for name, (d, e) in refs[vid].items():
        if np.array_equal(det, d) and np.array_equal(ear, e, equal_nan=True):
            return name
    return "other"


def run_probe(reps: int) -> pd.DataFrame:
    _cache()
    refs = {}
    for v, refdir in VIDS.items():
        refs[v] = {}
        for name, d in (("new", "frames_pts"), ("ref", refdir)):
            p = pd.read_parquet(DATA / d / f"{v}.parquet", columns=["detected", "ear_corrected"]).iloc[:K]
            refs[v][name] = (p.detected.to_numpy(bool), p.ear_corrected.to_numpy(float))
    ncpu = len(os.sched_getaffinity(0))
    conds = [  # name, affinity per run, concurrent workers, stress processes, reuse
        ("all cores, idle, sequential", None, 1, 0, False),
        ("all cores, 14 concurrent, idle", None, 14, 0, False),
        ("all cores, 14 concurrent, 48 busy processes", None, 14, 48, False),
        ("all cores, 14 concurrent, 48 busy, process reuse", None, 14, 48, True),
        ("1 core each, 14 concurrent, 48 busy processes", "one", 14, 48, False),
        ("4 cores each, 14 concurrent, idle", "four", 14, 0, False),
        ("1 core each, sequential, idle", "one", 1, 0, False),
    ]
    rows = []
    for name, aff, workers, n_stress, reuse in conds:
        jobs = []
        for r in range(reps):
            for i, v in enumerate(VIDS):
                k = r * len(VIDS) + i
                cpus = None if aff is None else ({k % ncpu} if aff == "one"
                                                 else {(4 * k + j) % ncpu for j in range(4)})
                jobs.append((v, cpus, reuse))
        ps = stress(n_stress, 3600) if n_stress else []
        t = time.time()
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, maxtasksperchild=None if reuse else 1) as pool:
            res = pool.map(_probe_one, jobs, chunksize=1)
        for p in ps:
            p.terminate()
        for v in VIDS:
            outs = [_classify(v, d, e, refs) for vv, d, e in res if vv == v]
            sigs = {(d.tobytes(), np.nan_to_num(e, nan=-1).tobytes()) for vv, d, e in res if vv == v}
            acq = sorted({int(np.argmax(d)) if d.any() else -1 for vv, d, e in res if vv == v})
            rows.append({"check": "landmarker start-up", "video_id": v, "condition": name,
                         "n_runs": len(outs), "n_distinct_outcomes": len(sigs),
                         "outcomes": ", ".join(f"{o}={outs.count(o)}" for o in ("new", "ref", "other")
                                               if outs.count(o)),
                         "first_detected_frames": " ".join(map(str, acq))})
        print(f"{name}: {time.time() - t:.0f}s", flush=True)
        print(pd.DataFrame(rows[-len(VIDS):]).to_string(index=False), flush=True)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["decode", "probe", "decode-start", "starve"])
    ap.add_argument("--reps", type=int, default=14)
    a = ap.parse_args(argv)
    T = {"decode": run_decode, "probe": lambda: run_probe(a.reps),
         "decode-start": lambda: run_decode_start(a.reps), "starve": run_starve}[a.what]()
    out = RES / "exp0c_determinism.csv"
    T.insert(0, "run_at", pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ"))
    T.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(T.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
