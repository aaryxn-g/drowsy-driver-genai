"""Reproducibility tooling (tracker row 2026-12-07, decisions after the 0c reproducibility failure).

  detector  hash every window-level prediction and probability of src.detector's leave-one-fold-out
            for one window table and feature set, per task / model / seed
  ablation  hash every prediction of gen.velocity_ablation's detector, per model / feature set / seed,
            on the synthetic clips and the driving clips
  loadtest  run the seed-0 restricted 3-class HGB fingerprint in fresh subprocesses: quiet at OMP 8,
            at OMP 8 under artificial load, and at OMP 1 under the same load; report distinct hashes

OMP_NUM_THREADS must be set in the environment BEFORE this module imports sklearn; `detector` and
`ablation` refuse to run unless it is "1", except inside `loadtest`, which sets it per subprocess.

Usage:
  OMP_NUM_THREADS=1 python -m src.repro detector --windows W --feature-set no_mouth --out a.json
  OMP_NUM_THREADS=1 python -m src.repro ablation --windows W --drivers D --out a.json
  python -m src.repro loadtest --out results/repro_loadtest.csv
  python -m src.repro compare a.json b.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
P2 = HERE.parent / "phase2_generator"


def _h(*arrays) -> str:
    import numpy as np
    m = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        m.update(str(a.dtype).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def _vote_hash(v) -> str:
    return _h(v["video_id"].astype(str).to_numpy().astype("U"), v["pred"].astype(str).to_numpy().astype("U"))


def verify_logged(fp_path: str, batch: str) -> int:
    """The logged batch's video votes must hash to the twice-repeated fingerprints."""
    import pandas as pd
    F = json.loads(Path(fp_path).read_text())
    V = pd.read_csv(HERE / "results" / "detector_window_votes.csv", dtype={"video_id": str})
    V = V[V.run_id.str.startswith(batch)]
    bad, n = [], 0
    for (task, model, seed), g in V.groupby(["task", "model", "seed"]):
        k = f"vote/{task}/{model}/s{seed}"
        n += 1
        if F.get(k) != _vote_hash(g.sort_values("video_id")):
            bad.append(k)
    print(f"{batch}: {n} logged task/model/seed vote sets; {len(bad)} differ from fingerprints {bad}")
    return 1 if bad or n == 0 else 0


def _need_single_thread(allow: bool = False) -> None:
    if os.environ.get("OMP_NUM_THREADS") != "1" and not allow:
        raise SystemExit("OMP_NUM_THREADS must be 1 (set before launch)")
    if os.environ.get("PYTHONNOUSERSITE") != "1" and not allow:
        raise SystemExit("PYTHONNOUSERSITE must be 1 (~/.local pandas 2.3.2 parses CSV inexactly)")


def fp_detector(windows: Path, feature_set: str, tasks, models, seeds) -> dict:
    from . import detector as det
    W = det.load_windows(windows)
    out = {}
    for task in tasks:
        for model in models:
            for s in seeds:
                p, _ = det.cross_validate(W, task, model, s, det.FEATURE_SETS[feature_set])
                prob = p[[c for c in p.columns if c.startswith("p_")]].to_numpy()
                out[f"{task}/{model}/s{s}"] = _h(p["pred"].astype(str).to_numpy().astype("U"), prob)
                v = det.video_vote(p, det.CLASSES[task]).sort_values("video_id")
                out[f"vote/{task}/{model}/s{s}"] = _vote_hash(v)
    return out


def fp_ablation(windows: Path, drivers: Path) -> dict:
    sys.path.insert(0, str(P2))
    import pandas as pd
    from gen import label_consistency as lc
    from gen.label_consistency import RES, det
    from gen.velocity_ablation import MODELS, SETS
    W = det.load_windows(windows)
    syn = pd.read_csv(RES / "label_consistency_clips.csv", dtype={"driving_subject": str})
    real = pd.read_csv(drivers, dtype={"driving_subject": str})
    out = {}
    for model in MODELS:
        for fs in SETS:
            lc.FEATS = det.FEATURE_SETS[fs]
            ps, pr = [], []
            for s in lc.SEEDS:
                ps.append(lc.predict(W, syn, model, s)); pr.append(lc.predict(W, real, model, s))
                out[f"{model}/{fs}/s{s}"] = _h(ps[-1].astype("U"), pr[-1].astype("U"))
            import numpy as np
            # the same agreement the logged run reports (velocity_ablation.agreement), for matching
            out[f"agree/{model}/{fs}/syn"] = repr(float((np.stack(ps, 1) == syn.true_class.to_numpy()[:, None]).mean(1).mean()))
            out[f"agree/{model}/{fs}/drv"] = repr(float((np.stack(pr, 1) == real.true_class.to_numpy()[:, None]).mean(1).mean()))
    return out


def verify_logged_ablation(fp_path: str, csv_path: str, batch: str) -> int:
    import pandas as pd
    F = json.loads(Path(fp_path).read_text())
    L = pd.read_csv(csv_path)
    L = L[L.batch_id == batch]
    bad = [f"{r.model}/{r.feature_set}" for r in L.itertuples()
           if F[f"agree/{r.model}/{r.feature_set}/syn"] != repr(float(r.synthetic_agree))
           or F[f"agree/{r.model}/{r.feature_set}/drv"] != repr(float(r.driving_agree_driver_level))]
    print(f"ablation {batch}: {len(L)} rows; {len(bad)} differ from fingerprints {bad}")
    return 1 if bad or L.empty else 0


def loadtest(out_csv: Path, n_burn: int, n_idle_threads: int, reps_load: int) -> int:
    import pandas as pd
    W = HERE / "data" / "window_features_w60_s30_pts.csv"
    cmd = [sys.executable, "-m", "src.repro", "detector", "--windows", str(W), "--feature-set",
           "no_mouth", "--tasks", "3class", "--models", "hgb", "--seeds", "0", "--allow-threads"]

    def one(omp: int, cond: str) -> dict:
        env = {**os.environ, "OMP_NUM_THREADS": str(omp)}
        t0 = time.time()
        r = subprocess.run(cmd + ["--out", "-"], cwd=HERE, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            return {"condition": cond, "omp": omp, "hash": "ERROR", "stderr": r.stderr[-300:]}
        h = json.loads(r.stdout.strip().splitlines()[-1])["3class/hgb/s0"]
        load = os.getloadavg()[0]
        pids = Path("/sys/fs/cgroup/pids.current").read_text().strip()
        print(f"{cond:10} OMP {omp:2}  {h}  load {load:.0f}  pids {pids}  {time.time() - t0:.0f}s",
              flush=True)
        return {"condition": cond, "omp": omp, "hash": h, "loadavg_1m": load, "pids_current": pids}

    rows = [one(8, "quiet") for _ in range(3)]
    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(n_burn)]
    idle = subprocess.Popen([sys.executable, "-c",
                             "import threading,time\n"
                             f"ev=threading.Event()\n"
                             f"ts=[threading.Thread(target=ev.wait,daemon=True) for _ in range({n_idle_threads})]\n"
                             "[t.start() for t in ts]\n"
                             "time.sleep(10**6)"])
    time.sleep(10)
    try:
        rows += [one(8, "load") for _ in range(reps_load)]
        rows += [one(1, "load") for _ in range(3)]
    finally:
        for p in burners + [idle]:
            p.kill()
    rows += [one(8, "quiet_after") for _ in range(2)]
    df = pd.DataFrame(rows)
    df.insert(0, "n_burn_procs", n_burn); df.insert(1, "n_idle_threads", n_idle_threads)
    df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    ref = set(df[df.condition == "quiet"].hash)
    print("quiet reference hashes:", ref)
    for (c, o), g in df.groupby(["condition", "omp"]):
        print(f"{c:12} OMP {o}: {g.hash.nunique()} distinct, {(~g.hash.isin(ref)).sum()}/{len(g)} differ from quiet")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detector")
    d.add_argument("--windows", type=Path, required=True)
    d.add_argument("--feature-set", required=True)
    d.add_argument("--tasks", nargs="+", default=["3class", "binary"])
    d.add_argument("--models", nargs="+", default=["hgb", "logreg"])
    d.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    d.add_argument("--out", required=True)
    d.add_argument("--allow-threads", action="store_true")
    a = sub.add_parser("ablation")
    a.add_argument("--windows", type=Path, required=True)
    a.add_argument("--drivers", type=Path, required=True)
    a.add_argument("--out", required=True)
    lt = sub.add_parser("loadtest")
    lt.add_argument("--out", type=Path, default=HERE / "results" / "repro_loadtest.csv")
    lt.add_argument("--burn", type=int, default=64)
    lt.add_argument("--idle-threads", type=int, default=1500)
    lt.add_argument("--reps", type=int, default=8)
    va = sub.add_parser("verify-ablation")
    va.add_argument("fingerprints"); va.add_argument("csv"); va.add_argument("batch")
    vl = sub.add_parser("verify-logged")
    vl.add_argument("fingerprints"); vl.add_argument("batch")
    c = sub.add_parser("compare")
    c.add_argument("a"); c.add_argument("b")
    args = ap.parse_args(argv)

    if args.cmd == "loadtest":
        return loadtest(args.out, args.burn, args.idle_threads, args.reps)
    if args.cmd == "verify-ablation":
        return verify_logged_ablation(args.fingerprints, args.csv, args.batch)
    if args.cmd == "verify-logged":
        return verify_logged(args.fingerprints, args.batch)
    if args.cmd == "compare":
        A, B = json.loads(Path(args.a).read_text()), json.loads(Path(args.b).read_text())
        diff = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k))
        print(f"{len(A)} vs {len(B)} keys; {len(diff)} differ" + (f": {diff}" if diff else ""))
        return 1 if diff or set(A) != set(B) else 0
    _need_single_thread(getattr(args, "allow_threads", False))
    res = (fp_detector(args.windows, args.feature_set, args.tasks, args.models, args.seeds)
           if args.cmd == "detector" else fp_ablation(args.windows, args.drivers))
    res = {"_omp": os.environ.get("OMP_NUM_THREADS"), **res}
    txt = json.dumps(res, sort_keys=True)
    if args.out == "-":
        print(txt)
    else:
        Path(args.out).write_text(txt)
        print(f"wrote {args.out}: {len(res) - 1} fingerprints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
