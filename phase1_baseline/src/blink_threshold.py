"""Blink-threshold robustness check (tracker row 2026-12-07, PRE-REGISTERED before it ran).

BLINK_MAX_S at 0.38, 0.40, 0.42 s; nothing else changed. Tables rebuilt from data/frames_pts with
the final baselines by the unchanged Experiment 0c builder (vfr_rerun.run_tables), written to
data/*_pts_b0NN.csv. The 0.40 rebuild must equal the final table exactly.

  tables  --threshold 0.38       build one threshold's window and video tables
  verify                         0.40 rebuild == data/window_features_w60_s30_pts.csv, video table too
  compare --ref-batch B --batch 0.38=B1 --batch 0.42=B2
                                 headline values at each threshold against the 0.40 reference's
                                 95% subject-bootstrap CIs; criterion as pre-registered

Writes results/blink_threshold_sensitivity.csv (appended).
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config, vfr_rerun
from . import vfr_headline as H
from .audit import load_votes

HERE = Path(__file__).resolve().parents[1]
DATA, RES = HERE / "data", HERE / "results"
THRESHOLDS = (0.38, 0.40, 0.42)


def tag(th: float) -> str:
    return f"b{round(th * 100):03d}"


def paths(th: float) -> tuple[Path, Path]:
    return (DATA / f"window_features_w60_s30_pts_{tag(th)}.csv", DATA / f"video_features_pts_{tag(th)}.csv")


def build(th: float) -> int:
    if th not in THRESHOLDS:
        raise SystemExit(f"threshold {th} not pre-registered")
    config.BLINK_MAX_S = th  # read at call time by blinks._classify (used by V-time too)
    w, v = paths(th)
    scratch = DATA / "blink_threshold"; scratch.mkdir(exist_ok=True)
    vfr_rerun.WIN_NEW, vfr_rerun.VID_NEW, vfr_rerun.RES = w, v, scratch
    vfr_rerun.SUFFIX = f"_{tag(th)}"
    rc = vfr_rerun.run_tables()
    print(f"BLINK_MAX_S={config.BLINK_MAX_S}: wrote {w.name}, {v.name}")
    return rc


def verify() -> int:
    ok = True
    for new, ref in zip(paths(0.40), (vfr_rerun.WIN_NEW, vfr_rerun.VID_NEW)):
        a, b = pd.read_csv(new), pd.read_csv(ref)
        same = a.shape == b.shape and list(a.columns) == list(b.columns) and a.equals(b)
        print(f"{new.name} == {ref.name}: {same}")
        ok &= same
    if not ok:
        raise SystemExit("STOP: the 0.40 rebuild does not equal the final table")
    return 0


def compare(ref_batch: str, batches: dict[float, str]) -> int:
    vp = RES / "detector_window_votes.csv"
    ref = {t: load_votes(vp, ref_batch, 60.0, t, "hgb") for t in ("3class", "binary")}
    ref_v = pd.read_csv(paths(0.40)[1], dtype={"subject_id": str, "video_id": str})
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    rows, verdicts = [], {}
    for th, b in sorted(batches.items()):
        new = {t: load_votes(vp, b, 60.0, t, "hgb") for t in ("3class", "binary")}
        new_v = pd.read_csv(paths(th)[1], dtype={"subject_id": str, "video_id": str})
        r = []
        for task in ("3class", "binary"):
            r += H.detector_rows("main detector (no_mouth)", ref[task], new[task], task)
        r = [x for x in r if not (x["result"].endswith("binary") and x["metric"] == "macro_f1")]
        r += H.gate3(ref_v, new_v)
        r25, verdict = H.section25(ref["3class"], new["3class"], paths(0.40)[1], paths(th)[1])
        r += r25
        g3 = new_v.groupby("class").perclos80_mean.mean()
        verdicts[th] = {"gate3_order_holds": bool(g3["alert"] < g3["low_vigilant"] < g3["drowsy"]),
                        "section25_survives": verdict["new"]["survives"],
                        "section25_survives_at_040": verdict["old"]["survives"]}
        for x in r:
            rows.append({"run_id": run, "threshold_s": th, "batch": b, "ref_batch_040": ref_batch, **x,
                         "outside_040_ci": x["changed"]})
    T = pd.DataFrame(rows).drop(columns=["changed"])
    moved = bool(T.outside_040_ci.any()) or not all(
        v["gate3_order_holds"] and v["section25_survives"] for v in verdicts.values())
    T["conclusion_moved_any"] = moved
    out = RES / "blink_threshold_sensitivity.csv"
    T.to_csv(out, mode="a", header=not out.exists(), index=False)
    pd.set_option("display.width", 250)
    print(T[["threshold_s", "result", "metric", "old", "old_ci_lo", "old_ci_hi", "new",
             "outside_040_ci"]].round(4).to_string(index=False))
    print(json.dumps(verdicts, indent=2))
    print("CONCLUSION MOVED:", moved)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables"); t.add_argument("--threshold", type=float, required=True)
    sub.add_parser("verify")
    c = sub.add_parser("compare")
    c.add_argument("--ref-batch", required=True)
    c.add_argument("--batch", action="append", required=True, help="THRESHOLD=BATCH")
    a = ap.parse_args(argv)
    if a.cmd == "tables":
        return build(a.threshold)
    if a.cmd == "verify":
        return verify()
    return compare(a.ref_batch, {float(k): v for k, v in (x.split("=") for x in a.batch)})


if __name__ == "__main__":
    raise SystemExit(main())
