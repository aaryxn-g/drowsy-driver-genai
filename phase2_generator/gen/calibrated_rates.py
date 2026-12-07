"""Calibrated-subset agreement rates for the label-consistency check (report Section 6.1).

The velocity ablation logs the calibrated subset's GAP but not its two agreement rates. This
recomputes them for the restricted (no_mouth) HGB detector, unchanged, on both inputs:

  old: committed window table + committed driver rows  (must reproduce 47.7% / 70.0% / -22.3)
  0c:  corrected window table + regenerated driver rows (must reproduce the single-threaded,
       pinned-package re-run velocity_ablation_label_consistency_0c_st1.csv to 1e-9: pooled and
       calibrated gap; the 2026-12-06 0c run, -18.8 / -16.2, was computed with pandas 2.3.2 and is
       superseded, tracker 2026-12-07)

Each run must also reproduce its logged pooled gap before anything is written. Nothing is generated and no rule is re-applied: this fills two descriptive numbers.

Runs in the `drowsy` env:  PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m gen.calibrated_rates [--no-log]
Writes results/label_consistency_calibrated_rates.csv (appended per run_id).
"""
from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone

import pandas as pd

from . import label_consistency as lc
from .label_consistency import P1, RES, det
from .velocity_ablation import agreement

INPUTS = {
    "old": (P1 / "data" / "window_features_w60_s30.csv", RES / "label_consistency_drivers.csv",
            -24.4, -22.3),
    "0c": (P1 / "data" / "window_features_w60_s30_pts.csv", RES / "label_consistency_drivers_pts.csv",
           None, None),
}
ST1 = RES / "velocity_ablation_label_consistency_0c_st1.csv"


def main() -> int:
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
        raise SystemExit("OMP_NUM_THREADS=1 and PYTHONNOUSERSITE=1 are required")
    st1 = pd.read_csv(ST1)
    st1 = st1[(st1.model == "hgb") & (st1.feature_set == "no_mouth")].iloc[0]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    syn = pd.read_csv(RES / "label_consistency_clips.csv", dtype={"driving_subject": str})
    cal = syn.stage.isin(lc.CALIBRATED).to_numpy()
    rows = []
    for name, (wpath, dpath, gap_logged, cal_logged) in INPUTS.items():
        windows = det.load_windows(wpath)
        real = pd.read_csv(dpath, dtype={"driving_subject": str})
        feats = det.FEATURE_SETS["no_mouth"]
        a_syn = agreement(windows, syn, feats, "hgb")
        a_drv = pd.Series(agreement(windows, real, feats, "hgb"), index=real.driving_clip_id)
        paired = syn.driving_clip_id.map(a_drv).to_numpy()
        gap, gap_cal = 100 * (a_syn - paired).mean(), 100 * (a_syn - paired)[cal].mean()
        if gap_logged is None:
            ok = abs(gap - st1.gap_pts) < 1e-9 and abs(gap_cal - st1.gap_calibrated_pts) < 1e-9
            gap_logged, cal_logged = st1.gap_pts, st1.gap_calibrated_pts
        else:
            ok = round(gap, 1) == gap_logged and round(gap_cal, 1) == cal_logged
        if not ok:
            raise SystemExit(f"{name}: gap {gap:.2f} / calibrated {gap_cal:.2f} does not reproduce "
                             f"logged {gap_logged} / {cal_logged}")
        rows.append({"run_id": f"{run_id}-{name}", "inputs": name, "model": "hgb",
                     "feature_set": "no_mouth", "windows": wpath.name, "drivers": dpath.name,
                     "n_synthetic_all": len(syn), "n_synthetic_calibrated": int(cal.sum()),
                     "synthetic_agree_all": a_syn.mean(), "driving_agree_all": paired.mean(),
                     "gap_all_pts": gap,
                     "synthetic_agree_calibrated": a_syn[cal].mean(),
                     "driving_agree_calibrated": paired[cal].mean(),
                     "gap_calibrated_pts": gap_cal})
        print(f"{name:4} all: syn {a_syn.mean():.3f} drv {paired.mean():.3f} gap {gap:+.1f} | "
              f"calibrated: syn {a_syn[cal].mean():.3f} drv {paired[cal].mean():.3f} gap {gap_cal:+.1f}")
    if "--no-log" in sys.argv:
        return 0
    out = RES / "label_consistency_calibrated_rates.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
