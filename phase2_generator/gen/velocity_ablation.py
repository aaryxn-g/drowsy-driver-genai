"""POST-HOC velocity ablation of the label-consistency check (tracker row 2026-12-03).

Nothing is generated and no gate is re-tested. The 75b3fc5 check is re-run unchanged except for
the detector's input feature set: no_mouth (must reproduce the committed −24.4), level_only,
velocity, no_velocity. Inputs are the per-clip and per-driver feature rows already committed in
results/label_consistency_{clips,drivers}.csv, so every set sees the identical clips.

Reading rule (declared before computing, HGB): mechanism SUPPORTED iff
  level_only gap >= −10 points, AND
  95% CI of (level_only gap − no_mouth gap), resampling driving clips, lies above 0, AND
  level_only real 3-class video accuracy >= 45% (from detector_window_runs.csv, checked in the report).

Runs in the `drowsy` env:  python -m gen.velocity_ablation

Experiment 0c (tracker, pre-registered d5dc0a3) re-runs it with --windows (corrected table),
--drivers (driver rows recomputed from the corrected parquets) and --tag; the committed −24.4
reproduction check applies only to the default inputs.
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import label_consistency as lc
from .label_consistency import P1, RES, SEEDS, det

SETS = ("no_mouth", "level_only", "velocity", "no_velocity")
MODELS = ("hgb", "logreg")
N_BOOT = 5000
COMMITTED_GAP_PTS = -24.4


def agreement(windows, items, feats, model) -> np.ndarray:
    lc.FEATS = feats  # predict() reads the module-level feature list
    preds = np.stack([lc.predict(windows, items, model, s) for s in SEEDS], axis=1)
    return (preds == items.true_class.to_numpy()[:, None]).mean(axis=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=Path, default=P1 / "data" / "window_features_w60_s30.csv")
    ap.add_argument("--drivers", type=Path, default=RES / "label_consistency_drivers.csv")
    ap.add_argument("--tag", default="", help="output suffix; non-empty skips the -24.4 reproduction check")
    a = ap.parse_args(argv)
    suffix = f"_{a.tag}" if a.tag else ""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    windows = det.load_windows(a.windows)
    syn = pd.read_csv(RES / "label_consistency_clips.csv", dtype={"driving_subject": str})
    real = pd.read_csv(a.drivers, dtype={"driving_subject": str})
    fold_of = windows.groupby("subject_id").fold.first()
    for t in (syn, real):
        if not (t.driving_subject.map(fold_of).astype(int) == t.driving_fold.astype(int)).all():
            raise SystemExit("driving fold disagrees with the window table")
    clips = sorted(syn.driving_clip_id.unique())
    idx = {c: i for i, c in enumerate(clips)}
    syn_clip = syn.driving_clip_id.map(idx).to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(clips), size=(N_BOOT, len(clips)))
    w = np.stack([np.bincount(d, minlength=len(clips)) for d in draws])[:, syn_clip]  # boot x clip

    rows, gaps = [], {}
    for model in MODELS:
        for fs in SETS:
            feats = det.FEATURE_SETS[fs]
            a_syn = agreement(windows, syn, feats, model)
            a_drv = pd.Series(agreement(windows, real, feats, model), index=real.driving_clip_id)
            paired = syn.driving_clip_id.map(a_drv).to_numpy()
            diff = a_syn - paired
            boot = (w @ diff) / w.sum(axis=1)
            gaps[(model, fs)] = diff
            cal = syn.stage.isin(lc.CALIBRATED).to_numpy()
            rows.append({
                "run_id": f"{run_id}-{model}-{fs}", "batch_id": run_id, "post_hoc": True,
                "model": model, "feature_set": fs, "n_features": len(feats),
                "n_synthetic": len(syn), "n_driving_clips": len(clips),
                "synthetic_agree": a_syn.mean(), "driving_agree_paired": paired.mean(),
                "driving_agree_driver_level": a_drv.mean(),
                "gap_pts": 100 * diff.mean(),
                "gap_ci_lo": 100 * np.percentile(boot, 2.5), "gap_ci_hi": 100 * np.percentile(boot, 97.5),
                "gap_calibrated_pts": 100 * diff[cal].mean(),
                **{f"gap_{c}_pts": 100 * diff[(syn.true_class == c).to_numpy()].mean()
                   for c in lc.LABELS},
                "pass_75b3fc5_margin": bool(diff.mean() >= -lc.MARGIN),
            })
            print(f"{model:6} {fs:12} syn {a_syn.mean():.3f}  drv {paired.mean():.3f}  "
                  f"gap {100 * diff.mean():+6.1f} [{rows[-1]['gap_ci_lo']:+.1f}, {rows[-1]['gap_ci_hi']:+.1f}]")
    out = pd.DataFrame(rows)

    nm = out[(out.model == "hgb") & (out.feature_set == "no_mouth")].gap_pts.iloc[0]
    if not a.tag and round(nm, 1) != COMMITTED_GAP_PTS:
        raise SystemExit(f"no_mouth gap {nm:.2f} does not reproduce the committed {COMMITTED_GAP_PTS}")

    contrasts = {}
    for model in MODELS:
        for fs in SETS[1:]:
            d = gaps[(model, fs)] - gaps[(model, "no_mouth")]
            b = (w @ d) / w.sum(axis=1)
            contrasts[f"{model}:{fs}-no_mouth"] = {
                "pts": 100 * d.mean(), "ci_lo": 100 * np.percentile(b, 2.5),
                "ci_hi": 100 * np.percentile(b, 97.5)}
    lvl = out[(out.model == "hgb") & (out.feature_set == "level_only")].iloc[0]
    c = contrasts["hgb:level_only-no_mouth"]
    verdict = {"run_id": run_id, "post_hoc": True, "declared_in": "tracker row 2026-12-03",
               "no_mouth_reproduces_committed": (True if not a.tag else "n/a, corrected inputs"),
               "windows": a.windows.name, "drivers": a.drivers.name, "tag": a.tag,
               "level_only_gap_pts": lvl.gap_pts, "crit1_gap_ge_minus10": bool(lvl.gap_pts >= -10),
               "contrast_level_minus_no_mouth": c, "crit2_contrast_ci_above_0": bool(c["ci_lo"] > 0),
               "crit3": "level_only real 3-class video accuracy >= 45%: read from detector_window_runs.csv",
               "contrasts": contrasts, "n_boot": N_BOOT, "bootstrap_unit": "driving clip"}
    out.to_csv(RES / f"velocity_ablation_label_consistency{suffix}.csv", index=False)
    (RES / f"velocity_ablation_verdict{suffix}.json").write_text(json.dumps(verdict, indent=2, default=float))
    print(json.dumps(verdict, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
