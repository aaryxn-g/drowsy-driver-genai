"""EXPLORATORY, descriptive, not pre-registered (2026-12-03): PERCLOS non-responders.

    python -m src.exploratory          # writes results/exploratory_perclos_nonresponders.csv

Per subject, the change from the alert video to the drowsy video (split drowsy parts combined as a
duration-weighted mean) for every no_mouth feature. A NON-RESPONDER is a subject whose PERCLOS80 does
not rise (drowsy minus alert <= 0). For each feature: the cohort mean change and the non-responders'
mean change, both in units of the SD of the per-subject change across all subjects (so the cohort
value is a paired effect size, d_z), and how many non-responders change in the cohort's direction.
Per-video features only; nothing is retrained.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import detector as det

OUT = det.DEFAULT_RESULTS / "exploratory_perclos_nonresponders.csv"


def per_subject_change(v: pd.DataFrame, feats) -> pd.DataFrame:
    X = det.build_features(v, feats)
    X["subject_id"], X["class"], X["w"] = v.subject_id.to_numpy(), v["class"].to_numpy(), v.duration_s.to_numpy()

    def wmean(g):
        return pd.Series({f: (np.average(g[f].dropna(), weights=g.loc[g[f].notna(), "w"])
                              if g[f].notna().any() else np.nan) for f in feats})
    m = X.groupby(["subject_id", "class"]).apply(wmean, include_groups=False).unstack("class")
    return pd.DataFrame({f: m[f]["drowsy"] - m[f]["alert"] for f in feats})


def run(features_path=det.DEFAULT_FEATURES, out=OUT, batch=None, acc_out=None) -> pd.DataFrame:
    """Defaults reproduce the committed outputs; Experiment 0c passes the corrected table and batch."""
    v = pd.read_csv(features_path, dtype={"subject_id": str, "video_id": str})
    feats = list(det.FEATURE_SETS["no_mouth"])
    d = per_subject_change(v, feats)
    non = d.index[d.perclos80_mean <= 0]
    rows = []
    for f in feats:
        x = d[f].dropna()
        sd = x.std(ddof=1)
        sign = np.sign(x.mean())
        xn = d.loc[non, f].dropna()
        rows.append({"feature": f, "n_subjects": len(x), "cohort_mean_change_dz": x.mean() / sd,
                     "cohort_frac_same_direction": float((np.sign(x) == sign).mean()),
                     "nonresponders_n": len(xn), "nonresponders_mean_change_dz": xn.mean() / sd,
                     "nonresponders_same_direction": int((np.sign(xn) == sign).sum()),
                     "nonresponder_subjects": ";".join(non), "exploratory": True})
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    accuracy_by_responder(set(non), batch, acc_out)
    print(f"{len(non)} of {len(d)} subjects with no PERCLOS80 increase: {list(non)}")
    print(t.drop(columns=["nonresponder_subjects", "exploratory"]).round(2).to_string(index=False))
    return t


def accuracy_by_responder(non: set, batch=None, out=None) -> pd.DataFrame:
    """Restricted Phase 4 baseline votes (60 s, 3-class HGB, seeds pooled), split by responder status."""
    from .posthoc import RESTRICTED_BATCH
    from .audit import DEFAULT_VOTES, load_votes
    batch = batch or RESTRICTED_BATCH
    v = load_votes(DEFAULT_VOTES, batch, 60.0, "3class", "hgb")
    v = v.assign(group=np.where(v.subject_id.isin(non), "nonresponder", "responder"))
    rows = []
    for (g, c), x in v.groupby(["group", "class"]):
        rows.append({"group": g, "true_class": c, "n_subjects": x.subject_id.nunique(),
                     "n_votes": len(x), "accuracy": float((x["class"] == x.pred).mean()),
                     **{f"pred_{k}": float((x.pred == k).mean()) for k in det.CLASSES["3class"]}})
    for g, x in v.groupby("group"):
        rows.append({"group": g, "true_class": "all", "n_subjects": x.subject_id.nunique(),
                     "n_votes": len(x), "accuracy": float((x["class"] == x.pred).mean())})
    t = pd.DataFrame(rows).assign(source_batch_id=batch, exploratory=True)
    t.to_csv(out or det.DEFAULT_RESULTS / "exploratory_nonresponder_accuracy.csv", index=False)
    print(t.round(3).to_string(index=False))
    return t


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=det.DEFAULT_FEATURES)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--batch", default=None, help="restricted window batch; default the Phase 4 baseline")
    ap.add_argument("--acc-out", type=Path, default=None)
    a = ap.parse_args()
    run(a.features, a.out, a.batch, a.acc_out)
