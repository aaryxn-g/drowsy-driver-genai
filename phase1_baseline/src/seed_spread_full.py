"""Experiment 4b: seed-only spread of the skin-tone gap on the FULL-feature model. DESCRIPTIVE,
with one pre-registered reading rule (tracker row written and committed before this ran).

Why: report Section 3.1 dismisses the full-feature skin-tone gap (20.2, p 0.047; SD form p 0.037)
partly because seed alone produces gaps that size. That spread (Experiment 4, N = 60) was measured
on the RESTRICTED model. This run measures it on the model the p-value comes from.

Design: all 60 subjects, official folds, leave-one-fold-out, 3-class HGB, 60 s windows, corrected
table, feature set "full", random_state d = 0..19 (the 20 runs differ only by seed, as Experiment 4's
N = 60 column). Per seed: video votes, per-subject confusion matrices, skin-tone groups by the audit
collapse rules (>= 3 subjects, unknown excluded), and the gap statistics computed by
posthoc.gap_statistics exactly as Section 3.1: max-min macro F1 and SD of group F1 (ddof 0). Chance:
group labels permuted across the eligible subjects, 2000 permutations per seed, null mean, 95th
percentile and p for each statistic.

Reproduction gate (must pass or nothing is logged): pooling seeds 0-4 must give the logged
full-feature point values of gaps batch 20261207T075838Z-eab208 (max-min 0.201783, SD 0.089413)
to 1e-6, which checks both the votes and the gap code against Section 3.1.

Usage: OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 python -m src.seed_spread_full [--no-log] --fp FP.json
"""
from __future__ import annotations

import argparse
import json
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from . import audit
from . import detector as det
from .posthoc import gap_statistics
from .repro import _h

R = det.REPO / "results"
WIN = det.REPO / "data" / "window_features_w60_s30_pts.csv"
SEEDS = range(20)
FEATS = det.FEATURE_SETS["full"]
LABELS = list(det.CLASSES["3class"])
AXIS = "skin_tone"
N_PERM = 2000
REF = {"batch": "20261207T075838Z-eab208", "maxmin_f1": 0.201783, "sd_f1": 0.089413}
OBSERVED = 0.2018  # the full-feature gap under discussion (Section 3.1)
_W = None


def _init():
    global _W
    _W = det.select_task(det.load_windows(WIN), "3class").reset_index(drop=True)


def votes_for(seed: int):
    det.assert_subject_level_folds(_W)
    p, _ = det.cross_validate(_W, "3class", "hgb", seed, FEATS)  # _check_split asserted per fold
    v = det.video_vote(p, LABELS)
    fp = _h(p["pred"].to_numpy().astype("U"), p[[f"p_{c}" for c in LABELS]].to_numpy())
    return seed, v, fp


def eligible_groups() -> pd.Series:
    g = audit.collapse_labels(pd.read_csv(det.DEFAULT_ANNOTATIONS, dtype=str)).set_index("subject_id")
    lab = g[AXIS]
    lab = lab[~lab.isin(audit.NOT_IN_GAP)]
    cnt = lab.value_counts()
    return lab[lab.isin(cnt.index[cnt >= det.MIN_SUBJECTS_FOR_GAP])].sort_index()


def gaps(v: pd.DataFrame, lab: pd.Series, n_perm: int, rng_seed) -> dict:
    cms = {s: confusion_matrix(g["class"], g["pred"], labels=LABELS) for s, g in v.groupby("subject_id")}
    subj = list(lab.index)
    allcm = np.stack([cms[s] for s in subj]).reshape(len(subj), -1)
    names = sorted(lab.unique())
    code = lab.map({n: i for i, n in enumerate(names)}).to_numpy()
    point_cm = np.stack([allcm[code == i].sum(0) for i in range(len(names))]).reshape(len(names), 3, 3)
    point = gap_statistics(point_cm)
    prng = np.random.default_rng(rng_seed)
    perm = np.empty((n_perm, len(names), 9))
    for k in range(n_perm):
        pl = prng.permutation(code)
        perm[k] = np.stack([allcm[pl == i].sum(0) for i in range(len(names))])
    null = gap_statistics(perm.reshape(n_perm, len(names), 3, 3))
    out = {}
    for st in ("maxmin_f1", "sd_f1"):
        val = float(point[st])
        out.update({st: val, f"{st}_null_mean": float(np.mean(null[st])),
                    f"{st}_null_p95": float(np.percentile(null[st], 95)),
                    f"{st}_p": float((1 + np.sum(null[st] >= val - 1e-12)) / (1 + n_perm))})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--fp", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
        raise SystemExit("OMP_NUM_THREADS=1 and PYTHONNOUSERSITE=1 are required")
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        res = sorted(ex.map(votes_for, SEEDS), key=lambda r: r[0])
    with open(a.fp, "w") as f:
        json.dump({f"seed{s}": fp for s, _, fp in res}, f, sort_keys=True)
    lab = eligible_groups()

    # reproduction gate: seeds 0-4 pooled must reproduce Section 3.1's full-feature point values
    pooled = pd.concat([v for s, v, _ in res if s < 5])
    chk = gaps(pooled, lab, 1, 0)
    for st in ("maxmin_f1", "sd_f1"):
        if abs(chk[st] - REF[st]) > 1e-6:
            raise SystemExit(f"REPRODUCTION GATE FAILED: pooled seeds 0-4 {st} {chk[st]:.6f} "
                             f"vs logged {REF[st]} ({REF['batch']}); nothing logged")
    print(f"reproduction gate passed: max-min {chk['maxmin_f1']:.6f}, SD {chk['sd_f1']:.6f}")

    rows = []
    for s, v, _ in res:
        acc = float((v["class"] == v.pred).mean())
        mf1 = float(f1_score(v["class"], v.pred, labels=LABELS, average="macro", zero_division=0))
        rows.append({"seed": s, "accuracy": acc, "macro_f1": mf1, **gaps(v, lab, N_PERM, [s, 1])})
    T = pd.DataFrame(rows)
    mm, sd = T.maxmin_f1, T.sd_f1
    contains = bool(mm.min() <= OBSERVED <= mm.max())
    print(T.round(4).to_string(index=False))
    print(f"max-min range {100*mm.min():.1f}-{100*mm.max():.1f}, median {100*mm.median():.1f}; "
          f"above own p95: {(mm > T.maxmin_f1_null_p95).sum()}/20; p<0.05: {(T.maxmin_f1_p < 0.05).sum()}/20")
    print(f"SD range {100*sd.min():.1f}-{100*sd.max():.1f}, median {100*sd.median():.1f}; "
          f"above own p95: {(sd > T.sd_f1_null_p95).sum()}/20; p<0.05: {(T.sd_f1_p < 0.05).sum()}/20")
    print(f"RULE: spread contains 20.2 -> {contains}")
    if a.no_log:
        return 0
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    T = T.assign(batch_id=batch, git_commit=det._git_commit(), table=WIN.name, model="hgb",
                 feature_set="full", axis=AXIS, groups=";".join(sorted(lab.unique())),
                 n_per_group=";".join(str(n) for n in lab.value_counts().sort_index()),
                 n_perm=N_PERM, gate_ref=REF["batch"], rule_contains_observed=contains)
    out = R / "seed_spread_full.csv"
    T.to_csv(out, mode="a", header=not out.exists(), index=False)
    print("wrote", out, "batch", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
