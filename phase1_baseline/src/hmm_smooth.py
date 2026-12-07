"""Experiment 5, step 1 only: HMM smoothing of window posteriors (docs/next_experiments.md).

Pre-registered in the tracker row written before this ran. Restricted (no_mouth) HGB, 3-class,
60 s windows, official folds, seeds 0-4, corrected table. The GRU (step 2) is NOT run.

Per seed and outer fold: the window posteriors are the detector's own out-of-fold ones
(detector.cross_validate). The transition matrix is estimated from the TRAINING folds' label
sequences only (windows of each training video in time order, counts + 1 Laplace), the initial
distribution is the training folds' window class frequencies. Emissions are scaled likelihoods,
posterior / training prior. Forward-backward per test video; the video label is the majority of
the smoothed per-window argmax (ties as detector.video_vote, on smoothed probabilities).
Baseline: the detector's majority vote on the same posteriors.

CRITERION: claim an improvement only if the paired subject-level bootstrap 95% CI (2000 resamples,
seeds pooled, a subject's videos travel together) on (HMM - majority) 3-class video accuracy
excludes zero. Otherwise: majority voting is not the bottleneck.

Writes results/hmm_smoothing.csv (appended).
Usage: OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 python -m src.hmm_smooth [--no-log] --fp FP.json
"""
from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import detector as det
from .repro import _h

R = det.REPO / "results"
WIN = det.REPO / "data" / "window_features_w60_s30_pts.csv"
SEEDS = (0, 1, 2, 3, 4)
LABELS = list(det.CLASSES["3class"])
FEATS = det.FEATURE_SETS["no_mouth"]
N_BOOT = 2000


def transitions(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    idx = {c: i for i, c in enumerate(LABELS)}
    A = np.ones((3, 3))
    for _, g in train.sort_values("window_start_s").groupby("video_id"):
        s = g["class"].map(idx).to_numpy()
        np.add.at(A, (s[:-1], s[1:]), 1)
    prior = train["class"].value_counts(normalize=True).reindex(LABELS).to_numpy()
    return A / A.sum(1, keepdims=True), prior


def forward_backward(e: np.ndarray, A: np.ndarray, pi: np.ndarray) -> np.ndarray:
    T = len(e)
    al, be = np.zeros((T, 3)), np.ones((T, 3))
    al[0] = pi * e[0]; al[0] /= al[0].sum()
    for t in range(1, T):
        al[t] = (al[t - 1] @ A) * e[t]; al[t] /= al[t].sum()
    for t in range(T - 2, -1, -1):
        be[t] = A @ (e[t + 1] * be[t + 1]); be[t] /= be[t].sum()
    g = al * be
    return g / g.sum(1, keepdims=True)


def smooth(pred: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    out = []
    data = det.select_task(W, "3class")
    for f in sorted(pred.fold.unique()):
        train = data[data.fold != f]
        test = pred[pred.fold == f]
        det._check_split(train, test)
        A, prior = transitions(train)
        for _, g in test.sort_values("window_start_s").groupby("video_id"):
            post = g[[f"p_{c}" for c in LABELS]].to_numpy()
            gam = forward_backward(np.clip(post, 1e-12, None) / prior, A, prior)
            h = g.copy()
            for i, c in enumerate(LABELS):
                h[f"p_{c}"] = gam[:, i]
            h["pred"] = [LABELS[i] for i in gam.argmax(1)]
            out.append(h)
    return pd.concat(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--fp", required=True)
    a = ap.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
        raise SystemExit("OMP_NUM_THREADS=1 and PYTHONNOUSERSITE=1 are required")
    W = det.load_windows(WIN)
    det.assert_subject_level_folds(W)
    fp, rows = {}, []
    for s in SEEDS:
        p, _ = det.cross_validate(W, "3class", "hgb", s, FEATS)
        base = det.video_vote(p, LABELS)
        hm = det.video_vote(smooth(p, W), LABELS)
        fp[f"s{s}"] = _h(base.pred.to_numpy().astype("U"), hm.pred.to_numpy().astype("U"))
        m = base[["video_id", "subject_id", "class", "pred"]].merge(
            hm[["video_id", "pred"]], on="video_id", suffixes=("_majority", "_hmm"))
        rows.append(m.assign(seed=s))
    with open(a.fp, "w") as f:
        json.dump(fp, f, sort_keys=True)
    V = pd.concat(rows)
    V["hit_maj"] = (V["class"] == V.pred_majority).astype(int)
    V["hit_hmm"] = (V["class"] == V.pred_hmm).astype(int)
    per_seed = V.groupby("seed")[["hit_maj", "hit_hmm"]].mean()
    S = V.groupby("subject_id")[["hit_maj", "hit_hmm"]].agg(["sum", "size"])
    subj = S.index.to_numpy()
    rng = np.random.default_rng(0)
    d = rng.integers(0, len(subj), size=(N_BOOT, len(subj)))
    hm_, mj_, n_ = (S[("hit_hmm", "sum")].to_numpy(), S[("hit_maj", "sum")].to_numpy(),
                    S[("hit_maj", "size")].to_numpy())
    diff = (hm_[d].sum(1) - mj_[d].sum(1)) / n_[d].sum(1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    point = V.hit_hmm.mean() - V.hit_maj.mean()
    verdict = {"majority_accuracy": V.hit_maj.mean(), "hmm_accuracy": V.hit_hmm.mean(),
               "diff": point, "diff_ci": [lo, hi], "improvement": bool(lo > 0),
               "per_seed": per_seed.round(4).to_dict(),
               "videos_changed": int((V.pred_majority != V.pred_hmm).sum())}
    print(json.dumps(verdict, indent=2, default=float))
    if a.no_log:
        return 0
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    row = {"batch_id": batch, "git_commit": det._git_commit(), "table": WIN.name, "model": "hgb",
           "feature_set": "no_mouth", "seeds": "0-4", "majority_accuracy": V.hit_maj.mean(),
           "hmm_accuracy": V.hit_hmm.mean(), "diff": point, "diff_ci_lo": lo, "diff_ci_hi": hi,
           "improvement": bool(lo > 0), "videos_changed": verdict["videos_changed"],
           "n_videos_x_seeds": len(V), "transition": "training-fold label sequences, +1 Laplace",
           "gru": "not run (stopped before step 2)"}
    out = R / "hmm_smoothing.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print("wrote", out, "batch", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
