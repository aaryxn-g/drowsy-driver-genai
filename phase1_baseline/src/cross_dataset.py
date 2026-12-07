"""Experiment 1: cross-dataset generalisation, UTA-RLDD <-> NTHU-DDD, binary alert vs drowsy.

Pre-registered in docs/next_experiments.md (Experiment 1) and the tracker row written before this
ran. Video level, because the NTHU-DDD data live on the laptop and only per-video aggregates are on
this server (results/nthu_video_features.csv, baseline_unit == "scenario", the Section 4.2
primary). UTA-RLDD side: the Experiment 0c corrected table, data/video_features_pts.csv.

Features: only those defined the same way under both baseline conventions (each subject's own
alert / non-drowsy reference) and present in both tables. Head pose is EXCLUDED: NTHU scripts
looking aside and nodding into one class each (report Section 4.1), so pose is a label proxy
there. The script prints the surviving list and refuses to train if any pose column survives.

Directions: A train UTA (60 subjects) -> test NTHU (18); B train NTHU -> test UTA.
References, same features and models: UTA within-dataset (official folds, leave-one-fold-out);
NTHU within-dataset (leave-one-person-out). Criterion (HGB, mean over seeds 0-4): transfer
succeeds only if cross-dataset accuracy >= target majority-class rate + 10 points.

Writes results/cross_dataset.csv (appended per batch).
Usage: OMP_NUM_THREADS=1 python -m src.cross_dataset [--no-log] --fp FP.json
Twice-repeat rule: run --no-log twice, compare the fingerprints, then the logged run must match.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from . import detector as det
from .repro import _h

R = det.REPO / "results"
SEEDS = (0, 1, 2, 3, 4)
LABELS = ("alert", "drowsy")
CANDIDATES = det.FEATURE_SETS["no_mouth"]
POSE = set(det.HEAD_FEATURES)
NOT_IN_NTHU_TABLE = ("mean_blink_duration_s", "mean_reopening_speed", "mean_closing_speed",
                     "total_closure_s_per_min")


def _features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in ("perclos80_mean", "perclos80_max", "perclos70_mean", "mean_openness",
              "blink_rate_per_min"):
        X[c] = df[c].astype(float)
    for c in ("n_long_closures", "n_microsleeps"):
        X[f"{c}_per_min"] = df[c].astype(float) / df["duration_s"].astype(float) * 60.0
    return X


def surviving() -> list[str]:
    keep = [f for f in CANDIDATES if f not in POSE and f not in NOT_IN_NTHU_TABLE]
    if POSE & set(keep):
        raise SystemExit(f"head-pose feature survived: {POSE & set(keep)}")
    return keep


def load():
    u = pd.read_csv(det.REPO / "data" / "video_features_pts.csv", dtype={"subject_id": str})
    u = u[u["class"].isin(LABELS)].reset_index(drop=True)
    det.assert_subject_level_folds(u)
    n = pd.read_csv(R / "nthu_video_features.csv", dtype={"person_id": str})
    n = n[n.baseline_unit.eq("scenario") & n["class"].isin(LABELS)].reset_index(drop=True)
    n = n.assign(subject_id="nthu_" + n.person_id)
    if set(u.subject_id) & set(n.subject_id):
        raise det.SubjectLeakageError("subject ids collide across datasets")
    return u, n


def _fit_predict(Xtr, ytr, Xte, model, seed):
    det.set_seeds(seed)
    m = det.make_model(model, seed).fit(Xtr, ytr)
    p = np.full(len(Xte), np.nan)
    p[:] = m.predict_proba(Xte)[:, list(m.classes_).index(1)]
    return m.predict(Xte), p


def _metrics(y, pred, p):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "auc": roc_auc_score(y, p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--fp", required=True, help="write prediction fingerprints here")
    a = ap.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("OMP_NUM_THREADS must be 1")
    fp = {}
    feats = surviving()
    print("Surviving features:", ", ".join(feats))
    print("Excluded, head pose (NTHU label proxy, report Section 4.1):", ", ".join(sorted(POSE)))
    print("Excluded, mouth (restricted set; NTHU scripts talking/yawning by class):",
          ", ".join(det.MOUTH_FEATURES))
    print("Excluded, not in the committed NTHU per-video table:", ", ".join(NOT_IN_NTHU_TABLE))
    u, n = load()
    Xu, Xn = _features(u)[feats], _features(n)[feats]
    yu = (u["class"] == "drowsy").astype(int).to_numpy()
    yn = (n["class"] == "drowsy").astype(int).to_numpy()
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    rows = []

    def record(setting, train, test, y, per_seed, majority):
        for model, res in per_seed.items():
            vals = pd.DataFrame(res)
            row = {"batch_id": batch, "setting": setting, "train": train, "test": test,
                   "model": model, "unit": "video", "features": ";".join(feats),
                   "n_test_videos": len(y), "target_majority_rate": majority,
                   **{f"{k}_mean": vals[k].mean() for k in vals},
                   **{f"{k}_sd": vals[k].std(ddof=1) for k in vals},
                   "seeds": "0-4", "nthu_clock": "constant-rate (idx/fps), never audited"}
            if setting.startswith("cross"):
                row["criterion_pass"] = bool(row["accuracy_mean"] >= majority + 0.10)
            rows.append(row)
            print(f"{setting:22} {model:6} acc {row['accuracy_mean']:.3f} "
                  f"F1 {row['macro_f1_mean']:.3f} AUC {row['auc_mean']:.3f} "
                  f"(majority {majority:.3f})" + (f"  PASS={row.get('criterion_pass')}"
                                                   if 'criterion_pass' in row else ""))

    maj = lambda y: max(y.mean(), 1 - y.mean())
    for setting, (Xtr, ytr, Xte, yte, tr, te) in {
            "cross A: UTA -> NTHU": (Xu, yu, Xn, yn, "UTA-RLDD (60)", "NTHU-DDD (18)"),
            "cross B: NTHU -> UTA": (Xn, yn, Xu, yu, "NTHU-DDD (18)", "UTA-RLDD (60)")}.items():
        res = {m: [] for m in det.MODELS}
        for model in det.MODELS:
            for s in SEEDS:
                pred, p = _fit_predict(Xtr, ytr, Xte, model, s)
                fp[f"{setting}/{model}/s{s}"] = _h(pred, p)
                res[model].append(_metrics(yte, pred, p))
        record(setting, tr, te, yte, res, maj(yte))

    for setting, (X, y, groups, tr) in {
            "within UTA (LOFO)": (Xu, yu, u.fold.to_numpy(), "UTA-RLDD"),
            "within NTHU (LOPO)": (Xn, yn, n.subject_id.to_numpy(), "NTHU-DDD")}.items():
        res = {m: [] for m in det.MODELS}
        for model in det.MODELS:
            for s in SEEDS:
                pred, p = np.empty(len(y), int), np.empty(len(y))
                for g in np.unique(groups):
                    te = groups == g
                    pred[te], p[te] = _fit_predict(X[~te], y[~te], X[te], model, s)
                fp[f"{setting}/{model}/s{s}"] = _h(pred, p)
                res[model].append(_metrics(y, pred, p))
        record(setting, tr, tr, y, res, maj(y))

    with open(a.fp, "w") as f:
        json.dump(fp, f, sort_keys=True)
    if a.no_log:
        print("no-log: fingerprints only ->", a.fp)
        return 0
    out = R / "cross_dataset.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    print("wrote", out, "batch", batch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
