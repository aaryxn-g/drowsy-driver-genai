"""Export the deployment model to deploy/space/model.json for the browser evaluator (model.js).

    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m src.export_model_json

A DEPLOYMENT ARTEFACT, NOT AN EVALUATION. HGB on the `no_head` feature set (tracker 2026-12-08,
pre-registered `cf0b2e4`: the browser cannot reproduce solvePnP), binary alert vs drowsy, fitted
on ALL 60 subjects of the corrected 60 s window table, so no fold is held out and nothing this
model scores on UTA-RLDD is a test result. meta.auc / far / recall are the held-out Experiment 2
figures for no_head, copied from results/roc_operating_point.csv, not recomputed here.

The model is the five-seed ensemble (seeds 0-4; `max_features=0.8` makes the seed matter), scored
as the mean of the members' P(drowsy), because that ensemble is what the held-out AUC describes.
model.js therefore reads `members: [{seed, baseline_prediction, trees}]` and averages their
sigmoids; a single top-level `trees` would be one seed, not the evaluated model.

Threshold: roc_far.youden (Youden's J, ties to the highest) on the seed-mean out-of-fold VIDEO
scores of the five official folds. Those scores are exactly the pooled held-out scores of the
logged no_head run, so this is the operating point on that run's ROC curve. Experiment 2 itself
applied a separate threshold per outer fold (chosen on that fold's training folds); those five are
copied into meta.held_out_fold_thresholds.

Parity (mandatory): phase1_baseline/tests/test_space_model_parity.py runs model.json through
model.js under node and asserts agreement with sklearn predict_proba to 1e-9.
"""
from __future__ import annotations

import os
import sys

if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
    sys.exit("run with PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1, launched directly (CLAUDE.md, Environment)")

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from . import detector as det
from . import roc_far
from .repro import _h

REPO = det.REPO
SPACE = REPO.parent / "deploy" / "space"
OUT = SPACE / "model.json"
WIN = roc_far.WIN
SEEDS = roc_far.SEEDS
FEATURE_SET = "no_head"
FEATS = det.FEATURE_SETS[FEATURE_SET]
roc_far.FEATS = FEATS  # the threshold's out-of-fold scores must use the exported feature set
REPO_URL = "https://github.com/aaryxn-g/drowsy-driver-genai"


def training_data() -> pd.DataFrame:
    W = det.load_windows(WIN)
    det.assert_subject_level_folds(W)
    return det.select_task(W, "binary").reset_index(drop=True)


def fit_ensemble(data: pd.DataFrame) -> list:
    y = (data["class"] == "drowsy").astype(int).to_numpy()
    X = det.build_features(data, FEATS)
    models = []
    for s in SEEDS:
        det.set_seeds(s)
        models.append(det.make_model("hgb", s).fit(X, y))
    return models


def ensemble_proba(models: list, X: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict_proba(X)[:, list(m.classes_).index(1)] for m in models], axis=0)


def tree_to_json(predictor) -> dict:
    nodes = predictor.nodes
    if nodes["is_categorical"].any():
        raise RuntimeError("categorical split found; model.js handles numeric splits only")
    out = []
    for n in nodes:
        if n["is_leaf"]:
            out.append({"leaf": True, "value": float(n["value"])})
        else:
            out.append({"leaf": False, "value": float(n["value"]),
                        "feature_idx": int(n["feature_idx"]), "threshold": float(n["num_threshold"]),
                        "missing_go_to_left": bool(n["missing_go_to_left"]),
                        "left": int(n["left"]), "right": int(n["right"])})
    return {"nodes": out}


def member_to_json(model, seed: int) -> dict:
    if list(model.classes_) != [0, 1] or model.n_trees_per_iteration_ != 1:
        raise RuntimeError("expected a binary model with one tree per iteration")
    if getattr(model, "_preprocessor", None) is not None:
        raise RuntimeError("model has a categorical preprocessor; feature_idx would not map to columns")
    base = np.asarray(model._baseline_prediction).ravel()
    return {"seed": int(seed), "baseline_prediction": float(base[0]),
            "trees": [tree_to_json(it[0]) for it in model._predictors]}


def deployment_threshold(data: pd.DataFrame) -> tuple[float, dict]:
    """Youden's J on seed-mean leave-one-fold-out video scores over all five folds."""
    if roc_far.FEATS != FEATS:  # roc_far._fit_scores reads its module-level FEATS
        raise RuntimeError("roc_far.FEATS is not the export feature set")
    vid = data.groupby("video_id")["class"].first()
    scores = []
    for f in sorted(data.fold.unique()):
        te, tr = data[data.fold == f], data[data.fold != f]
        scores.append(pd.concat([roc_far._fit_scores(tr, te, s) for s in SEEDS], axis=1).mean(axis=1))
    scores = pd.concat(scores).sort_index()
    drowsy = vid.eq("drowsy").loc[scores.index]
    t = roc_far.youden(scores, drowsy)
    flag, y = (scores >= t).to_numpy(), drowsy.to_numpy()
    return t, {"oof_far": float(flag[~y].mean()), "oof_recall": float(flag[y].mean()),
               "oof_fingerprint": _h(scores.to_numpy())}


def held_out_summary() -> dict:
    roc = pd.read_csv(REPO / "results" / "roc_operating_point.csv", dtype=str)
    s = roc[(roc.kind == "summary") & (roc.feature_set == FEATURE_SET) & (roc.model == "hgb")
            & (roc.table == WIN.name)]
    if s.empty:
        raise SystemExit(f"no {FEATURE_SET} summary row in results/roc_operating_point.csv")
    r = s.iloc[-1]
    return {"batch_id": r.batch_id, "git_commit": r.git_commit, "auc": float(r.auc),
            "auc_ci": [float(r.auc_ci_lo), float(r.auc_ci_hi)],
            "far": float(r.far_overall), "recall": float(r.recall_overall),
            "fold_thresholds": [float(r[f"threshold_fold{k}"]) for k in range(1, 6)]}


def main() -> int:
    data = training_data()
    X = det.build_features(data, FEATS)
    if list(X.columns) != list(FEATS):
        raise RuntimeError(f"feature order drifted from FEATURE_SETS[{FEATURE_SET!r}]")

    runs = [fit_ensemble(data) for _ in range(2)]
    fps = [_h(ensemble_proba(m, X)) for m in runs]
    if fps[0] != fps[1]:
        raise SystemExit(f"two fits disagree ({fps}); nothing written")
    models = runs[0]
    thr_runs = [deployment_threshold(data) for _ in range(2)]
    if thr_runs[0] != thr_runs[1]:
        raise SystemExit(f"two threshold runs disagree ({thr_runs}); nothing written")
    threshold, oof = thr_runs[0]
    held = held_out_summary()

    meta = {
        "auc": held["auc"], "far": held["far"], "recall": held["recall"],
        "n_subjects": int(data.subject_id.nunique()),
        "feature_set": FEATURE_SET,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": det._git_commit(),
        "sklearn_version": sklearn.__version__,
        "repo_url": REPO_URL,
        "kind": "deployment artefact, NOT an evaluation: fitted on all 60 subjects, no held-out fold. "
                "auc / far / recall are the held-out Experiment 2 figures for this feature set, "
                "not scores of this fitted model.",
        "auc_ci": held["auc_ci"],
        "held_out_source": f"phase1_baseline/results/roc_operating_point.csv batch {held['batch_id']} "
                           f"(commit {held['git_commit']})",
        "held_out_fold_thresholds": held["fold_thresholds"],
        "threshold_rule": "Youden J on the seed-mean out-of-fold video scores of all five folds "
                          "(the pooled held-out scores of the run above); ties to the highest",
        "threshold_oof_far": oof["oof_far"], "threshold_oof_recall": oof["oof_recall"],
        "threshold_note": "chosen on video scores (mean P over a video's 60 s windows); the live tab "
                          "scores one trailing window, which is noisier than a video mean",
        "training_table": f"phase1_baseline/data/{WIN.name}",
        "task": "binary alert vs drowsy (low_vigilant excluded from training)",
        "n_videos": int(data.video_id.nunique()), "n_windows": int(len(data)),
        "ensemble": "mean of P(drowsy) over HGB members, seeds " + ",".join(map(str, SEEDS)),
        "fit_fingerprint": fps[0], "threshold_fingerprint": oof["oof_fingerprint"],
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    }
    doc = {"feature_order": list(FEATS), "threshold": float(threshold), "meta": meta,
           "members": [member_to_json(m, s) for m, s in zip(models, SEEDS)]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    n_trees = sum(len(m["trees"]) for m in doc["members"])
    print(f"wrote {OUT}  {OUT.stat().st_size / 1024:.1f} KiB  {len(doc['members'])} members, {n_trees} trees")
    print(f"subjects {meta['n_subjects']}  videos {meta['n_videos']}  windows {meta['n_windows']}")
    print(f"threshold {threshold:.6f} (oof FAR {oof['oof_far']:.3f}, recall {oof['oof_recall']:.3f}); "
          f"held-out per-fold {[round(t, 4) for t in held['fold_thresholds']]}")
    print(f"held-out AUC {held['auc']:.4f} FAR {held['far']:.4f} recall {held['recall']:.4f} "
          f"({held['batch_id']}); fit fingerprint {fps[0]}; commit {meta['commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
