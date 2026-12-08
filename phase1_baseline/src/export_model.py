"""Export the deployment model for the Hugging Face Space (deploy/space/).

    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m src.export_model

A DEPLOYMENT ARTEFACT, NOT AN EVALUATION. The restricted (no_mouth) HGB is fitted on all 60
subjects of the corrected 60 s window table, binary alert vs drowsy, so no fold is held out and
nothing this model scores on UTA-RLDD is a test result. The performance figures written into the
metadata are the held-out ones from results/roc_operating_point.csv (Experiment 2), copied, not
recomputed here.

What it reuses rather than restates:
  * the model and the feature construction: detector.make_model("hgb", seed), detector.build_features
  * the score: the mean over seeds 0-4 of P(drowsy), as roc_far scores a window, so the deployed
    model is the five-seed ensemble that the held-out AUC describes
  * the threshold rule: roc_far.youden (Youden's J, ties to the highest threshold) on leave-one-fold-out
    scores over the five official folds. Experiment 2 chose each fold's threshold that way on its four
    training folds; with all five folds training the deployed model, the same rule runs on all five.

Run twice internally: two independent fits must give the same prediction fingerprint or nothing is
written (tracker 2026-12-07 reproducibility rule).
"""
from __future__ import annotations

import os
import sys

if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
    sys.exit("run with PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1, launched directly (CLAUDE.md, Environment)")

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import detector as det
from . import roc_far
from .repro import _h

REPO = det.REPO
SPACE = REPO.parent / "deploy" / "space"
WIN = roc_far.WIN                       # data/window_features_w60_s30_pts.csv, the corrected table
SEEDS = roc_far.SEEDS                   # 0-4
FEATURE_SET = "no_mouth"
FEATS = det.FEATURE_SETS[FEATURE_SET]
MAX_BYTES = 50 * 1024 * 1024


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


def deployment_threshold(data: pd.DataFrame) -> tuple[float, dict]:
    """Youden's J on seed-mean leave-one-fold-out video scores over all five folds."""
    vid = data.groupby("video_id")["class"].first()
    scores = []
    for f in sorted(data.fold.unique()):
        te, tr = data[data.fold == f], data[data.fold != f]
        scores.append(pd.concat([roc_far._fit_scores(tr, te, s) for s in SEEDS], axis=1).mean(axis=1))
    scores = pd.concat(scores).sort_index()
    drowsy = vid.eq("drowsy")
    t = roc_far.youden(scores, drowsy)
    flag = scores >= t
    y = drowsy.loc[scores.index].to_numpy()
    return t, {"oof_far": float(flag[~y].mean()), "oof_recall": float(flag[y].mean()),
               "oof_fingerprint": _h(scores.to_numpy())}


def held_out_summary() -> dict:
    roc = pd.read_csv(REPO / "results" / "roc_operating_point.csv", dtype=str)
    s = roc[(roc.kind == "summary") & (roc.feature_set == FEATURE_SET) & (roc.model == "hgb")
            & (roc.table == WIN.name)]
    if s.empty:
        raise SystemExit("no matching summary row in results/roc_operating_point.csv")
    r = s.iloc[-1]
    return {"batch_id": r.batch_id, "git_commit": r.git_commit, "auc": float(r.auc),
            "auc_ci": [float(r.auc_ci_lo), float(r.auc_ci_hi)],
            "far": float(r.far_overall), "recall": float(r.recall_overall),
            "fold_thresholds": [float(r[f"threshold_fold{k}"]) for k in range(1, 6)],
            "threshold_rule": r.threshold_rule}


def main() -> int:
    W = det.load_windows(WIN)
    det.assert_subject_level_folds(W)
    data = det.select_task(W, "binary").reset_index(drop=True)
    X = det.build_features(data, FEATS)
    if list(X.columns) != list(FEATS):
        raise RuntimeError("feature order drifted from FEATURE_SETS['no_mouth']")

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
    commit = det._git_commit()
    SPACE.mkdir(parents=True, exist_ok=True)
    model_path = SPACE / "model.joblib"
    joblib.dump({"estimators": models, "seeds": list(SEEDS), "feature_order": list(FEATS),
                 "positive_class": "drowsy", "scaler": None}, model_path, compress=3)
    size = model_path.stat().st_size

    meta = {
        "kind": "deployment artefact, NOT an evaluation: fitted on all subjects, no held-out fold. "
                "auc / far / recall below are the held-out Experiment 2 figures, not this model's.",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_commit": commit,
        "training_table": f"phase1_baseline/data/{WIN.name}",
        "task": "binary alert vs drowsy (low_vigilant windows excluded from training)",
        "model": "HistGradientBoostingClassifier via detector.make_model('hgb', seed); "
                 "score = mean P(drowsy) over seeds 0-4; no scaler",
        "feature_set": FEATURE_SET,
        "feature_order": list(FEATS),
        "n_subjects": int(data.subject_id.nunique()),
        "n_videos": int(data.video_id.nunique()),
        "n_windows": int(len(data)),
        "auc": held["auc"], "auc_ci": held["auc_ci"], "far": held["far"], "recall": held["recall"],
        "held_out_source": f"phase1_baseline/results/roc_operating_point.csv batch {held['batch_id']} "
                           f"(commit {held['git_commit']})",
        "held_out_fold_thresholds": held["fold_thresholds"],
        "threshold": threshold,
        "threshold_rule": "roc_far.youden on seed-mean leave-one-fold-out VIDEO scores over all five "
                          "official folds (Experiment 2's per-fold rule, applied to the full training set)",
        "threshold_oof_far": oof["oof_far"], "threshold_oof_recall": oof["oof_recall"],
        "threshold_note": "chosen on video scores (mean over a video's windows); the Space scores one "
                          "trailing window, which is noisier than a video mean",
        "fit_fingerprint": fps[0], "threshold_fingerprint": oof["oof_fingerprint"],
        "model_bytes": size,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
        "examples": [],
    }
    meta_path = SPACE / "model_meta.json"
    if meta_path.exists():  # examples are curated by hand; keep them across re-exports
        meta["examples"] = json.loads(meta_path.read_text()).get("examples", [])
        for k in ("borderline_margin", "sweep_clips", "examples_note"):
            if k in json.loads(meta_path.read_text()):
                meta[k] = json.loads(meta_path.read_text())[k]
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"model   {model_path}  {size / 1024:.1f} KiB  ({'OK' if size < MAX_BYTES else 'OVER 50 MB'})")
    print(f"meta    {meta_path}")
    print(f"subjects {meta['n_subjects']}  videos {meta['n_videos']}  windows {meta['n_windows']}")
    print(f"threshold {threshold:.4f}  (oof FAR {oof['oof_far']:.3f}, recall {oof['oof_recall']:.3f}); "
          f"held-out fold thresholds {held['fold_thresholds']}")
    print(f"fingerprints fit {fps[0]}  threshold {oof['oof_fingerprint']}  commit {commit}")
    return 0 if size < MAX_BYTES else 1


if __name__ == "__main__":
    raise SystemExit(main())
