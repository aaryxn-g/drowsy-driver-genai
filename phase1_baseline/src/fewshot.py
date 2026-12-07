"""Experiment 3: few-shot personalisation on the eight invisible subjects (docs/next_experiments.md).

Pre-registered in the tracker row written before this ran. Restricted (no_mouth) HGB, 3-class,
60 s windows, official folds, seeds 0-4, on the corrected table.

For each held-out subject s (in its official test fold) and each k in {0, 1, 2, 4, 8}: the model is
trained on the four training folds PLUS k labelled windows of s, then predicts s's videos.
LEAKAGE CONTROL (asserted, not assumed): the k calibration windows come only from s's ALERT and
LOW-VIGILANT videos, never the drowsy video; no other window of s is in training; the calibration
windows are removed from evaluation. Draws are nested (the k = 2 windows contain the k = 1 window)
and seeded per (seed, subject); k = 0 is the unpersonalised model.

Reported separately for the fixed Section 2.5 eight and the other 52, per seed: video accuracy
(majority vote over the remaining windows) and drowsy recall (drowsy videos voted drowsy).
CRITERION: personalisation is effective for the eight only if their drowsy recall at k = 8 has
mean > 0.25 over the five seeds AND exceeds the k = 0 value in every seed.

Writes results/fewshot_personalisation.csv (appended). Each fit is single-threaded; fits are
spread over --workers processes. Twice-repeat rule: --no-log twice, compare --fp, then logged.
Usage: OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 python -m src.fewshot [--no-log] --fp FP.json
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

from . import detector as det
from .repro import _h

R = det.REPO / "results"
WIN = det.REPO / "data" / "window_features_w60_s30_pts.csv"
SEEDS = (0, 1, 2, 3, 4)
KS = (0, 1, 2, 4, 8)
EIGHT = ("06", "15", "19", "27", "36", "54", "57", "60")
FEATS = det.FEATURE_SETS["no_mouth"]
LABELS = list(det.CLASSES["3class"])
CALIB_CLASSES = {"alert", "low_vigilant"}

_W = None


def _init():
    global _W
    _W = det.select_task(det.load_windows(WIN), "3class").reset_index(drop=True)


def calibration_order(W: pd.DataFrame, subject: str, seed: int) -> np.ndarray:
    """Row indices of s's alert / low-vigilant windows in a seeded random order (nested draws)."""
    pool = W.index[(W.subject_id == subject) & W["class"].isin(CALIB_CLASSES)].to_numpy()
    rng = np.random.default_rng([seed, int(subject)])
    return rng.permutation(pool)


def one(args) -> dict:
    subject, seed, k = args
    W = _W
    fold = W.loc[W.subject_id == subject, "fold"].iloc[0]
    calib = calibration_order(W, subject, seed)[:k]
    train = W[(W.fold != fold)]
    test_s = W[(W.subject_id == subject)]
    # leakage control
    cw = W.loc[calib]
    assert (cw.subject_id == subject).all(), "calibration window from another subject"
    assert set(cw["class"]) <= CALIB_CLASSES, "calibration window from a drowsy video"
    drowsy_videos = set(W.loc[(W.subject_id == subject) & (W["class"] == "drowsy"), "video_id"])
    assert not set(cw.video_id) & drowsy_videos, "calibration window from the drowsy video"
    assert not (set(train.subject_id) & {subject}), "subject in its own training folds"
    assert len(calib) == k
    det._check_split(train, test_s)
    tr = pd.concat([train, cw])
    ev = test_s.drop(index=calib)
    assert not set(ev.index) & set(calib), "calibration window evaluated"
    det.set_seeds(seed)
    y = tr["class"].map({c: i for i, c in enumerate(LABELS)}).to_numpy()
    m = det.make_model("hgb", seed).fit(det.build_features(tr, FEATS), y)
    proba = np.full((len(ev), len(LABELS)), 0.0)
    proba[:, m.classes_] = m.predict_proba(det.build_features(ev, FEATS))
    p = ev[["video_id", "subject_id", "fold", "class"]].copy()
    p["pred"] = [LABELS[i] for i in proba.argmax(1)]
    for i, c in enumerate(LABELS):
        p[f"p_{c}"] = proba[:, i]
    v = det.video_vote(p, LABELS)
    return {"subject_id": subject, "seed": seed, "k": k,
            "calib_windows": ";".join(map(str, sorted(calib))),
            "calib_classes": ";".join(sorted(set(cw["class"]))),
            "fp": _h(p["pred"].to_numpy().astype("U"), proba),
            "votes": v[["video_id", "class", "pred"]].to_dict("records")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--fp", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
        raise SystemExit("OMP_NUM_THREADS=1 and PYTHONNOUSERSITE=1 are required")
    _init()
    det.assert_subject_level_folds(_W)
    subjects = sorted(_W.subject_id.unique())
    if not set(EIGHT) <= set(subjects) or len(subjects) != 60:
        raise SystemExit("subject set is not the 60 with the eight")
    jobs = [(s, seed, k) for s in subjects for seed in SEEDS for k in KS]
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    fp = {f"{r['subject_id']}/s{r['seed']}/k{r['k']}": r["fp"] for r in res}
    with open(a.fp, "w") as f:
        json.dump(fp, f, sort_keys=True)

    V = pd.DataFrame([{**v, "subject_id": r["subject_id"], "seed": r["seed"], "k": r["k"]}
                      for r in res for v in r["votes"]])
    V["group"] = np.where(V.subject_id.isin(EIGHT), "eight", "other 52")
    per = (V.assign(hit=V["class"] == V.pred, dr=V["class"].eq("drowsy"),
                    drhit=V["class"].eq("drowsy") & V.pred.eq("drowsy"))
           .groupby(["group", "k", "seed"])
           .agg(n_videos=("hit", "size"), video_accuracy=("hit", "mean"),
                n_drowsy=("dr", "sum"), drowsy_hits=("drhit", "sum"))
           .reset_index())
    per["drowsy_recall"] = per.drowsy_hits / per.n_drowsy
    e = per[per.group == "eight"].set_index(["k", "seed"]).drowsy_recall
    r8, r0 = e.xs(8), e.xs(0)
    verdict = {"eight_recall_k8_mean": float(r8.mean()), "eight_recall_k0_by_seed": r0.to_dict(),
               "eight_recall_k8_by_seed": r8.to_dict(),
               "improves_every_seed": bool((r8 > r0).all()),
               "effective": bool(r8.mean() > 0.25 and (r8 > r0).all())}
    print(per.groupby(["group", "k"])[["video_accuracy", "drowsy_recall"]].agg(["mean", "min", "max"])
          .round(3).to_string())
    print(json.dumps(verdict, indent=2, default=float))
    if a.no_log:
        return 0
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    per = per.assign(batch_id=batch, git_commit=det._git_commit(), table=WIN.name, model="hgb",
                     feature_set="no_mouth",
                     leakage_control="k windows only from the subject's alert and low-vigilant "
                                     "videos (asserted per fit); removed from evaluation; drowsy "
                                     "video never in training",
                     criterion_effective=verdict["effective"],
                     eight_recall_k8_mean=verdict["eight_recall_k8_mean"])
    out = R / "fewshot_personalisation.csv"
    per.to_csv(out, mode="a", header=not out.exists(), index=False)
    print("wrote", out, "batch", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
