"""Deployment cost of uncorrected EAR in the static Space (descriptive; tracker 2026-12-08).

The training table uses `ear_corrected` (EAR x cos(yaw), yaw from solvePnP, NaN beyond 45 degrees).
The browser cannot reproduce solvePnP, so deploy/space/features.js uses uncorrected `ear`. This
measures what that costs, under Experiment 2's protocol, on the model the Space ships (no_head):

  1. rebuild the 60 s / 30 s window table from the same corrected-timestamp parquets
     (data/frames_pts) with use_corrected=False, baselines included (per subject, alert video,
     aggregate.build_baselines), through the same vfr_compare.window_features_t;
  2. per outer fold, fit seeds 0-4 on the CORRECTED table's training folds (as deployed) and score
     the held-out fold's UNCORRECTED windows (what the browser would compute); video score = mean
     window P(drowsy), mean over seeds; pooled AUC; FAR / recall at the same per-fold thresholds as
     the logged no_head run (training-fold Youden, roc_far.run);
  3. also the per-feature relative difference corrected vs uncorrected on matched windows.

Writes data/window_features_w60_s30_pts_rawear.csv (git-ignored, like its original) and
results/space_uncorrected_ear.csv (aggregate only).
Usage: PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m src.space_uncorrected_ear [--no-log] --fp FP
Twice-repeat rule: --no-log twice with identical --fp, then the logged run.
"""
from __future__ import annotations

import os
import sys

if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
    sys.exit("run with PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1")

import argparse
import json
from datetime import datetime, timezone
import uuid

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import aggregate, detector as det, roc_far
from .repro import _h
from .vfr_compare import window_features_t
from .vfr_rerun import PTS, manifest

FEATURE_SET = "no_head"
FEATS = det.FEATURE_SETS[FEATURE_SET]
RAW = det.REPO / "data" / "window_features_w60_s30_pts_rawear.csv"
OUT = det.REPO / "results" / "space_uncorrected_ear.csv"


def build_raw_table() -> pd.DataFrame:
    if RAW.exists():
        return det.load_windows(RAW)
    man = manifest()
    base, problems = aggregate.build_baselines(man, PTS, use_corrected=False)
    if problems:
        raise SystemExit(f"STOP: raw-EAR baseline problems, no subject dropped: {problems}")
    rows = []
    for r in man.to_dict("records"):
        df = aggregate.load_frames(PTS, r["video_id"])
        w, _ = window_features_t(df, base[r["subject_id"]], use_corrected=False)
        ident = {"video_id": r["video_id"], "subject_id": r["subject_id"], "fold": r.get("fold", ""),
                 "class": r.get("class", ""), "part": r["part"] if isinstance(r.get("part"), str) else ""}
        rows.extend({**ident, **x} for x in w)
    W = pd.DataFrame(rows)
    tmp = RAW.with_name(RAW.name + f".{os.getpid()}.part")
    W.to_csv(tmp, index=False)
    tmp.rename(RAW)
    return det.load_windows(RAW)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--fp", required=True)
    args = ap.parse_args(argv)
    roc_far.FEATS = FEATS
    C = det.select_task(det.load_windows(roc_far.WIN), "binary").reset_index(drop=True)
    R = det.select_task(build_raw_table(), "binary").reset_index(drop=True)
    det.assert_subject_level_folds(C); det.assert_subject_level_folds(R)

    vid, thr = roc_far.run(det.load_windows(roc_far.WIN), {})   # corrected, reproduces the logged run
    scores = {}
    for f in sorted(C.fold.unique()):
        tr, te = C[C.fold != f], R[R.fold == f]
        s = pd.concat([roc_far._fit_scores(tr, te, k) for k in roc_far.SEEDS], axis=1).mean(axis=1)
        scores.update(s.to_dict())
    raw = pd.DataFrame({"score": pd.Series(scores)})
    raw["cls"] = vid.cls.reindex(raw.index)
    raw["fold"] = vid.fold.reindex(raw.index)
    raw = raw.dropna(subset=["cls"])
    raw["flag"] = raw.score >= raw.fold.map(thr)
    y_c, y_r = vid.cls.eq("drowsy"), raw.cls.eq("drowsy")
    common = raw.index.intersection(vid.index)
    res = {
        "auc_corrected": roc_auc_score(y_c, vid.score),
        "auc_uncorrected": roc_auc_score(y_r, raw.score),
        "auc_corrected_common_videos": roc_auc_score(y_c.loc[common], vid.score.loc[common]),
        "auc_uncorrected_common_videos": roc_auc_score(y_r.loc[common], raw.score.loc[common]),
        "far_corrected": vid[~y_c].flag.mean(), "recall_corrected": vid[y_c].flag.mean(),
        "far_uncorrected": raw[~y_r].flag.mean(), "recall_uncorrected": raw[y_r].flag.mean(),
        "n_videos_corrected": len(vid), "n_videos_uncorrected": len(raw),
        "n_windows_corrected": len(C), "n_windows_uncorrected": len(R),
        "score_spearman_common": vid.score.loc[common].corr(raw.score.loc[common], method="spearman"),
        "score_fingerprint": _h(raw.sort_index().score.to_numpy()),
    }
    for k, v in res.items():
        print(f"{k:34s} {v}")

    # per-feature relative difference on matched windows
    key = ["video_id", "window_start_s"]
    m = C.merge(R, on=key, suffixes=("_c", "_r"))
    Xc = det.build_features(m.rename(columns=lambda c: c[:-2] if c.endswith("_c") else c), FEATS)
    Xr = det.build_features(m.rename(columns=lambda c: c[:-2] if c.endswith("_r") else c), FEATS)
    feat_rows = []
    for f in FEATS:
        a, b = Xc[f].to_numpy(), Xr[f].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        rel = np.abs(b[ok] - a[ok]) / np.maximum(np.abs(a[ok]), 1e-12)
        feat_rows.append({"feature": f, "n_windows": int(ok.sum()),
                          "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
                          "median_rel_diff": float(np.median(rel)), "p90_rel_diff": float(np.percentile(rel, 90)),
                          "spearman": float(pd.Series(a[ok]).corr(pd.Series(b[ok]), method="spearman"))})
    ft = pd.DataFrame(feat_rows)
    print(ft.round(4).to_string(index=False))

    with open(args.fp, "w") as fh:
        json.dump({"scores": res["score_fingerprint"], "auc": repr(res["auc_uncorrected"])}, fh, sort_keys=True)
    if args.no_log:
        return 0
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    head = {"batch_id": batch, "git_commit": det._git_commit(), "feature_set": FEATURE_SET,
            "model": "hgb", "seeds": "0-4", "table_corrected": roc_far.WIN.name, "table_uncorrected": RAW.name}
    rows = [{**head, "kind": "summary", **res}] + [{**head, "kind": "feature", **r} for r in feat_rows]
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print("wrote", OUT, "batch", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
