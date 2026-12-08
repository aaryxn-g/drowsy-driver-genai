"""Experiment 2: ROC, AUC, precision-recall and per-subgroup false-alarm rate (docs/next_experiments.md).

Pre-registered in the tracker row written before this ran. Binary alert vs drowsy, restricted
(no_mouth) HGB, 60 s windows, official folds, seeds 0-4, on the corrected table.

  video score     mean over the video's windows of P(drowsy), then mean over seeds 0-4
  ROC / PR        pooled over the five held-out folds; AUC with a subject-level bootstrap CI
                  (2000 resamples, a subject's videos travel together); average precision
  operating point chosen per OUTER fold on the training folds only: inner leave-one-fold-out over
                  the four training folds gives out-of-fold scores for training videos; the
                  threshold maximising Youden's J on those (ties: the highest threshold) is applied
                  to the held-out fold. The test fold never touches its own threshold (asserted).
  false alarm     an ALERT video scored >= its fold's threshold. Per subgroup on skin tone, age,
                  gender presentation (glasses supplementary), audit collapse rules and eligibility.
                  Null: group labels shuffled across eligible subjects, 2000 permutations,
                  statistic max-min FAR; a FINDING only if observed > null 95th percentile.

Writes results/roc_operating_point.csv (appended) and phase7_writeup/figures/fig8_roc.png,
fig9_subgroup_far.png. Twice-repeat rule: --no-log twice, compare --fp, then the logged run.
Usage: OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 python -m src.roc_far [--no-log] --fp FP.json
"""
from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import audit
from . import detector as det
from .repro import _h

R = det.REPO / "results"
FIG = det.REPO.parent / "phase7_writeup" / "figures"
WIN = det.REPO / "data" / "window_features_w60_s30_pts.csv"
SEEDS = (0, 1, 2, 3, 4)
FEATS = det.FEATURE_SETS["no_mouth"]  # rebound by --feature-set in main()
AXES = {"skin_tone": "primary", "age": "primary", "gender_presentation": "primary",
        "glasses": "supplementary"}
N_BOOT = N_PERM = 2000


def _fit_scores(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> pd.Series:
    """Video score (mean window P(drowsy)) for the test videos, model fitted on train only."""
    det._check_split(train, test)
    det.set_seeds(seed)
    y = (train["class"] == "drowsy").astype(int).to_numpy()
    m = det.make_model("hgb", seed).fit(det.build_features(train, FEATS), y)
    p = m.predict_proba(det.build_features(test, FEATS))[:, list(m.classes_).index(1)]
    return pd.Series(p, index=test.index).groupby(test["video_id"]).mean()


def youden(scores: pd.Series, drowsy: pd.Series) -> float:
    """Threshold t maximising TPR - FPR for 'drowsy iff score >= t'; ties -> highest t."""
    s, y = scores.to_numpy(), drowsy.loc[scores.index].to_numpy().astype(bool)
    best_j, best_t = -np.inf, np.inf
    for t in np.unique(s)[::-1]:  # descending, so a tie keeps the highest threshold
        pred = s >= t
        j = pred[y].mean() - pred[~y].mean()
        if j > best_j + 1e-12:
            best_j, best_t = j, t
    return float(best_t)


def run(W: pd.DataFrame, fp: dict):
    det.assert_subject_level_folds(W)
    data = det.select_task(W, "binary").reset_index(drop=True)
    vid = data.groupby("video_id").agg(subject_id=("subject_id", "first"), fold=("fold", "first"),
                                       cls=("class", "first"))
    drowsy = vid.cls.eq("drowsy")
    outer = {}  # video -> seed-mean score
    thr = {}
    for f in sorted(data.fold.unique()):
        te, tr = data[data.fold == f], data[data.fold != f]
        s_out = pd.concat([_fit_scores(tr, te, s) for s in SEEDS], axis=1)
        fp[f"outer/f{f}"] = _h(s_out.to_numpy())
        inner = []
        for g in sorted(tr.fold.unique()):
            itr, ite = tr[tr.fold != g], tr[tr.fold == g]
            inner.append(pd.concat([_fit_scores(itr, ite, s) for s in SEEDS], axis=1).mean(axis=1))
        inner = pd.concat(inner)
        if set(inner.index) & set(te.video_id) or set(vid.loc[inner.index].fold) & {f}:
            raise det.SubjectLeakageError(f"fold {f}: a test video entered its own threshold choice")
        thr[f] = youden(inner, drowsy)
        fp[f"inner/f{f}"] = _h(inner.sort_index().to_numpy())
        outer.update(s_out.mean(axis=1).to_dict())
    vid["score"] = pd.Series(outer)
    vid["threshold"] = vid.fold.map(thr)
    vid["flag"] = vid.score >= vid.threshold
    return vid, thr


def _boot_auc_ap(vid: pd.DataFrame, rng) -> tuple:
    subj = np.array(sorted(vid.subject_id.unique()))
    by = {s: g for s, g in vid.groupby("subject_id")}
    auc, ap = [], []
    for _ in range(N_BOOT):
        d = pd.concat([by[s] for s in rng.choice(subj, len(subj))])
        y = d.cls.eq("drowsy")
        auc.append(roc_auc_score(y, d.score)); ap.append(average_precision_score(y, d.score))
    return tuple(np.percentile(auc, [2.5, 97.5])), tuple(np.percentile(ap, [2.5, 97.5]))


def far_by_group(vid: pd.DataFrame, groups: pd.DataFrame, rng):
    alert = vid[vid.cls == "alert"].merge(groups, on="subject_id", how="left")
    rows, gaps = [], []
    for axis, role in AXES.items():
        eligible = []
        for g, sub in alert.groupby(axis):
            n = sub.subject_id.nunique()
            ok = n >= det.MIN_SUBJECTS_FOR_GAP and g not in audit.NOT_IN_GAP
            far = sub.flag.mean()
            fl = sub.flag.to_numpy().astype(float)
            b = np.percentile([fl[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)], [2.5, 97.5])
            rows.append({"axis": axis, "axis_role": role, "group": g, "in_gap": ok, "n_subjects": n,
                         "n_alert_videos": len(sub), "far": far, "far_ci_lo": b[0], "far_ci_hi": b[1]})
            if ok:
                eligible.append(sub)
        if len(eligible) < 2:
            continue
        E = pd.concat(eligible)
        lab, x = E[axis].to_numpy(), E.flag.to_numpy().astype(float)
        names = sorted(set(lab))
        stat = lambda L: max(x[L == k].mean() for k in names) - min(x[L == k].mean() for k in names)
        obs = stat(lab)
        null = np.array([stat(rng.permutation(lab)) for _ in range(N_PERM)])
        gaps.append({"axis": axis, "axis_role": role, "groups": ";".join(names),
                     "n_per_group": ";".join(str((lab == k).sum()) for k in names),
                     "far_gap": obs, "null_mean": null.mean(), "null_p95": np.percentile(null, 95),
                     "null_p": (1 + (null >= obs - 1e-12).sum()) / (1 + N_PERM),
                     "finding": bool(obs > np.percentile(null, 95))})
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def figures(vid, gaps_tbl, far_tbl, auc, auc_ci, ap, ap_ci):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, str(det.REPO.parent / "phase7_writeup"))
    import make_figures as mf  # palette and rcParams of the existing figures
    y = vid.cls.eq("drowsy")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    fpr, tpr, _ = roc_curve(y, vid.score)
    a.plot(fpr, tpr, color=mf.BLUE, lw=2, label=f"AUC {auc:.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]")
    a.plot([0, 1], [0, 1], color=mf.INK2, lw=1, ls="--")
    op_f, op_t = vid[~y].flag.mean(), vid[y].flag.mean()
    a.scatter([op_f], [op_t], color=mf.ORANGE, zorder=3, s=40,
              label=f"operating point (training-fold Youden J)\nFPR {op_f:.2f}, TPR {op_t:.2f}")
    a.set_xlabel("False-alarm rate (alert videos flagged)"); a.set_ylabel("Drowsy recall")
    a.set_title("ROC, alert vs drowsy, per video"); a.legend(loc="lower right", fontsize=8.5)
    p, r, _ = precision_recall_curve(y, vid.score)
    b.plot(r, p, color=mf.BLUE, lw=2, label=f"AP {ap:.3f} [{ap_ci[0]:.3f}, {ap_ci[1]:.3f}]")
    b.axhline(y.mean(), color=mf.INK2, lw=1, ls="--", label=f"prevalence {y.mean():.3f}")
    prec = vid[vid.flag].cls.eq("drowsy").mean()
    b.scatter([op_t], [prec], color=mf.ORANGE, zorder=3, s=40)
    b.set_xlabel("Drowsy recall"); b.set_ylabel("Precision"); b.set_ylim(0, 1.02)
    b.set_title("Precision-recall"); b.legend(loc="lower left", fontsize=8.5)
    fig.text(0, -0.04, "Restricted HGB, 60 s windows, scores pooled over the five held-out folds; "
             "CIs resample subjects.", fontsize=8.5, color=mf.INK2)
    mf.save(fig, "fig8_roc.png")

    axes = [a for a in AXES if a in set(gaps_tbl.axis)]
    fig, axs = plt.subplots(1, len(axes), figsize=(2.6 * len(axes), 3.8), sharey=True)
    for ax, axis in zip(np.atleast_1d(axs), axes):
        t = far_tbl[(far_tbl.axis == axis) & far_tbl.in_gap]
        x = np.arange(len(t))
        ax.bar(x, t.far, color=mf.BLUE, width=0.6)
        ax.errorbar(x, t.far, yerr=[t.far - t.far_ci_lo, t.far_ci_hi - t.far], fmt="none",
                    ecolor=mf.INK, lw=1, capsize=3)
        ax.set_xticks(x, [f"{g.replace('_presenting', '')}\n(n={n})" for g, n in zip(t.group, t.n_subjects)],
                      fontsize=8.5)
        ax.set_ylim(0, 0.85)
        g = gaps_tbl[gaps_tbl.axis == axis].iloc[0]
        ax.set_title(axis.replace("_", " ").replace("presentation", "pres."), fontsize=10)
        ax.text(0.98, 0.98, f"gap {100 * g.far_gap:.1f} points\nnull p95 {100 * g.null_p95:.1f}\n"
                f"p {g.null_p:.2f}", transform=ax.transAxes, va="top", ha="right", fontsize=8.5,
                color=mf.INK2, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    np.atleast_1d(axs)[0].set_ylabel("False-alarm rate, alert videos")
    fig.suptitle("False alarms by subgroup at the training-fold operating point", x=0.0, ha="left",
                 fontweight="bold", fontsize=11)
    fig.text(0, -0.06, "Bars: subject-bootstrap 95% CI. Gap = max-min; null = group labels shuffled "
             "(2000). Glasses is supplementary.", fontsize=8.5, color=mf.INK2)
    mf.save(fig, "fig9_subgroup_far.png")


def main(argv=None) -> int:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--no-log", action="store_true")
    ap_.add_argument("--fp", required=True)
    ap_.add_argument("--figures", action="store_true", help="with --no-log: render the figures only")
    ap_.add_argument("--feature-set", default="no_mouth", choices=sorted(det.FEATURE_SETS),
                     help="fig8/fig9 are the no_mouth figures and are drawn for no_mouth only")
    a = ap_.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
        raise SystemExit("OMP_NUM_THREADS=1 and PYTHONNOUSERSITE=1 are required")
    global FEATS
    FEATS = det.FEATURE_SETS[a.feature_set]
    draw = a.feature_set == "no_mouth"
    print("feature set", a.feature_set, len(FEATS), FEATS)
    fp = {}
    W = det.load_windows(WIN)
    vid, thr = run(W, fp)
    fp["video_scores"] = _h(vid.sort_index().score.to_numpy(), vid.sort_index().flag.to_numpy())
    rng = np.random.default_rng(0)
    y = vid.cls.eq("drowsy")
    auc, ap = roc_auc_score(y, vid.score), average_precision_score(y, vid.score)
    auc_ci, ap_ci = _boot_auc_ap(vid, rng)
    groups = audit.collapse_labels(pd.read_csv(det.DEFAULT_ANNOTATIONS, dtype=str))
    far_tbl, gaps_tbl = far_by_group(vid, groups, np.random.default_rng(1))
    acc = (vid.flag == y).mean()
    print(f"AUC {auc:.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]  AP {ap:.3f} [{ap_ci[0]:.3f}, {ap_ci[1]:.3f}]")
    print("per-fold thresholds (training folds only):", {k: round(v, 4) for k, v in thr.items()})
    print(f"at the operating point: FAR {vid[~y].flag.mean():.3f}  recall {vid[y].flag.mean():.3f}  "
          f"video accuracy {acc:.3f}")
    print(far_tbl.round(3).to_string(index=False)); print(gaps_tbl.round(3).to_string(index=False))
    Path_fp = a.fp
    with open(Path_fp, "w") as fh:
        json.dump(fp, fh, sort_keys=True)
    if a.no_log:
        if a.figures and draw:
            figures(vid, gaps_tbl, far_tbl, auc, auc_ci, ap, ap_ci)
        return 0
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    head = {"batch_id": batch, "git_commit": det._git_commit(), "table": WIN.name,
            "model": "hgb", "feature_set": a.feature_set, "seeds": "0-4",
            "threshold_rule": "per outer fold, Youden J on inner leave-one-fold-out scores of the "
                              "training folds only; ties -> highest threshold",
            "auc": auc, "auc_ci_lo": auc_ci[0], "auc_ci_hi": auc_ci[1],
            "average_precision": ap, "ap_ci_lo": ap_ci[0], "ap_ci_hi": ap_ci[1],
            "far_overall": vid[~y].flag.mean(), "recall_overall": vid[y].flag.mean(),
            "video_accuracy_at_op": acc,
            **{f"threshold_fold{k}": v for k, v in thr.items()},
            "power_note": "subgroup power: results/posthoc_power.csv (report Section 3.3)"}
    rows = [{**head, "kind": "summary"}]
    rows += [{**head, "kind": "group_far", **r} for r in far_tbl.to_dict("records")]
    rows += [{**head, "kind": "axis_gap", **r} for r in gaps_tbl.to_dict("records")]
    out = R / "roc_operating_point.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    if draw:
        figures(vid, gaps_tbl, far_tbl, auc, auc_ci, ap, ap_ci)
    print("wrote", out, "batch", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
