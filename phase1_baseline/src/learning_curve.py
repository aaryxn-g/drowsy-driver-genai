"""Experiment 4: learning curve over subject count (docs/next_experiments.md). DESCRIPTIVE.

Pre-registered in the tracker row written before this ran. Restricted (no_mouth) HGB, 3-class,
60 s windows, corrected table. N in {10, 20, 30, 40, 50, 60}, 20 draws per N: draw d at size N
takes N subjects without replacement (rng seeded [N, d]); every subject keeps its OFFICIAL fold and
the draw is evaluated leave-one-fold-out over the folds it contains (subject-disjoint, asserted);
HGB random_state = d. Video votes per draw give accuracy, macro F1 and, per axis (skin tone, age,
gender presentation; audit collapse rules), the max-min macro-F1 gap over groups with >= 3 subjects
in the draw (unknown / unsure excluded; NaN if fewer than two such groups). Chance envelope, per
draw: group labels permuted across that draw's eligible subjects (500), gap null mean and 95th
percentile. No trend line is fitted and no required N is extrapolated.

Writes results/learning_curve.csv (appended) and phase7_writeup/figures/fig10_learning_curve.png.
Usage: OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 python -m src.learning_curve [--no-log] --fp FP.json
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
from sklearn.metrics import f1_score

from . import audit
from . import detector as det
from .repro import _h

R = det.REPO / "results"
WIN = det.REPO / "data" / "window_features_w60_s30_pts.csv"
NS = (10, 20, 30, 40, 50, 60)
DRAWS = 20
AXES = ("skin_tone", "age", "gender_presentation")
FEATS = det.FEATURE_SETS["no_mouth"]
LABELS = list(det.CLASSES["3class"])
N_PERM = 500
_W = _G = None


def _init():
    global _W, _G
    _W = det.select_task(det.load_windows(WIN), "3class").reset_index(drop=True)
    _G = audit.collapse_labels(pd.read_csv(det.DEFAULT_ANNOTATIONS, dtype=str)).set_index("subject_id")


def _gap(per_subj_cm: dict, lab: pd.Series) -> float:
    vals = []
    for g in sorted(lab.unique()):
        cm = sum(per_subj_cm[s] for s in lab.index[lab == g])
        tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
        vals.append(np.mean(np.divide(2 * tp, d, out=np.zeros(len(tp)), where=d > 0)))
    return max(vals) - min(vals)


def one(args) -> dict:
    from sklearn.metrics import confusion_matrix
    N, d = args
    subjects = sorted(_W.subject_id.unique())
    rng = np.random.default_rng([N, d])
    pick = sorted(rng.choice(subjects, N, replace=False))
    D = _W[_W.subject_id.isin(pick)]
    det.assert_subject_level_folds(D)
    p, _ = det.cross_validate(D, "3class", "hgb", d, FEATS)  # _check_split asserted per fold
    v = det.video_vote(p, LABELS)
    out = {"N": N, "draw": d, "subjects": ";".join(pick), "n_folds": D.fold.nunique(),
           "accuracy": float((v["class"] == v.pred).mean()),
           "macro_f1": float(f1_score(v["class"], v.pred, labels=LABELS, average="macro", zero_division=0)),
           "fp": _h(p["pred"].to_numpy().astype("U"), p[[f"p_{c}" for c in LABELS]].to_numpy())}
    cms = {s: confusion_matrix(g["class"], g.pred, labels=LABELS) for s, g in v.groupby("subject_id")}
    prng = np.random.default_rng([N, d, 1])
    for ax in AXES:
        lab = _G.loc[pick, ax]
        lab = lab[~lab.isin(audit.NOT_IN_GAP)]
        cnt = lab.value_counts()
        lab = lab[lab.isin(cnt.index[cnt >= det.MIN_SUBJECTS_FOR_GAP])]
        if lab.nunique() < 2:
            out.update({f"{ax}_gap": np.nan, f"{ax}_null_mean": np.nan, f"{ax}_null_p95": np.nan,
                        f"{ax}_n_groups": int(lab.nunique())})
            continue
        null = [_gap(cms, pd.Series(prng.permutation(lab.to_numpy()), index=lab.index))
                for _ in range(N_PERM)]
        out.update({f"{ax}_gap": _gap(cms, lab), f"{ax}_null_mean": float(np.mean(null)),
                    f"{ax}_null_p95": float(np.percentile(null, 95)), f"{ax}_n_groups": int(lab.nunique())})
    return out


def figure(T: pd.DataFrame) -> None:
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(det.REPO.parent / "phase7_writeup"))
    import make_figures as mf
    g = T.groupby("N")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for col, c, name in (("accuracy", mf.BLUE, "accuracy"), ("macro_f1", mf.ORANGE, "macro F1")):
        a.fill_between(g[col].quantile(0.1).index, g[col].quantile(0.1), g[col].quantile(0.9),
                       color=c, alpha=0.18, lw=0)
        a.plot(g[col].median().index, g[col].median(), "o-", color=c, lw=2, label=f"{name}, median")
    a.axhline(1 / 3, color=mf.INK2, ls="--", lw=1, label="chance, 3 classes")
    a.set_xlabel("Subjects in the draw (N)"); a.set_ylabel("3-class video score")
    a.set_title("(a) Accuracy and macro F1 against N"); a.legend(fontsize=8.5, loc="lower right")
    for ax_name, c in zip(AXES, (mf.BLUE, mf.ORANGE, mf.AQUA)):
        m = g[f"{ax_name}_gap"].median(); nl = g[f"{ax_name}_null_p95"].median()
        b.plot(m.index, 100 * m, "o-", color=c, lw=2, label=f"{ax_name.replace('_', ' ')}: measured gap")
        b.plot(nl.index, 100 * nl, "--", color=c, lw=1.5, label="  chance 95th percentile")
    b.set_xlabel("Subjects in the draw (N)"); b.set_ylabel("Max-min macro F1 gap, points")
    b.set_title("(b) Subgroup gap against its chance envelope"); b.legend(fontsize=7.5, ncol=1)
    fig.text(0, -0.05, "20 draws per N, official folds inside each draw; band: 10th-90th percentile "
             "over draws; lines are medians over draws. Descriptive; no trend fitted.",
             fontsize=8.5, color=mf.INK2)
    fig.tight_layout()
    mf.save(fig, "fig10_learning_curve.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--fp", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
        raise SystemExit("OMP_NUM_THREADS=1 and PYTHONNOUSERSITE=1 are required")
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        res = list(ex.map(one, [(n, d) for n in NS for d in range(DRAWS)]))
    with open(a.fp, "w") as f:
        json.dump({f"N{r['N']}/d{r['draw']}": r["fp"] for r in res}, f, sort_keys=True)
    T = pd.DataFrame(res).drop(columns="fp")
    cols = ["accuracy", "macro_f1"] + [f"{x}_{s}" for x in AXES for s in ("gap", "null_p95")]
    print(T.groupby("N")[cols].median().round(3).to_string())
    if a.no_log:
        return 0
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    T = T.assign(batch_id=batch, git_commit=det._git_commit(), table=WIN.name, model="hgb",
                 feature_set="no_mouth", n_perm=N_PERM)
    out = R / "learning_curve.csv"
    T.to_csv(out, mode="a", header=not out.exists(), index=False)
    figure(T)
    print("wrote", out, "batch", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
