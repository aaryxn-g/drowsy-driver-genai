"""Experiment 0c: every headline number, committed ("old") against corrected ("new").

Pre-registered in PROJECT_TRACKER.md (row 2026-12-06 "Experiment 0c", commit d5dc0a3). CONCLUSION
FLOOR: a number counts as CHANGED only if the new point estimate lies outside the old value's 95%
subject-level bootstrap CI. Old CIs are computed from the committed outputs with the same procedure
the logged ones came from (detector.bootstrap_ci on pooled seeds, 2000 resamples, seed 0) and are
checked against the logged values where those exist.

    python -m src.vfr_headline --new-full B --new-nm B --new-video B --new-gaps B \
        --new-explore results/exp0c_nonresponders.csv --new-explore-acc results/exp0c_nonresponder_accuracy.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import detector as det
from .audit import load_votes

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
GEN = HERE.parent / "phase2_generator" / "pilot" / "results"
OLD_FULL, OLD_NM, OLD_VIDEO = "20261201T114013Z-c7cf5e", "20261201T114015Z-6ea114", "20261125T063830Z-0ebb2f"
OLD_GAPS = "20261203T171830Z-3f2f9d"
EIGHT = ["06", "15", "19", "27", "36", "54", "57", "60"]
EYE_LEVEL = ["perclos80_mean", "mean_openness", "total_closure_s_per_min", "n_microsleeps_per_min"]
N_BOOT = 2000


def _seed_metrics(pred: pd.DataFrame, labels) -> tuple[float, float]:
    acc, f1 = [], []
    for _, g in pred.groupby("seed"):
        acc.append((g["class"] == g["pred"]).mean())
        f1.append(f1_score(g["class"], g["pred"], labels=list(labels), average="macro", zero_division=0))
    return float(np.mean(acc)), float(np.mean(f1))


def detector_rows(name, old_pred, new_pred, task) -> list[dict]:
    labels = det.CLASSES[task]
    out = []
    (oa, of), (na, nf) = _seed_metrics(old_pred, labels), _seed_metrics(new_pred, labels)
    oci = det.bootstrap_ci(old_pred, labels, n_boot=N_BOOT, seed=0)
    nci = det.bootstrap_ci(new_pred, labels, n_boot=N_BOOT, seed=0)
    for metric, o, n, ok, nk in (("accuracy", oa, na, "accuracy_ci", "accuracy_ci"),
                                 ("macro_f1", of, nf, "macro_f1_ci", "macro_f1_ci")):
        out.append(_row(f"{name}, {task}", metric, o, oci[ok], n, nci[nk]))
    return out


def _row(what, metric, old, old_ci, new, new_ci) -> dict:
    return {"result": what, "metric": metric, "old": old, "old_ci_lo": old_ci[0], "old_ci_hi": old_ci[1],
            "new": new, "new_ci_lo": new_ci[0], "new_ci_hi": new_ci[1], "delta": new - old,
            "changed": bool(new < old_ci[0] or new > old_ci[1])}


def _video_preds(batch, task):
    p = pd.read_csv(RES / "detector_predictions.csv", dtype={"subject_id": str, "video_id": str})
    p = p[p.run_id.str.startswith(batch) & (p.task == task) & (p.model == "hgb")]
    if p.empty:
        raise SystemExit(f"no per-video predictions for {batch} {task}")
    return p


def _subject_boot_mean(df, value, rng_seed=0) -> tuple[float, float]:
    """Class mean of a per-video value with subjects resampled (a subject's videos travel together)."""
    rng = np.random.default_rng(rng_seed)
    subj = sorted(df.subject_id.unique())
    by = {s: g[value].to_numpy(float) for s, g in df.groupby("subject_id")}
    draws = rng.integers(0, len(subj), size=(N_BOOT, len(subj)))
    means = [np.nanmean(np.concatenate([by[subj[i]] for i in d])) for d in draws]
    return tuple(np.percentile(means, [2.5, 97.5]))


def gate3(old_v, new_v) -> list[dict]:
    rows = []
    for c in det.CLASSES["3class"]:
        o, n = old_v[old_v["class"] == c], new_v[new_v["class"] == c]
        rows.append(_row(f"Gate 3, {c}", "mean perclos80_mean", o.perclos80_mean.mean(),
                         _subject_boot_mean(o, "perclos80_mean"), n.perclos80_mean.mean(),
                         _subject_boot_mean(n, "perclos80_mean")))
    for r, v in (("old", old_v), ("new", new_v)):
        m = v.groupby("class").perclos80_mean.mean()
        print(f"Gate 3 {r}: alert {m['alert']:.3f} < low {m['low_vigilant']:.3f} < drowsy "
              f"{m['drowsy']:.3f}: {'PASS' if m['alert'] < m['low_vigilant'] < m['drowsy'] else 'FAIL'}")
    return rows


def _acc_ci(v: pd.DataFrame, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    subj = sorted(v.subject_id.unique())
    hit = v.assign(h=(v["class"] == v.pred).astype(int)).groupby("subject_id").h.agg(["sum", "size"])
    hs, ns = hit.loc[subj, "sum"].to_numpy(), hit.loc[subj, "size"].to_numpy()
    d = rng.integers(0, len(subj), size=(N_BOOT, len(subj)))
    return tuple(np.percentile(hs[d].sum(1) / ns[d].sum(1), [2.5, 97.5]))


def section25(old_nm, new_nm, old_feat, new_feat) -> tuple[list[dict], dict]:
    from .exploratory import per_subject_change
    rows = []
    for grp, sel in (("eight", lambda v: v.subject_id.isin(EIGHT)), ("other 52", lambda v: ~v.subject_id.isin(EIGHT))):
        o, n = old_nm[sel(old_nm)], new_nm[sel(new_nm)]
        rows.append(_row(f"Section 2.5, {grp} (fixed original eight)", "accuracy",
                         (o["class"] == o.pred).mean(), _acc_ci(o), (n["class"] == n.pred).mean(), _acc_ci(n)))
    feats = list(det.FEATURE_SETS["no_mouth"])
    verdict = {}
    for name, path in (("old", old_feat), ("new", new_feat)):
        v = pd.read_csv(path, dtype={"subject_id": str, "video_id": str})
        d = per_subject_change(v, feats)
        sd = d.std(ddof=1)
        coh = np.sign(d.mean())
        eight = d.loc[EIGHT]
        votes = old_nm if name == "old" else new_nm
        dz = {f: float((eight[f].mean() / sd[f]) * coh[f]) for f in feats}  # + = cohort direction
        drowsy8 = votes[votes.subject_id.isin(EIGHT) & (votes["class"] == "drowsy")]
        verdict[name] = {
            "n_eight_with_perclos_change_le_0": int((eight.perclos80_mean <= 0).sum()),
            "eight_dz_in_cohort_direction": dz,
            "nonresponder_set": sorted(d.index[d.perclos80_mean <= 0]),
            "eight_drowsy_votes_right": f"{int((drowsy8.pred == 'drowsy').sum())}/{len(drowsy8)}",
            "eight_drowsy_votes_called_alert": float((drowsy8.pred == "alert").mean()),
            "reopening_speed_eight_dz_signed": float(eight.mean_reopening_speed.mean() / sd.mean_reopening_speed),
            "reopening_speed_eight_same_direction": int((np.sign(eight.mean_reopening_speed.dropna())
                                                         == coh.mean_reopening_speed).sum()),
            "reopening_speed_cohort_dz": float(d.mean_reopening_speed.mean() / sd.mean_reopening_speed),
        }
        verdict[name]["survives"] = bool(verdict[name]["n_eight_with_perclos_change_le_0"] >= 7 and
                                         all(dz[f] < 0.25 for f in EYE_LEVEL))
    return rows, verdict


def gaps(new_batch) -> list[dict]:
    g = pd.read_csv(RES / "posthoc_gap_metrics.csv", dtype=str)
    rows = []
    for _, o in g[(g.batch_id == OLD_GAPS) & g.statistic.isin(["maxmin_f1", "sd_f1", "eo_gap"])].iterrows():
        n = g[(g.batch_id == new_batch) & (g.feature_set == o.feature_set) & (g.scope == o.scope)
              & (g.axis == o.axis) & (g.statistic == o.statistic)].iloc[0]
        f = lambda x: 100 * float(x)
        r = _row(f"gap {o.feature_set}, {o.scope}, {o.axis}", o.statistic, f(o.value),
                 (f(o.ci_lo), f(o.ci_hi)), f(n.value), (f(n.ci_lo), f(n.ci_hi)))
        r.update({"old_null_mean": f(o.null_mean), "old_null_p": float(o.null_p),
                  "new_null_mean": f(n.null_mean), "new_null_p": float(n.null_p),
                  "groups": n.groups, "n_per_group": n.n_subjects_per_group})
        rows.append(r)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for a in ("--new-full", "--new-nm", "--new-video", "--new-gaps"):
        ap.add_argument(a, required=True)
    ap.add_argument("--new-video-features", type=Path, default=HERE / "data" / "video_features_pts.csv")
    ap.add_argument("--tag", default="", help="output suffix; the untagged files are never overwritten by a tagged run")
    a = ap.parse_args(argv)
    suffix = f"_{a.tag}" if a.tag else ""
    vp = RES / "detector_window_votes.csv"
    rows = []
    for name, ob, nb in (("60 s windows, no_mouth (PRIMARY)", OLD_NM, a.new_nm),
                         ("60 s windows, full", OLD_FULL, a.new_full)):
        for task in ("3class", "binary"):
            rows += detector_rows(name, load_votes(vp, ob, 60.0, task, "hgb"),
                                  load_votes(vp, nb, 60.0, task, "hgb"), task)
    for task in ("3class", "binary"):
        rows += detector_rows("per-video features", _video_preds(OLD_VIDEO, task),
                              _video_preds(a.new_video, task), task)
    old_v = pd.read_csv(HERE / "data" / "video_features.csv", dtype={"subject_id": str, "video_id": str})
    new_v = pd.read_csv(a.new_video_features, dtype={"subject_id": str, "video_id": str})
    rows += gate3(old_v, new_v)
    r25, verdict = section25(load_votes(vp, OLD_NM, 60.0, "3class", "hgb"),
                             load_votes(vp, a.new_nm, 60.0, "3class", "hgb"),
                             HERE / "data" / "video_features.csv", a.new_video_features)
    rows += r25
    rows += gaps(a.new_gaps)
    T = pd.DataFrame(rows)
    T.to_csv(RES / f"exp0c_headline{suffix}.csv", index=False)
    (RES / f"exp0c_section25{suffix}.json").write_text(json.dumps(verdict, indent=2, default=float))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(T.round(4).to_string(index=False))
    print(json.dumps(verdict, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
