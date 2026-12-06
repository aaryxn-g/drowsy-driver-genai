"""POST-HOC Phase 1.3 analyses (tracker row 2026-12-03, reading rules declared before computing).

    python -m src.posthoc gaps          # SD and equalized-odds gap beside max-min, every axis
    python -m src.posthoc power         # subjects per group for a 10-point macro-F1 gap, 80% power
    python -m src.posthoc importance    # permutation importance, restricted HGB, subject-level folds

All three read logged out-of-fold votes or retrain the logged configuration; none re-tests a gate.
Results are appended (never overwritten) to results/posthoc_*.csv with a run_id.
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from . import audit
from . import detector as det

RESULTS = det.DEFAULT_RESULTS
RESTRICTED_BATCH = "20261201T114015Z-6ea114"   # no_mouth, the Phase 4 paired baseline
FULL_BATCH = "20261201T114013Z-c7cf5e"         # full-feature control, reproduces 20261125
LABELS = list(det.CLASSES["3class"])


def _batch_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def _subject_cms(votes: pd.DataFrame) -> dict[str, np.ndarray]:
    """One 3x3 confusion matrix per subject, seeds pooled (they travel together)."""
    return {s: confusion_matrix(g["class"], g["pred"], labels=LABELS)
            for s, g in votes.groupby("subject_id")}


# ======================================================================== gap metrics
def group_stats(cm: np.ndarray) -> dict[str, np.ndarray]:
    """cm: (..., G, k, k) summed per group. Macro F1 and one-vs-rest TPR/FPR per class."""
    cm = cm.astype(float)
    tp = np.einsum("...ii->...i", cm)
    row, col = cm.sum(axis=-1), cm.sum(axis=-2)
    n = cm.sum(axis=(-2, -1))[..., None]
    denom = row + col
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0).mean(axis=-1)
    tpr = np.divide(tp, row, out=np.full_like(tp, np.nan), where=row > 0)
    fpr = np.divide(col - tp, n - row, out=np.full_like(tp, np.nan), where=(n - row) > 0)
    return {"f1": f1, "tpr": tpr, "fpr": fpr}


def gap_statistics(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Gap statistics across the group axis (-3) of cm (..., G, k, k)."""
    s = group_stats(cm)
    f1 = s["f1"]
    tpr_rng = np.nanmax(s["tpr"], axis=-2) - np.nanmin(s["tpr"], axis=-2)  # (..., k)
    fpr_rng = np.nanmax(s["fpr"], axis=-2) - np.nanmin(s["fpr"], axis=-2)
    return {"maxmin_f1": f1.max(axis=-1) - f1.min(axis=-1),
            "sd_f1": f1.std(axis=-1, ddof=0),
            "eo_gap": np.maximum(tpr_rng, fpr_rng).max(axis=-1),
            **{f"tpr_range_{c}": tpr_rng[..., i] for i, c in enumerate(LABELS)},
            **{f"fpr_range_{c}": fpr_rng[..., i] for i, c in enumerate(LABELS)}}


GAP_STATS = ["maxmin_f1", "sd_f1", "eo_gap"] + [f"{r}_range_{c}" for r in ("tpr", "fpr")
                                                 for c in LABELS]
GAP_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "post_hoc", "source_batch_id",
               "feature_set", "scope", "axis", "groups", "n_subjects_per_group", "statistic",
               "value", "ci_lo", "ci_hi", "null_mean", "null_p", "n_boot", "n_perm",
               "subgroup_metadata_version", "notes"]


def gap_metrics(votes, groups, axes, n_boot=2000, n_perm=2000, seed=0) -> list[dict]:
    """Bootstrap draws follow audit.audit exactly (one rng, axes then groups in groupby order,
    every group drawn, eligible or not), so the max-min CI reproduces subgroup_audit.csv."""
    rng = np.random.default_rng(seed)
    cms = _subject_cms(votes)
    out = []
    for col, axis in axes.items():
        names, boot_cm, point_cm, members = [], [], [], []
        for group, gsub in groups.groupby(col):
            subj = sorted(set(gsub.subject_id) & set(cms))
            n = len(subj)
            cm = np.stack([cms[s] for s in subj])
            draws = rng.integers(0, n, size=(n_boot, n))
            counts = np.stack([np.bincount(d, minlength=n) for d in draws])
            if n >= det.MIN_SUBJECTS_FOR_GAP and group not in audit.NOT_IN_GAP:
                names.append(group)
                point_cm.append(cm.sum(axis=0))
                boot_cm.append(np.einsum("bs,sij->bij", counts, cm))
                members.append(subj)
        if len(names) < 2:
            continue
        point = gap_statistics(np.stack(point_cm))
        boot = gap_statistics(np.stack(boot_cm, axis=1))
        # permutation null: shuffle group membership across the eligible subjects
        prng = np.random.default_rng(seed + 1)
        allsubj = [s for m in members for s in m]
        allcm = np.stack([cms[s] for s in allsubj]).reshape(len(allsubj), -1)
        sizes = [len(m) for m in members]
        lab = np.repeat(np.arange(len(sizes)), sizes)
        perm_cm = np.empty((n_perm, len(sizes), 9))
        for p in range(n_perm):
            pl = prng.permutation(lab)
            perm_cm[p] = np.stack([allcm[pl == g].sum(axis=0) for g in range(len(sizes))])
        null = gap_statistics(perm_cm.reshape(n_perm, len(sizes), 3, 3))
        for stat in GAP_STATS:
            v = float(point[stat])
            out.append({"axis": axis, "groups": ";".join(names),
                        "n_subjects_per_group": ";".join(map(str, sizes)), "statistic": stat,
                        "value": v, "ci_lo": np.nanpercentile(boot[stat], 2.5),
                        "ci_hi": np.nanpercentile(boot[stat], 97.5),
                        "null_mean": float(np.nanmean(null[stat])),
                        "null_p": float((1 + np.sum(null[stat] >= v - 1e-12)) / (1 + n_perm))})
    return out


def run_gaps(log=True, n_boot=2000, n_perm=2000, restricted_batch=RESTRICTED_BATCH,
             full_batch=FULL_BATCH) -> pd.DataFrame:
    ann = pd.read_csv(det.DEFAULT_ANNOTATIONS, dtype=str)
    groups = audit.collapse_labels(ann)
    version = det._file_version(det.DEFAULT_ANNOTATIONS)
    reliable = audit.reliable_subset(ann)
    batch, rows = _batch_id(), []
    for src, fs in ((restricted_batch, "no_mouth"), (full_batch, "full")):
        votes = audit.load_votes(audit.DEFAULT_VOTES, src, 60.0, "3class", "hgb")
        for scope, v, g, axes in (
                ("all subjects", votes, groups, {a: a for a in audit.COLLAPSE}),
                ("ita_reliable only", votes[votes.subject_id.isin(reliable)],
                 groups[groups.subject_id.isin(reliable)], {"skin_tone": audit.RELIABLE_AXIS})):
            for r in gap_metrics(v, g, axes, n_boot, n_perm):
                ngroups = len(r["groups"].split(";"))
                note = ("2 groups: SD = max-min / 2 exactly, adds no information"
                        if r["statistic"] == "sd_f1" and ngroups == 2 else "")
                rows.append({**r, "source_batch_id": src, "feature_set": fs, "scope": scope,
                             "notes": note})
    meta = {"batch_id": batch, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": det._git_commit(), "post_hoc": True, "n_boot": n_boot, "n_perm": n_perm,
            "subgroup_metadata_version": version}
    t = pd.DataFrame(rows).assign(**meta)
    t["run_id"] = [f"{batch}-{fs}-{a}-{s}" for fs, a, s in zip(t.feature_set, t.axis, t.statistic)]
    show = t[t.statistic.isin(["maxmin_f1", "sd_f1", "eo_gap"])]
    for (fs, scope), g in show.groupby(["feature_set", "scope"], sort=False):
        print(f"\n== {fs}, {scope}  (points; [95% CI]; null mean; permutation p)")
        for _, r in g.iterrows():
            print(f"{r.axis:24} {r.statistic:10} {100 * r.value:5.1f} [{100 * r.ci_lo:5.1f}, "
                  f"{100 * r.ci_hi:5.1f}]  null {100 * r.null_mean:5.1f}  p {r.null_p:.3f}  "
                  f"({r.groups} = {r.n_subjects_per_group})")
    if log:
        det.append_csv(RESULTS / "posthoc_gap_metrics.csv", t.to_dict("records"), GAP_COLUMNS)
    return t


# ======================================================================== power
POWER_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "post_hoc", "source_batch_id",
                 "design", "target_gap", "tilt_theta", "pop_f1_high", "pop_f1_low",
                 "n_high", "n_low", "power", "power_mc_se", "mean_observed_gap",
                 "sd_observed_gap", "n_sims", "n_perm", "alpha", "notes"]


def _macro_f1(cm: np.ndarray) -> np.ndarray:
    return group_stats(cm)["f1"]


def tilt_weights(acc: np.ndarray, theta: float) -> np.ndarray:
    w = np.exp(theta * (acc - acc.mean()))
    return w / w.sum()


def solve_tilt(cms: np.ndarray, acc: np.ndarray, gap: float) -> float:
    """theta such that population macro F1 at +theta minus at -theta equals `gap`."""
    def diff(th):
        hi = np.einsum("s,sij->ij", tilt_weights(acc, th), cms)
        lo = np.einsum("s,sij->ij", tilt_weights(acc, -th), cms)
        return _macro_f1(hi) - _macro_f1(lo)
    a, b = 0.0, 1.0
    while diff(b) < gap:
        b *= 2
        if b > 1e3:
            raise RuntimeError(f"cannot tilt to a {gap} gap with this subject pool")
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if diff(m) < gap else (a, m)
    return (a + b) / 2


def simulate_power(cms, acc, theta, n_hi, n_lo, n_sims, n_perm, alpha, rng):
    """Two-sided subject-level permutation test of the macro-F1 difference, per simulated study."""
    flat = cms.reshape(len(cms), -1).astype(float)
    p_hi, p_lo = tilt_weights(acc, theta), tilt_weights(acc, -theta)
    n = n_hi + n_lo
    lab = np.r_[np.ones(n_hi), np.zeros(n_lo)]
    perm_ind = np.stack([rng.permutation(lab) for _ in range(n_perm)])  # (P, n)
    reject, obs_gaps = 0, []
    for _ in range(n_sims):
        idx = np.r_[rng.choice(len(cms), n_hi, p=p_hi), rng.choice(len(cms), n_lo, p=p_lo)]
        x = flat[idx]
        obs = _macro_f1(x[:n_hi].sum(0).reshape(3, 3)) - _macro_f1(x[n_hi:].sum(0).reshape(3, 3))
        a = (perm_ind @ x).reshape(n_perm, 3, 3)
        b = ((1 - perm_ind) @ x).reshape(n_perm, 3, 3)
        null = _macro_f1(a) - _macro_f1(b)
        p = (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (1 + n_perm)
        reject += p <= alpha
        obs_gaps.append(obs)
    pw = reject / n_sims
    return pw, np.sqrt(pw * (1 - pw) / n_sims), float(np.mean(obs_gaps)), float(np.std(obs_gaps))


def run_power(log=True, n_sims=1000, n_perm=500, alpha=0.05, seed=0) -> pd.DataFrame:
    votes = audit.load_votes(audit.DEFAULT_VOTES, RESTRICTED_BATCH, 60.0, "3class", "hgb")
    sc = _subject_cms(votes)
    subj = sorted(sc)
    cms = np.stack([sc[s] for s in subj])
    acc = np.einsum("sii->s", cms) / cms.sum(axis=(1, 2))
    rng = np.random.default_rng(seed)
    batch, rows = _batch_id(), []
    designs = [("equal n", t, n, n) for t in (0.10, 0.15)
               for n in (10, 15, 20, 26, 30, 40, 50, 60, 80, 100, 130, 160, 200, 250)]
    designs += [("minority vs 51", 0.10, n, 51) for n in (9, 15, 26, 51, 80, 120, 200)]
    designs += [("null check", 0.0, n, n) for n in (15, 60)]
    theta_cache = {}
    for design, gap, n_hi, n_lo in designs:
        th = theta_cache.setdefault(gap, solve_tilt(cms, acc, gap) if gap > 0 else 0.0)
        hi = _macro_f1(np.einsum("s,sij->ij", tilt_weights(acc, th), cms))
        lo = _macro_f1(np.einsum("s,sij->ij", tilt_weights(acc, -th), cms))
        pw, se, mg, sg = simulate_power(cms, acc, th, n_hi, n_lo, n_sims, n_perm, alpha, rng)
        print(f"{design:15} gap {gap:.2f}  n {n_hi:3d} vs {n_lo:3d}  power {pw:.3f} ± {se:.3f}  "
              f"observed gap {mg:+.3f} (sd {sg:.3f})", flush=True)
        rows.append({"design": design, "target_gap": gap, "tilt_theta": th, "pop_f1_high": hi,
                     "pop_f1_low": lo, "n_high": n_hi, "n_low": n_lo, "power": pw,
                     "power_mc_se": se, "mean_observed_gap": mg, "sd_observed_gap": sg,
                     "notes": "null check: power column is the type I error rate"
                     if design == "null check" else ""})
    meta = {"batch_id": batch, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": det._git_commit(), "post_hoc": True, "source_batch_id": RESTRICTED_BATCH,
            "n_sims": n_sims, "n_perm": n_perm, "alpha": alpha}
    t = pd.DataFrame(rows).assign(**meta)
    t["run_id"] = [f"{batch}-{i:02d}" for i in range(len(t))]
    if log:
        det.append_csv(RESULTS / "posthoc_power.csv", t.to_dict("records"), POWER_COLUMNS)
    return t


# ======================================================================== importance
IMP_COLUMNS = ["run_id", "batch_id", "timestamp", "git_commit", "post_hoc", "feature_set",
               "model", "permuted", "kind", "n_columns", "seeds", "n_repeats",
               "base_video_accuracy", "drop_video_accuracy", "drop_video_accuracy_sd",
               "base_video_macro_f1", "drop_video_macro_f1", "drop_video_macro_f1_sd",
               "base_window_macro_f1", "drop_window_macro_f1", "drop_window_macro_f1_sd",
               "frac_repeats_video_acc_drop_gt0"]


def _video_metrics(data, proba):
    pred = data[["video_id", "subject_id", "fold", "class"]].copy()
    pred["pred"] = np.array(LABELS)[proba.argmax(axis=1)]
    for i, c in enumerate(LABELS):
        pred[f"p_{c}"] = proba[:, i]
    vote = det.video_vote(pred, LABELS)
    return (float(np.mean(vote["class"] == vote["pred"])),
            f1_score(vote["class"], vote["pred"], labels=LABELS, average="macro", zero_division=0),
            f1_score(pred["class"], pred["pred"], labels=LABELS, average="macro", zero_division=0))


def run_importance(log=True, seeds=(0, 1, 2, 3, 4), n_repeats=10, feature_set="no_mouth"):
    windows = det.load_windows(det.REPO / "data" / "window_features_w60_s30.csv")
    det.assert_subject_level_folds(windows)
    data = det.select_task(windows, "3class")
    feats = list(det.FEATURE_SETS[feature_set])
    X = det.build_features(data, feats).to_numpy()
    y = data["class"].map({c: i for i, c in enumerate(LABELS)}).to_numpy()
    folds = data["fold"].to_numpy()
    targets = [(f, "feature", [feats.index(f)]) for f in feats]
    for name, cols in (("GROUP level", det.LEVEL_FEATURES), ("GROUP velocity", det.VELOCITY_FEATURES),
                       ("GROUP head", det.HEAD_FEATURES)):
        targets.append((name, "group", [feats.index(c) for c in cols if c in feats]))
    res = {t[0]: {"acc": [], "vf1": [], "wf1": []} for t in targets}
    base = {"acc": [], "vf1": [], "wf1": []}
    for seed in seeds:
        models = {}
        for f in sorted(np.unique(folds)):
            test = folds == f
            det._check_split(data[~test], data[test])
            det.set_seeds(seed)
            models[f] = det.make_model("hgb", seed).fit(X[~test], y[~test])

        def proba_with(Xp):
            out = np.empty((len(X), len(LABELS)))
            for f, m in models.items():
                t = folds == f
                p = np.zeros((t.sum(), len(LABELS)))
                p[:, m.classes_] = m.predict_proba(Xp[t])
                out[t] = p
            return out

        b = _video_metrics(data, proba_with(X))
        for k, v in zip(("acc", "vf1", "wf1"), b):
            base[k].append(v)
        rng = np.random.default_rng(1000 + seed)
        for name, _, cols in targets:
            for _ in range(n_repeats):
                Xp = X.copy()
                for f in models:  # permute rows within each held-out fold, columns jointly
                    t = np.flatnonzero(folds == f)
                    perm = rng.permutation(t)
                    Xp[np.ix_(t, cols)] = X[np.ix_(perm, cols)]
                m = _video_metrics(data, proba_with(Xp))
                for k, bv, v in zip(("acc", "vf1", "wf1"), b, m):
                    res[name][k].append(bv - v)
        print(f"  seed {seed}: base video accuracy {b[0]:.3f}", file=sys.stderr, flush=True)
    batch, rows = _batch_id(), []
    for name, kind, cols in targets:
        r = res[name]
        rows.append({"run_id": f"{batch}-{name.replace(' ', '_')}", "permuted": name, "kind": kind,
                     "n_columns": len(cols),
                     "base_video_accuracy": np.mean(base["acc"]),
                     "drop_video_accuracy": np.mean(r["acc"]), "drop_video_accuracy_sd": np.std(r["acc"], ddof=1),
                     "base_video_macro_f1": np.mean(base["vf1"]),
                     "drop_video_macro_f1": np.mean(r["vf1"]), "drop_video_macro_f1_sd": np.std(r["vf1"], ddof=1),
                     "base_window_macro_f1": np.mean(base["wf1"]),
                     "drop_window_macro_f1": np.mean(r["wf1"]), "drop_window_macro_f1_sd": np.std(r["wf1"], ddof=1),
                     "frac_repeats_video_acc_drop_gt0": float(np.mean(np.array(r["acc"]) > 0))})
    meta = {"batch_id": batch, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": det._git_commit(), "post_hoc": True, "feature_set": feature_set,
            "model": "hgb", "seeds": ";".join(map(str, seeds)), "n_repeats": n_repeats}
    t = pd.DataFrame(rows).assign(**meta).sort_values("drop_video_accuracy", ascending=False)
    print(f"\nbase video accuracy {100 * np.mean(base['acc']):.1f}%, video macro F1 "
          f"{100 * np.mean(base['vf1']):.1f}, window macro F1 {100 * np.mean(base['wf1']):.1f}")
    print(f"{'permuted':28} {'Δ video acc':>14} {'Δ video F1':>14} {'Δ window F1':>14} {'P(Δacc>0)':>10}")
    for _, r in t.iterrows():
        print(f"{r.permuted:28} {100 * r.drop_video_accuracy:6.1f} ± {100 * r.drop_video_accuracy_sd:4.1f} "
              f"{100 * r.drop_video_macro_f1:6.1f} ± {100 * r.drop_video_macro_f1_sd:4.1f} "
              f"{100 * r.drop_window_macro_f1:6.1f} ± {100 * r.drop_window_macro_f1_sd:4.1f} "
              f"{r.frac_repeats_video_acc_drop_gt0:10.2f}")
    if log:
        det.append_csv(RESULTS / "posthoc_permutation_importance.csv", t.to_dict("records"), IMP_COLUMNS)
    return t


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=["gaps", "power", "importance"])
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--restricted-batch", default=RESTRICTED_BATCH, help="gaps only")
    p.add_argument("--full-batch", default=FULL_BATCH, help="gaps only")
    a = p.parse_args(argv)
    if a.what == "gaps":
        run_gaps(log=not a.no_log, restricted_batch=a.restricted_batch, full_batch=a.full_batch)
    else:
        {"power": run_power, "importance": run_importance}[a.what](log=not a.no_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
