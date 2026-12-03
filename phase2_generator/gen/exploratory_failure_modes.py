"""EXPLORATORY, descriptive. NOT pre-registered and NOT a test of anything (2026-12-03).

Two passes run after the velocity ablation rejected its mechanism, now recorded in the repo so the
final report can cite them. Inputs are the committed label-consistency tables only; nothing is
generated or retrained.

  1. Failure modes by configuration. Calibrated stages (Stage C, confirmation, Stage D, QC, QC
     re-pilot) against uncalibrated ones (Gate 4 pilot, retarget): confusion against the drivers'
     classes, ordinal skew, paired PERCLOS80 and mean_openness shifts, and per-feature paired
     shifts (SMD in driving-SD units, Spearman, direction against real class means, ranked by
     |SMD| x permutation importance).
  2. Calibrated stages only: does a clip's PERCLOS overshoot (synthetic PERCLOS80 minus the
     driver's perclos80_cut) track its ordinal prediction shift (synthetic minus driver predicted
     class, alert 0 / low_vigilant 1 / drowsy 2, seed-paired)? Spearman, 95% CI from resampling
     DRIVING SUBJECTS (clips repeat drivers).

Runs in the `drowsy` env:  python -m gen.exploratory_failure_modes
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .label_consistency import CALIBRATED, P1, RES, det

LABELS = list(det.CLASSES["3class"])
ORD = {c: i for i, c in enumerate(LABELS)}
PRED = [f"pred_hgb_s{s}" for s in range(5)]
N_BOOT = 5000


def load():
    syn = pd.read_csv(RES / "label_consistency_clips.csv", dtype={"driving_subject": str})
    drv = pd.read_csv(RES / "label_consistency_drivers.csv").set_index("driving_clip_id")
    syn["config"] = np.where(syn.stage.isin(CALIBRATED), "calibrated", "uncalibrated")
    return syn, drv


def confusion(true, pred):
    long = pd.DataFrame({"true": np.repeat(true, pred.shape[1]), "pred": pred.ravel()})
    ct = pd.crosstab(long.true, long.pred, normalize="index").reindex(index=LABELS, columns=LABELS,
                                                                      fill_value=0)
    skew = float(np.mean(long.pred.map(ORD) - long.true.map(ORD)))
    return (100 * ct).round(1).to_dict("index"), skew


def failure_modes(syn, drv):
    feats = list(det.FEATURE_SETS["no_mouth"])
    Xs = det.build_features(syn, feats)
    Xd_all = det.build_features(drv.reset_index(), feats).set_index(drv.index)
    Xp = Xd_all.loc[syn.driving_clip_id].reset_index(drop=True)
    d_open = Xs.mean_openness - Xp.mean_openness
    d_p80 = Xs.perclos80_mean - Xp.perclos80_mean
    out = {"all_144": {"n": int(len(syn)), "perclos80_above_driver": int((d_p80 > 0).sum()),
                       "openness_above_driver": int((d_open > 0).sum()),
                       "both_above": int(((d_p80 > 0) & (d_open > 0)).sum()),
                       "spearman_d_open_vs_d_perclos80": float(spearmanr(d_open, d_p80).statistic)}}
    for cfg in ("calibrated", "uncalibrated"):
        m = (syn.config == cfg).to_numpy()
        t = syn[m]
        cs, ks = confusion(t.true_class.to_numpy(), t[PRED].to_numpy())
        cd, kd = confusion(t.true_class.to_numpy(), drv.loc[t.driving_clip_id, PRED].to_numpy())
        dr = m & (syn.true_class == "drowsy").to_numpy()
        out[cfg] = {
            "n_clips": int(m.sum()), "stages": sorted(t.stage.unique()),
            "confusion_synthetic_row_pct": cs, "ordinal_skew_synthetic": ks,
            "confusion_driver_row_pct": cd, "ordinal_skew_driver": kd,
            "true_drowsy": {
                "n_clips": int(dr.sum()),
                "called_alert_pct_synthetic": float(100 * (syn.loc[dr, PRED].to_numpy() == "alert").mean()),
                "called_alert_pct_driver": float(100 * (drv.loc[syn.driving_clip_id[dr], PRED].to_numpy() == "alert").mean()),
                "perclos80_above_driver": int((d_p80[dr] > 0).sum()),
                "mean_d_openness": float(d_open[dr].mean()), "mean_d_perclos80": float(d_p80[dr].mean())},
        }
    q = (syn.stage == "qc2").to_numpy()
    out["qc_repilot"] = {"n": int(q.sum()), "perclos80_above_driver": int((d_p80[q] > 0).sum()),
                         "openness_above_driver": int((d_open[q] > 0).sum())}

    # per-feature paired shift, all 144 (pooled over both configurations: see the note)
    win = det.select_task(det.load_windows(P1 / "data" / "window_features_w60_s30.csv"), "3class")
    cm = det.build_features(win, feats).groupby(win["class"].to_numpy()).mean()
    imp = (pd.read_csv(P1 / "results" / "posthoc_permutation_importance.csv")
           .drop_duplicates("permuted", keep="last").set_index("permuted"))
    rows = []
    for f in feats:
        d = (Xs[f] - Xp[f]).dropna()
        smd = d.mean() / Xd_all[f].std(ddof=1)
        axis = cm.loc["drowsy", f] - cm.loc["alert", f]
        i = 100 * imp.loc[f, "drop_video_accuracy"]
        rows.append({"feature": f, "n_pairs": int(len(d)), "smd_driving_sd": smd,
                     "spearman": spearmanr(Xs[f][d.index], Xp[f][d.index]).statistic,
                     "toward": "drowsy" if np.sign(smd) == np.sign(axis) else "alert",
                     "importance_pts": i, "score_abs_smd_x_importance": abs(smd) * max(i, 0.0),
                     "note": "pooled over calibrated and uncalibrated clips, which shift in opposite directions"})
    shift = pd.DataFrame(rows).sort_values("score_abs_smd_x_importance", ascending=False)
    return out, shift


def rho(t):
    if t["shift"].nunique() < 2 or t.over.nunique() < 2:
        return np.nan
    return spearmanr(t.over, t["shift"]).statistic


def overshoot(syn, drv):
    s = syn[syn.config == "calibrated"].reset_index(drop=True)
    ps = np.vectorize(ORD.get)(s[PRED].to_numpy())
    pd_ = np.vectorize(ORD.get)(drv.loc[s.driving_clip_id, PRED].to_numpy())
    s["shift"] = (ps - pd_).mean(axis=1)          # seed-paired, then averaged
    s["over"] = s.perclos80_mean - s.perclos80_cut
    rng = np.random.default_rng(0)
    res = {}
    for name, m in [("all_calibrated", np.ones(len(s), bool)),
                    ("excluding_baseline_driver_clips", (s.role != "baseline").to_numpy()),
                    ("true_alert", (s.true_class == "alert").to_numpy()),
                    ("true_low_vigilant", (s.true_class == "low_vigilant").to_numpy()),
                    ("true_drowsy", (s.true_class == "drowsy").to_numpy())]:
        t = s[m]
        groups = {k: g for k, g in t.groupby("driving_subject")}
        subs = list(groups)
        boot = np.array([rho(pd.concat([groups[k] for k in rng.choice(subs, len(subs))]))
                         for _ in range(N_BOOT)])
        res[name] = {"n_clips": int(len(t)), "n_driving_subjects": len(subs), "spearman": float(rho(t)),
                     "ci_lo": float(np.nanpercentile(boot, 2.5)), "ci_hi": float(np.nanpercentile(boot, 97.5)),
                     "boot_undefined_frac": float(np.isnan(boot).mean()),
                     "mean_overshoot": float(t.over.mean()), "mean_ordinal_shift": float(t["shift"].mean())}
    s["tercile"] = pd.qcut(s.over, 3, labels=["low", "mid", "high"])
    res["by_overshoot_tercile_mean_shift"] = s.groupby("tercile", observed=True)["shift"].mean().round(3).to_dict()
    return res, s[["video_id", "stage", "identity_id", "driving_clip_id", "driving_subject", "true_class",
                   "over", "shift"]]


def main() -> int:
    syn, drv = load()
    modes, shift = failure_modes(syn, drv)
    over, per_clip = overshoot(syn, drv)
    out = {"EXPLORATORY": "descriptive, not pre-registered, not a test", "date": "2026-12-03",
           "failure_modes": modes, "overshoot_vs_prediction_shift_calibrated": over,
           "bootstrap": f"{N_BOOT} resamples of driving subjects, seed 0"}
    (RES / "exploratory_failure_modes.json").write_text(json.dumps(out, indent=2, default=float))
    shift.to_csv(RES / "exploratory_feature_shift.csv", index=False)
    per_clip.to_csv(RES / "exploratory_overshoot_clips.csv", index=False)
    print(json.dumps(out, indent=2, default=float))
    print(shift.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
