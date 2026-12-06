"""Experiment 0c: corrected PTS tables, noise floor, timestamp-stability result.

Pre-registered in PROJECT_TRACKER.md (row 2026-12-06 "Experiment 0c", commit d5dc0a3) before any
of this ran. Nothing in extract.py, video.py, blinks.py or aggregate.py is modified.

    python -m src.vfr_rerun check        # frame counts vs committed; determinism on the 43
    python -m src.vfr_rerun floor        # amended floor: components A, B, C separately; table + fig11
    python -m src.vfr_rerun tables       # rebuilt baselines (STOP on any problem), corrected tables
    python -m src.vfr_rerun compare      # old-vs-corrected change per feature, against the floor
    python -m src.vfr_rerun drivers      # velocity-ablation driver rows from the corrected parquets

Inputs (git-ignored, per-frame): data/frames (committed extraction), data/frames_pts (corrected),
data/frames_pts_jitter (20 videos, +/-1 ms on the landmarker timestamp), data/frames_posmsec.
Outputs are aggregate only: data/*_pts.csv (git-ignored like their originals) and results/exp0c_*.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregate, config, detector
from .vfr_compare import summarise_t, window_features_t

HERE = Path(__file__).resolve().parent.parent
DATA, RES = HERE / "data", HERE / "results"
OLD, PTS, JIT, POSMSEC = DATA / "frames", DATA / "frames_pts", DATA / "frames_pts_jitter", DATA / "frames_posmsec"
REPEAT = DATA / "frames_pts_repeat"
WIN_OLD, WIN_NEW = DATA / "window_features_w60_s30.csv", DATA / "window_features_w60_s30_pts.csv"
VID_NEW = DATA / "video_features_pts.csv"
FIG11 = HERE.parent / "phase7_writeup" / "figures" / "fig11_velocity_stability.png"

TIME_KEYS = ("duration_s", "fps", "n_blinks", "blink_rate_per_min", "mean_blink_duration_s",
             "mean_reopening_speed", "mean_closing_speed", "n_long_closures", "n_microsleeps",
             "total_closure_s")
FEATS = list(detector.FEATURES)                     # every detector input, full set
VELOCITY = list(detector.VELOCITY_FEATURES)
DT_BINS = [(-0.5, 0.0, "0"), (0.0, 1.0, "(0,1]"), (1.0, 10.0, "(1,10]"),
           (10.0, 100.0, "(10,100]"), (100.0, np.inf, ">100")]


def manifest() -> pd.DataFrame:
    return pd.read_csv(DATA / "manifest.csv", dtype=str)


# ------------------------------------------------------------------------- check
def run_check() -> int:
    man = manifest()
    bad, missing = [], []
    for vid in man.video_id:
        p = PTS / f"{vid}.parquet"
        if not p.exists():
            missing.append(vid)
            continue
        n_new = len(pd.read_parquet(p, columns=["frame"]))
        n_old = len(pd.read_parquet(OLD / f"{vid}.parquet", columns=["frame"]))
        if n_new != n_old:
            bad.append((vid, n_old, n_new))
    print(f"frame counts: {len(man) - len(missing) - len(bad)} equal, {len(bad)} differ, "
          f"{len(missing)} missing")
    det_rows = []
    for p in sorted(POSMSEC.glob("*.parquet")):
        a, b = pd.read_parquet(p), pd.read_parquet(PTS / p.name)
        cols = [c for c in a.columns if c in b.columns]
        same = all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)
                   if a[c].dtype.kind == "f" else (a[c].to_numpy() == b[c].to_numpy()).all()
                   for c in cols)
        det_rows.append({"video_id": p.stem, "identical": bool(same and len(a) == len(b))})
    D = pd.DataFrame(det_rows)
    print(f"determinism: {int(D.identical.sum())}/{len(D)} frames_posmsec parquets reproduced exactly")
    if not D.identical.all():
        print("  NOT reproduced:", list(D.video_id[~D.identical]))
    if bad or missing:
        print("STOP: frame-count mismatch or missing:", bad, missing)
        return 2
    return 0


# ------------------------------------------------------------------------ tables
def rebuilt_baselines(man: pd.DataFrame):
    b, problems = aggregate.build_baselines(man, PTS, True)
    if problems:
        print("STOP: build_baselines on the corrected parquets reported problems; no subject dropped.")
        for p in problems:
            print("  ", p)
        raise SystemExit(2)
    return b


def run_tables() -> int:
    man = manifest()
    b_new = rebuilt_baselines(man)
    b_old, _ = aggregate.build_baselines(man, OLD, True)
    pd.DataFrame([{"subject_id": s, "old_open": b_old[s].ear_open, "old_closed": b_old[s].ear_closed,
                   "old_span": b_old[s].span, "new_open": b_new[s].ear_open,
                   "new_closed": b_new[s].ear_closed, "new_span": b_new[s].span,
                   "min_span": config.MIN_BASELINE_SPAN} for s in sorted(b_new)]
                 ).to_csv(RES / f"exp0c_baselines{SUFFIX}.csv", index=False)
    print(f"baselines rebuilt for {len(b_new)} subjects, min span "
          f"{min(x.span for x in b_new.values()):.4f}")

    win_rows, vid_rows, dropped = [], [], {}
    for row in man.to_dict("records"):
        vid, subj = row["video_id"], row["subject_id"]
        df = aggregate.load_frames(PTS, vid)
        ident = {"video_id": vid, "subject_id": subj, "fold": row.get("fold", ""),
                 "class": row.get("class", ""),
                 "part": row["part"] if isinstance(row.get("part"), str) else ""}
        rows, n_drop = window_features_t(df, b_new[subj])
        win_rows.extend({**ident, **r} for r in rows)
        dropped[vid] = n_drop

        fps = aggregate.video_fps(df)
        summary, open_series = aggregate.summarise_frames(df, b_new[subj], fps, True)
        t = summarise_t(open_series, df["mar"].to_numpy(float), df["pitch"].to_numpy(float),
                        df["t_s"].to_numpy(float), fps, b_new[subj])
        summary.update({k: t[k] for k in TIME_KEYS})
        summary.update(aggregate.resolution_features(row))
        vid_rows.append({**ident, **summary})

    lead = ["video_id", "subject_id", "fold", "class", "part", "window_start_s", "window_s",
            "stride_s", "coverage"]
    W = pd.DataFrame(win_rows)
    W = W[lead + [c for c in W.columns if c not in lead]]
    aggregate.assert_subject_baselines(W, b_new)
    W.to_csv(WIN_NEW, index=False)
    V = pd.DataFrame(vid_rows)
    old_cols = list(pd.read_csv(DATA / "video_features.csv", nrows=1).columns)
    V = V[old_cols + [c for c in V.columns if c not in old_cols]]
    aggregate.assert_subject_baselines(V, b_new)
    V.to_csv(VID_NEW, index=False)
    old_w = pd.read_csv(WIN_OLD)
    kept = W.groupby("video_id").size()
    pv = pd.DataFrame({"subject_id": man.set_index("video_id").subject_id,
                       "dropped": pd.Series(dropped), "kept": kept}).fillna(0).astype({"dropped": int, "kept": int})
    ps = pv.groupby("subject_id")[["dropped", "kept"]].sum()
    meta = {"window_s": 60.0, "stride_s": 30.0, "min_coverage": config.MIN_WINDOW_COVERAGE,
            "n_windows": len(W), "n_windows_old": len(old_w),
            "n_videos": int(W.video_id.nunique()), "n_subjects": int(W.subject_id.nunique()),
            "windows_dropped_low_coverage": int(pv.dropped.sum()),
            "videos_without_windows": sorted(pv.index[pv.kept == 0]),
            "subjects_without_windows": sorted(set(man.subject_id) - set(W.subject_id)),
            "dropped_by_subject": {k: {"dropped": int(v.dropped), "kept": int(v.kept)}
                                   for k, v in ps[ps.dropped > 0].iterrows()},
            "baseline_problems": [], "prereg": "d5dc0a3",
            "baseline": "per subject, whole alert video, rebuilt from frames_pts (asserted)",
            "time_axis": "PTS (vfr_compare.window_features_t / summarise_t)"}
    WIN_NEW.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


# ------------------------------------------------------------- per-video change
def _window_matrix(rows_or_df) -> pd.DataFrame:
    df = pd.DataFrame(rows_or_df) if not isinstance(rows_or_df, pd.DataFrame) else rows_or_df
    X = detector.build_features(df.reset_index(drop=True), FEATS)
    X["duration_s"] = df["duration_s"].astype(float).to_numpy()
    X.index = df["window_start_s"].to_numpy()
    return X


def rel_change(A: pd.DataFrame, B: pd.DataFrame, feats) -> dict:
    """Experiment 0b PRIMARY metric: |mean B - mean A| / |mean A| over matched windows finite in both."""
    keys = A.index.intersection(B.index)
    out = {"n_matched": len(keys), "n_only_a": len(A.index.difference(B.index)),
           "n_only_b": len(B.index.difference(A.index))}
    for f in feats:
        a, b = A.loc[keys, f].astype(float), B.loc[keys, f].astype(float)
        ok = np.isfinite(a) & np.isfinite(b)
        ma, mb = a[ok].mean(), b[ok].mean()
        out[f] = abs(mb - ma) / abs(ma) if ok.any() and ma != 0 else np.nan
    return out


COMPONENTS = {"A": "run-to-run, identical timestamps (repeat vs main, 20)",
              "B": "+/-1 ms jitter (jitter vs main, 20)",
              "C": "drift spread (committed vs corrected, 182)"}
ALL = FEATS + ["duration_s"]
SUFFIX = ""  # --tag: outputs written beside the committed ones, never over them


def _lm_identical(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return bool(len(a) == len(b) and (a.detected.to_numpy() == b.detected.to_numpy()).all() and
                all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)
                    for c in ("ear_corrected", "mar", "pitch", "nose_y_norm")))


def _pair(vid, subj, ref, other, b, component, dts) -> dict:
    """Both members scored by V-time on ref's PTS axis with the same baseline: only landmarks differ."""
    if len(ref) != len(other):
        raise SystemExit(f"{vid}: frame counts differ in component {component}")
    A = _window_matrix(window_features_t(ref, b[subj])[0])
    B = _window_matrix(window_features_t(other.assign(t_s=ref.t_s.to_numpy()), b[subj])[0])
    return {"component": component, "video_id": vid, "subject_id": subj,
            "mean_abs_dts_ms": float(dts.mean()), "max_abs_dts_ms": float(dts.max()),
            "landmarks_identical": _lm_identical(ref, other), **rel_change(A, B, ALL)}


def run_floor() -> int:
    """Amended floor (tracker, 8cff240): components A, B, C separately; floor = p95 of B."""
    man = manifest().set_index("video_id")
    b = rebuilt_baselines(man.reset_index())
    print(f"baseline gate passed: {len(b)} subjects, min span {min(x.span for x in b.values()):.4f}")
    ids = [s for s in (DATA / "jitter_ids.txt").read_text().split() if s]
    rows = []
    for vid in ids:
        subj = man.at[vid, "subject_id"]
        main = aggregate.load_frames(PTS, vid)
        for comp, d in (("A", REPEAT), ("B", JIT)):
            other = aggregate.load_frames(d, vid)
            if not np.array_equal(main.t_s.to_numpy(), other.t_s.to_numpy()):
                raise SystemExit(f"{vid}: {d.name} t_s differs from the main run's")
            dts = np.abs(other.ts_ms.to_numpy() - main.ts_ms.to_numpy())
            if comp == "A" and dts.any():
                raise SystemExit(f"{vid}: repeat run's landmarker timestamps are not identical")
            rows.append(_pair(vid, subj, main, other, b, comp, dts))
    for vid in man.index:
        subj = man.at[vid, "subject_id"]
        new, old = aggregate.load_frames(PTS, vid), aggregate.load_frames(OLD, vid)
        if not np.allclose(old.t_s.to_numpy(), new.t_s_nominal.to_numpy()):
            raise SystemExit(f"{vid}: committed t_s is not idx / fps")
        old_ts = np.round(1000.0 * new.t_s_nominal.to_numpy()).astype(np.int64)
        rows.append(_pair(vid, subj, new, old, b, "C", np.abs(new.ts_ms.to_numpy() - old_ts)))
    P = pd.DataFrame(rows)
    P.insert(2, "class", P.video_id.map(man["class"]))
    P.to_csv(RES / f"exp0c_floor_per_video{SUFFIX}.csv", index=False)

    summ = []
    for f in ALL:
        r = {"feature": f, "velocity": f in VELOCITY}
        for comp in COMPONENTS:
            x = P.loc[P.component == comp, f].dropna()
            r[f"{comp}_median"], r[f"{comp}_p95"], r[f"{comp}_max"] = x.median(), x.quantile(0.95), x.max()
            r[f"{comp}_n"] = len(x)
        r["floor_p95_B"] = r["B_p95"]
        r["C_p95_over_A_p95"] = r["C_p95"] / r["A_p95"] if r["A_p95"] > 0 else np.inf
        summ.append(r)
    S = pd.DataFrame(summ)
    S.to_csv(RES / f"exp0c_noise_floor{SUFFIX}.csv", index=False)

    tab = []
    for comp, g in P.groupby("component"):
        for lo, hi, name in DT_BINS:
            sub = g[(g.mean_abs_dts_ms > lo) & (g.mean_abs_dts_ms <= hi)]
            for f in VELOCITY:
                x = sub[f].dropna()
                if len(x):
                    tab.append({"component": comp, "dts_bin_ms": name, "feature": f, "n_videos": len(x),
                                "n_landmarks_identical": int(sub.landmarks_identical.sum()),
                                "median_rel": x.median(), "p95_rel": x.quantile(0.95), "max_rel": x.max()})
    T = pd.DataFrame(tab)
    T.to_csv(RES / f"velocity_stability{SUFFIX}.csv", index=False)

    pd.set_option("display.width", 250)
    ident = P.groupby("component").landmarks_identical.agg(["sum", "size"])
    print("landmarks bit-identical per component:", ident.to_dict("index"))
    zero = P[(P.component == "C") & (P.max_abs_dts_ms == 0)]
    print(f"C with identical timestamps: {len(zero)}, of which landmarks differ: "
          f"{list(zero.video_id[~zero.landmarks_identical])}")
    print(S.round(4).to_string(index=False))
    print(T.round(4).to_string(index=False))
    return 0  # fig11 is drawn by `fig11` (amendment 2), after `compare` writes the known divergences


KNOWN_DIVERGENCES = {"06_0": POSMSEC, "13_0": POSMSEC, "04_0": OLD, "04_10": OLD}


def operative_floor() -> pd.DataFrame:
    """Declared deviation (tracker, amendment after 3abf11d): floor = max(A_est, B_p95) per feature.

    A_est = the maximum relative change over the four known identical-input divergences, every
    feature, same metric as the floor. Four points: an estimate, not a p95."""
    man = manifest().set_index("video_id")
    b = rebuilt_baselines(man.reset_index())
    rows = []
    for vid, d in KNOWN_DIVERGENCES.items():
        main, other = aggregate.load_frames(PTS, vid), aggregate.load_frames(d, vid)
        if d == POSMSEC:
            if not np.array_equal(main.t_s.to_numpy(), other.t_s.to_numpy()):
                raise SystemExit(f"{vid}: posmsec t_s differs")
            dts = np.zeros(len(main))
        else:
            dts = np.abs(main.ts_ms.to_numpy() - np.round(1000.0 * main.t_s_nominal.to_numpy()))
        if dts.any():
            raise SystemExit(f"{vid}: timestamps not identical, not a run-to-run case")
        rows.append(_pair(vid, man.at[vid, "subject_id"], main, other, b, "A-known", dts))
    K = pd.DataFrame(rows)
    K.to_csv(RES / "exp0c_runtorun_known_divergences_allfeatures.csv", index=False)
    S = pd.read_csv(RES / f"exp0c_noise_floor{SUFFIX}.csv").set_index("feature")
    out = []
    for f in ALL:
        a = K[f].dropna()
        a_est = float(a.max()) if len(a) else 0.0
        out.append({"feature": f, "velocity": f in VELOCITY, "A_est_max_of_4": a_est,
                    "A_est_argmax": K.loc[a.idxmax(), "video_id"] if len(a) and a_est > 0 else "",
                    "A_n": len(a), "B_p95": S.at[f, "floor_p95_B"],
                    "operative_floor": max(a_est, S.at[f, "floor_p95_B"]),
                    "binding": "A" if a_est > S.at[f, "floor_p95_B"] else "B"})
    F = pd.DataFrame(out)
    F.to_csv(RES / "exp0c_operative_floor.csv", index=False)
    return F


def run_compare() -> int:
    """Old-vs-corrected per-video change in every feature, against the PRE-REGISTERED floor (p95 of B).

    Decision a518e03: the max(A_est, B) operative floor is withdrawn; its share is reported beside
    for transparency only."""
    man = manifest().set_index("video_id")
    S = pd.read_csv(RES / f"exp0c_noise_floor{SUFFIX}.csv").set_index("feature")
    W = pd.read_csv(RES / "exp0c_operative_floor.csv").set_index("feature")
    old = pd.read_csv(WIN_OLD, dtype={"video_id": str, "subject_id": str})
    new = pd.read_csv(WIN_NEW, dtype={"video_id": str, "subject_id": str})
    C = pd.DataFrame([{"video_id": v, **rel_change(_window_matrix(old[old.video_id == v]),
                                                   _window_matrix(new[new.video_id == v]), ALL)}
                      for v in man.index])
    summ = []
    for f in ALL:
        x, fl = C[f].dropna(), S.at[f, "floor_p95_B"]
        summ.append({"feature": f, "floor_B_p95": fl,
                     "old_vs_new_median": x.median(), "old_vs_new_p95": x.quantile(0.95),
                     "old_vs_new_max": x.max(), "argmax_video": C.loc[x.idxmax(), "video_id"],
                     "n_videos": len(x), "frac_above_floor": float((x > fl).mean()),
                     "median_below_floor": bool(x.median() <= fl),
                     "withdrawn_operative_floor": W.at[f, "operative_floor"],
                     "frac_above_withdrawn_operative": float((x > W.at[f, "operative_floor"]).mean())})
    C.to_csv(RES / f"exp0c_old_vs_new_per_video{SUFFIX}.csv", index=False)
    out = pd.DataFrame(summ)
    out.to_csv(RES / f"exp0c_old_vs_new_summary{SUFFIX}.csv", index=False)
    print(out.round(4).to_string(index=False))
    return 0


def segment_features_t(df: pd.DataFrame, start: int, n: int, baseline) -> dict:
    """One fixed frame range scored exactly as window_features_t scores a window."""
    from . import blinks
    seg = df.iloc[start:start + n]
    t = df["t_s"].to_numpy(float)
    end = start + len(seg)
    t_seg = t[start:end + 1] if end < len(t) else t[start:end]
    open_series = blinks.openness(aggregate.ear_column(seg, True), baseline)
    out = summarise_t(open_series, seg["mar"].to_numpy(float), seg["pitch"].to_numpy(float),
                      t_seg, aggregate.video_fps(df), baseline)
    if len(t_seg) > len(seg):
        out["fps"] = len(seg) / out["duration_s"]
    out.update(aggregate.framing_features(seg))
    return out


def run_drivers() -> int:
    gen = HERE.parent / "phase2_generator" / "pilot"
    committed = pd.read_csv(gen / "results" / "label_consistency_drivers.csv",
                            dtype={"driving_subject": str, "video_id": str})
    clips = pd.concat([pd.read_csv(gen / d / "driving_clips.csv", dtype={"subject_id": str, "video_id": str})
                       for d in ("driving", "confirm", "qc", "qc2")], ignore_index=True)
    clips = clips.set_index("driving_clip_id")
    b = rebuilt_baselines(manifest())
    rows = []
    for r in committed.to_dict("records"):
        c = clips.loc[r["driving_clip_id"]]
        df = aggregate.load_frames(PTS, c.video_id)
        new = segment_features_t(df, int(c.start_frame), int(c.n_frames), b[c.subject_id])
        rows.append({**r, **{k: v for k, v in new.items() if k in r}})
    out = pd.DataFrame(rows)[committed.columns]
    pred = [c for c in out.columns if c.startswith(("pred_", "agree_")) or c == "run_id"]
    out = out.drop(columns=pred)
    path = gen / "results" / "label_consistency_drivers_pts.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} driver rows -> {path}")
    return 0


def run_fig11() -> int:
    """Amendment (2): fig11 redrawn as TRACKER-PATH INSTABILITY; its point is dose independence."""
    from scipy.stats import spearmanr
    P = pd.read_csv(RES / f"exp0c_floor_per_video{SUFFIX}.csv", dtype={"video_id": str, "subject_id": str})
    K = pd.read_csv(RES / "exp0c_runtorun_known_divergences_allfeatures.csv", dtype={"video_id": str})
    frac = {}
    for v in P.loc[P.component == "C", "video_id"]:
        d = pd.read_parquet(PTS / f"{v}.parquet", columns=["ts_ms", "t_s_nominal"])
        frac[v] = float((np.abs(d.ts_ms.to_numpy() - np.round(1000 * d.t_s_nominal.to_numpy())) > 0).mean())
    P["frac_frames_perturbed"] = np.where(P.component == "C", P.video_id.map(frac), np.nan)
    C = P[(P.component == "C") & (P.mean_abs_dts_ms > 0)]
    rows = []
    for f in VELOCITY:
        for name, g, x in (("C, all perturbed (Δ > 0)", C, "mean_abs_dts_ms"),
                           ("C, Δ >= 10 ms (nearly every frame perturbed)", C[C.mean_abs_dts_ms >= 10], "mean_abs_dts_ms"),
                           ("C, 0 < Δ < 10 ms", C[C.mean_abs_dts_ms < 10], "mean_abs_dts_ms"),
                           ("C, all perturbed, x = fraction of frames perturbed", C, "frac_frames_perturbed")):
            g = g[[x, f]].dropna()
            rho, p = spearmanr(g[x], g[f])
            rows.append({"feature": f, "set": name, "x": x, "n": len(g), "spearman_rho": rho, "p": p,
                         "median_rel_change": g[f].median(), "p95_rel_change": g[f].quantile(0.95)})
    D = pd.DataFrame(rows)
    D.to_csv(RES / f"velocity_dose_independence{SUFFIX}.csv", index=False)
    print(D.round(4).to_string(index=False))
    _fig11(P, K, D)
    return 0


def _fig11(P: pd.DataFrame, K: pd.DataFrame, D: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"mean_reopening_speed": "Reopening speed", "mean_closing_speed": "Closing speed",
             "mean_blink_duration_s": "Blink duration", "blink_rate_per_min": "Blink rate"}
    style = {"C": ("#4a6fa5", "o", 12, "committed vs corrected timestamps (182 videos)"),
             "B": ("#d1495b", "^", 22, "±1 ms jitter (20)"),
             "A": ("#2a9d8f", "s", 18, "identical input, repeat run (20; all bit-identical)"),
             "A-known": ("#e9a23b", "D", 34, "same timestamps, corrupted frames at the start (failed colour conversion; 4)")}
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 5.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, f in zip(axes, VELOCITY):
        for comp, g in (("C", P[P.component == "C"]), ("B", P[P.component == "B"]),
                        ("A", P[P.component == "A"]), ("A-known", K)):
            color, marker, size, label = style[comp]
            x = g.mean_abs_dts_ms.to_numpy(float)
            x = np.where(x > 0, x, 10 ** rng.uniform(-2.3, -1.7, len(x)))  # Δ = 0 drawn in a band
            ax.scatter(x, 100 * g[f].to_numpy(float), s=size, c=color, marker=marker, alpha=0.85,
                       label=label, edgecolors="none", zorder=3 if comp == "A-known" else 2)
        c = P[(P.component == "C") & (P.mean_abs_dts_ms > 0)]
        for lo, hi in ((0.03, 1), (1, 10), (10, 100), (100, 1000), (1000, 1e5)):
            y = c.loc[(c.mean_abs_dts_ms > lo) & (c.mean_abs_dts_ms <= hi), f].dropna()
            if len(y) >= 3:
                ax.hlines(100 * y.quantile(0.95), lo, hi, colors="0.25", lw=1.4, zorder=4,
                          label="p95 of C in each perturbation decade" if lo == 0.03 else None)
        for vid in ("47_5", "34_0"):
            r = c[c.video_id == vid]
            if len(r) and np.isfinite(r[f].iloc[0]) and r[f].iloc[0] > 0.05:
                ax.annotate(vid, (r.mean_abs_dts_ms.iloc[0], 100 * r[f].iloc[0]), fontsize=7.5,
                            xytext=(4, 3), textcoords="offset points")
        hi = D[(D.feature == f) & D.set.str.startswith("C, Δ >= 10")].iloc[0]
        lo = D[(D.feature == f) & D.set.str.startswith("C, 0 < Δ")].iloc[0]
        ax.axvline(10, color="0.55", lw=0.8, ls="--", zorder=1)
        ax.text(0.97, 0.03, f"Spearman ρ, change vs Δ\nΔ ≥ 10 ms: {hi.spearman_rho:+.2f} (n {hi.n}, p {hi.p:.2f})\n"
                f"0 < Δ < 10 ms: {lo.spearman_rho:+.2f} (n {lo.n}, p {lo.p:.1g})", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, bbox=dict(fc="white", ec="0.8", lw=0.5))
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylim(0, 400)
        ax.axvspan(3e-3, 0.03, color="0.93", zorder=0)
        ax.text(8.5e-3, 0.002, "Δ = 0", ha="center", fontsize=7, color="0.4")
        ax.set_xlim(3e-3, None)
        ax.set_title(names[f])
        ax.grid(alpha=0.25, which="major")
    axes[0].set_ylabel("relative change in video mean (%)\n(symlog; 0 = bit-identical)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.supxlabel("input perturbation per video: mean |Δ landmarker timestamp| between the two extractions (ms, log)",
                  fontsize=9.5, y=0.065)
    fig.suptitle("Tracker-path instability in MediaPipe VIDEO mode: velocity features move by a few percent, "
                 "occasionally tens of percent. Identical decoded input reproduces exactly (green); ANY perturbation "
                 "moves the tracker onto another path:\na few corrupted frames at the start (orange), ±1 ms jitter "
                 "(red), corrected timestamps (blue). Once nearly every frame is perturbed (Δ ≥ 10 ms, dashed) "
                 "the size of the move does not grow with\nthe size of the perturbation over three decades; "
                 "below that it grows with the fraction of frames perturbed. Each pair: same video, time axis "
                 "and baseline; only the landmarks differ.\nThe 10 ms knee is coverage saturation: below it, "
                 "perturbation size proxies the fraction of frames shifted; above it nearly every frame is shifted "
                 "and that fraction saturates.", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    FIG11.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG11, dpi=150)
    print(f"wrote {FIG11}")


def run_attrib() -> int:
    """Decision e48988f (3): split subject 03's old->new change into corruption and timestamp parts.

    O = committed (corrupted) parquet, committed method and baseline; K = clean extraction at the
    committed timestamps (frames_clean_nominal), same method and baseline; N = final corrected
    table. corruption = O vs K; timestamp = K vs N; total = O vs N."""
    man = manifest()
    nom = DATA / "frames_clean_nominal"
    ctrl_new, ctrl_old = aggregate.load_frames(nom, "03_0"), aggregate.load_frames(OLD, "03_0")
    ctrl = _lm_identical(ctrl_old, ctrl_new)
    print(f"control 03_0 clean-nominal == committed: {ctrl}")
    if not ctrl:
        raise SystemExit("control failed: the nominal re-extraction does not reproduce a clean committed parquet")
    b_old, probs = aggregate.build_baselines(man[man.subject_id == "03"], OLD, True)
    if probs:
        raise SystemExit(f"baseline problems {probs}")
    old_tab = pd.read_csv(WIN_OLD, dtype={"video_id": str, "subject_id": str})
    new_tab = pd.read_csv(WIN_NEW, dtype={"video_id": str, "subject_id": str})
    rows = []
    for vid in ("03_5", "03_10"):
        O = _window_matrix(aggregate.window_features(aggregate.load_frames(OLD, vid), b_old["03"], 60.0, 30.0)[0])
        committed = _window_matrix(old_tab[old_tab.video_id == vid])
        same = np.allclose(O[FEATS].to_numpy(float), committed.loc[O.index, FEATS].to_numpy(float), equal_nan=True)
        k = aggregate.load_frames(nom, vid)
        K = _window_matrix(aggregate.window_features(k.assign(t_s=k.t_s_nominal.to_numpy()), b_old["03"], 60.0, 30.0)[0])
        N = _window_matrix(new_tab[new_tab.video_id == vid])
        for comp, a, b in (("corruption (committed vs clean, committed timestamps)", O, K),
                           ("timestamp (clean committed timestamps vs corrected)", K, N),
                           ("total (committed vs corrected)", O, N)):
            rows.append({"video_id": vid, "component": comp, "rescored_committed_matches_table": same,
                         **rel_change(a, b, ALL)})
    T = pd.DataFrame(rows)
    T.to_csv(RES / f"exp0c_attribution_03{SUFFIX}.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["video_id", "component", "rescored_committed_matches_table", "perclos80_mean", "mean_reopening_speed",
            "mean_closing_speed", "blink_rate_per_min", "n_long_closures_per_min", "n_microsleeps_per_min"]
    print(T[show].round(4).to_string(index=False))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["check", "floor", "tables", "compare", "drivers", "fig11", "attrib"])
    p.add_argument("--tag", default="", help="suffix for result files, e.g. fix3")
    a = p.parse_args(argv)
    global SUFFIX
    SUFFIX = f"_{a.tag}" if a.tag else ""
    return {"check": run_check, "floor": run_floor, "tables": run_tables,
            "compare": run_compare, "drivers": run_drivers, "fig11": run_fig11, "attrib": run_attrib}[a.what]()


if __name__ == "__main__":
    sys.exit(main())
