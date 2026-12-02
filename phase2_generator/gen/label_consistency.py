"""POST-HOC label-consistency check (tracker row 2026-12-02, rule committed in 75b3fc5).

Does NOT overturn the QC stop. Nothing is generated. For every synthetic clip already scored under
a subject-level baseline, and for its real DRIVING clip, the existing Phase 1.3 restricted detector
(no_mouth, 60 s windows, 3-class) predicts a class. That detector is trained on every fold EXCEPT the
driving subject's fold (asserted). Agreement = prediction equals the driver video's class, as the
mean over seeds 0-4.

RULE (HGB, primary population): PASS if synthetic agreement >= paired driving agreement - 0.10.

Runs in the `drowsy` env:  python -m gen.label_consistency
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PILOT = HERE / "pilot"
RES = PILOT / "results"
P1 = HERE.parent / "phase1_baseline"
sys.path.insert(0, str(P1))
from src import aggregate  # noqa: E402
from src import detector as det  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
MODELS = ("hgb", "logreg")
PRIMARY_MODEL, MARGIN = "hgb", 0.10
LABELS = det.CLASSES["3class"]
FEATS = det.FEATURE_SETS["no_mouth"]
STAGES = {  # stage: (features table, prefix, driver table)
    "gate4_pilot": ("features_P_synthetic_production.csv", "p2pilot-lp-", "driving"),
    "retarget": ("features_retarget_P_production.csv", "p2pilot-lpret-", "driving"),
    "stage_c": ("features_stage_c_P_production.csv", "p2pilot-lpcal-", "driving"),
    "confirm": ("features_confirm_P_production.csv", "p2conf-lpcal-", "confirm"),
    "stage_d": ("features_stage_d_P_production.csv", "p2pilot-lpD-", "driving"),
    "qc": ("features_qc_baselineclip.csv", "p3qc-lp2-", "qc"),
    "qc2": ("features_qc2_baselineclip.csv", "p3qc2-lp2-", "qc2"),
}
CALIBRATED = ("stage_c", "confirm", "stage_d", "qc", "qc2")
BINS, BIN_LABELS = (0.0, 0.10, 0.30, 1.0001), ("[0, 0.10)", "[0.10, 0.30)", "[0.30, 1]")


def drivers() -> pd.DataFrame:
    out = []
    for d in ("driving", "confirm", "qc", "qc2"):
        t = pd.read_csv(PILOT / d / "driving_clips.csv", dtype={"subject_id": str, "video_id": str})
        out.append(t.assign(driver_set=d))
    t = pd.concat(out, ignore_index=True)
    if t.driving_clip_id.duplicated().any():
        raise SystemExit("driver id reused across sets")
    return t


def synthetic(drv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage, (table, prefix, dset) in STAGES.items():
        f = pd.read_csv(RES / table)
        f = f[f.video_id.str.startswith(prefix)].copy()
        rest = f.video_id.str[len(prefix):]
        f["identity_id"] = rest.str.split("-", n=1).str[0]
        f["driving_clip_id"] = rest.str.split("-", n=1).str[1]
        f["stage"] = stage
        known = set(drv[drv.driver_set == dset].driving_clip_id)
        if not set(f.driving_clip_id) <= known:
            raise SystemExit(f"{stage}: clips with unknown drivers {set(f.driving_clip_id) - known}")
        if f.baseline_source.str.contains("within", na=False).any():
            raise SystemExit(f"{stage}: within-clip baseline in a production table")
        rows.append(f)
    s = pd.concat(rows, ignore_index=True)
    # QC gate: recorded outcome for qc / qc2; post-hoc |err| > 0.10 for earlier stages
    s = s.merge(drv[["driving_clip_id", "perclos80_cut"]], on="driving_clip_id")
    s["role"] = "test"
    s["gate"] = np.where((s.perclos80_mean - s.perclos80_cut).abs() <= 0.10, "pass", "fail")
    s["gate_source"] = "post-hoc"
    for b in ("qc", "qc2"):
        q = pd.read_csv(RES / f"{b}_clips.csv").set_index("video_id")
        m = s.stage == b
        s.loc[m, "role"] = s.loc[m, "video_id"].map(q.role)
        s.loc[m, "gate"] = np.where(s.loc[m, "video_id"].map(q.rejected).astype(bool), "fail", "pass")
        s.loc[m, "gate_source"] = "recorded"
        s.loc[m & (s.role == "baseline"), "gate"] = "n/a (baseline clip)"
    return s


def driving_features(drv: pd.DataFrame) -> pd.DataFrame:
    """Each driver's own 60 s cut, summarised exactly as a training window is."""
    manifest = pd.read_csv(P1 / "data" / "manifest.csv", dtype=str)
    frames = P1 / "data" / "frames"
    need = manifest[manifest.subject_id.isin(set(drv.subject_id))]
    baselines, problems = aggregate.build_baselines(need, frames, True)
    rows = []
    for d in drv.itertuples():
        df = aggregate.load_frames(frames, d.video_id)
        seg = df.iloc[int(d.start_frame):int(d.start_frame) + int(d.n_frames)]
        summary, _ = aggregate.summarise_frames(seg, baselines[d.subject_id],
                                                aggregate.video_fps(df), True)
        rows.append({"video_id": f"real-{d.driving_clip_id}", "driving_clip_id": d.driving_clip_id,
                     **summary})
    return pd.DataFrame(rows)


def predict(windows: pd.DataFrame, items: pd.DataFrame, model: str, seed: int) -> np.ndarray:
    """items needs driving_subject, driving_fold and the feature columns."""
    det.assert_subject_level_folds(windows)
    data = det.select_task(windows, "3class")
    y = data["class"].map({c: i for i, c in enumerate(LABELS)}).to_numpy()
    X = det.build_features(data, FEATS)
    Xi = det.build_features(items, FEATS)
    out = np.full(len(items), -1)
    for fold in sorted(items.driving_fold.unique()):
        train = (data.fold != fold).to_numpy()
        tgt = (items.driving_fold == fold).to_numpy()
        leak = set(data[train].subject_id) & set(items[tgt].driving_subject)
        if leak:
            raise det.SubjectLeakageError(f"driving subjects in training: {sorted(leak)}")
        if "is_synthetic" in data and data[train].is_synthetic.astype(bool).any():
            raise ValueError("synthetic rows in training")
        det.set_seeds(seed)
        m = det.make_model(model, seed).fit(X[train], y[train])
        out[tgt] = m.predict(Xi[tgt])
    if (out < 0).any():
        raise RuntimeError("unpredicted items")
    return np.array([LABELS[i] for i in out])


def main() -> int:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    windows = det.load_windows(P1 / "data" / "window_features_w60_s30.csv")
    fold_of = windows.groupby("subject_id").fold.first()
    drv = drivers()
    if not (drv.subject_id.map(fold_of).astype(int) == drv.fold.astype(int)).all():
        raise SystemExit("driver fold disagrees with the window table")
    syn = synthetic(drv)
    real = driving_features(drv)
    meta = drv[["driving_clip_id", "subject_id", "fold", "class", "perclos80_cut"]].rename(
        columns={"subject_id": "driving_subject", "fold": "driving_fold", "class": "true_class"})
    syn = syn.drop(columns=[c for c in ("class",) if c in syn]).merge(meta.drop(columns="perclos80_cut"),
                                                                       on="driving_clip_id")
    real = real.merge(meta, on="driving_clip_id")
    syn["bin"] = pd.cut(syn.perclos80_cut, BINS, right=False, labels=BIN_LABELS).astype(str)

    for model in MODELS:
        for seed in SEEDS:
            syn[f"pred_{model}_s{seed}"] = predict(windows, syn, model, seed)
            real[f"pred_{model}_s{seed}"] = predict(windows, real, model, seed)
    for model in MODELS:
        cols = [f"pred_{model}_s{s}" for s in SEEDS]
        for t in (syn, real):
            t[f"agree_{model}"] = (t[cols].to_numpy() == t.true_class.to_numpy()[:, None]).mean(axis=1)
        # paired: each synthetic clip carries its driver's agreement
        syn[f"driver_agree_{model}"] = syn.driving_clip_id.map(real.set_index("driving_clip_id")[f"agree_{model}"])

    def compare(df, model):
        return {"n": int(len(df)), "synthetic": float(df[f"agree_{model}"].mean()),
                "driving_paired": float(df[f"driver_agree_{model}"].mean()),
                "gap_pts": float(100 * (df[f"agree_{model}"].mean() - df[f"driver_agree_{model}"].mean()))}

    def confusion(df, model, col):
        cols = [f"{col}_{model}_s{s}" for s in SEEDS] if col == "pred" else None
        long = pd.DataFrame({"true": np.repeat(df.true_class.to_numpy(), len(SEEDS)),
                             "pred": df[cols].to_numpy().ravel()})
        return pd.crosstab(long.true, long.pred).reindex(index=LABELS, columns=LABELS, fill_value=0)

    v = {"run_id": run_id, "rule": "PASS if synthetic >= driving_paired - 0.10 (hgb, all clips)",
         "pre_registration": "75b3fc5", "post_hoc": True, "n_synthetic": int(len(syn)),
         "n_drivers": int(len(real))}
    for model in MODELS:
        r = {"all": compare(syn, model),
             "driver_level_unweighted": {"n": int(len(real)), "driving": float(real[f"agree_{model}"].mean())},
             "calibrated_only": compare(syn[syn.stage.isin(CALIBRATED)], model),
             "by_stage": {k: compare(g, model) for k, g in syn.groupby("stage")},
             "by_bin": {k: compare(g, model) for k, g in syn.groupby("bin")},
             "by_identity": {k: compare(g, model) for k, g in syn.groupby("identity_id")},
             "by_gate": {f"{k[0]} {k[1]}": compare(g, model) for k, g in syn.groupby(["gate_source", "gate"])},
             "by_true_class": {k: compare(g, model) for k, g in syn.groupby("true_class")}}
        r["confusion_synthetic"] = confusion(syn, model, "pred").to_dict("index")
        r["confusion_driving_driver_level"] = confusion(real, model, "pred").to_dict("index")
        v[model] = r
    p = v[PRIMARY_MODEL]["all"]
    v["PASS"] = bool(p["synthetic"] >= p["driving_paired"] - MARGIN)

    syn.assign(run_id=run_id).to_csv(RES / "label_consistency_clips.csv", index=False)
    real.assign(run_id=run_id).drop(columns=[c for c in real if c.startswith(("ear_", "baseline"))],
                                    errors="ignore").to_csv(RES / "label_consistency_drivers.csv", index=False)
    (RES / "label_consistency_verdict.json").write_text(json.dumps(v, indent=2, default=float))
    print(json.dumps(v, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
