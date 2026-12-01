"""Phase 3 QC pilot batch (pre-registered, tracker row 2026-12-01 "QC pilot batch").

Two-pass production configuration (Stage D) on fresh drivers, run through the Guard 1 per-clip
QC gate, to measure the rejection rate by driver-PERCLOS bin before any full run is sized.

  identities  syn01-syn04 (the only identities with a Stage A transfer function)
  drivers     8 test drivers by the existing rule (gen.confirm selection, blind exclusion),
              every subject used before excluded at subject level; plus ONE baseline driver
              per batch, the window closest to PERCLOS 0.06 (as Stage A), also a fresh subject
  baseline    each identity's eye baseline comes ONLY from its own two-pass clip on the
              baseline driver (class 'alert' in the aggregate manifest; every test clip is
              given a non-alert class so it can never enter the baseline)
  gate        REJECT if |PERCLOS80 - driver perclos80_cut| > 0.10
  stop rule   rejection > 25% in the [0.30, 1] driver-PERCLOS bin -> stop and report

Subcommands (env in brackets):
  select [drowsy] | pass1 [venv] | targets [drowsy] | write-templates [venv] |
  pass2 [venv] | evaluate [drowsy]
pass1 / pass2 take --shard i/n to split clips across GPUs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PILOT = HERE / "pilot"
QC = PILOT / "qc"
DRV_DIR = QC / "driving"          # real-driver crops and templates: never committed
PER_FRAME = QC / "per_frame"      # never committed
TPL_DIR = QC / "templates"        # never committed
PASS1 = QC / "pass1"
PASS2 = QC / "pass2"
RES = PILOT / "results"
CAL = PILOT / "calibration"
LP = HERE / "external" / "LivePortrait"
IDENT = PILOT / "identities"

IDENTITIES = ("syn01", "syn02", "syn03", "syn04")
BASELINE_TARGET = 0.06
GATE = 0.10
BINS = (0.0, 0.10, 0.30, 1.0001)
BIN_LABELS = ("[0, 0.10)", "[0.10, 0.30)", "[0.30, 1]")
STOP_BIN, STOP_RATE = "[0.30, 1]", 0.25
OPEN_ABOVE_BASELINE_MAX = 0.25
PREFIX1, PREFIX2 = "p3qc-lp1", "p3qc-lp2"
CAP = len(IDENTITIES) * 9


def _drivers() -> list[dict]:
    with open(QC / "driving_clips.csv", newline="") as f:
        return list(csv.DictReader(f))


def _pairs(shard: str | None):
    drivers = _drivers()
    if len(drivers) * len(IDENTITIES) > CAP:
        raise SystemExit(f"{len(drivers) * len(IDENTITIES)} pairs; capped at {CAP}")
    if shard:  # shard by DRIVER, so two processes never write the same driver's template
        k, n = (int(x) for x in shard.split("/"))
        drivers = drivers[k::n]
    return [(i, d) for d in drivers for i in IDENTITIES]


# ------------------------------------------------------------------ select [drowsy]
def cmd_select() -> None:
    import numpy as np
    import pandas as pd
    from . import pilot_driving as pdv
    from src import aggregate, blinks

    root = Path("/home/Shivang/data/UTA-RLDD")
    frames_dir = pdv.P1 / "data" / "frames"
    windows = pd.read_csv(pdv.P1 / "data" / "window_features_w60_s30.csv",
                          dtype={"subject_id": str, "video_id": str})
    manifest = pd.read_csv(pdv.P1 / "data" / "manifest.csv", dtype=str)
    vf = pd.read_csv(pdv.P1 / "data" / "video_features.csv", dtype={"video_id": str})
    used = set(pd.read_csv(PILOT / "driving" / "driving_clips.csv", dtype={"subject_id": str}).subject_id)
    used |= set(pd.read_csv(PILOT / "confirm" / "driving_clips.csv", dtype={"subject_id": str}).subject_id)
    used.add(json.loads((CAL / "calibration_driver.json").read_text())["subject_id"])
    pool = pdv.candidates(windows, vf)
    pool = pool[~pool.subject_id.isin(used)].reset_index(drop=True)

    cache, bases = {}, {}

    def video_open(video_id, subject):
        if video_id not in cache:
            df = aggregate.load_frames(frames_dir, video_id)
            if subject not in bases:
                bases[subject] = pdv.subject_baseline(subject, manifest, frames_dir)
            op = np.asarray(blinks.openness(aggregate.ear_column(df, True), bases[subject]), float)
            cache[video_id] = (df, op, aggregate.video_fps(df))
        return cache[video_id]

    def frac_above(op):
        t = op[np.isfinite(op)]
        return float((t > 1.0).mean()) if len(t) else float("nan")

    def pick(target, taken, skipped, role):
        cand = pool[~pool.subject_id.isin(taken)]
        for idx in (cand.perclos80_mean - target).abs().sort_values(kind="stable").index:
            w = cand.loc[idx]
            df, op, fps = video_open(w.video_id, w.subject_id)
            n = int(round(pdv.CLIP_S * fps))
            wf = int(np.searchsorted(df.t_s.to_numpy(), float(w.window_start_s)))
            try:
                start, tier = pdv.nudge_start(op, fps, wf, n)
            except ValueError:
                skipped.append({"role": role, "target": target, "video_id": w.video_id,
                                "window_start_s": float(w.window_start_s), "reason": "no nudge"})
                continue
            fa = frac_above(op[start:start + n])
            if not fa <= OPEN_ABOVE_BASELINE_MAX:
                skipped.append({"role": role, "target": target, "video_id": w.video_id,
                                "window_start_s": float(w.window_start_s),
                                "reason": "open above baseline", "frac_above": fa})
                continue
            return (w, df, op, fps, n, start, tier, fa, target, role)
        raise SystemExit(f"no admissible window for {role} target {target}")

    skipped, taken, picks = [], set(used), []
    base = pick(BASELINE_TARGET, taken, skipped, "baseline")   # baseline driver first
    taken.add(base[0].subject_id)
    for t in pdv.TARGETS:
        p = pick(t, taken, skipped, "test")
        taken.add(p[0].subject_id)
        picks.append(p)
    if {p[0]["class"] for p in picks} != {"alert", "low_vigilant", "drowsy"}:
        raise SystemExit("test drivers do not cover all three classes")

    DRV_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for w, df, op, fps, n, start, tier, fa, t, role in [base] + picks:
        m = manifest[manifest.video_id == w.video_id].iloc[0]
        seg = df.iloc[start:start + n].reset_index(drop=True)
        summary, _ = aggregate.summarise_frames(seg, bases[w.subject_id], fps, use_corrected=True)
        clip_id = f"drv_{w.video_id}_t{int(w.window_start_s)}"
        box = pdv.face_box(seg, int(m.effective_width), int(m.effective_height))
        vinfo = pdv.write_crop(root / m.relpath, DRV_DIR / f"{clip_id}.mp4", start, n, fps, box)
        rows.append({"driving_clip_id": clip_id, "role": role, "video_id": w.video_id,
                     "subject_id": w.subject_id, "fold": int(w.fold), "class": w["class"],
                     "window_start_s": float(w.window_start_s),
                     "perclos80_mean": float(w.perclos80_mean), "target_perclos": t,
                     "start_frame": int(start), "n_frames": n, "fps": fps,
                     "start_openness": float(op[start]), "nudge_tier": int(tier),
                     "frac_open_above_baseline": fa,
                     "perclos80_cut": float(summary["perclos80_mean"]),
                     "blink_rate_cut": float(summary["blink_rate_per_min"]),
                     "detection_rate_cut": float(summary["detection_rate"]),
                     **vinfo, "crop_x0": box[0], "crop_y0": box[1], "crop_side": box[2],
                     "file": f"{clip_id}.mp4"})
        r = rows[-1]
        print(f"  {role:8s} {clip_id}: {r['class']}, target {t}, cut {r['perclos80_cut']:.3f}, "
              f"above-baseline {fa:.2f}, tier {tier}")
    pd.DataFrame(rows).to_csv(QC / "driving_clips.csv", index=False)
    rec = {"excluded_subjects": sorted(used), "pool_windows": int(len(pool)),
           "pool_subjects": int(pool.subject_id.nunique()),
           "skipped_open_above_baseline": sum(s["reason"] == "open above baseline" for s in skipped),
           "skipped_no_nudge": sum(s["reason"] == "no nudge" for s in skipped),
           "skipped": skipped}
    (QC / "selection.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "skipped"}, indent=2))


# ------------------------------------------------------------------ venv helpers
def _run_lp(source: Path, driving: Path, out_dir: Path, pid: str, flags) -> tuple[bool, float]:
    tmp = out_dir / "_lp_tmp" / pid
    shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "inference.py", "-s", str(source), "-d", str(driving),
                        "-o", str(tmp), *flags], cwd=LP, capture_output=True, text=True)
    (out_dir / f"{pid}.log").write_text(r.stdout + "\n" + r.stderr)
    made = [p for p in tmp.glob("*.mp4") if not p.stem.endswith("_concat")]
    if r.returncode != 0 or len(made) != 1:
        print(f"  FAILED {pid}: exit {r.returncode}", flush=True)
        return False, time.time() - t0
    shutil.move(str(made[0]), out_dir / f"{pid}.mp4")
    shutil.rmtree(tmp, ignore_errors=True)
    return True, time.time() - t0


def _prov(pid, ident, drv, source: Path, driving: Path, flags, variant, seconds, pass1=""):
    import torch
    from .pilot_generate import lp_commit, sha1
    return {"provenance_id": pid, "is_synthetic": True, "file": f"{pid}.mp4",
            "identity_id": ident["identity_id"], "identity_file": ident["file"],
            "identity_seed": int(ident["seed"]), "identity_sha1": sha1(IDENT / ident["file"]),
            "source_file": source.name, "source_sha1": sha1(source),
            "pass1_provenance_id": pass1, "driving_clip_id": drv["driving_clip_id"],
            "driving_role": drv["role"], "driving_video_id": drv["video_id"],
            "driving_subject_id": drv["subject_id"], "driving_fold": int(drv["fold"]),
            "driving_class": drv["class"], "driving_sha1": sha1(driving),
            "generator": "LivePortrait", "generator_commit": lp_commit(),
            "generator_flags": list(flags),
            "generator_flags_hash": hashlib.sha1(" ".join(flags).encode()).hexdigest()[:10],
            "variant": variant, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "seconds": round(seconds, 1),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _idents():
    from .pilot_generate import read_csv
    return {i["identity_id"]: i for i in read_csv(IDENT / "chosen.csv")}


def cmd_pass1(shard) -> None:
    """Pilot configuration from the identity image. The first run on a driver also writes
    that driver's motion template next to its crop (LivePortrait side effect)."""
    from .pilot_generate import LP_FLAGS
    idents = _idents()
    PASS1.mkdir(parents=True, exist_ok=True)
    for iid, d in _pairs(shard):
        pid = f"{PREFIX1}-{iid}-{d['driving_clip_id']}"
        if (PASS1 / f"{pid}.mp4").exists():
            continue
        src, drv = IDENT / idents[iid]["file"], DRV_DIR / d["file"]
        ok, sec = _run_lp(src, drv, PASS1, pid, LP_FLAGS)
        if ok:
            (PASS1 / f"{pid}.json").write_text(json.dumps(
                _prov(pid, idents[iid], d, src, drv, LP_FLAGS, "qc-pass1", sec), indent=2))
            print(f"  {pid} {sec:.0f}s", flush=True)


def cmd_write_templates() -> None:
    import numpy as np
    for d in _drivers():
        cid = d["driving_clip_id"]
        with open((DRV_DIR / d["file"]).with_suffix(".pkl"), "rb") as f:
            tpl = pickle.load(f)
        for iid in IDENTITIES:
            with open(PER_FRAME / f"{iid}__{cid}.csv", newline="") as f:
                r = np.array([float(x["commanded_eye_ratio"]) for x in csv.DictReader(f)])
            if tpl["n_frames"] != len(r) or len(tpl["c_eyes_lst"]) != len(r):
                raise SystemExit(f"{cid}: template {tpl['n_frames']} vs {len(r)} frames")
            out = dict(tpl)
            out["c_eyes_lst"] = [np.array([[v, v]], dtype=np.float32) for v in r]
            dst = TPL_DIR / iid / f"{cid}.pkl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "wb") as f:
                pickle.dump(out, f)
            with open(dst, "rb") as f:
                back = pickle.load(f)
            same = (back["n_frames"] == tpl["n_frames"]
                    and all(np.array_equal(back["c_lip_lst"][i], tpl["c_lip_lst"][i]) for i in range(len(r)))
                    and all(all(np.array_equal(np.asarray(back["motion"][i][k]),
                                               np.asarray(tpl["motion"][i][k]))
                                for k in tpl["motion"][i]) for i in range(len(r))))
            if not same:
                raise SystemExit(f"{iid} {cid}: template copy altered motion or lip entries")
    print(f"  wrote {len(_drivers()) * len(IDENTITIES)} templates, motion+lip identical")


def cmd_pass2(shard) -> None:
    """Stage D: pass-1 clip as source video, driven by the calibrated template."""
    from .pilot_generate import VARIANTS
    flags = VARIANTS["stage_d"]["flags"]
    idents = _idents()
    PASS2.mkdir(parents=True, exist_ok=True)
    for iid, d in _pairs(shard):
        cid = d["driving_clip_id"]
        p1, pid = f"{PREFIX1}-{iid}-{cid}", f"{PREFIX2}-{iid}-{cid}"
        if (PASS2 / f"{pid}.mp4").exists():
            continue
        src, tpl = PASS1 / f"{p1}.mp4", TPL_DIR / iid / f"{cid}.pkl"
        if not src.exists():
            print(f"  FAILED {pid}: pass-1 clip missing", flush=True)
            continue
        ok, sec = _run_lp(src, tpl, PASS2, pid, flags)
        if ok:
            (PASS2 / f"{pid}.json").write_text(json.dumps(
                _prov(pid, idents[iid], d, src, tpl, flags, "qc-pass2", sec, p1), indent=2))
            print(f"  {pid} {sec:.0f}s", flush=True)


# ------------------------------------------------------------------ targets [drowsy]
def cmd_targets() -> None:
    import numpy as np
    import pandas as pd
    from . import pilot_driving as pdv
    from src import aggregate, blinks

    manifest = pd.read_csv(pdv.P1 / "data" / "manifest.csv", dtype=str)
    drv = pd.read_csv(QC / "driving_clips.csv", dtype={"subject_id": str, "video_id": str})
    inv_all = pd.read_csv(CAL / "transfer_inverse.csv")
    frames_dir = pdv.P1 / "data" / "frames"
    PER_FRAME.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in drv.itertuples():
        df = aggregate.load_frames(frames_dir, d.video_id)
        if not (df.frame.to_numpy() == np.arange(len(df))).all():
            raise SystemExit(f"{d.video_id}: parquet rows are not contiguous frames")
        base = pdv.subject_baseline(d.subject_id, manifest, frames_dir)
        op = np.asarray(blinks.openness(aggregate.ear_column(df, True), base), float)
        op = op[d.start_frame:d.start_frame + d.n_frames]
        if len(op) != d.n_frames:
            raise SystemExit(f"{d.driving_clip_id}: cut runs past the video")
        filled = pd.Series(op).interpolate("linear", limit_direction="both").to_numpy()
        clipped = np.clip(filled, 0.0, 1.0)
        for iid in IDENTITIES:
            inv = inv_all[inv_all.identity_id == iid].sort_values("openness")
            grid, cmd = inv.openness.to_numpy(float), inv.commanded_eye_ratio.to_numpy(float)
            if len(grid) == 0 or not np.all(np.diff(cmd) >= 0):
                raise SystemExit(f"{iid}: inverse missing or not monotone")
            r = np.interp(clipped, grid, cmd)
            pd.DataFrame({"frame": np.arange(d.n_frames), "openness": op,
                          "commanded_eye_ratio": r}
                         ).to_csv(PER_FRAME / f"{iid}__{d.driving_clip_id}.csv", index=False)
            rows.append({"identity_id": iid, "driving_clip_id": d.driving_clip_id,
                         "role": d.role, "perclos80_cut": d.perclos80_cut,
                         "nan_frames": int(np.isnan(op).sum()),
                         "frac_open_below_0.2": float((filled < 0.2).mean()),
                         "frac_clipped_high": float((filled > 1).mean())})
    pd.DataFrame(rows).to_csv(QC / "targets.csv", index=False)
    print(f"  {len(rows)} target series written")


# ------------------------------------------------------------------ evaluate [drowsy]
def cmd_evaluate() -> None:
    import numpy as np
    import pandas as pd
    from . import pilot_gate4 as g4
    from . import pilot_manifest as pm
    from .stage_d import sharpness

    rows = []
    for jp in sorted(PASS2.glob("*.json")):
        prov = json.loads(jp.read_text())
        path = jp.with_suffix(".mp4")
        probe = pm.p1manifest.probe_columns(path)
        probe["size_bytes"] = path.stat().st_size
        rows.append(pm.synthetic_row(prov, f"qc/pass2/{path.name}", probe) | {"role": prov["driving_role"]})
    m = pd.DataFrame(rows)
    pm.check_manifest(m[pm.PHASE1_COLUMNS + pm.PROVENANCE_COLUMNS])
    m.drop(columns="role").to_csv(QC / "qc_manifest.csv", index=False)
    drv = pd.read_csv(QC / "driving_clips.csv", dtype={"subject_id": str})
    missing = len(IDENTITIES) * len(drv) - len(m)
    g4.run_p1(["src.extract", "--manifest", str(QC / "qc_manifest.csv"), "--root", str(PILOT),
               "--out", str(g4.FRAMES)], RES / "qc_extract.log")

    # PRE-REGISTERED baseline: subject = identity; only the baseline-driver clip is 'alert'
    b = m[pm.PHASE1_COLUMNS + pm.PROVENANCE_COLUMNS].copy()
    b["subject_id"] = b.identity_id
    b["class"] = np.where(m.role == "baseline", "alert", "")
    bpath = RES / "qc_manifest_baselineclip.csv"
    b.to_csv(bpath, index=False)
    B = g4.aggregate(bpath, "qc_baselineclip")
    # sensitivity only: pooled over each identity's test clips
    pooled = m[m.role == "test"][pm.PHASE1_COLUMNS + pm.PROVENANCE_COLUMNS]
    ppath = RES / "qc_manifest_test.csv"
    pooled.to_csv(ppath, index=False)
    Pp = g4.aggregate(g4.pooled_identity(ppath, RES / "qc_manifest_pooled.csv"), "qc_pooled")

    df = (m[["video_id", "identity_id", "driving_clip_id", "relpath", "role"]]
          .merge(B[["video_id", "perclos80_mean", "baseline_source", "detection_rate",
                    "pitch_std", "blink_rate_per_min"]], on="video_id", how="left")
          .merge(Pp[["video_id", "perclos80_mean"]].rename(columns={"perclos80_mean": "perclos80_pooled"}),
                 on="video_id", how="left")
          .merge(drv[["driving_clip_id", "class", "perclos80_cut", "n_frames"]], on="driving_clip_id"))
    df = df.rename(columns={"perclos80_mean": "perclos80_P"})
    df["sharpness"] = [sharpness(PILOT / r) for r in df.relpath]
    df["err"] = df.perclos80_P - df.perclos80_cut
    df["abs_err"] = df.err.abs()
    df["rejected"] = ~(df.abs_err <= GATE)        # NaN (unmeasurable) counts as rejected
    df["abs_err_pooled"] = (df.perclos80_pooled - df.perclos80_cut).abs()
    df["bin"] = pd.cut(df.perclos80_cut, BINS, right=False, labels=BIN_LABELS).astype(str)
    df.to_csv(RES / "qc_clips.csv", index=False)

    t = df[df.role == "test"]
    by_bin = (t.groupby("bin").agg(n=("rejected", "size"), rejected=("rejected", "sum"))
              .reindex(BIN_LABELS).fillna(0).astype(int))
    by_bin["rate"] = by_bin.rejected / by_bin.n.replace(0, np.nan)
    by_id = t.groupby("identity_id").rejected.agg(["size", "sum"])
    stop_rate = float(by_bin.loc[STOP_BIN, "rate"])
    v = {"n_test_clips": int(len(t)), "missing_clips": int(missing),
         "baseline_sources": sorted(df.baseline_source.dropna().unique()),
         "overall_rejection": float(t.rejected.mean()),
         "by_bin": by_bin.reset_index().to_dict("records"),
         "by_identity": {k: {"n": int(r["size"]), "rejected": int(r["sum"])} for k, r in by_id.iterrows()},
         "stop_bin": STOP_BIN, "stop_bin_rate": stop_rate,
         "STOP": bool(not stop_rate <= STOP_RATE),
         "sensitivity_pooled_baseline_rejection": float((~(t.abs_err_pooled <= GATE)).mean())}
    (RES / "qc_verdict.json").write_text(json.dumps(v, indent=2, default=float))
    g4.contact_sheet(df.sort_values(["identity_id", "perclos80_cut"]), RES / "qc_contact_sheet.jpg")
    pd.set_option("display.width", 240)
    print(df.sort_values(["identity_id", "perclos80_cut"])[
        ["identity_id", "driving_clip_id", "role", "perclos80_cut", "perclos80_P", "err",
         "rejected", "perclos80_pooled", "detection_rate", "pitch_std", "sharpness"]
    ].round(3).to_string(index=False))
    print(json.dumps(v, indent=2, default=float))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["select", "pass1", "targets", "write-templates", "pass2",
                                     "evaluate"])
    ap.add_argument("--shard", default=None, help="i/n: this process takes pairs i, i+n, ...")
    a = ap.parse_args()
    QC.mkdir(parents=True, exist_ok=True)
    if a.step == "pass1":
        cmd_pass1(a.shard)
    elif a.step == "pass2":
        cmd_pass2(a.shard)
    else:
        {"select": cmd_select, "targets": cmd_targets, "write-templates": cmd_write_templates,
         "evaluate": cmd_evaluate}[a.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
