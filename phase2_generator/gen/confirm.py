"""Phase 2 confirmation run (pre-registered, tracker row 2026-12-01, commit 7473a6b).

The Stage C generator, unchanged, on fresh data along both axes: identities syn02 and syn03,
and 8 new drivers chosen by the existing fixed rule. Subjects excluded: the 8 Stage C subjects
and the calibration subject. A blind exclusion is applied at selection.
PASS requires syn02 AND syn03 each to pass C1-C3; the pooled result is reported but does not decide.

Subcommands, in order (env in brackets):
  select          [drowsy] 8 new drivers: nudge, crop, blind exclusion; skip counts recorded
  template        [venv]   one pilot-config LivePortrait run per driver (syn01 source, output
                           discarded) to obtain its driving template (.pkl)
  targets         [drowsy] per driver x identity: Phase 1 openness on the cut frames through
                           that identity's Stage A inverse (Stage B procedure)
  write-templates [venv]   copy of each driver template with c_eyes_lst = [[r, r]] per frame
  generate        [venv]   16 clips, Stage C flags (VARIANTS["calibrated"]), capped at 16
  evaluate        [drowsy] unchanged Phase 1 extract/aggregate; C1-C3 per identity and pooled

LivePortrait's code is not modified; only its inputs are.
"""
from __future__ import annotations

import argparse
import csv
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
CONF = PILOT / "confirm"
DRV_DIR = CONF / "driving"            # real-driver crops and templates: never committed
PER_FRAME = CONF / "per_frame"        # real-driver per-frame series: never committed
TPL_DIR = CONF / "templates"          # .pkl, derived from real motion: never committed
CLIPS = CONF / "clips"
RES = PILOT / "results"
CAL = PILOT / "calibration"
LP = HERE / "external" / "LivePortrait"
IDENT = PILOT / "identities"

IDENTITIES = ("syn02", "syn03")
STAGE_C_SUBJECTS = ("08", "13", "14", "15", "26", "33", "39", "50")
CAL_SUBJECT = "34"
OPEN_ABOVE_BASELINE_MAX = 0.25        # blind exclusion: openness > 1 on > 25% of tracked frames
PREFIX = "p2conf-lpcal"
CAP = 16

C1_MIN = 0.8
C2_MEDIAN_MAX, C2_DROWSY_MAX = 0.10, 0.15
C3_MEDIAN_RANGE, C3_DROWSY_MIN = (0.80, 1.25), 0.70


def _drivers() -> list[dict]:
    with open(CONF / "driving_clips.csv", newline="") as f:
        return list(csv.DictReader(f))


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
    # the previous drivers, read from disk, must equal the hard-coded exclusion list
    old = pd.read_csv(PILOT / "driving" / "driving_clips.csv", dtype={"subject_id": str})
    cal = json.loads((CAL / "calibration_driver.json").read_text())
    if sorted(old.subject_id) != sorted(STAGE_C_SUBJECTS) or cal["subject_id"] != CAL_SUBJECT:
        raise SystemExit("excluded-subject list disagrees with the files on disk")
    excluded = set(STAGE_C_SUBJECTS) | {CAL_SUBJECT}
    pool = pdv.candidates(windows, vf)
    pool = pool[~pool.subject_id.isin(excluded)].reset_index(drop=True)

    cache: dict[str, tuple] = {}
    bases: dict[str, object] = {}

    def video_open(video_id: str, subject: str):
        if video_id not in cache:
            df = aggregate.load_frames(frames_dir, video_id)
            if subject not in bases:
                bases[subject] = pdv.subject_baseline(subject, manifest, frames_dir)
            op = np.asarray(blinks.openness(aggregate.ear_column(df, True), bases[subject]), float)
            cache[video_id] = (df, op, aggregate.video_fps(df))
        return cache[video_id]

    def frac_above(op) -> float:
        tracked = op[np.isfinite(op)]
        return float((tracked > 1.0).mean()) if len(tracked) else float("nan")

    # context only: pool-wide count on the un-nudged windows
    pool_flag = []
    for w in pool.itertuples():
        df, op, fps = video_open(w.video_id, w.subject_id)
        i = int(np.searchsorted(df.t_s.to_numpy(), float(w.window_start_s)))
        pool_flag.append(frac_above(op[i:i + int(round(pdv.CLIP_S * fps))]) > OPEN_ABOVE_BASELINE_MAX)
    pool_flag = np.array(pool_flag)

    used, picks, skipped = set(), [], []
    for t in pdv.TARGETS:
        cand = pool[~pool.subject_id.isin(used)]
        if cand.empty:
            raise SystemExit("ran out of subjects")
        order = (cand.perclos80_mean - t).abs().sort_values(kind="stable").index
        chosen = None
        for idx in order:
            w = cand.loc[idx]
            df, op, fps = video_open(w.video_id, w.subject_id)
            n_frames = int(round(pdv.CLIP_S * fps))
            win_frame = int(np.searchsorted(df.t_s.to_numpy(), float(w.window_start_s)))
            try:
                start, tier = pdv.nudge_start(op, fps, win_frame, n_frames)
            except ValueError:
                skipped.append({"target": t, "video_id": w.video_id,
                                "window_start_s": float(w.window_start_s), "reason": "no nudge"})
                continue
            fa = frac_above(op[start:start + n_frames])
            if not fa <= OPEN_ABOVE_BASELINE_MAX:
                skipped.append({"target": t, "video_id": w.video_id,
                                "window_start_s": float(w.window_start_s),
                                "reason": "open above baseline", "frac_above": fa})
                continue
            chosen = (w, df, op, fps, n_frames, start, tier, fa)
            break
        if chosen is None:
            raise SystemExit(f"no admissible window for target {t}")
        used.add(chosen[0].subject_id)
        picks.append(chosen + (t,))

    classes = {p[0]["class"] for p in picks}
    if classes != {"alert", "low_vigilant", "drowsy"}:
        raise SystemExit(f"selection does not cover all three classes: {classes}")

    DRV_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for w, df, op, fps, n_frames, start, tier, fa, t in picks:
        m = manifest[manifest.video_id == w.video_id].iloc[0]
        base = bases[w.subject_id]
        seg = df.iloc[start:start + n_frames].reset_index(drop=True)
        summary, _ = aggregate.summarise_frames(seg, base, fps, use_corrected=True)
        clip_id = f"drv_{w.video_id}_t{int(w.window_start_s)}"
        box = pdv.face_box(seg, int(m.effective_width), int(m.effective_height))
        vinfo = pdv.write_crop(root / m.relpath, DRV_DIR / f"{clip_id}.mp4", start, n_frames,
                               fps, box)
        rows.append({
            "driving_clip_id": clip_id, "video_id": w.video_id, "subject_id": w.subject_id,
            "fold": int(w.fold), "class": w["class"], "window_start_s": float(w.window_start_s),
            "perclos80_mean": float(w.perclos80_mean), "target_perclos": t,
            "nudged_start_s": float(df.t_s.iloc[start]),
            "nudge_s": float(df.t_s.iloc[start]) - float(w.window_start_s),
            "start_frame": int(start), "n_frames": n_frames, "fps": fps,
            "start_openness": float(op[start]), "nudge_tier": int(tier),
            "frac_open_above_baseline": fa,
            "perclos80_cut": float(summary["perclos80_mean"]),
            "blink_rate_cut": float(summary["blink_rate_per_min"]),
            "mean_reopening_speed_cut": float(summary["mean_reopening_speed"]),
            "detection_rate_cut": float(summary["detection_rate"]),
            "rotation_deg": int(float(m.rotation_deg)), **vinfo,
            "crop_x0": box[0], "crop_y0": box[1], "crop_side": box[2],
            "source_relpath": m.relpath, "file": f"{clip_id}.mp4"})
        r = rows[-1]
        print(f"  {clip_id}: {r['class']}, target {t}, window {r['perclos80_mean']:.3f} -> cut "
              f"{r['perclos80_cut']:.3f}, above-baseline {fa:.2f}, tier {tier}")
    pd.DataFrame(rows).to_csv(CONF / "driving_clips.csv", index=False)
    rec = {"rule": "pilot_driving.candidates + TARGETS, subject-level exclusion, blind "
                   f"exclusion frac(openness>1) > {OPEN_ABOVE_BASELINE_MAX} on nudged cut",
           "excluded_subjects": sorted(excluded), "pool_windows": int(len(pool)),
           "pool_subjects": int(pool.subject_id.nunique()),
           "pool_windows_flagged_unnudged": int(pool_flag.sum()),
           "skipped_open_above_baseline": sum(s["reason"] == "open above baseline" for s in skipped),
           "skipped_no_nudge": sum(s["reason"] == "no nudge" for s in skipped),
           "skipped": skipped}
    (CONF / "selection.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "skipped"}, indent=2))


# ------------------------------------------------------------------ template [venv]
def cmd_template() -> None:
    from .pilot_generate import LP_FLAGS
    for d in _drivers():
        mp4 = DRV_DIR / d["file"]
        if mp4.with_suffix(".pkl").exists():
            print(f"  skip {d['driving_clip_id']} (template exists)")
            continue
        tmp = CONF / "_template_run" / d["driving_clip_id"]
        shutil.rmtree(tmp, ignore_errors=True)
        r = subprocess.run([sys.executable, "inference.py", "-s", str(IDENT / "syn01_1.png"),
                            "-d", str(mp4), "-o", str(tmp), *LP_FLAGS], cwd=LP,
                           capture_output=True, text=True)
        (DRV_DIR / f"{d['driving_clip_id']}.template.log").write_text(r.stdout + r.stderr)
        shutil.rmtree(tmp, ignore_errors=True)  # rendered output discarded
        if r.returncode != 0 or not mp4.with_suffix(".pkl").exists():
            raise SystemExit(f"template run failed for {d['driving_clip_id']}")
        print(f"  {d['driving_clip_id']}.pkl")


# ------------------------------------------------------------------ targets [drowsy]
def cmd_targets() -> None:
    import numpy as np
    import pandas as pd
    from . import pilot_driving as pdv
    from .calibration import _nan_runs
    from src import aggregate, blinks

    manifest = pd.read_csv(pdv.P1 / "data" / "manifest.csv", dtype=str)
    drv = pd.read_csv(CONF / "driving_clips.csv", dtype={"subject_id": str, "video_id": str}
                      ).rename(columns={"class": "cls"})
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
            grid, cmd_grid = inv.openness.to_numpy(float), inv.commanded_eye_ratio.to_numpy(float)
            if len(grid) == 0 or not np.all(np.diff(cmd_grid) >= 0):
                raise SystemExit(f"{iid}: inverse missing or not monotone")
            r = np.interp(clipped, grid, cmd_grid)
            pd.DataFrame({"frame": np.arange(d.n_frames), "openness": op,
                          "openness_filled": filled, "openness_clipped": clipped,
                          "commanded_eye_ratio": r}
                         ).to_csv(PER_FRAME / f"{iid}__{d.driving_clip_id}.csv", index=False)
            rows.append({"identity_id": iid, "driving_clip_id": d.driving_clip_id,
                         "class": d.cls, "perclos80_cut": d.perclos80_cut,
                         "n_frames": d.n_frames, "nan_frames": int(np.isnan(op).sum()),
                         "nan_runs": _nan_runs(op),
                         "frac_open_below_0.2": float((filled < 0.2).mean()),
                         "frac_clipped_high": float((filled > 1).mean()),
                         "openness_median": float(np.median(filled)),
                         "cmd_min": float(r.min()), "cmd_median": float(np.median(r)),
                         "cmd_max": float(r.max())})
    s = pd.DataFrame(rows).sort_values(["identity_id", "perclos80_cut"])
    s.to_csv(CONF / "targets.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))


# ------------------------------------------------------------------ write-templates [venv]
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
            same = (back["n_frames"] == tpl["n_frames"] and back["output_fps"] == tpl["output_fps"]
                    and all(np.array_equal(back["c_lip_lst"][i], tpl["c_lip_lst"][i])
                            for i in range(len(r)))
                    and all(all(np.array_equal(np.asarray(back["motion"][i][k]),
                                               np.asarray(tpl["motion"][i][k]))
                                for k in tpl["motion"][i]) for i in range(len(r))))
            eyes = np.array([e[0, 0] for e in back["c_eyes_lst"]])
            print(f"  {iid} {cid}: {len(r)} frames, motion+lip identical: {same}, "
                  f"eye max |diff| {np.abs(eyes - r).max():.2e}")
            if not same:
                raise SystemExit("template copy altered motion or lip entries")


# ------------------------------------------------------------------ generate [venv]
def cmd_generate(only: list[str] | None) -> None:
    import hashlib
    import torch
    from .pilot_generate import VARIANTS, lp_commit, read_csv, sha1
    flags = VARIANTS["calibrated"]["flags"]  # identical to Stage C
    idents = [i for i in read_csv(IDENT / "chosen.csv") if i["identity_id"] in IDENTITIES]
    pairs = [(i, d) for i in idents for d in _drivers()]
    if len(pairs) > CAP:
        raise SystemExit(f"{len(pairs)} pairs requested; capped at {CAP}")
    CLIPS.mkdir(parents=True, exist_ok=True)
    commit = lp_commit()
    flags_hash = hashlib.sha1(" ".join(flags).encode()).hexdigest()[:10]
    for ident, drv in pairs:
        iid, cid = ident["identity_id"], drv["driving_clip_id"]
        pid = f"{PREFIX}-{iid}-{cid}"
        if only and pid not in only:
            continue
        final = CLIPS / f"{pid}.mp4"
        if final.exists() and not only:
            print(f"  skip {pid} (exists)")
            continue
        tpl = TPL_DIR / iid / f"{cid}.pkl"
        tmp = CLIPS / "_lp_tmp" / pid
        shutil.rmtree(tmp, ignore_errors=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "inference.py", "-s", str(IDENT / ident["file"]),
                            "-d", str(tpl), "-o", str(tmp), *flags], cwd=LP,
                           capture_output=True, text=True)
        (CLIPS / f"{pid}.log").write_text(r.stdout + "\n" + r.stderr)
        made = [p for p in tmp.glob("*.mp4") if not p.stem.endswith("_concat")]
        if r.returncode != 0 or len(made) != 1:
            print(f"  FAILED {pid}: exit {r.returncode}, outputs {[p.name for p in made]}")
            continue
        shutil.move(str(made[0]), final)
        shutil.rmtree(tmp, ignore_errors=True)
        prov = {
            "provenance_id": pid, "is_synthetic": True, "file": final.name,
            "identity_id": iid, "identity_file": ident["file"],
            "identity_seed": int(ident["seed"]), "identity_sha1": sha1(IDENT / ident["file"]),
            "source_file": ident["file"], "source_sha1": sha1(IDENT / ident["file"]),
            "pass1_provenance_id": "",
            "driving_clip_id": cid, "driving_video_id": drv["video_id"],
            "driving_subject_id": drv["subject_id"], "driving_fold": int(drv["fold"]),
            "driving_class": drv["class"], "driving_sha1": sha1(tpl),
            "generator": "LivePortrait", "generator_commit": commit,
            "generator_flags": flags, "generator_flags_hash": flags_hash,
            "variant": "calibrated-confirm",
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "seconds": round(time.time() - t0, 1),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (CLIPS / f"{pid}.json").write_text(json.dumps(prov, indent=2))
        print(f"  {pid}  {prov['seconds']}s", flush=True)


# ------------------------------------------------------------------ evaluate [drowsy]
def criteria(df) -> dict:
    """C1-C3 on one set of clips. The two drowsiest are the two highest perclos80_cut drivers."""
    import numpy as np
    from scipy.stats import spearmanr
    drowsy_ids = (df.drop_duplicates("driving_clip_id")
                  .nlargest(2, "perclos80_cut").driving_clip_id.tolist())
    dz = df[df.driving_clip_id.isin(drowsy_ids)]
    err = (df.perclos80_P - df.perclos80_cut).abs()
    err_dz = (dz.perclos80_P - dz.perclos80_cut).abs()
    c1 = float(spearmanr(df.perclos80_cut, df.perclos80_P)[0])
    c2_med, c2_dz = float(err.median()), float(err_dz.max())
    c3_med, c3_dz = float(df.d3_compression.median()), float(dz.d3_compression.min())
    v = {"n_clips": int(len(df)), "drowsiest": drowsy_ids,
         "C1_spearman": c1, "C1_pass": bool(c1 >= C1_MIN),
         "C2_median_abs_err": c2_med, "C2_drowsiest_max_abs_err": c2_dz,
         "C2_pass": bool(c2_med <= C2_MEDIAN_MAX and c2_dz <= C2_DROWSY_MAX),
         "C3_median_d3": c3_med, "C3_drowsiest_min_d3": c3_dz,
         "C3_pass": bool(C3_MEDIAN_RANGE[0] <= c3_med <= C3_MEDIAN_RANGE[1]
                         and c3_dz >= C3_DROWSY_MIN)}
    v["PASS"] = v["C1_pass"] and v["C2_pass"] and v["C3_pass"]
    if not np.isfinite([c1, c2_med, c2_dz, c3_med, c3_dz]).all():
        v["PASS"] = False
        v["note"] = "non-finite criterion value"
    return v


def cmd_evaluate() -> None:
    import pandas as pd
    from . import pilot_gate4 as g4
    from . import pilot_manifest as pm

    rows = []
    for jp in sorted(CLIPS.glob("*.json")):
        prov = json.loads(jp.read_text())
        path = jp.with_suffix(".mp4")
        probe = pm.p1manifest.probe_columns(path)
        probe["size_bytes"] = path.stat().st_size
        rows.append(pm.synthetic_row(prov, f"confirm/clips/{path.name}", probe))
    m = pd.DataFrame(rows, columns=pm.PHASE1_COLUMNS + pm.PROVENANCE_COLUMNS)
    pm.check_manifest(m)
    if len(m) != CAP or set(m.identity_id) != set(IDENTITIES):
        raise SystemExit(f"expected {CAP} clips over {IDENTITIES}, got {len(m)} {set(m.identity_id)}")
    man = CONF / "confirm_manifest.csv"
    m.to_csv(man, index=False)

    drv = pd.read_csv(CONF / "driving_clips.csv", dtype={"subject_id": str})
    dman = CONF / "driving_manifest.csv"
    pd.DataFrame([{"video_id": r.driving_clip_id, "subject_id": r.driving_clip_id,
                   "fold": str(r.fold), "class": r["class"], "part": "",
                   "relpath": f"confirm/driving/{r.file}",
                   "size_bytes": (DRV_DIR / r.file).stat().st_size,
                   **pm.p1manifest.probe_columns(DRV_DIR / r.file), "is_synthetic": False,
                   "provenance_id": f"uta-rldd-{r.video_id}-f{r.start_frame}"}
                  for _, r in drv.iterrows()]).to_csv(dman, index=False)
    for mf, log in ((man, "confirm_extract.log"), (dman, "confirm_extract_driving.log")):
        g4.run_p1(["src.extract", "--manifest", str(mf), "--root", str(PILOT),
                   "--out", str(g4.FRAMES)], RES / log)
    P = g4.aggregate(g4.pooled_identity(man, RES / "confirm_manifest_pooled.csv"),
                     "confirm_P_production")

    df = (m[["video_id", "identity_id", "driving_clip_id", "relpath"]]
          .merge(P[["video_id", *g4.METRICS, "baseline_source"]], on="video_id", how="left")
          .merge(drv[["driving_clip_id", "class", "perclos80_cut", "blink_rate_cut",
                      "mean_reopening_speed_cut", "n_frames", "frac_open_above_baseline"]],
                 on="driving_clip_id"))
    df = df.rename(columns={"perclos80_mean": "perclos80_P"})
    extra = pd.DataFrame([{"video_id": r.video_id,
                           **g4.frame_checks(PILOT / r.relpath, r.n_frames),
                           **g4.ear_compare(r.video_id, r.driving_clip_id)}
                          for r in df.itertuples()])
    df = (df.merge(extra, on="video_id")
            .merge(g4.diagnostics(df, man, CONF / "driving_clips.csv"), on="video_id"))
    df["abs_err"] = (df.perclos80_P - df.perclos80_cut).abs()
    df.to_csv(RES / "confirm_clips.csv", index=False)

    verdict = {iid: criteria(df[df.identity_id == iid]) for iid in IDENTITIES}
    verdict["pooled"] = criteria(df)
    verdict["identity_dependence"] = len({verdict[i]["PASS"] for i in IDENTITIES}) > 1
    verdict["PASS"] = all(verdict[i]["PASS"] for i in IDENTITIES)
    verdict["governing_rule"] = "syn02 AND syn03 each pass C1-C3; pooled reported, not deciding"
    (RES / "confirm_verdict.json").write_text(json.dumps(verdict, indent=2, default=float))

    g4.contact_sheet(df.sort_values(["identity_id", "perclos80_cut"]),
                     RES / "confirm_contact_sheet.jpg")
    pd.set_option("display.width", 240)
    cols = ["identity_id", "driving_clip_id", "class", "perclos80_cut", "perclos80_P",
            "abs_err", "d3_compression", "ear_frame_corr", "blink_rate_cut",
            "blink_rate_per_min", "detection_rate", "frozen_fraction"]
    print(df[cols].sort_values(["identity_id", "perclos80_cut"]).round(3).to_string(index=False))
    print(json.dumps(verdict, indent=2, default=float))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["select", "template", "targets", "write-templates",
                                     "generate", "evaluate"])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    CONF.mkdir(parents=True, exist_ok=True)
    if a.step == "generate":
        cmd_generate(a.only)
    else:
        {"select": cmd_select, "template": cmd_template, "targets": cmd_targets,
         "write-templates": cmd_write_templates, "evaluate": cmd_evaluate}[a.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
