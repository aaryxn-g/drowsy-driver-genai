"""Final Phase 2 attempt, Stage A: per-identity eye transfer function (tracker row 2026-11-28).

Subcommands, in order (env in brackets):
  select          [drowsy] 9th driver by the fixed rule, test subjects excluded; nudge + crop
  template        [venv]   one pilot-config LivePortrait run on that driver, to obtain its
                           driving template (.pkl); the rendered output is discarded
  source-ratios   [venv]   each identity's source eye ratio, LivePortrait's own measure
  ramps           [venv]   one 600-frame ramp template per identity: eye target linear from the
                           source ratio down to 0.0, written as [[r, r]]
  generate        [venv]   4 calibration clips, retargeting on, driven by the ramp templates
  analyse         [drowsy] unchanged Phase 1 extractor; transfer function, monotonicity,
                           closure depth, isotonic inverse; stop rule
Stage B:
  targets         [drowsy] each test driver's Phase 1 openness on the exact cut frames (subject
                           alert baseline), NaN runs interpolated, clipped to [0, 1], through
                           syn01's inverse
  write-templates [venv]   copy of each driver's template with c_eyes_lst = [[r, r]] per frame

LivePortrait's code is not modified anywhere; only its inputs are.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PILOT = HERE / "pilot"
CAL = PILOT / "calibration"
LP = HERE / "external" / "LivePortrait"
IDENT = PILOT / "identities"
RAMP_FRAMES = 600
CAL_TARGET_PERCLOS = 0.06
SMOOTH = 15
MONOTONIC_MIN = 0.95
DEPTH_MIN = 0.6


def _identities() -> list[dict]:
    with open(IDENT / "chosen.csv", newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ select [drowsy]
def cmd_select() -> None:
    import numpy as np
    import pandas as pd
    from . import pilot_driving as pdv
    from src import aggregate, blinks  # phase1, via pilot_driving's sys.path

    windows = pd.read_csv(pdv.P1 / "data" / "window_features_w60_s30.csv",
                          dtype={"subject_id": str, "video_id": str}).rename(columns={"class": "cls"})
    vf = pd.read_csv(pdv.P1 / "data" / "video_features.csv", dtype={"video_id": str})
    manifest = pd.read_csv(pdv.P1 / "data" / "manifest.csv", dtype=str)
    test = pd.read_csv(PILOT / "driving" / "driving_clips.csv", dtype={"subject_id": str})
    c = pdv.candidates(windows, vf)
    c = c[~c.subject_id.isin(set(test.subject_id))]
    d = (c.perclos80_mean - CAL_TARGET_PERCLOS).abs()
    p = c.loc[d.sort_values(kind="stable").index[0]]

    frames_dir = pdv.P1 / "data" / "frames"
    m = manifest[manifest.video_id == p.video_id].iloc[0]
    df = aggregate.load_frames(frames_dir, p.video_id)
    fps = aggregate.video_fps(df)
    base = pdv.subject_baseline(p.subject_id, manifest, frames_dir)
    op = blinks.openness(aggregate.ear_column(df, True), base)
    n_frames = int(round(pdv.CLIP_S * fps))
    win_frame = int(np.searchsorted(df.t_s.to_numpy(), float(p.window_start_s)))
    start, tier = pdv.nudge_start(op, fps, win_frame, n_frames)
    seg = df.iloc[start:start + n_frames]
    box = pdv.face_box(seg, int(m.effective_width), int(m.effective_height))
    clip_id = f"cal_{p.video_id}_t{int(p.window_start_s)}"
    out = CAL / "driving" / f"{clip_id}.mp4"
    pdv.write_crop(pdv.Path("/home/Shivang/data/UTA-RLDD") / m.relpath, out, start, n_frames, fps, box)
    rec = {"driving_clip_id": clip_id, "video_id": p.video_id, "subject_id": p.subject_id,
           "fold": int(p.fold), "class": p["class"], "window_start_s": float(p.window_start_s),
           "perclos80_mean": float(p.perclos80_mean), "start_frame": int(start),
           "nudge_tier": int(tier), "n_frames": n_frames, "fps": fps,
           "excluded_test_subjects": sorted(set(test.subject_id)),
           "rule": f"pilot_driving.candidates, test subjects excluded, closest to "
                   f"perclos {CAL_TARGET_PERCLOS}", "file": str(out.relative_to(PILOT))}
    (CAL / "calibration_driver.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


# ------------------------------------------------------------------ venv steps
def _driver() -> dict:
    return json.loads((CAL / "calibration_driver.json").read_text())


def cmd_template() -> None:
    drv = _driver()
    mp4 = PILOT / drv["file"]
    tmp = CAL / "_template_run"
    shutil.rmtree(tmp, ignore_errors=True)
    from .pilot_generate import LP_FLAGS
    r = subprocess.run([sys.executable, "inference.py", "-s", str(IDENT / "syn01_1.png"),
                        "-d", str(mp4), "-o", str(tmp), *LP_FLAGS], cwd=LP,
                       capture_output=True, text=True)
    (CAL / "template_run.log").write_text(r.stdout + r.stderr)
    shutil.rmtree(tmp, ignore_errors=True)  # rendered output discarded, as pre-registered
    pkl = mp4.with_suffix(".pkl")
    if r.returncode != 0 or not pkl.exists():
        raise SystemExit(f"template run failed (exit {r.returncode}); see template_run.log")
    print(f"template: {pkl}")


def cmd_source_ratios() -> None:
    import cv2
    sys.path.insert(0, str(LP))
    from src.config.crop_config import CropConfig
    from src.utils.cropper import Cropper
    from src.utils.retargeting_utils import calc_eye_close_ratio
    cropper = Cropper(crop_cfg=CropConfig(), flag_force_cpu=True)
    out = {}
    for ident in _identities():
        img = cv2.cvtColor(cv2.imread(str(IDENT / ident["file"])), cv2.COLOR_BGR2RGB)
        info = cropper.crop_source_image(img, CropConfig())
        lr = calc_eye_close_ratio(info["lmk_crop"][None])[0]
        out[ident["identity_id"]] = {"left": float(lr[0]), "right": float(lr[1]),
                                     "mean": float(lr.mean())}
    (CAL / "source_eye_ratios.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def cmd_ramps() -> None:
    import numpy as np
    drv = _driver()
    with open((PILOT / drv["file"]).with_suffix(".pkl"), "rb") as f:
        tpl = pickle.load(f)
    if tpl["n_frames"] < RAMP_FRAMES:
        raise SystemExit("calibration driver template shorter than the ramp")
    ratios = json.loads((CAL / "source_eye_ratios.json").read_text())
    (CAL / "templates").mkdir(parents=True, exist_ok=True)
    for ident, r in ratios.items():
        ramp = np.linspace(r["mean"], 0.0, RAMP_FRAMES)
        t = {"n_frames": RAMP_FRAMES, "output_fps": tpl["output_fps"],
             "motion": tpl["motion"][:RAMP_FRAMES], "c_lip_lst": tpl["c_lip_lst"][:RAMP_FRAMES],
             "c_eyes_lst": [np.array([[v, v]], dtype=np.float32) for v in ramp]}
        with open(CAL / "templates" / f"ramp_{ident}.pkl", "wb") as f:
            pickle.dump(t, f)
        np.savetxt(CAL / "templates" / f"ramp_{ident}.csv", ramp, header="commanded_eye_ratio")
    print(f"wrote {len(ratios)} ramp templates of {RAMP_FRAMES} frames")


def cmd_generate() -> None:
    from .pilot_generate import VARIANTS
    flags = VARIANTS["retarget"]["flags"]
    (CAL / "clips").mkdir(parents=True, exist_ok=True)
    for ident in _identities():
        iid = ident["identity_id"]
        tmp = CAL / "_gen" / iid
        shutil.rmtree(tmp, ignore_errors=True)
        r = subprocess.run([sys.executable, "inference.py", "-s", str(IDENT / ident["file"]),
                            "-d", str(CAL / "templates" / f"ramp_{iid}.pkl"), "-o", str(tmp),
                            *flags], cwd=LP, capture_output=True, text=True)
        (CAL / "clips" / f"cal_{iid}.log").write_text(r.stdout + r.stderr)
        made = [p for p in tmp.glob("*.mp4") if not p.stem.endswith("_concat")]
        if r.returncode != 0 or len(made) != 1:
            print(f"  FAILED {iid}: exit {r.returncode}")
            continue
        shutil.move(str(made[0]), CAL / "clips" / f"cal_{iid}.mp4")
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"  cal_{iid}.mp4")


# ------------------------------------------------------------------ analyse [drowsy]
def cmd_analyse() -> None:
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.isotonic import IsotonicRegression
    from . import pilot_gate4 as g4
    from src import manifest as p1manifest

    rows = []
    for ident in _identities():
        iid = ident["identity_id"]
        path = CAL / "clips" / f"cal_{iid}.mp4"
        rows.append({"video_id": f"cal_{iid}", "subject_id": f"cal_{iid}", "fold": "",
                     "class": "", "part": "", "relpath": str(path.relative_to(PILOT)),
                     "size_bytes": path.stat().st_size, **p1manifest.probe_columns(path)})
    man = CAL / "calibration_manifest.csv"
    pd.DataFrame(rows).to_csv(man, index=False)
    g4.run_p1(["src.extract", "--manifest", str(man), "--root", str(PILOT),
               "--out", str(g4.FRAMES)], CAL / "extract.log")

    results, curves, inverses = [], [], []
    for ident in _identities():
        iid = ident["identity_id"]
        ear = pd.read_parquet(g4.FRAMES / f"cal_{iid}.parquet").ear_corrected.to_numpy(float)
        cmd = np.loadtxt(CAL / "templates" / f"ramp_{iid}.csv")
        n = min(len(ear), len(cmd))
        ear, cmd = ear[:n], cmd[:n]
        sm = pd.Series(ear).rolling(SMOOTH, center=True, min_periods=1).median().to_numpy()
        ear_open = float(np.nanmedian(ear[:SMOOTH]))
        ear_min = float(np.nanmin(sm))
        depth = (ear_open - ear_min) / ear_open
        ok = np.isfinite(ear)
        rho = float(spearmanr(cmd[ok], ear[ok])[0])
        openness = (sm - ear_min) / (ear_open - ear_min)
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
            openness[np.isfinite(openness)], cmd[np.isfinite(openness)])
        grid = np.linspace(0, 1, 101)
        inverses.append(pd.DataFrame({"identity_id": iid, "openness": grid,
                                      "commanded_eye_ratio": iso.predict(grid)}))
        curves.append(pd.DataFrame({"identity_id": iid, "frame": np.arange(n),
                                    "commanded": cmd, "ear": ear, "ear_smoothed": sm,
                                    "openness": openness}))
        passed = rho >= MONOTONIC_MIN and depth >= DEPTH_MIN
        results.append({"identity_id": iid, "band": ident["collapsed_band"],
                        "source_ratio": float(cmd[0]), "ear_open": ear_open,
                        "ear_min_smoothed": ear_min, "closure_depth": depth,
                        "spearman_commanded_ear": rho,
                        "detection_rate": float(np.isfinite(ear).mean()),
                        "monotonic": rho >= MONOTONIC_MIN, "capacity_ok": depth >= DEPTH_MIN,
                        "stage_a_pass": passed})
    res = pd.DataFrame(results)
    res.to_csv(CAL / "transfer_summary.csv", index=False)
    pd.concat(curves).to_csv(CAL / "transfer_curves.csv", index=False)
    pd.concat(inverses).to_csv(CAL / "transfer_inverse.csv", index=False)
    _plot(pd.concat(curves), CAL / "transfer_functions.png")
    g4.contact_sheet(pd.DataFrame({"relpath": [r["relpath"] for r in rows],
                                   "video_id": [r["video_id"] for r in rows]}),
                     CAL / "calibration_contact_sheet.jpg")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print("STAGE A:", "PASS" if res.stage_a_pass.all() else "STOP (an identity failed)")


# ------------------------------------------------------------------ Stage B
STAGE_B = CAL / "stage_b"
PER_FRAME = STAGE_B / "per_frame"      # real-driver per-frame series: never committed
B_TEMPLATES = STAGE_B / "templates"    # .pkl, derived from real motion: never committed
B_IDENTITY = "syn01"


def _nan_runs(x) -> int:
    import numpy as np
    m = np.isnan(x).astype(int)
    return int(((np.diff(np.r_[0, m]) == 1)).sum())


def cmd_targets() -> None:
    """[drowsy] Driver openness on the exact cut frames, through syn01's inverse."""
    import numpy as np
    import pandas as pd
    from . import pilot_driving as pdv
    from src import aggregate, blinks

    manifest = pd.read_csv(pdv.P1 / "data" / "manifest.csv", dtype=str)
    drv = pd.read_csv(PILOT / "driving" / "driving_clips.csv",
                      dtype={"subject_id": str, "video_id": str}).rename(columns={"class": "cls"})
    inv = pd.read_csv(CAL / "transfer_inverse.csv")
    inv = inv[inv.identity_id == B_IDENTITY].sort_values("openness")
    grid, cmd_grid = inv.openness.to_numpy(float), inv.commanded_eye_ratio.to_numpy(float)
    if not np.all(np.diff(cmd_grid) >= 0):
        raise SystemExit("inverse is not monotone")
    frames_dir = pdv.P1 / "data" / "frames"
    PER_FRAME.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in drv.itertuples():
        df = aggregate.load_frames(frames_dir, d.video_id)
        if not (df.frame.to_numpy() == np.arange(len(df))).all():
            raise SystemExit(f"{d.video_id}: parquet rows are not contiguous frames")
        base = pdv.subject_baseline(d.subject_id, manifest, frames_dir)
        op_all = blinks.openness(aggregate.ear_column(df, True), base)
        op = np.asarray(op_all, float)[d.start_frame:d.start_frame + d.n_frames]
        if len(op) != d.n_frames:
            raise SystemExit(f"{d.driving_clip_id}: cut runs past the video")
        n_nan, runs = int(np.isnan(op).sum()), _nan_runs(op)
        filled = pd.Series(op).interpolate("linear", limit_direction="both").to_numpy()
        clipped = np.clip(filled, 0.0, 1.0)
        r = np.interp(clipped, grid, cmd_grid)
        pd.DataFrame({"frame": np.arange(d.n_frames), "openness": op, "openness_filled": filled,
                      "openness_clipped": clipped, "commanded_eye_ratio": r}
                     ).to_csv(PER_FRAME / f"{d.driving_clip_id}.csv", index=False)
        rows.append({"driving_clip_id": d.driving_clip_id, "class": d.cls,
                     "perclos80_cut": d.perclos80_cut, "n_frames": d.n_frames,
                     "nan_frames": n_nan, "nan_runs": runs,
                     "frac_open_below_0.2": float((filled < 0.2).mean()),
                     "frac_clipped_low": float((filled < 0).mean()),
                     "frac_clipped_high": float((filled > 1).mean()),
                     "openness_median": float(np.median(filled)),
                     "cmd_min": float(r.min()), "cmd_median": float(np.median(r)),
                     "cmd_max": float(r.max())})
    s = pd.DataFrame(rows).sort_values("perclos80_cut")
    s.to_csv(STAGE_B / "stage_b_targets.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{B_IDENTITY} inverse: openness 0 -> {cmd_grid[0]:.4f}, 0.2 -> "
          f"{np.interp(0.2, grid, cmd_grid):.4f}, 1 -> {cmd_grid[-1]:.4f}")
    print(s.round(4).to_string(index=False))


def cmd_write_templates() -> None:
    """[venv] Copy each driver's template; replace c_eyes_lst with [[r, r]] per frame."""
    import numpy as np  # venv: numpy 1.26, no pandas
    with open(PILOT / "driving" / "driving_clips.csv", newline="") as f:
        drv = list(csv.DictReader(f))
    B_TEMPLATES.mkdir(parents=True, exist_ok=True)
    for d in drv:
        cid = d["driving_clip_id"]
        with open((PILOT / "driving" / d["file"]).with_suffix(".pkl"), "rb") as f:
            tpl = pickle.load(f)
        with open(PER_FRAME / f"{cid}.csv", newline="") as f:
            r = np.array([float(x["commanded_eye_ratio"]) for x in csv.DictReader(f)])
        if tpl["n_frames"] != len(r) or len(tpl["c_eyes_lst"]) != len(r):
            raise SystemExit(f"{cid}: template {tpl['n_frames']} vs {len(r)} frames")
        out = dict(tpl)  # motion and c_lip_lst are the same objects, untouched
        out["c_eyes_lst"] = [np.array([[v, v]], dtype=np.float32) for v in r]
        with open(B_TEMPLATES / f"{cid}.pkl", "wb") as f:
            pickle.dump(out, f)
        # read back and confirm only c_eyes_lst differs
        with open(B_TEMPLATES / f"{cid}.pkl", "rb") as f:
            back = pickle.load(f)
        same = (back["n_frames"] == tpl["n_frames"] and back["output_fps"] == tpl["output_fps"]
                and all(np.array_equal(back["c_lip_lst"][i], tpl["c_lip_lst"][i])
                        for i in range(len(r)))
                and all(all(np.array_equal(np.asarray(back["motion"][i][k]),
                                           np.asarray(tpl["motion"][i][k]))
                            for k in tpl["motion"][i]) for i in range(len(r))))
        eyes = np.array([e[0, 0] for e in back["c_eyes_lst"]])
        print(f"  {cid}: {len(r)} frames, motion+lip identical: {same}, "
              f"eye target max |diff| {np.abs(eyes - r).max():.2e}")
        if not same:
            raise SystemExit("template copy altered motion or lip entries")


def _plot(curves, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .pilot_gate4 import STYLE
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=150)
    for iid, g in curves.groupby("identity_id"):
        c, m = STYLE[iid]
        ax.plot(g.commanded, g.ear_smoothed, color=c, lw=2, label=iid)
        ax.plot(g.commanded.iloc[::40], g.ear_smoothed.iloc[::40], ls="none", marker=m,
                color=c, ms=6, mec="white")
    ax.invert_xaxis()
    ax.set_xlabel("Commanded eye ratio (ramp: source ratio → 0)")
    ax.set_ylabel("Measured EAR, Phase 1 (15-frame running median)")
    ax.set_title("Stage A: per-identity eye transfer function", fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["select", "template", "source-ratios", "ramps",
                                     "generate", "analyse", "targets", "write-templates"])
    a = ap.parse_args()
    CAL.mkdir(parents=True, exist_ok=True)
    {"select": cmd_select, "template": cmd_template, "source-ratios": cmd_source_ratios,
     "ramps": cmd_ramps, "generate": cmd_generate, "analyse": cmd_analyse,
     "targets": cmd_targets, "write-templates": cmd_write_templates}[a.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
