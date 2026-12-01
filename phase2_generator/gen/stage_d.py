"""Final attempt, Stage D (tracker rows 2026-11-28 and the 2026-12-01 addendum, commit 536927a).

syn01 x the 8 Stage C drivers, two-pass: the pilot clip as source video, pass 2 driven by
the Stage B calibrated template. PASS = all of:
  C1-C3  the confirmation-run criteria, scored the same way (gen.confirm.criteria);
  C4     544f319's C3: for pitch_std and mar_p95, (a) across-clip SD on the 8 two-pass clips
         >= 50% of the SD on the 8 pilot syn01 clips, and (b) median per-clip ratio
         two-pass / pilot >= 0.5.
Everything is paired per clip against Stage C (single pass) and the pilot on the same driver.

Runs in the `drowsy` env:  python -m gen.stage_d
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import pilot_gate4 as g4
from . import pilot_manifest as pm
from .confirm import criteria
from .pilot_gate4 import PILOT, RES

SD = PILOT / "stage_d"
HEAD = ("pitch_std", "mar_p95")
C4_SD_MIN, C4_RATIO_MIN = 0.5, 0.5


def build_manifest():
    rows = []
    for jp in sorted(SD.glob("*.json")):
        prov = json.loads(jp.read_text())
        path = jp.with_suffix(".mp4")
        probe = pm.p1manifest.probe_columns(path)
        probe["size_bytes"] = path.stat().st_size
        rows.append(pm.synthetic_row(prov, f"stage_d/{path.name}", probe))
    m = pd.DataFrame(rows, columns=pm.PHASE1_COLUMNS + pm.PROVENANCE_COLUMNS)
    pm.check_manifest(m)
    if len(m) != 8 or set(m.identity_id) != {"syn01"}:
        raise SystemExit(f"expected 8 syn01 clips, got {len(m)}")
    out = PILOT / "stage_d_manifest.csv"
    m.to_csv(out, index=False)
    return out, m


def sharpness(path, n=30) -> float:
    """Median Laplacian variance over the central 50% of n evenly spaced frames (face region)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vals = []
    for k in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        g = cv2.cvtColor(f[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_BGR2GRAY)
        vals.append(cv2.Laplacian(g, cv2.CV_64F).var())
    cap.release()
    return float(np.median(vals)) if vals else float("nan")


def main() -> int:
    man, m = build_manifest()
    g4.run_p1(["src.extract", "--manifest", str(man), "--root", str(PILOT),
               "--out", str(g4.FRAMES)], RES / "stage_d_extract.log")
    P = g4.aggregate(g4.pooled_identity(man, RES / "stage_d_manifest_pooled.csv"),
                     "stage_d_P_production")

    drv = pd.read_csv(PILOT / "driving" / "driving_clips.csv", dtype={"subject_id": str})
    df = (m[["video_id", "identity_id", "driving_clip_id", "relpath"]]
          .merge(P[["video_id", *g4.METRICS, *HEAD, "baseline_source"]], on="video_id")
          .merge(drv[["driving_clip_id", "class", "perclos80_cut", "blink_rate_cut",
                      "n_frames"]], on="driving_clip_id"))
    df = df.rename(columns={"perclos80_mean": "perclos80_P"})
    extra = pd.DataFrame([{"video_id": r.video_id,
                           **g4.frame_checks(PILOT / r.relpath, r.n_frames),
                           **g4.ear_compare(r.video_id, r.driving_clip_id),
                           "sharpness": sharpness(PILOT / r.relpath)}
                          for r in df.itertuples()])
    df = df.merge(extra, on="video_id").merge(g4.diagnostics(df, man), on="video_id")
    df["abs_err"] = (df.perclos80_P - df.perclos80_cut).abs()

    # references on the same drivers
    pf = pd.read_csv(RES / "features_P_synthetic_production.csv")
    pf = pf[pf.video_id.str.startswith("p2pilot-lp-syn01-")]
    pf["driving_clip_id"] = pf.video_id.str.replace("p2pilot-lp-syn01-", "", regex=False)
    pilot = pd.read_csv(RES / "gate4_clips.csv")
    pilot = pilot[pilot.identity_id == "syn01"].set_index("driving_clip_id")
    sc = pd.read_csv(RES / "stage_c_clips.csv").set_index("driving_clip_id")
    scf = pd.read_csv(RES / "features_stage_c_P_production.csv")
    scf["driving_clip_id"] = scf.video_id.str.replace("p2pilot-lpcal-syn01-", "", regex=False)
    dvf = pd.read_csv(RES / "features_C_driving_ownclip.csv").set_index("video_id")
    for c in HEAD:
        df[f"pilot_{c}"] = df.driving_clip_id.map(pf.set_index("driving_clip_id")[c])
        df[f"stage_c_{c}"] = df.driving_clip_id.map(scf.set_index("driving_clip_id")[c])
        df[f"driving_{c}"] = df.driving_clip_id.map(dvf[c])
    for c in ("perclos80_P", "d3_compression", "ear_frame_corr", "frozen_fraction",
              "blink_rate_per_min", "detection_rate"):
        df[f"stage_c_{c}"] = df.driving_clip_id.map(sc[c])
    df["stage_c_abs_err"] = (df.stage_c_perclos80_P - df.perclos80_cut).abs()
    df["pilot_frozen_fraction"] = df.driving_clip_id.map(pilot["frozen_fraction"])
    sharp_ref = {}
    for r in df.itertuples():
        sharp_ref[r.driving_clip_id] = {
            "pilot_sharpness": sharpness(PILOT / "synthetic" / f"p2pilot-lp-syn01-{r.driving_clip_id}.mp4"),
            "stage_c_sharpness": sharpness(PILOT / "calibrated" / f"p2pilot-lpcal-syn01-{r.driving_clip_id}.mp4")}
    df = df.join(pd.DataFrame(sharp_ref).T, on="driving_clip_id")
    df["sharpness_vs_pilot"] = df.sharpness / df.pilot_sharpness
    df.to_csv(RES / "stage_d_clips.csv", index=False)

    v = criteria(df)
    c4 = {}
    for c in HEAD:
        sd_ratio = float(df[c].std() / df[f"pilot_{c}"].std())
        med_ratio = float((df[c] / df[f"pilot_{c}"]).median())
        rho_drv = float(spearmanr(df[f"driving_{c}"], df[c])[0])
        rho_drv_pilot = float(spearmanr(df[f"driving_{c}"], df[f"pilot_{c}"])[0])
        c4[c] = {"sd_ratio_vs_pilot": sd_ratio, "median_clip_ratio_vs_pilot": med_ratio,
                 "spearman_vs_driving": rho_drv, "pilot_spearman_vs_driving": rho_drv_pilot,
                 "pass": bool(sd_ratio >= C4_SD_MIN and med_ratio >= C4_RATIO_MIN)}
    v["C4"] = c4
    v["C4_pass"] = all(c4[c]["pass"] for c in HEAD)
    v["PASS"] = bool(v["PASS"] and v["C4_pass"])
    v["old_C2_rank_not_applied"] = float(spearmanr(df.perclos80_cut, df.d3_compression)[0])
    sc_df = df.assign(perclos80_P=df.stage_c_perclos80_P, d3_compression=df.stage_c_d3_compression)
    v["stage_c_same_scoring_reference"] = criteria(sc_df)
    (RES / "stage_d_verdict.json").write_text(json.dumps(v, indent=2, default=float))

    # contact sheet: pilot / Stage C / Stage D per driver, drivers by ground truth
    rows = []
    for r in df.sort_values("perclos80_cut").itertuples():
        for rel, tag in ((f"synthetic/p2pilot-lp-syn01-{r.driving_clip_id}.mp4", "pilot"),
                         (f"calibrated/p2pilot-lpcal-syn01-{r.driving_clip_id}.mp4", "C"),
                         (r.relpath, "D")):
            rows.append({"relpath": rel, "video_id": f"{tag} {r.driving_clip_id}"})
    g4.contact_sheet(pd.DataFrame(rows), RES / "stage_d_contact_sheet.jpg")

    pd.set_option("display.width", 250)
    cols = ["driving_clip_id", "perclos80_cut", "stage_c_perclos80_P", "perclos80_P",
            "stage_c_abs_err", "abs_err", "stage_c_d3_compression", "d3_compression",
            "stage_c_ear_frame_corr", "ear_frame_corr"]
    print(df[cols].sort_values("perclos80_cut").round(3).to_string(index=False))
    cols = ["driving_clip_id", "driving_pitch_std", "pilot_pitch_std", "stage_c_pitch_std",
            "pitch_std", "driving_mar_p95", "pilot_mar_p95", "stage_c_mar_p95", "mar_p95",
            "pilot_frozen_fraction", "stage_c_frozen_fraction", "frozen_fraction",
            "pilot_sharpness", "stage_c_sharpness", "sharpness", "detection_rate"]
    print(df[cols].sort_values("driving_clip_id").round(3).to_string(index=False))
    print(json.dumps(v, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
