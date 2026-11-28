"""Final attempt, Stage C (pre-registered, tracker row 2026-11-28): syn01 x the 8 test drivers,
eye retargeting on, driven by the Stage B calibrated templates.

PASS requires both, exactly as for the retargeting test:
  C1  production-baseline PERCLOS80 Spearman >= 0.8 against perclos80_cut, the synthetic
      baseline being p2/p90 pooled over these 8 clips;
  C2  |Spearman(D3 compression factor, driver PERCLOS)| < 0.5.
The two drowsiest drivers are reported individually. Every clip is paired with syn01's Gate 4
pilot clip and its retargeting-only clip on the same driver. Reuses the Gate 4 functions
unchanged (unchanged Phase 1 extract/aggregate, same diagnostics).

Runs in the `drowsy` env:  python -m gen.stage_c
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import pilot_gate4 as g4
from . import pilot_manifest as pm
from .pilot_gate4 import PILOT, RES
from .retarget_test import C1_MIN, C2_MAX, DROWSIEST

CALD = PILOT / "calibrated"
PAIRED = ["perclos80_P", "perclos80_A", "d1_mean_open_synthetic", "d2_range_synthetic",
          "d3_compression", "ear_frame_corr", "closure_depth_ratio", "blink_rate_per_min",
          "detection_rate"]


def build_manifest() -> Path:
    rows = []
    for jp in sorted(CALD.glob("*.json")):
        prov = json.loads(jp.read_text())
        path = jp.with_suffix(".mp4")
        probe = pm.p1manifest.probe_columns(path)
        probe["size_bytes"] = path.stat().st_size
        rows.append(pm.synthetic_row(prov, f"calibrated/{path.name}", probe))
    m = pd.DataFrame(rows, columns=pm.PHASE1_COLUMNS + pm.PROVENANCE_COLUMNS)
    pm.check_manifest(m)
    if len(m) != 8 or set(m.identity_id) != {"syn01"}:
        raise RuntimeError(f"expected 8 syn01 clips, got {len(m)} {set(m.identity_id)}")
    out = PILOT / "stage_c_manifest.csv"
    m.to_csv(out, index=False)
    return out


def scatter(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    cols = ["perclos80_cut", "perclos80_P", "pilot_perclos80_P", "ret_perclos80_P"]
    lim = float(np.nanmax(df[cols].to_numpy())) * 1.08
    ax.plot([0, lim], [0, lim], color="#9c9c9c", lw=1, ls="--", zorder=1, label="y = x")
    for r in df.itertuples():
        ys = [r.pilot_perclos80_P, r.ret_perclos80_P, r.perclos80_P]
        ax.plot([r.perclos80_cut] * 2, [min(ys), max(ys)], color="#c8c8c8", lw=1, zorder=2)
    for col, c, m, lab in [("pilot_perclos80_P", "#257de0", "o", "Gate 4 pilot"),
                           ("ret_perclos80_P", "#9c9c9c", "^", "eye retargeting only"),
                           ("perclos80_P", "#f47230", "s", "calibrated targets (Stage C)")]:
        ax.scatter(df.perclos80_cut, df[col], s=46, color=c, marker=m, edgecolor="white",
                   linewidth=1.2, zorder=3, label=f"syn01, {lab}")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Driving clip PERCLOS80 (ground truth, subject alert baseline)")
    ax.set_ylabel("Synthetic PERCLOS80 (production per-identity baseline)")
    ax.set_title("Stage C: same identity, same 8 drivers, three generators", fontsize=10,
                 loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main() -> int:
    man = build_manifest()
    g4.run_p1(["src.extract", "--manifest", str(man), "--root", str(PILOT),
               "--out", str(g4.FRAMES)], RES / "stage_c_extract.log")
    P = g4.aggregate(g4.pooled_identity(man, RES / "stage_c_manifest_pooled.csv"),
                     "stage_c_P_production")
    A = g4.aggregate(g4.own_clip(man, RES / "stage_c_manifest_ownclip.csv"),
                     "stage_c_A_ownclip")

    sm = pd.read_csv(man, dtype=str)
    drv = pd.read_csv(PILOT / "driving" / "driving_clips.csv", dtype={"subject_id": str})
    df = (sm[["video_id", "identity_id", "driving_clip_id", "relpath"]]
          .merge(P[["video_id", *g4.METRICS, "baseline_source"]], on="video_id", how="left")
          .merge(A[["video_id", "perclos80_mean"]].rename(columns={"perclos80_mean": "perclos80_A"}),
                 on="video_id", how="left")
          .merge(drv[["driving_clip_id", "perclos80_cut", "blink_rate_cut",
                      "mean_reopening_speed_cut", "n_frames"]], on="driving_clip_id"))
    df = df.rename(columns={"perclos80_mean": "perclos80_P"})
    extra = pd.DataFrame([{"video_id": r.video_id,
                           **g4.frame_checks(PILOT / r.relpath, r.n_frames),
                           **g4.ear_compare(r.video_id, r.driving_clip_id)}
                          for r in df.itertuples()])
    df = df.merge(extra, on="video_id").merge(g4.diagnostics(df, man), on="video_id")

    pilot = pd.read_csv(RES / "gate4_clips.csv")
    pilot = pilot[pilot.identity_id == "syn01"].set_index("driving_clip_id")
    pilot = pilot.rename(columns={"perclos80_mean": "perclos80_A"})
    ret = pd.read_csv(RES / "retarget_clips.csv").set_index("driving_clip_id")
    for c in PAIRED:
        df[f"pilot_{c}"] = df.driving_clip_id.map(pilot[c])
        df[f"ret_{c}"] = df.driving_clip_id.map(ret[c])
    df.to_csv(RES / "stage_c_clips.csv", index=False)

    def sp(x, y):
        d = df[[x, y]].dropna()
        return (spearmanr(d[x], d[y])[0] if len(d) >= 3 else np.nan), len(d)

    rows = []
    for label, x, y in [
        ("C1 production PERCLOS80 vs ground truth", "perclos80_cut", "perclos80_P"),
        ("C2 D3 compression vs driver PERCLOS", "perclos80_cut", "d3_compression"),
        ("own-clip PERCLOS80 vs ground truth (not a criterion)", "perclos80_cut", "perclos80_A"),
        ("D1 mean openness vs driving", "d1_mean_open_driving", "d1_mean_open_synthetic"),
        ("D2 openness range vs driving", "d2_range_driving", "d2_range_synthetic"),
        ("blink rate vs driving", "blink_rate_cut", "blink_rate_per_min"),
    ]:
        rho, n = sp(x, y)
        prho, _ = sp(x, f"pilot_{y}") if f"pilot_{y}" in df else (np.nan, 0)
        rrho, _ = sp(x, f"ret_{y}") if f"ret_{y}" in df else (np.nan, 0)
        rows.append({"measure": label, "stage_c_spearman": rho, "n": n,
                     "pilot_syn01_spearman": prho, "retarget_syn01_spearman": rrho})
    summary = pd.DataFrame(rows)
    c1, c2 = summary.loc[0, "stage_c_spearman"], summary.loc[1, "stage_c_spearman"]
    verdict = {"C1": c1, "C1_pass": bool(c1 >= C1_MIN), "C2": c2,
               "C2_pass": bool(abs(c2) < C2_MAX)}
    verdict["PASS"] = verdict["C1_pass"] and verdict["C2_pass"]
    summary.to_csv(RES / "stage_c_summary.csv", index=False)
    (RES / "stage_c_verdict.json").write_text(json.dumps(verdict, indent=2, default=float))

    per_clip = df[["driving_clip_id", "perclos80_cut", "pilot_perclos80_P", "ret_perclos80_P",
                   "perclos80_P", "d1_mean_open_driving", "d1_mean_open_synthetic",
                   "pilot_d3_compression", "ret_d3_compression", "d3_compression",
                   "ear_frame_corr", "blink_rate_cut", "blink_rate_per_min",
                   "detection_rate", "frozen_fraction"]].sort_values("perclos80_cut")
    g4.contact_sheet(df.sort_values("perclos80_cut"), RES / "stage_c_contact_sheet.jpg")
    scatter(df, RES / "stage_c_scatter.png")

    pd.set_option("display.width", 240)
    print(summary.round(3).to_string(index=False))
    print(json.dumps(verdict, indent=2, default=float))
    print(per_clip.round(3).to_string(index=False))
    print("two drowsiest:")
    print(per_clip[per_clip.driving_clip_id.isin(DROWSIEST)].round(3).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
