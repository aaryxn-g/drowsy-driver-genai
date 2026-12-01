"""Driver head-pose screen for the Phase 3 QC re-pilot (tracker row 2026-12-01, commit 58fd932).

Driver-side features only, from the Phase 1 per-frame parquet over the driver's own 60 s cut,
detected frames only. References are the median over the cut's first 30 detected frames,
because LivePortrait runs with --flag-relative-motion (it transfers motion relative to frame 0).
Positive pitch = head down (forehead toward camera), established from the solvePnP projection
geometry before any driver was inspected.

Fit on the 25 drivers used so far: positives drv_15_0_t120 and drv_04_5_t270 (broke every
identity), negatives the other 23. A feature separates a positive if the positive lies beyond
every negative (above the negative max; for detection_rate_cut, below the negative min). The
screen is an OR over the SMALLEST feature set separating both positives, ties broken by larger
margin relative to the negatives' range. Each threshold = midpoint between that positive and
the nearest negative. No rule with <= 2 features -> STOP.

Fitted on 2 positives and 23 negatives: a coarse screen, not a validated classifier.

Runs in the `drowsy` env:  python -m gen.head_screen fit
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PILOT = HERE / "pilot"
RES = PILOT / "results"
RULE = PILOT / "head_screen_rule.json"
P1 = HERE.parent / "phase1_baseline"

YAW_OFF_DEG, PITCH_DOWN_DEG, REF_FRAMES = 20.0, 15.0, 30
POSITIVES = ("drv_15_0_t120", "drv_04_5_t270")
# direction: +1 = large values are bad, -1 = small values are bad
FEATURES = {"pitch_std": +1, "pitch_range": +1, "yaw_off_frac": +1,
            "pitch_down_frac": +1, "nose_y_drift": +1, "detection_rate_cut": -1}
FIT_SETS = (PILOT / "driving" / "driving_clips.csv", PILOT / "confirm" / "driving_clips.csv",
            PILOT / "qc" / "driving_clips.csv")


def cut_features(seg: pd.DataFrame) -> dict[str, float]:
    """seg = the per-frame parquet rows of the cut (all frames, detected or not)."""
    det = seg["detected"].astype(bool).to_numpy() if "detected" in seg else np.isfinite(seg.pitch)
    d = seg[det & np.isfinite(seg.pitch.to_numpy()) & np.isfinite(seg.yaw.to_numpy())]
    if len(d) < REF_FRAMES:
        return {k: float("nan") for k in FEATURES} | {"detection_rate_cut": float(det.mean())}
    pitch, yaw, ny = (d[c].to_numpy(float) for c in ("pitch", "yaw", "nose_y_norm"))
    p_ref, y_ref = np.median(pitch[:REF_FRAMES]), np.median(yaw[:REF_FRAMES])
    return {"pitch_std": float(np.std(pitch)),
            "pitch_range": float(np.percentile(pitch, 95) - np.percentile(pitch, 5)),
            "yaw_off_frac": float((np.abs(yaw - y_ref) > YAW_OFF_DEG).mean()),
            "pitch_down_frac": float((pitch - p_ref > PITCH_DOWN_DEG).mean()),
            "nose_y_drift": float(np.percentile(ny, 95) - np.percentile(ny, 5)),
            "detection_rate_cut": float(det.mean())}


def driver_features(video_id: str, start: int, n: int) -> dict[str, float]:
    sys.path.insert(0, str(P1))
    from src import aggregate
    df = aggregate.load_frames(P1 / "data" / "frames", video_id)
    return cut_features(df.iloc[start:start + n])


def screened(feats: dict[str, float], rule: dict) -> list[str]:
    """Names of the rule's features that reject this driver (empty = admitted)."""
    out = []
    for f, r in rule["thresholds"].items():
        v = feats[f]
        if not np.isfinite(v) or (v > r["threshold"] if r["direction"] > 0 else v < r["threshold"]):
            out.append(f)
    return out


def fit() -> int:
    rows = []
    for path in FIT_SETS:
        for _, d in pd.read_csv(path, dtype={"subject_id": str, "video_id": str}).iterrows():
            rows.append({"driving_clip_id": d.driving_clip_id, "source": path.parent.name,
                         "class": d["class"], "perclos80_cut": d.perclos80_cut,
                         **driver_features(d.video_id, int(d.start_frame), int(d.n_frames))})
    X = pd.DataFrame(rows)
    if len(X) != 25 or not set(POSITIVES) <= set(X.driving_clip_id):
        raise SystemExit(f"expected 25 drivers incl. both positives, got {len(X)}")
    X["positive"] = X.driving_clip_id.isin(POSITIVES)
    neg, pos = X[~X.positive], X[X.positive].set_index("driving_clip_id")

    # per feature, per positive: separation and margin
    sep = {}
    for f, s in FEATURES.items():
        nv = neg[f].to_numpy(float)
        edge = np.nanmax(nv) if s > 0 else np.nanmin(nv)
        spread = float(np.nanmax(nv) - np.nanmin(nv)) or 1e-9
        for p in POSITIVES:
            v = float(pos.loc[p, f])
            ok = bool(np.isfinite(v) and (v > edge if s > 0 else v < edge))
            sep[(f, p)] = {"separates": ok, "value": v, "nearest_negative": float(edge),
                           "threshold": (v + edge) / 2, "margin": abs(v - edge) / 2,
                           "rel_margin": abs(v - edge) / 2 / spread}

    best = None
    for k in (1, 2):
        for combo in itertools.combinations(FEATURES, k):
            # each positive must be separated by at least one feature in the combo;
            # every feature in the combo must separate at least one positive
            cover = {p: [f for f in combo if sep[(f, p)]["separates"]] for p in POSITIVES}
            if not all(cover.values()) or not all(any(sep[(f, p)]["separates"] for p in POSITIVES) for f in combo):
                continue
            # threshold per feature: midpoint to nearest negative from the LEAST extreme positive it separates
            th = {}
            for f in combo:
                cands = [sep[(f, p)] for p in POSITIVES if sep[(f, p)]["separates"]]
                c = min(cands, key=lambda r: r["margin"])
                th[f] = {"threshold": c["threshold"], "direction": FEATURES[f],
                         "nearest_negative": c["nearest_negative"], "positive_value": c["value"],
                         "margin_abs": c["margin"], "margin_rel_to_negative_range": c["rel_margin"],
                         "catches": [p for p in POSITIVES if sep[(f, p)]["separates"]]}
            score = min(t["margin_rel_to_negative_range"] for t in th.values())
            if best is None or score > best[1]:
                best = (th, score)
        if best:
            break

    X.to_csv(RES / "head_screen_fit.csv", index=False)
    pd.set_option("display.width", 220)
    print(X.sort_values("positive").round(3).to_string(index=False))
    print("\nper feature x positive:")
    for (f, p), r in sep.items():
        print(f"  {f:20s} {p:15s} sep={r['separates']!s:5s} value={r['value']:.3f} "
              f"nearest_neg={r['nearest_negative']:.3f} rel_margin={r['rel_margin']:.3f}")
    if best is None:
        rec = {"fitted": False, "reason": "no rule with <= 2 features separates both positives"}
        RULE.write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec, indent=2))
        return 1
    rec = {"fitted": True, "pre_registration": "58fd932", "n_positive": 2, "n_negative": 23,
           "positives": list(POSITIVES), "rule": "reject if ANY threshold is crossed (or feature NaN)",
           "yaw_off_deg": YAW_OFF_DEG, "pitch_down_deg": PITCH_DOWN_DEG, "ref_frames": REF_FRAMES,
           "thresholds": best[0],
           "caveat": "fitted on 2 positives and 23 negatives: a coarse screen, not a validated classifier"}
    RULE.write_text(json.dumps(rec, indent=2))
    for _, d in X.iterrows():
        assert bool(screened(d.to_dict(), rec)) == d.positive, d.driving_clip_id
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(fit() if sys.argv[1:] == ["fit"] else 2)
