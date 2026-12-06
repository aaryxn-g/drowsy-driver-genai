"""Experiment 0c, verification (row e48988f item 5): the full guarded re-extraction
(data/frames_pts_verify/) against the final table's parquets (data/frames_pts/), bit for bit.
Every video identical = the final table is clean by construction, not by inference.

    python -m src.vfr_verify        -> results/exp0c_verify.csv (per-video identity flags only)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .vfr_rerun import _lm_identical

HERE = Path(__file__).resolve().parent.parent
DATA, RES = HERE / "data", HERE / "results"


def main() -> int:
    ids = [s for s in (DATA / "all_ids.txt").read_text().split() if s]
    log = DATA / "frames_pts_verify" / "_reextract_log.jsonl"
    meta = {d["video_id"]: d for d in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    rows = []
    for v in ids:
        f = DATA / "frames_pts_verify" / f"{v}.parquet"
        if not f.exists():
            rows.append({"video_id": v, "verified": False, "status": "missing (failed or not written)"})
            continue
        a, b = pd.read_parquet(f), pd.read_parquet(DATA / "frames_pts" / f"{v}.parquet")
        same_ts = len(a) == len(b) and (a.ts_ms.to_numpy() == b.ts_ms.to_numpy()).all()
        ident = _lm_identical(a, b) and same_ts
        rows.append({"video_id": v, "verified": ident, "status": "identical" if ident else "DIFFERS",
                     "n_black_frames": meta.get(v, {}).get("n_black_frames"),
                     "pids_at_start": meta.get(v, {}).get("pids_at_start")})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "exp0c_verify.csv", index=False)
    print(T.status.value_counts().to_string())
    print(T[T.status != "identical"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
