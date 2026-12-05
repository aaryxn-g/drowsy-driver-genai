#!/usr/bin/env bash
# Pass 2 and both analyses, for both pre-registered baseline units.
# Pass 1 (src.extract) must already have produced data/nthu_frames/*.parquet.
set -euo pipefail
export OMP_NUM_THREADS=1
ROOT="../Training_Evaluation_Dataset"

for unit in scenario person; do
  if [ "$unit" = "scenario" ]; then MAN=data/nthu_manifest.csv
  else MAN=data/nthu_manifest_person.csv; fi
  DIR="data/nthu_$unit"
  mkdir -p "$DIR"
  echo "######## baseline unit: $unit ########"
  python -m src.aggregate --manifest "$MAN" --frames data/nthu_frames \
    --out "$DIR/video_features.csv" --events-out "$DIR/closure_events.csv"
  python -m src.aggregate --manifest "$MAN" --frames data/nthu_frames \
    --out "$DIR/video_features.csv" --window-s 10 30
  python -m src.nthu_analysis --manifest "$MAN" --features "$DIR/video_features.csv" \
    --windows-dir "$DIR" --frames data/nthu_frames --nthu-root "$ROOT" \
    --baseline-unit "$unit"
done
