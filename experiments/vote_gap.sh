#!/bin/bash
# Experiment: clearing a worker's votes after a gap > 1 s (same track id) -- does it change any
# alert on the real videos? Same model and settings, rule off (0) vs on (1.0 s, the default).
set -e
M=models/site11hhrj2v.onnx
for V in results/pexels_site.mp4 site_demo2.mp4; do
  N=$(basename "$V" .mp4)
  for G in 0 1.0; do
    PYTHONPATH=src python -m epa.pipeline --source "$V" --model $M --imgsz 960 \
      --zones configs/ppe_zones.json --safety --hazards --vote-reset-gap $G --out results/vg_${N}_${G} > /dev/null
    echo "done: $N gap=$G"
  done
  echo; echo "===== $N: votes kept vs cleared after 1 s"
  python scripts/compare_runs.py results/vg_${N}_0 results/vg_${N}_1.0
done
