#!/bin/bash
# Experiment: does "a worker cut by the top edge of the frame gets no 'missing' verdict" remove
# false alarms without losing true ones? Same model and settings, with and without the rule.
set -e
M=models/site11hhrj2v.onnx
for V in results/pexels_site.mp4 site_demo2.mp4; do
  N=$(basename "$V" .mp4)
  for C in base 0.03 0.06; do
    EXTRA=""; [ "$C" != base ] && EXTRA="--top-cut $C"
    PYTHONPATH=src python -m epa.pipeline --source "$V" --model $M --imgsz 960 \
      --zones configs/ppe_zones.json --safety --hazards $EXTRA --out results/tc_${N}_${C} > /dev/null
    echo "done: $N $C"
  done
done
for V in pexels_site site_demo2; do
  for C in 0.03 0.06; do
    echo; echo "===== $V: base vs top-cut $C"
    python scripts/compare_runs.py results/tc_${V}_base results/tc_${V}_${C}
  done
done
