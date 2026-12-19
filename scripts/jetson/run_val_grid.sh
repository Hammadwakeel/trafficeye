#!/usr/bin/env bash
# Tracker / NMS settings grid on the 6 held-out validation sequences (configs/detrac_val), for the COCO and
# the fine-tuned YOLO11s FP16 engines. The setting with the best validation count accuracy is then run once
# on the 40 test sequences (selection never looks at test results).
set -euo pipefail
cd "$(dirname "$0")/../.."
T=configs/trackers
grid=()
for m in "coco:yolo11s_fp16:car,bus,truck" "ft:yolo11s_detrac_fp16:car,bus,van,others"; do
  IFS=: read -r tag engine classes <<< "$m"
  grid+=("${tag}_bt:$engine:bytetrack.yaml:$classes"
         "${tag}_bt_agn:$engine:bytetrack.yaml:$classes:agnostic"
         "${tag}_b90_agn:$engine:$T/bytetrack_b90.yaml:$classes:agnostic"
         "${tag}_strict_agn:$engine:$T/bytetrack_strict.yaml:$classes:agnostic"
         "${tag}_botsort_agn:$engine:botsort.yaml:$classes:agnostic")
done
SPLIT=val scripts/jetson/run_detrac_test.sh "${grid[@]}"
echo "$(date +%T) done: val grid"
