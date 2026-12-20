#!/usr/bin/env bash
# Single test-split run of the configurations chosen on the validation sequences (results/raw/val/selection.json,
# after the stitcher ID-revival fix):
#   COCO YOLO11s FP16:       ByteTrack b90 + agnostic NMS, naive line rule, live stitching (gap 2.5 s, gate 1.0 h)
#   fine-tuned YOLO11s FP16: BoT-SORT match 0.9 + agnostic NMS, hysteresis rule, no stitching (FP16 and INT8)
set -euo pipefail
cd "$(dirname "$0")/../.."
T=configs/trackers
scripts/jetson/run_detrac_test.sh \
  coco_s_fp16_stitch:yolo11s_fp16:$T/bytetrack_b90.yaml:car,bus,truck:agnostic:naive:2.5,1.0,0 \
  ft_s_fp16_m09:yolo11s_detrac_fp16:$T/botsort_m09.yaml:car,bus,van,others:agnostic:hysteresis \
  ft_s_int8_m09:yolo11s_detrac_int8:$T/botsort_m09.yaml:car,bus,van,others:agnostic:hysteresis
echo "$(date +%T) done: test stitch"
