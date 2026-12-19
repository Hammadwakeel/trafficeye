#!/usr/bin/env bash
# Test-split runs with the settings chosen on the validation sequences (results/raw/val/selection.json):
#   COCO YOLO11s: ByteTrack with a 90-frame buffer, class-agnostic NMS, naive line rule
#   fine-tuned YOLO11s: BoT-SORT, class-agnostic NMS, hysteresis line rule (FP16 and INT8)
# plus the COCO YOLO11n FP16 default as the small-model reference.
set -euo pipefail
cd "$(dirname "$0")/../.."
scripts/jetson/run_detrac_test.sh \
  coco_s_fp16_sel:yolo11s_fp16:configs/trackers/bytetrack_b90.yaml:car,bus,truck:agnostic:naive \
  ft_s_fp16_sel:yolo11s_detrac_fp16:botsort.yaml:car,bus,van,others:agnostic:hysteresis \
  ft_s_int8_sel:yolo11s_detrac_int8:botsort.yaml:car,bus,van,others:agnostic:hysteresis \
  coco_n_fp16:yolo11n_fp16:bytetrack.yaml:car,bus,truck
echo "$(date +%T) done: test selected"
