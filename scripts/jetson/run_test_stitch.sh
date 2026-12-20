#!/usr/bin/env bash
# Single test-split run of the configurations chosen on the validation sequences (results/raw/val/selection.json),
# with live tracklet stitching. tracks.csv keeps the raw tracker IDs, so stitching on/off is also re-countable offline.
#   COCO YOLO11s FP16:       ByteTrack b90 + agnostic NMS, naive line rule, stitching gap 2.5 s / gate 1.0 h
#   fine-tuned YOLO11s FP16: BoT-SORT match 0.9 + agnostic NMS, min-displacement rule, stitching 1.5 s / 1.0 h
#   fine-tuned YOLO11s INT8: same as FP16
set -euo pipefail
cd "$(dirname "$0")/../.."
T=configs/trackers
scripts/jetson/run_detrac_test.sh \
  ft_s_fp16_stitch:yolo11s_detrac_fp16:$T/botsort_m09.yaml:car,bus,van,others:agnostic:mindisp:1.5,1.0,0 \
  coco_s_fp16_stitch:yolo11s_fp16:$T/bytetrack_b90.yaml:car,bus,truck:agnostic:naive:2.5,1.0,0 \
  ft_s_int8_stitch:yolo11s_detrac_int8:$T/botsort_m09.yaml:car,bus,van,others:agnostic:mindisp:1.5,1.0,0
echo "$(date +%T) done: test stitch"
