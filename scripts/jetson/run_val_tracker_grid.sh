#!/usr/bin/env bash
# Tracker tuning for the fine-tuned YOLO11s FP16 engine on the 6 validation sequences (class-agnostic NMS):
# BoT-SORT one-factor variations (lost-track buffer, IoU match threshold, low-confidence second association).
set -euo pipefail
cd "$(dirname "$0")/../.."
T=configs/trackers
C=car,bus,van,others
SPLIT=val scripts/jetson/run_detrac_test.sh \
  ft_botsort_b60_agn:yolo11s_detrac_fp16:$T/botsort_b60.yaml:$C:agnostic \
  ft_botsort_b90_agn:yolo11s_detrac_fp16:$T/botsort_b90.yaml:$C:agnostic \
  ft_botsort_m09_agn:yolo11s_detrac_fp16:$T/botsort_m09.yaml:$C:agnostic \
  ft_botsort_low05_agn:yolo11s_detrac_fp16:$T/botsort_low05.yaml:$C:agnostic \
  ft_botsort_tuned_agn:yolo11s_detrac_fp16:$T/botsort_tuned.yaml:$C:agnostic
echo "$(date +%T) done: val tracker grid"
