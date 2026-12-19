#!/usr/bin/env bash
# Everything that needs the fine-tuned model, in order, one heavy job at a time (Jetson Orin Nano):
#   1. FP16 + INT8 TensorRT engines of models/yolo11s_detrac.pt (INT8 calibrated on 300 UA-DETRAC *train* frames)
#   2. class-agnostic test mAP per weather: COCO yolo11n/yolo11s vs fine-tuned (PyTorch and INT8 engine)
#   3. counting + tracking runs on all 40 test sequences (scripts/jetson/run_detrac_test.sh)
#   scripts/jetson/run_after_train.sh [steps...]   steps: engines map counting   (default: all)
set -euo pipefail
cd "$(dirname "$0")/../.."
STEPS="${*:-engines map counting}"
IMG=trafficeye:jetson
dr() { sudo -n docker run --rm --no-healthcheck --runtime nvidia --ipc host --memory 5g -v "$PWD":/app -w /app \
       --entrypoint "$1" "$IMG" "${@:2}"; }
for step in $STEPS; do
case $step in
engines)
  ls data/detrac_yolo/images/train | grep -v -E "_(night|rain|blur)\.jpg$" | awk 'NR % 25 == 1' | head -300 \
    | sed 's#^#./images/train/#' > data/detrac_yolo/calib.txt
  dr python3 scripts/jetson/export_engines.py --models yolo11s_detrac --precisions fp16 int8 \
     --calib-list data/detrac_yolo/calib.txt ;;
map)
  dr python3 scripts/eval/eval_detrac_map.py --models models/yolo11n.pt:coco models/yolo11s.pt:coco \
     models/yolo11s_detrac.pt:ft models/yolo11s_detrac_int8.engine:ft ;;
counting)
  scripts/jetson/run_detrac_test.sh \
    coco_s_fp16:yolo11s_fp16:bytetrack.yaml:car,bus,truck \
    ft_s_fp16:yolo11s_detrac_fp16:bytetrack.yaml:car,bus,van,others \
    ft_s_fp16_botsort:yolo11s_detrac_fp16:botsort.yaml:car,bus,van,others \
    ft_s_int8:yolo11s_detrac_int8:bytetrack.yaml:car,bus,van,others \
    coco_n_fp16:yolo11n_fp16:bytetrack.yaml:car,bus,truck ;;
*) echo "unknown step $step"; exit 2 ;;
esac
echo "$(date +%T) done: $step"
done
