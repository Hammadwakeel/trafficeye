#!/usr/bin/env bash
# Counting + tracking runs on all 40 UA-DETRAC test sequences (configs/detrac_test), one variant per argument.
#   scripts/jetson/run_detrac_test.sh name:engine:tracker:classes ...
#   e.g. coco_s_fp16:yolo11s_fp16:bytetrack.yaml:car,bus,truck
#        ft_s_fp16:yolo11s_detrac_fp16:bytetrack.yaml:car,bus,van,others
# Outputs runs/detrac_test/<name>/<seq>/{events.jsonl,tracks.csv,summary.json}; existing runs are skipped.
# Evaluate on the PC: scripts/eval/eval_counting.py and scripts/eval/eval_mot.py (TrackEval).
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=trafficeye:jetson
for v in "$@"; do
  IFS=: read -r name engine tracker classes <<< "$v"
  for cfg in configs/detrac_test/*.yaml; do
    seq=$(basename "$cfg" .yaml)
    out="runs/detrac_test/$name/$seq"
    [ -f "$out/summary.json" ] && continue
    sudo -n docker run --rm --no-healthcheck --runtime nvidia --ipc host --memory 5g -v "$PWD":/app -w /app \
      --entrypoint trafficeye "$IMG" --log-level WARNING run --config "$cfg" --weights "models/$engine.engine" \
      --tracker "$tracker" --classes "$classes" --output-dir "$out" --headless --no-video > /dev/null       && echo "$(date +%T) $name $seq done" || echo "$(date +%T) $name $seq FAILED"
  done
done
