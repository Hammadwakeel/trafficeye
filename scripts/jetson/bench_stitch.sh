#!/usr/bin/env bash
# FPS / latency cost of tracklet stitching: highway clip, headless, YOLO11s FP16 and INT8, stitching off vs on.
# (The "off" rows are the regular bench in results/raw/bench/<engine>_headless.) Run on an otherwise idle board.
set -euo pipefail
cd "$(dirname "$0")/../.."
for e in yolo11s_fp16 yolo11s_int8; do
  out=runs/bench/${e}_headless_stitch
  [ -f "results/raw/bench/${e}_headless_stitch/summary.json" ] && continue
  sudo -n docker run --rm --no-healthcheck --runtime nvidia --ipc host --memory 5g -v "$PWD":/app -w /app \
    --entrypoint trafficeye trafficeye:jetson --log-level WARNING run --config configs/highway_uk.yaml \
    --weights "models/$e.engine" --output-dir "$out" --headless --stitch > /dev/null
  mkdir -p "results/raw/bench/${e}_headless_stitch"
  cp "$out/summary.json" "$out/timings.csv" "results/raw/bench/${e}_headless_stitch/"
done
echo "$(date +%T) done: bench stitch"
