#!/usr/bin/env bash
# Counting + tracking runs on all 40 UA-DETRAC test sequences (configs/detrac_test), one variant per argument.
#   [SPLIT=val] scripts/jetson/run_detrac_test.sh name:engine:tracker:classes[:agnostic[:min_disp_px]] ...
#   e.g. coco_s_fp16:yolo11s_fp16:bytetrack.yaml:car,bus,truck
#        ft_s_fp16:yolo11s_detrac_fp16:bytetrack.yaml:car,bus,van,others
# Outputs runs/detrac_test/<name>/<seq>/{events.jsonl,tracks.csv,summary.json}; existing runs are skipped.
# Evaluate on the PC: scripts/eval/eval_counting.py and scripts/eval/eval_mot.py (TrackEval).
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=trafficeye:jetson
SPLIT=${SPLIT:-test}   # test = configs/detrac_test (40 seqs); val = configs/detrac_val (6 held-out train seqs)
for v in "$@"; do
  IFS=: read -r name engine tracker classes agn mdisp <<< "$v"
  extra=""; [ "${agn:-}" = "agnostic" ] && extra="--agnostic-nms"
  [ -n "${mdisp:-}" ] && extra="$extra --min-displacement-px $mdisp"
  for cfg in configs/detrac_$SPLIT/*.yaml; do
    seq=$(basename "$cfg" .yaml)
    out="runs/detrac_$SPLIT/$name/$seq"
    [ -f "$out/summary.json" ] && continue
    sudo -n docker run --rm --no-healthcheck --runtime nvidia --ipc host --memory 5g -v "$PWD":/app -w /app \
      --entrypoint trafficeye "$IMG" --log-level WARNING run --config "$cfg" --weights "models/$engine.engine" \
      --tracker "$tracker" --classes "$classes" $extra --output-dir "$out" --headless --no-video > /dev/null       && echo "$(date +%T) $name $seq done" || echo "$(date +%T) $name $seq FAILED"
  done
done
