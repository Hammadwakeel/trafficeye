#!/usr/bin/env bash
# Full on-device evaluation (run on the Jetson host from the repo root; uses sudo for docker/tegrastats).
#   scripts/jetson/run_eval.sh [steps...]   steps: coco engines map counting bench demo   (default: all)
# Raw outputs go to results/raw/, the generated tables to results/summary.md (scripts/make_summary.py).
set -euo pipefail
cd "$(dirname "$0")/../.."
STEPS="${*:-coco engines map counting bench demo}"
IMG=trafficeye:jetson
ENGINES="yolo11n_fp16 yolo11n_int8 yolo11s_fp16 yolo11s_int8"
dr() {  # docker run with the repo mounted; first arg = entrypoint
  local ep=$1; shift
  sudo -n docker run --rm --no-healthcheck --runtime nvidia --ipc host -v "$PWD":/app -w /app --entrypoint "$ep" "$IMG" "$@"
}
power_start() {  # $1 = log file; tegrastats runs on the host (500 ms period), detached from this shell
  sudo -n tegrastats --interval 500 --logfile "$1" > /dev/null 2>&1 &
  sleep 1
}
power_stop() {  # kill tegrastats itself (killing the sudo wrapper does not forward the signal)
  sudo -n pkill -f "tegrastats --interval 500 --logfile $1" 2>/dev/null || true
  sleep 1
  sudo -n chown "$(id -u):$(id -g)" "$1" 2>/dev/null || true
}
mkdir -p results/raw/{engines,map,counting,bench,power,demo} runs
{ nvpmodel -q 2>/dev/null; cat /etc/nv_tegra_release; uname -r; } > results/raw/hardware.txt || true
sudo -n docker image inspect "$IMG" --format '{{.Id}}' >> results/raw/hardware.txt

for step in $STEPS; do
case $step in
coco)
  dr python3 scripts/eval/prepare_coco.py --root data/coco ;;
engines)
  dr python3 scripts/jetson/export_engines.py --models yolo11n yolo11s --precisions fp16 int8 \
     --calib-list data/coco/calib.txt ;;
map)
  dr python3 scripts/eval/eval_map.py --models models/yolo11n.pt models/yolo11n_fp16.engine \
     models/yolo11n_int8.engine models/yolo11s.pt models/yolo11s_fp16.engine models/yolo11s_int8.engine ;;
counting)
  for e in $ENGINES; do
    for cfg in configs/detrac/*.yaml; do
      seq=$(basename "$cfg" .yaml)
      dr trafficeye --log-level WARNING run --config "$cfg" --weights "models/$e.engine" \
         --output-dir "runs/detrac/$e/$seq" --headless > /dev/null
    done
    dr python3 scripts/eval/eval_counting.py --runs "runs/detrac/$e" --engine "$e"
  done ;;
bench)
  # idle baseline (nothing of ours running)
  if [ ! -s results/raw/power/idle.log ] || [ "$(wc -l < results/raw/power/idle.log)" -gt 200 ]; then
    rm -f results/raw/power/idle.log
    power_start results/raw/power/idle.log; sleep 30; power_stop results/raw/power/idle.log
  fi
  for e in $ENGINES; do
    for mode in headless full; do
      tag="${e}_${mode}"
      [ -f "results/raw/bench/$tag/summary.json" ] && continue
      flags="--headless"; [ "$mode" = full ] && flags=""
      power_start "results/raw/power/$tag.log"
      dr trafficeye --log-level WARNING run --config configs/highway_uk.yaml --weights "models/$e.engine" \
         --output-dir "runs/bench/$tag" $flags > /dev/null
      power_stop "results/raw/power/$tag.log"
      mkdir -p "results/raw/bench/$tag"
      cp "runs/bench/$tag/summary.json" "runs/bench/$tag/timings.csv" "results/raw/bench/$tag/"
    done
    # two concurrent streams (two pipeline processes sharing the GPU), headless
    tag="${e}_2streams"
    [ -f "results/raw/bench/$tag/s2/summary.json" ] && continue
    power_start "results/raw/power/$tag.log"
    pids=""
    for k in 1 2; do
      dr trafficeye --log-level WARNING run --config configs/highway_uk.yaml --weights "models/$e.engine"          --output-dir "runs/bench/$tag/s$k" --headless > /dev/null &
      pids="$pids $!"
    done
    wait $pids   # only the two streams (a bare `wait` would also wait for tegrastats)
    power_stop "results/raw/power/$tag.log"
    for k in 1 2; do
      mkdir -p "results/raw/bench/$tag/s$k"
      cp "runs/bench/$tag/s$k/summary.json" "runs/bench/$tag/s$k/timings.csv" "results/raw/bench/$tag/s$k/"
    done
  done ;;
demo)
  for cfg in highway_uk junction_london; do
    power_start "results/raw/power/demo_$cfg.log"
    dr trafficeye run --config "configs/$cfg.yaml" --weights "models/${DEMO_ENGINE:-yolo11s_fp16}.engine" \
       --output-dir "runs/demo/$cfg" > "results/raw/demo/$cfg.stdout.json"
    power_stop "results/raw/power/demo_$cfg.log"
    mkdir -p "results/raw/demo/$cfg"
    cp runs/demo/$cfg/{summary.json,events.csv,events.jsonl,state.json,timings.csv,trafficeye.log} "results/raw/demo/$cfg/"
    cp -r "runs/demo/$cfg/snapshots" "results/raw/demo/$cfg/" 2>/dev/null || true
  done ;;
*) echo "unknown step $step"; exit 2 ;;
esac
done
sudo -n chown -R "$(id -u):$(id -g)" results runs models data 2>/dev/null || true
echo "done: $STEPS"
