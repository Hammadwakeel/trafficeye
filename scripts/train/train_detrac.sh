#!/usr/bin/env bash
# Fine-tune YOLO11s (COCO-pretrained) on the UA-DETRAC train split built by prepare_detrac_yolo.py.
# Memory-safe for an 8 GB Jetson that also runs other services: batch 4, 2 loader workers, container capped.
#   scripts/train/train_detrac.sh [epochs]
set -euo pipefail
cd "$(dirname "$0")/../.."
EPOCHS=${1:-15}
sudo -n docker run --rm --runtime nvidia --ipc host --memory 5g --memory-swap 6g --name trafficeye-train \
  -v "$PWD":/app -w /app --entrypoint yolo trafficeye:jetson train \
  model=models/yolo11s.pt data=data/detrac_yolo/train.yaml imgsz=640 batch=4 workers=2 epochs="$EPOCHS" \
  optimizer=SGD lr0=0.01 cos_lr=True close_mosaic=3 patience=6 amp=True seed=0 plots=False \
  project=runs/train name=detrac_yolo11s exist_ok=True
sudo -n chown -R "$(id -u):$(id -g)" runs/train
mkdir -p results/raw/train
cp runs/train/detrac_yolo11s/results.csv runs/train/detrac_yolo11s/args.yaml results/raw/train/
cp runs/train/detrac_yolo11s/weights/best.pt models/yolo11s_detrac.pt
