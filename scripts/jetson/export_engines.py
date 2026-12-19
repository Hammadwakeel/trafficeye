#!/usr/bin/env python3
"""Download YOLO11 weights, export static ONNX, build TensorRT FP16 and INT8 engines (run on the Jetson).

TensorRT engines are tied to the GPU and TensorRT version, so they are built on the device and never
committed. Example (inside the container):
  python3 scripts/jetson/export_engines.py --models yolo11n yolo11s --precisions fp16 int8
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo11n"])
    ap.add_argument("--precisions", nargs="+", default=["fp16"], choices=["fp16", "int8"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="models")
    ap.add_argument("--calib-list", default="data/coco/calib.txt")
    a = ap.parse_args()

    from ultralytics import YOLO

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for m in a.models:
        pt = out / f"{m}.pt"
        if not pt.exists():
            YOLO(f"{m}.pt")  # downloads the official weights into the cwd
            shutil.move(f"{m}.pt", pt)
        onnx = out / f"{m}.onnx"
        if not onnx.exists():
            f = Path(YOLO(str(pt)).export(format="onnx", imgsz=a.imgsz, simplify=True, dynamic=False, batch=1))
            if f.resolve() != onnx.resolve():
                shutil.move(str(f), onnx)
        # Ultralytics' CPU export sets CUDA_VISIBLE_DEVICES=-1 in this process; the builder needs the GPU.
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        for prec in a.precisions:
            eng = out / f"{m}_{prec}.engine"
            if eng.exists():
                print(f"exists: {eng}")
                continue
            subprocess.check_call([sys.executable, str(HERE / "build_trt.py"), "--onnx", str(onnx),
                                   "--precision", prec, "--out", str(eng), "--calib-list", a.calib_list,
                                   "--imgsz", str(a.imgsz)], env=env)


if __name__ == "__main__":
    main()
