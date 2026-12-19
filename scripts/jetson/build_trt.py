#!/usr/bin/env python3
"""Build a static-shape TensorRT engine (FP16 or INT8) from a static ONNX; the result loads in Ultralytics.

Both precisions are built by this same code from the same 1x3x640x640 ONNX so the comparison is fair:
  fp16: BuilderFlag.FP16
  int8: BuilderFlag.INT8 + FP16 fallback, IInt8EntropyCalibrator2 over every image of --calib-list
        (COCO val2017 images excluded from the mAP evaluation), preprocessed exactly like Ultralytics
        inference (letterbox to 640 with pad 114, BGR->RGB, /255).
(Ultralytics 8.3.x `export(format="engine", int8=True)` builds a dynamic-shape engine whose calibration
batch does not match a batch-1 profile, hence this builder.)

The engine file is prefixed with Ultralytics' metadata header (int32 length + JSON taken from the ONNX
metadata), so `YOLO("x.engine")` knows the class names, stride and image size.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def letterbox_batches(paths: list[Path], imgsz: int):
    import cv2
    from ultralytics.data.augment import LetterBox

    lb = LetterBox((imgsz, imgsz), auto=False, stride=32)
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        x = lb(image=im)[..., ::-1].transpose(2, 0, 1)
        yield np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--precision", choices=["fp16", "int8"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-list", default="data/coco/calib.txt", help="text file, one image path per line")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workspace-gb", type=float, default=2.0)
    ap.add_argument("--log", default="results/raw/engines/build_log.json")
    a = ap.parse_args()

    import onnx
    import tensorrt as trt
    import torch

    t0 = time.time()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(a.onnx).read_bytes()):
        raise SystemExit("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    shape = tuple(network.get_input(0).shape)
    if shape != (1, 3, a.imgsz, a.imgsz):
        raise SystemExit(f"expected a static 1x3x{a.imgsz}x{a.imgsz} ONNX, got {shape}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(a.workspace_gb * (1 << 30)))
    config.set_flag(trt.BuilderFlag.FP16)
    calib = None
    if a.precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        lst = Path(a.calib_list)
        paths = [Path(ln.strip()) if Path(ln.strip()).is_absolute() else (lst.parent / ln.strip())
                 for ln in lst.read_text().splitlines() if ln.strip()]

        class Calibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self) -> None:
                super().__init__()
                self.it = letterbox_batches(paths, a.imgsz)
                self.buf = torch.empty(shape, dtype=torch.float32, device="cuda")
                self.count = 0

            def get_batch_size(self) -> int:
                return 1

            def get_batch(self, names):  # noqa: ANN001
                try:
                    x = next(self.it)
                except StopIteration:
                    return None
                self.buf.copy_(torch.from_numpy(x))
                self.count += 1
                return [int(self.buf.data_ptr())]

            def read_calibration_cache(self):  # never reuse a stale cache
                return None

            def write_calibration_cache(self, data) -> None:  # noqa: ANN001
                Path(a.out).with_suffix(".calib.cache").write_bytes(bytes(data))

        calib = Calibrator()
        config.int8_calibrator = calib

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("engine build failed")

    meta = {p.key: p.value for p in onnx.load(a.onnx).metadata_props}
    meta["batch"] = 1
    meta["args"] = str({"batch": 1, "half": a.precision == "fp16", "int8": a.precision == "int8",
                        "imgsz": a.imgsz, "dynamic": False})
    blob = json.dumps(meta).encode()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        fh.write(len(blob).to_bytes(4, byteorder="little", signed=True))
        fh.write(blob)
        fh.write(bytes(serialized))

    rec = {"file": str(out), "onnx": a.onnx, "precision": a.precision, "static_shape": list(shape),
           "tensorrt": trt.__version__, "calibration_images": calib.count if calib else 0,
           "build_s": round(time.time() - t0, 1), "size_mb": round(out.stat().st_size / 1e6, 2)}
    print(json.dumps(rec))
    lp = Path(a.log)
    lp.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(lp.read_text()) if lp.exists() else {}
    prev[out.name] = rec
    lp.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
