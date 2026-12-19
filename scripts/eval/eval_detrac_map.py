#!/usr/bin/env python3
"""Class-agnostic vehicle mAP on the UA-DETRAC test split, per weather (sunny/cloudy/rainy/night) and pooled.

The test set (data/detrac_yolo/test_<weather>.yaml, every 10th frame of the 40 test sequences, ignored regions
masked) has one class, "vehicle". COCO models are evaluated on their car/bus/truck outputs, the fine-tuned
model on all four of its classes; both with single_cls=True, so a detection counts if its box matches any
vehicle, whatever the class. Run inside the Jetson image:

  python3 scripts/eval/eval_detrac_map.py --models models/yolo11s.pt:coco models/yolo11s_detrac.pt:ft
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

WEATHERS = ["sunny", "cloudy", "rainy", "night", "all"]
COCO_VEHICLES = [2, 5, 7]  # car, bus, truck


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="path:kind, kind = coco | ft")
    ap.add_argument("--data-dir", default="data/detrac_yolo")
    ap.add_argument("--out", default="results/raw/map_detrac")
    a = ap.parse_args()
    from ultralytics import YOLO
    from ultralytics.utils import ops

    # DetectionValidator ignores `classes`, so restrict NMS ourselves (COCO models: vehicle classes only)
    nms_orig = ops.non_max_suppression
    keep: dict = {"classes": None}

    def nms(*args, **kw):
        kw["classes"] = keep["classes"]
        return nms_orig(*args, **kw)

    ops.non_max_suppression = nms

    Path(a.out).mkdir(parents=True, exist_ok=True)
    for spec in a.models:
        m, kind = spec.rsplit(":", 1)
        keep["classes"] = COCO_VEHICLES if kind == "coco" else None
        res: dict = {"model": m, "kind": kind, "per_weather": {}}
        for w in WEATHERS:
            t0 = time.time()
            model = YOLO(m, task="detect")
            r = model.val(data=f"{a.data_dir}/test_{w}.yaml", imgsz=640, batch=1, conf=0.001, iou=0.7, device=0,
                          single_cls=True, rect=False,
                          half=False, plots=False, verbose=False, project="/tmp/val_detrac",
                          name=f"{Path(m).stem}_{w}", exist_ok=True)
            res["per_weather"][w] = {"mAP50_95": round(float(r.box.map), 4), "mAP50": round(float(r.box.map50), 4),
                                     "P": round(float(r.box.mp), 4), "R": round(float(r.box.mr), 4),
                                     "seconds": round(time.time() - t0, 1)}
            print(json.dumps({"model": m, "weather": w, **res["per_weather"][w]}), flush=True)
        (Path(a.out) / f"map_{Path(m).stem}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
