#!/usr/bin/env python3
"""mAP of each model/engine on the COCO val2017 traffic subset (eval split, disjoint from INT8 calibration).

Ultralytics validator: conf 0.001, IoU 0.7, imgsz 640, batch 1, rect=False (every backend sees the same
640x640 letterboxed input). Reported: AP50-95 and AP50 per traffic class (person, bicycle, car,
motorcycle, bus, truck) and their mean, plus the validator's per-image speed.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/coco/eval.yaml")
    ap.add_argument("--subset", default="data/coco/subset.json")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="results/raw/map")
    a = ap.parse_args()
    from ultralytics import YOLO

    traffic = {int(k): v for k, v in json.loads(Path(a.subset).read_text())["traffic_class_index"].items()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for m in a.models:
        t0 = time.time()
        model = YOLO(m, task="detect")
        r = model.val(data=a.data, imgsz=640, batch=1, conf=0.001, iou=0.7, device=0, rect=False, half=False,
                      plots=False, verbose=False, project="/tmp/val", name=Path(m).stem, exist_ok=True)
        idx = list(int(i) for i in r.box.ap_class_index)
        per = {}
        for cid, name in sorted(traffic.items()):
            p, rc, ap50, ap5095 = r.box.class_result(idx.index(cid))
            per[name] = {"AP50_95": round(float(ap5095), 4), "AP50": round(float(ap50), 4),
                         "P": round(float(p), 4), "R": round(float(rc), 4)}
        res = {"model": m, "data": a.data,
               "traffic_mean": {"mAP50_95": round(sum(v["AP50_95"] for v in per.values()) / len(per), 4),
                                "mAP50": round(sum(v["AP50"] for v in per.values()) / len(per), 4)},
               "per_class": per,
               "all80_mAP50_95_on_subset": round(float(r.box.map), 4),
               "speed_ms_per_image": {k: round(v, 2) for k, v in r.speed.items()},
               "seconds": round(time.time() - t0, 1)}
        print(json.dumps({"model": m, **res["traffic_mean"]}))
        (Path(a.out) / f"map_{Path(m).stem}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
