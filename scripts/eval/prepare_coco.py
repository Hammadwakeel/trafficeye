#!/usr/bin/env python3
"""COCO val2017 traffic subset for INT8 calibration and the FP16-vs-INT8 mAP comparison.

Subset: val2017 images containing at least one non-crowd instance of person, bicycle, car,
motorcycle, bus or truck. A fixed random split (seed 0) puts 300 of them in calib.txt (INT8
calibration only) and the rest in eval.txt (mAP only), so calibration and evaluation never overlap.
Labels are written in YOLO format for all 80 classes (so the 80-class model is scored as is); the
report averages AP over the six traffic classes.

Input: data/coco/val2017.zip and annotations_trainval2017.zip (images.cocodataset.org).
"""
from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path

TRAFFIC = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}  # COCO category ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/coco")
    ap.add_argument("--n-calib", type=int, default=300)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if not (root / "images" / "val2017").exists():
        with zipfile.ZipFile(root / "val2017.zip") as z:
            z.extractall(root / "images")
    ann_path = root / "annotations" / "instances_val2017.json"
    if not ann_path.exists():
        with zipfile.ZipFile(root / "annotations_trainval2017.zip") as z:
            z.extract("annotations/instances_val2017.json", root)
    ann = json.loads(ann_path.read_text())
    cats = sorted(c["id"] for c in ann["categories"])
    cat_index = {cid: i for i, cid in enumerate(cats)}
    names = {cat_index[c["id"]]: c["name"] for c in ann["categories"]}
    imgs = {im["id"]: im for im in ann["images"]}
    per_img: dict[int, list[dict]] = {}
    for an in ann["annotations"]:
        per_img.setdefault(an["image_id"], []).append(an)
    lab_dir = root / "labels" / "val2017"
    lab_dir.mkdir(parents=True, exist_ok=True)
    subset = []
    for iid, anns in per_img.items():
        im = imgs[iid]
        w, h = im["width"], im["height"]
        lines = []
        for an in anns:
            if an.get("iscrowd", 0):
                continue
            x, y, bw, bh = an["bbox"]
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f"{cat_index[an['category_id']]} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                         f"{bw / w:.6f} {bh / h:.6f}")
        (lab_dir / im["file_name"].replace(".jpg", ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        if any(an["category_id"] in TRAFFIC and not an.get("iscrowd", 0) for an in anns):
            subset.append(im["file_name"])
    subset.sort()
    random.Random(0).shuffle(subset)
    calib, evals = sorted(subset[:a.n_calib]), sorted(subset[a.n_calib:])
    (root / "calib.txt").write_text("".join(f"./images/val2017/{f}\n" for f in calib))
    (root / "eval.txt").write_text("".join(f"./images/val2017/{f}\n" for f in evals))
    yaml_lines = [f"path: {root}", "train: eval.txt", "val: eval.txt", "names:"]
    yaml_lines += [f"  {i}: {names[i]}" for i in sorted(names)]
    (root / "eval.yaml").write_text("\n".join(yaml_lines) + "\n")
    traffic_idx = {cat_index[c]: n for c, n in TRAFFIC.items()}
    (root / "subset.json").write_text(json.dumps({"traffic_class_index": traffic_idx, "n_subset": len(subset),
                                                  "n_calib": len(calib), "n_eval": len(evals), "seed": 0}, indent=2))
    print(f"subset {len(subset)} images: calib {len(calib)}, eval {len(evals)}; traffic classes {traffic_idx}")


if __name__ == "__main__":
    main()
