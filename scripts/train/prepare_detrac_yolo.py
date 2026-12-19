#!/usr/bin/env python3
"""Build YOLO datasets from UA-DETRAC for domain adaptation (fixed split, decided before training).

Split
* train: the 60 official training sequences minus 6 held out for validation (model selection only)
* val:   MVI_20012 (sunny), MVI_39801 (night), MVI_40141 (cloudy), MVI_63525 (rainy), MVI_40752 (cloudy),
         MVI_39861 (night) - one or two per weather, never trained on
* test:  the 40 official test sequences, never used for training or selection; split by weather

Frames: every `--stride`-th annotated frame (default 10, i.e. 2.5 fps from 25 fps video) to limit
near-duplicates. DETRAC "ignored regions" (unannotated areas, e.g. parked cars far away) are filled
with grey (114) in train/val/test images so unlabelled vehicles are neither learned as background nor
counted as false positives; the counting benchmark applies the same regions as ignore zones.
Train and val labels keep DETRAC's 4 types (car, bus, van, others); test labels are class-agnostic
"vehicle" (the COCO baseline has no 'van'/'others', so detection is compared class-agnostically).

Condition augmentation (train only): for a seeded 35% of train images one extra copy is written with
exactly one of: synthetic night (gamma darkening, blue shift, sensor noise, headlight-like glare at the
bottom-centre of each box), rain (semi-transparent streaks + slight blur + contrast loss) or motion blur
(random-angle linear kernel 7-17 px). Ultralytics' own augmentation (HSV, mosaic, flips, scale) runs on top.
"""
from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

VAL = {"MVI_20012", "MVI_39801", "MVI_40141", "MVI_63525", "MVI_40752", "MVI_39861"}
TYPES = {"car": 0, "bus": 1, "van": 2, "others": 3}


def parse(xml: Path):
    root = ET.parse(xml).getroot()
    attr = dict(root.find("sequence_attribute").attrib)  # type: ignore[union-attr]
    ign = []
    for b in root.find("ignored_region") or []:
        x, y, w, h = (float(b.attrib[k]) for k in ("left", "top", "width", "height"))
        ign.append((x, y, x + w, y + h))
    frames = {}
    for fr in root.iter("frame"):
        boxes = []
        for t in fr.iter("target"):
            b = t.find("box").attrib  # type: ignore[union-attr]
            x, y, w, h = (float(b[k]) for k in ("left", "top", "width", "height"))
            vt = t.find("attribute").attrib.get("vehicle_type", "car")  # type: ignore[union-attr]
            boxes.append((x, y, x + w, y + h, TYPES.get(vt, 3)))
        frames[int(fr.attrib["num"])] = boxes
    return attr, ign, frames


def mask(img: np.ndarray, ign) -> np.ndarray:
    for x1, y1, x2, y2 in ign:
        img[int(max(0, y1)):int(y2), int(max(0, x1)):int(x2)] = 114
    return img


def night(img, boxes, rng):
    g = rng.uniform(1.8, 2.6)
    out = (255 * (img / 255.0) ** g).astype(np.float32)
    out[..., 0] *= rng.uniform(1.05, 1.25)  # blue shift (BGR)
    out[..., 2] *= rng.uniform(0.8, 0.95)
    out += rng.normal(0, rng.uniform(4, 9), out.shape)
    glare = np.zeros(img.shape[:2], np.float32)
    for x1, y1, x2, y2, _ in boxes:
        if rng.random() < 0.7:
            cx, cy, r = int((x1 + x2) / 2), int(y2 - 0.25 * (y2 - y1)), max(3, int(0.18 * (x2 - x1)))
            cv2.circle(glare, (cx, cy), r, 1.0, -1)
    glare = cv2.GaussianBlur(glare, (0, 0), 6) * rng.uniform(120, 200)
    out += glare[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def rain(img, rng):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    ang = rng.uniform(-20, 20)
    length = int(rng.uniform(12, 30))
    dx, dy = int(length * np.sin(np.radians(ang))), int(length * np.cos(np.radians(ang)))
    for _ in range(int(rng.uniform(400, 1200))):
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        cv2.line(layer, (x, y), (x + dx, y + dy), int(rng.uniform(150, 255)), 1)
    layer = cv2.blur(layer, (3, 3))
    out = img.astype(np.float32) * rng.uniform(0.75, 0.9) + rng.uniform(15, 35)  # contrast loss / haze
    out = cv2.GaussianBlur(out, (3, 3), 0)
    out = out * (1 - layer[..., None] / 255.0 * 0.6) + layer[..., None] * 0.6
    return np.clip(out, 0, 255).astype(np.uint8)


def motion_blur(img, rng):
    k = int(rng.choice([7, 9, 11, 13, 15, 17]))
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    m = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
    ker = cv2.warpAffine(ker, m, (k, k))
    ker /= max(ker.sum(), 1e-6)
    return cv2.filter2D(img, -1, ker)


def write(img, boxes, img_path: Path, agnostic: bool) -> None:
    h, w = img.shape[:2]
    cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = []
    for x1, y1, x2, y2, c in boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{0 if agnostic else c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    img_path.parent.parent.parent.joinpath("labels", img_path.parent.name).mkdir(parents=True, exist_ok=True)
    lab = img_path.parent.parent.parent / "labels" / img_path.parent.name / f"{img_path.stem}.txt"  # OS-independent
    lab.write_text("\n".join(lines) + ("\n" if lines else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-images", default="data/detrac_full/train")  # detrac_N_MVI_x/image%06d.jpg
    ap.add_argument("--test-images", default="data/detrac_full/test")    # detrac_N_MVI_x/img%05d.jpg
    ap.add_argument("--train-xml", default="data/detrac_xml/DETRAC-Train-Annotations-XML")
    ap.add_argument("--test-xml", default="data/detrac_xml/DETRAC-Test-Annotations-XML")
    ap.add_argument("--out", default="data/detrac_yolo")
    ap.add_argument("--yaml-root", default="/app/data/detrac_yolo", help="'path:' written into the dataset yamls")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--aug-frac", type=float, default=0.35)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    rng = np.random.default_rng(0)
    pyrng = random.Random(0)
    stats: dict = {"train": 0, "train_aug": {"night": 0, "rain": 0, "blur": 0}, "val": 0, "test": {}}

    def folder(root: str, seq: str) -> Path:
        hits = [p for p in Path(root).iterdir() if p.name.endswith("_" + seq)]
        if not hits:
            raise SystemExit(f"images for {seq} not found under {root}")
        return hits[0]

    for xml in sorted(Path(a.train_xml).glob("*.xml")):
        seq = xml.stem
        split = "val" if seq in VAL else "train"
        attr, ign, frames = parse(xml)
        src = folder(a.train_images, seq)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        for n in sorted(frames)[:: a.stride]:
            img = cv2.imread(str(src / f"image{n:06d}.jpg"))
            if img is None:
                continue
            img = mask(img, ign)
            boxes = frames[n]
            write(img, boxes, out / "images" / split / f"{seq}_{n:05d}.jpg", agnostic=False)
            stats[split] += 1
            if split == "train" and pyrng.random() < a.aug_frac:
                kind = pyrng.choice(["night", "rain", "blur"])
                aug = night(img, boxes, rng) if kind == "night" else rain(img, rng) if kind == "rain" else \
                    motion_blur(img, rng)
                write(aug, boxes, out / "images" / split / f"{seq}_{n:05d}_{kind}.jpg", agnostic=False)
                stats["train_aug"][kind] += 1
        print(seq, split, attr.get("sence_weather"), flush=True)

    lists: dict[str, list[str]] = {}
    for xml in sorted(Path(a.test_xml).glob("*.xml")):
        seq = xml.stem
        attr, ign, frames = parse(xml)
        wth = attr.get("sence_weather", "unknown")
        src = folder(a.test_images, seq)
        (out / "images" / "test").mkdir(parents=True, exist_ok=True)
        for n in sorted(frames)[:: a.stride]:
            img = cv2.imread(str(src / f"img{n:05d}.jpg"))
            if img is None:
                continue
            p = out / "images" / "test" / f"{seq}_{n:05d}.jpg"
            write(mask(img, ign), frames[n], p, agnostic=True)
            lists.setdefault(wth, []).append(f"./images/test/{p.name}")
            lists.setdefault("all", []).append(f"./images/test/{p.name}")
        stats["test"][wth] = stats["test"].get(wth, 0) + 1
        print(seq, "test", wth, flush=True)
    yroot = a.yaml_root or out.as_posix()  # dataset root as seen by the trainer (inside the container)

    names4 = "\n".join(f"  {v}: {k}" for k, v in TYPES.items())
    (out / "train.yaml").write_text(f"path: {yroot}\ntrain: images/train\nval: images/val\nnames:\n{names4}\n")
    for k, v in lists.items():
        (out / f"test_{k}.txt").write_text("\n".join(v) + "\n")
        (out / f"test_{k}.yaml").write_text(f"path: {yroot}\ntrain: test_{k}.txt\nval: test_{k}.txt\nnames:\n"
                                            "  0: vehicle\n")
    stats["test_images"] = {k: len(v) for k, v in lists.items()}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
