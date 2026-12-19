#!/usr/bin/env python3
"""Build the UA-DETRAC counting benchmark: ground-truth line counts and one TrafficEye config per sequence.

Protocol (fixed before any detector was run on these sequences):
* Sequences: MVI_40201 (cloudy), MVI_63544 (rainy), MVI_20035 (sunny), MVI_39821 (night) from the
  UA-DETRAC training set, chosen as the shortest sequence of four different weather conditions.
* Frames: all annotated frames, except MVI_63544 where frames 892-1095 have no annotation; only its
  contiguous annotated part (frames 1-891) is used.
* Count line: one horizontal, full-width line per sequence. Its height is chosen from the ground
  truth only: the y in [0.35 H, 0.85 H] (5 px steps) crossed by the most ground-truth tracks
  (ties: closest to 0.6 H).
* Ground-truth count: every annotated track whose box bottom-centre crosses that line, computed with the
  same `LaneCounter` (3 px dead band, 2-frame confirmation) that TrafficEye uses at run time, split
  into "down" (towards the bottom of the image) and "up". All DETRAC vehicle types (car, van, bus,
  others) count as vehicles.
* Prediction: TrafficEye's count events on the same line, detector classes car/bus/truck (DETRAC does not
  annotate motorcycles, bicycles or people), and the DETRAC "ignored regions" as `ignore_zones`
  (UA-DETRAC's own evaluation also discards detections there).

Test-split mode (`--split test`, the main benchmark): all 40 official UA-DETRAC test sequences, frames
1..N where N ends the longest annotated run from frame 1 (gaps of <= 5 frames allowed), the same line
rule, ground truth also written in MOTChallenge format (data/detrac_mot/gt/<seq>/gt/gt.txt) for TrackEval.

Writes results/raw/counting/gt[_test]/<seq>.json and configs/detrac[_test]/<seq>.yaml.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trafficeye.config import parse_config  # noqa: E402
from trafficeye.lanes import LaneCounter  # noqa: E402
from trafficeye.types import Track  # noqa: E402

SEQS = {  # sequence -> (image folder in the HF mirror, last frame used)
    "MVI_40201": ("detrac_33_MVI_40201", 925),
    "MVI_63544": ("detrac_54_MVI_63544", 891),
    "MVI_20035": ("detrac_6_MVI_20035", 800),
    "MVI_39821": ("detrac_19_MVI_39821", 880),
}
W, H, FPS = 960, 540, 25.0


def parse_xml(p: Path, last: int) -> tuple[dict[int, list[Track]], list[list[list[float]]], dict[str, str]]:
    root = ET.parse(p).getroot()
    attr = dict(root.find("sequence_attribute").attrib)  # type: ignore[union-attr]
    ignored = []
    for b in root.find("ignored_region") or []:
        x, y, w, h = (float(b.attrib[k]) for k in ("left", "top", "width", "height"))
        ignored.append([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    frames: dict[int, list[Track]] = {}
    for fr in root.iter("frame"):
        n = int(fr.attrib["num"])
        if n > last:
            continue
        trs = []
        for t in fr.iter("target"):
            b = t.find("box").attrib  # type: ignore[union-attr]
            x, y, w, h = (float(b[k]) for k in ("left", "top", "width", "height"))
            vt = t.find("attribute").attrib.get("vehicle_type", "car")  # type: ignore[union-attr]
            trs.append(Track(int(t.attrib["id"]), x, y, x + w, y + h, vt))
        frames[n] = trs
    return frames, ignored, attr


def gt_counts(frames: dict[int, list[Track]], y: float, last: int) -> dict[str, int]:
    cfg = parse_config({"source": {"uri": "x"}, "lanes": [{
        "name": "all", "polygon": [[-10, -10], [W + 10, -10], [W + 10, H + 10], [-10, H + 10]],
        "direction": [[W / 2, 0], [W / 2, H]], "count_line": [[0, y], [W, y]]}]})
    lc = LaneCounter(cfg.lanes)
    for n in range(1, last + 1):
        trs = [Track(t.track_id, t.x1, t.y1, t.x2, t.y2, "car") for t in frames.get(n, [])]
        lc.update((n - 1) / FPS, trs)
    tot = lc.totals()["all"]
    return {"down": sum(tot["forward"].values()), "up": sum(tot["reverse"].values())}


def contiguous_end(nums: list[int], max_gap: int = 5) -> int:
    end = nums[0]
    for n in nums[1:]:
        if n - end > max_gap + 1:
            break
        end = n
    return end


# held out from fine-tuning (scripts/train/prepare_detrac_yolo.py); used to choose counting/tracker settings
VAL_SEQS = {"MVI_20012", "MVI_39801", "MVI_40141", "MVI_63525", "MVI_40752", "MVI_39861"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "val", "test"], default="pilot")
    ap.add_argument("--mot-out", default="data/detrac_mot")
    ap.add_argument("--xml-dir", default="data_in/detrac/DETRAC-Annos/DETRAC-Train-Annotations-XML")
    ap.add_argument("--images", default="data/detrac/images", help="image root as seen by the pipeline")
    ap.add_argument("--gt-out", default="results/raw/counting/gt")
    ap.add_argument("--cfg-out", default="configs/detrac")
    ap.add_argument("--images-local", default=None, help="local image root to map sequence -> folder name")
    a = ap.parse_args()
    seqs = dict(SEQS)
    pattern = "image%06d.jpg"
    if a.split in ("val", "test"):
        val = a.split == "val"
        if not val and a.xml_dir.endswith("Train-Annotations-XML"):
            a.xml_dir = a.xml_dir.replace("Train", "Test")
        a.gt_out, a.cfg_out = a.gt_out + f"_{a.split}", a.cfg_out + f"_{a.split}"
        pattern = "image%06d.jpg" if val else "img%05d.jpg"
        folders = {p.name.split("_", 2)[2]: p.name for p in Path(a.images_local).iterdir()} if a.images_local else {}
        seqs = {}
        for x in sorted(Path(a.xml_dir).glob("*.xml")):
            if val and x.stem not in VAL_SEQS:
                continue
            nums = sorted(int(fr.attrib["num"]) for fr in ET.parse(x).getroot().iter("frame"))
            seqs[x.stem] = (folders.get(x.stem, f"detrac_X_{x.stem}"), contiguous_end(nums))
    Path(a.gt_out).mkdir(parents=True, exist_ok=True)
    Path(a.cfg_out).mkdir(parents=True, exist_ok=True)
    for seq, (folder, last) in seqs.items():
        frames, ignored, attr = parse_xml(Path(a.xml_dir) / f"{seq}.xml", last)
        if a.split in ("val", "test"):
            md = Path(a.mot_out) / "gt" / seq / "gt"
            md.mkdir(parents=True, exist_ok=True)
            with (md / "gt.txt").open("w") as fh:
                for n in sorted(frames):
                    for t in frames[n]:
                        fh.write(f"{n},{t.track_id},{t.x1:.2f},{t.y1:.2f},{t.x2 - t.x1:.2f},"
                                 f"{t.y2 - t.y1:.2f},1,1,1\n")
            (md.parent / "seqinfo.ini").write_text(
                f"[Sequence]\nname={seq}\nseqLength={last}\nimWidth={W}\nimHeight={H}\nframeRate=25\n")
        best = None
        for y in range(int(0.35 * H), int(0.85 * H) + 1, 5):
            c = gt_counts(frames, y, last)
            key = (c["down"] + c["up"], -abs(y - 0.6 * H))
            if best is None or key > best[0]:
                best = (key, y, c)
        assert best is not None
        _, y, c = best
        gt = {"sequence": seq, "attributes": attr, "frames_used": [1, last], "line_y": y, "counts": c,
              "gt_tracks": len({t.track_id for trs in frames.values() for t in trs}),
              "ignored_regions": ignored}
        (Path(a.gt_out) / f"{seq}.json").write_text(json.dumps(gt, indent=2))
        cfg = {
            "source": {"uri": f"{a.images}/{folder}/{pattern}", "name": seq, "fps": FPS,
                       "duration_s": last / FPS},
            "model": {"weights": "models/yolo11n_fp16.engine", "imgsz": 640, "conf": 0.25,
                      "classes": ["car", "bus", "truck"]},
            "lanes": [{"name": "all", "polygon": [[-10, -10], [W + 10, -10], [W + 10, H + 10], [-10, H + 10]],
                       "direction": [[W / 2, 0], [W / 2, H]], "count_line": [[0, y], [W, y]]}],
            "ignore_zones": ignored,
            "rules": {"red_light": {"enabled": False}, "wrong_way": {"enabled": False}},
            "recommend": {"enabled": False},
            "output": {"dir": f"runs/detrac/{seq}", "save_video": False, "live_jpeg": False,
                       "snapshots": False, "state_every_s": 5.0, "log_tracks": a.split in ("val", "test")},
        }
        parse_config(cfg)  # validate
        (Path(a.cfg_out) / f"{seq}.yaml").write_text(
            f"# Generated by scripts/eval/prepare_detrac.py (UA-DETRAC {seq}, {attr}); do not edit by hand.\n"
            + yaml.safe_dump(cfg, sort_keys=False))
        print(f"{seq}: line y={y}, GT down={c['down']} up={c['up']}, {gt['gt_tracks']} GT tracks, "
              f"{len(ignored)} ignored regions, frames 1-{last}")


if __name__ == "__main__":
    main()
