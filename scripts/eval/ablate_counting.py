#!/usr/bin/env python3
"""Counting-rule ablation: replay logged tracks (tracks.csv) through LaneCounter with different rules.

The Jetson runs log every track box per frame. This script re-counts those exact tracks on the PC with
the line-crossing rules switched on one at a time, so the detector and tracker are held fixed:

  naive        any change of side counts (no hysteresis band, 1 frame)
  +hysteresis  3 px band around the line, 2 consecutive frames on the new side (the shipped default)
  +min-disp    also require 15 px of travel across the line since the track was first seen

Settings were fixed before looking at test results; none is tuned here. Use runs made without live stitching
(tracks.csv holds the IDs after stitching when it was enabled).

  python scripts/eval/ablate_counting.py --runs runs/detrac_test/ft_s_fp16 --name ft_s_fp16
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_counting import aggregate  # noqa: E402

from trafficeye.config import load_config  # noqa: E402
from trafficeye.geometry import point_in_polygon  # noqa: E402
from trafficeye.lanes import LaneCounter  # noqa: E402
from trafficeye.stitch import TrackletStitcher  # noqa: E402
from trafficeye.types import Track  # noqa: E402

RULES = {
    "naive": {"deadband_px": 0.0, "confirm_frames": 1, "min_displacement_px": 0.0},
    "+hysteresis": {"deadband_px": 3.0, "confirm_frames": 2, "min_displacement_px": 0.0},
    "+min-disp": {"deadband_px": 3.0, "confirm_frames": 2, "min_displacement_px": 15.0},
    "+dir": {"deadband_px": 3.0, "confirm_frames": 2, "min_displacement_px": 0.0, "direction_consistent": True},
    "+min-disp+dir": {"deadband_px": 3.0, "confirm_frames": 2, "min_displacement_px": 15.0,
                      "direction_consistent": True},
}
# tracklet-stitching settings (trafficeye.stitch.TrackletStitcher); "off" = tracker IDs as they are
STITCH = {
    "off": None,
    "s1.5_g0.5": {"max_gap_s": 1.5, "gate_h": 0.5},
    "s1.5_g1.0": {"max_gap_s": 1.5, "gate_h": 1.0},
    "s2.5_g0.5": {"max_gap_s": 2.5, "gate_h": 0.5},
    "s2.5_g1.0": {"max_gap_s": 2.5, "gate_h": 1.0},
    # with appearance: colour-histogram cosine similarity >= 0.6 / 0.8 (needs --images-local)
    "s2.5_g1.0_app0.6": {"max_gap_s": 2.5, "gate_h": 1.0, "min_hist_sim": 0.6},
    "s2.5_g1.0_app0.8": {"max_gap_s": 2.5, "gate_h": 1.0, "min_hist_sim": 0.8},
    "s1.5_g1.0_app0.6": {"max_gap_s": 1.5, "gate_h": 1.0, "min_hist_sim": 0.6},
}


def load_frames(cfg_path: Path, tracks_csv: Path) -> tuple[dict[int, list[Track]], dict[int, float]]:
    """tracks.csv already holds only the classes the run detected (model.classes / --classes)."""
    cfg = load_config(cfg_path)
    frames: dict[int, list[Track]] = defaultdict(list)
    times: dict[int, float] = {}
    with tracks_csv.open() as fh:
        for r in csv.DictReader(fh):
            tr = Track(track_id=int(r["track_id"]), x1=float(r["x1"]), y1=float(r["y1"]), x2=float(r["x2"]),
                       y2=float(r["y2"]), cls=r["cls"], conf=float(r["conf"]))
            if any(point_in_polygon(tr.anchor, z) for z in cfg.ignore_zones):
                continue
            f = int(r["frame"])
            frames[f].append(tr)
            times[f] = float(r["t"])
    return frames, times


def replay(cfg_path: Path, frames: dict[int, list[Track]], times: dict[int, float], rule: dict,
           stitch: dict | None, images_local: str | None = None) -> dict[str, int]:
    cfg = load_config(cfg_path)
    lc = LaneCounter(cfg.lanes, **rule)
    st = TrackletStitcher(**stitch) if stitch else None
    pattern = None
    if st and st.min_hist_sim > 0:
        if not images_local:
            raise SystemExit("appearance stitching needs --images-local")
        pattern = cfg.source.uri.replace("data/detrac/images", images_local)
    for f in sorted(frames):
        img = cv2.imread(pattern % (f + 1)) if pattern else None
        lc.update(times[f], st.update(times[f], frames[f], img) if st else frames[f])
    tot = lc.totals()
    return {"down": sum(sum(v["forward"].values()) for v in tot.values()),
            "up": sum(sum(v["reverse"].values()) for v in tot.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gt", default="results/raw/counting/gt_test")
    ap.add_argument("--configs", default="configs/detrac_test")
    ap.add_argument("--out", default="results/raw/ablation")
    ap.add_argument("--rules", nargs="+", default=list(RULES))
    ap.add_argument("--stitch", nargs="+", default=["off"], help=f"stitching settings from {list(STITCH)}")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--images-local", default=None, help="local frame root for appearance stitching")
    a = ap.parse_args()
    data = {}
    for gp in sorted(Path(a.gt).glob("*.json")):
        gt = json.loads(gp.read_text())
        tp = Path(a.runs) / gt["sequence"] / "tracks.csv"
        if tp.exists():
            cfg = Path(a.configs) / f"{gt['sequence']}.yaml"
            data[gt["sequence"]] = (gt, cfg, *load_frames(cfg, tp))
    res: dict = {"name": a.name, "rules": {k: RULES[k] for k in a.rules},
                 "stitch": {k: STITCH[k] for k in a.stitch}, "results": {}}
    for sname in a.stitch:
        for rname in a.rules:
            rows = []
            for seq, (gt, cfg, frames, times) in data.items():
                pred = replay(cfg, frames, times, RULES[rname], STITCH[sname], a.images_local)
                g = gt["counts"]
                rows.append({"sequence": seq, "weather": gt["attributes"].get("sence_weather"), "gt": g,
                             "pred": pred, "gt_total": g["down"] + g["up"], "pred_total": pred["down"] + pred["up"],
                             "abs_err_total": abs(pred["down"] + pred["up"] - g["down"] - g["up"]),
                             "abs_err_directional": abs(pred["down"] - g["down"]) + abs(pred["up"] - g["up"])})
            key = rname if sname == "off" else f"{rname}|stitch:{sname}"
            res["results"][key] = {"pooled": aggregate(rows),
                                   "per_weather": {w: aggregate([r for r in rows if r["weather"] == w])
                                                   for w in sorted({r["weather"] for r in rows})}}
            p = res["results"][key]["pooled"]
            if not a.quiet:
                print(f"{a.name} {key}: count acc {p['count_accuracy_pct']}% "
                      f"(pred {p['pred_total']} / gt {p['gt_total']})")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    suffix = "" if a.stitch == ["off"] else "_stitch"
    (Path(a.out) / f"counting_rules{suffix}_{a.name}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
