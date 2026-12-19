#!/usr/bin/env python3
"""Counting-rule ablation: replay logged tracks (tracks.csv) through LaneCounter with different rules.

The Jetson runs log every track box per frame. This script re-counts those exact tracks on the PC with
the line-crossing rules switched on one at a time, so the detector and tracker are held fixed:

  naive        any change of side counts (no hysteresis band, 1 frame)
  +hysteresis  3 px band around the line, 2 consecutive frames on the new side (the shipped default)
  +min-disp    also require 15 px of travel across the line since the track was first seen

Settings were fixed before looking at test results; none is tuned here.

  python scripts/eval/ablate_counting.py --runs runs/detrac_test/ft_s_fp16 --name ft_s_fp16
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_counting import aggregate  # noqa: E402

from trafficeye.config import load_config  # noqa: E402
from trafficeye.geometry import point_in_polygon  # noqa: E402
from trafficeye.lanes import LaneCounter  # noqa: E402
from trafficeye.types import Track  # noqa: E402

RULES = {
    "naive": {"deadband_px": 0.0, "confirm_frames": 1, "min_displacement_px": 0.0},
    "+hysteresis": {"deadband_px": 3.0, "confirm_frames": 2, "min_displacement_px": 0.0},
    "+min-disp": {"deadband_px": 3.0, "confirm_frames": 2, "min_displacement_px": 15.0},
}


def replay(cfg_path: Path, tracks_csv: Path, rule: dict) -> dict[str, int]:
    """tracks.csv already holds only the classes the run detected (model.classes / --classes)."""
    cfg = load_config(cfg_path)
    lc = LaneCounter(cfg.lanes, **rule)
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
    for f in sorted(frames):
        lc.update(times[f], frames[f])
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
    a = ap.parse_args()
    res: dict = {"name": a.name, "rules": RULES, "results": {}}
    for rname, rule in RULES.items():
        rows = []
        for gp in sorted(Path(a.gt).glob("*.json")):
            gt = json.loads(gp.read_text())
            seq = gt["sequence"]
            tp = Path(a.runs) / seq / "tracks.csv"
            if not tp.exists():
                continue
            cfg = Path(a.configs) / f"{seq}.yaml"
            pred = replay(cfg, tp, rule)
            g = gt["counts"]
            rows.append({"sequence": seq, "weather": gt["attributes"].get("sence_weather"), "gt": g, "pred": pred,
                         "gt_total": g["down"] + g["up"], "pred_total": pred["down"] + pred["up"],
                         "abs_err_total": abs(pred["down"] + pred["up"] - g["down"] - g["up"]),
                         "abs_err_directional": abs(pred["down"] - g["down"]) + abs(pred["up"] - g["up"])})
        res["results"][rname] = {"pooled": aggregate(rows),
                                 "per_weather": {w: aggregate([r for r in rows if r["weather"] == w])
                                                 for w in sorted({r["weather"] for r in rows})}}
        p = res["results"][rname]["pooled"]
        print(f"{a.name} {rname}: count acc {p['count_accuracy_pct']}% (pred {p['pred_total']} / gt {p['gt_total']})")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"counting_rules_{a.name}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
