#!/usr/bin/env python3
"""Event-level counting evaluation: match every predicted line crossing to a GT crossing.

Count accuracy (eval_counting.py) lets over- and under-counts cancel within a sequence; this script does not.
GT crossings come from replaying the GT boxes through the same LaneCounter. A predicted crossing (from the run's
tracks.csv, replayed with the default rule) is a true positive if its box overlaps (IoU >= 0.3) a GT box in that
frame whose GT track crosses in the same direction and was not matched yet. Other predictions are classified as
  no_gt_box: no GT box there (false detection, or a vehicle DETRAC did not annotate)
  gt_no_cross: a GT vehicle whose GT track does not cross the line (line at a track start/end, box offsets)
  duplicate: the GT crossing was already matched (fragmented track or duplicate box counted twice)

  python scripts/eval/eval_count_events.py --runs runs/detrac_test/<name> --name <name>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trafficeye.config import load_config  # noqa: E402
from trafficeye.geometry import point_in_polygon  # noqa: E402
from trafficeye.lanes import LaneCounter  # noqa: E402
from trafficeye.types import Track  # noqa: E402


def iou(a: tuple, b: tuple) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def evaluate(seq: str, run: Path, cfg_dir: Path, mot_gt: Path) -> dict:
    cfg = load_config(cfg_dir / f"{seq}.yaml")
    gtb: dict[int, list] = defaultdict(list)
    for ln in (mot_gt / seq / "gt" / "gt.txt").read_text().splitlines():
        f, i, x, y, w, h = ln.split(",")[:6]
        gtb[int(f) - 1].append((int(i), (float(x), float(y), float(x) + float(w), float(y) + float(h))))
    lc = LaneCounter(cfg.lanes)
    gcross = set()
    for f in sorted(gtb):
        for e in lc.update(f / 25, [Track(track_id=i, x1=b[0], y1=b[1], x2=b[2], y2=b[3], cls="car")
                                    for i, b in gtb[f]]):
            gcross.add((e.track_id, e.direction))
    fr: dict[int, list[Track]] = defaultdict(list)
    with (run / seq / "tracks.csv").open() as fh:
        for r in csv.DictReader(fh):
            tr = Track(track_id=int(r["track_id"]), x1=float(r["x1"]), y1=float(r["y1"]), x2=float(r["x2"]),
                       y2=float(r["y2"]), cls=r["cls"])
            if not any(point_in_polygon(tr.anchor, z) for z in cfg.ignore_zones):
                fr[int(r["frame"])].append(tr)
    lc = LaneCounter(cfg.lanes)
    used: set = set()
    c = {"tp": 0, "no_gt_box": 0, "gt_no_cross": 0, "duplicate": 0}
    for f in sorted(fr):
        for e in lc.update(f / 25, fr[f]):
            box = next(t for t in fr[f] if t.track_id == e.track_id)
            b = (box.x1, box.y1, box.x2, box.y2)
            best = max(((iou(b, g), gi) for gi, g in gtb.get(f, [])), default=(0.0, None))
            key = (best[1], e.direction)
            if best[0] < 0.3:
                c["no_gt_box"] += 1
            elif key not in gcross:
                c["gt_no_cross"] += 1
            elif key in used:
                c["duplicate"] += 1
            else:
                used.add(key)
                c["tp"] += 1
    c["gt"] = len(gcross)
    return c


def prf(c: dict) -> dict:
    pred = c["tp"] + c["no_gt_box"] + c["gt_no_cross"] + c["duplicate"]
    p = c["tp"] / max(1, pred)
    r = c["tp"] / max(1, c["gt"])
    return {**c, "pred": pred, "precision_pct": round(100 * p, 2), "recall_pct": round(100 * r, 2),
            "f1_pct": round(200 * p * r / max(1e-9, p + r), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gt", default="results/raw/counting/gt_test")
    ap.add_argument("--configs", default="configs/detrac_test")
    ap.add_argument("--mot-gt", default="data/detrac_mot/gt")
    ap.add_argument("--out", default="results/raw/count_events")
    a = ap.parse_args()
    per_seq, weather = {}, {}
    for gp in sorted(Path(a.gt).glob("*.json")):
        g = json.loads(gp.read_text())
        if (Path(a.runs) / g["sequence"] / "tracks.csv").exists():
            per_seq[g["sequence"]] = evaluate(g["sequence"], Path(a.runs), Path(a.configs), Path(a.mot_gt))
            weather[g["sequence"]] = g["attributes"].get("sence_weather")

    def pool(seqs: list[str]) -> dict:
        return prf({k: sum(per_seq[s][k] for s in seqs) for k in ("tp", "no_gt_box", "gt_no_cross", "duplicate", "gt")})

    res = {"name": a.name, "pooled": pool(list(per_seq)),
           "per_weather": {w: pool([s for s in per_seq if weather[s] == w]) for w in sorted(set(weather.values()))},
           "per_sequence": {s: prf(v) for s, v in per_seq.items()}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"events_{a.name}.json").write_text(json.dumps(res, indent=2))
    p = res["pooled"]
    print(a.name, {k: p[k] for k in ("precision_pct", "recall_pct", "f1_pct", "tp", "no_gt_box", "gt_no_cross",
                                     "duplicate", "gt")})


if __name__ == "__main__":
    main()
