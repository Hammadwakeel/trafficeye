#!/usr/bin/env python3
"""Vehicle tracking metrics (HOTA, MOTA, IDF1) on the UA-DETRAC test split with TrackEval.

Predictions whose box centre lies in a DETRAC ignored region are removed before evaluation.

Ground truth: data/detrac_mot/gt/<seq>/gt/gt.txt (written by prepare_detrac.py --split test, frames
1..N of the counting protocol). Predictions: <runs>/<seq>/tracks.csv from `trafficeye run` with
output.log_tracks (tracker output after the config's ignore zones and, when enabled, tracklet stitching; vehicle
classes only). TrackEval's MOTChallenge 2D box evaluator, class-agnostic, no MOT17
distractor preprocessing.
Needs a numpy<1.24 environment for TrackEval (see README).

  python scripts/eval/eval_mot.py --runs runs/detrac_test/<engine> --name <engine>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/detrac_mot/gt")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--work", default="data/detrac_mot/trackers")
    ap.add_argument("--out", default="results/raw/tracking")
    ap.add_argument("--gt-json", default="results/raw/counting/gt_test", help="per-sequence weather attributes")
    a = ap.parse_args()
    import trackeval

    gt_root = Path(a.gt)
    seqs = sorted(p.name for p in gt_root.iterdir() if (Path(a.runs) / p.name / "tracks.csv").exists())
    data_dir = Path(a.work) / a.name / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dup_ids = 0
    for s in seqs:
        n_frames = int([ln for ln in (gt_root / s / "seqinfo.ini").read_text().splitlines()
                        if ln.startswith("seqLength")][0].split("=")[1])
        gp = Path(a.gt_json) / f"{s}.json"
        ignored = json.loads(gp.read_text()).get("ignored_regions", []) if gp.exists() else []
        boxes = [(min(x for x, _ in r), min(y for _, y in r), max(x for x, _ in r), max(y for _, y in r))
                 for r in ignored]
        best: dict[tuple[int, str], tuple[float, str]] = {}
        with (Path(a.runs) / s / "tracks.csv").open() as fh:
            for r in csv.DictReader(fh):
                f = int(r["frame"]) + 1
                if f > n_frames:
                    continue
                x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if any(bx1 <= cx <= bx2 and by1 <= cy <= by2 for bx1, by1, bx2, by2 in boxes):
                    continue  # DETRAC protocol: no GT inside ignored regions, so predictions there are dropped
                line = f"{f},{r['track_id']},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{r['conf']},-1,-1,-1\n"
                key = (f, r["track_id"])
                if key in best:  # one ID twice in a frame (seen with BoT-SORT): keep the most confident box
                    dup_ids += 1
                    if float(r["conf"]) <= best[key][0]:
                        continue
                best[key] = (float(r["conf"]), line)
        with (data_dir / f"{s}.txt").open("w") as out:
            out.writelines(v[1] for v in best.values())
    seqmap = Path(a.work) / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")
    ev = trackeval.Evaluator({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                              "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                              "TIME_PROGRESS": False})
    ds = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(Path(a.work)), "TRACKERS_TO_EVAL": [a.name],
        "SEQMAP_FILE": str(seqmap), "SKIP_SPLIT_FOL": True, "TRACKER_SUB_FOLDER": "data",
        "DO_PREPROC": False, "CLASSES_TO_EVAL": ["pedestrian"], "BENCHMARK": "DETRAC", "SPLIT_TO_EVAL": "test",
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt"})
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = ev.evaluate([ds], metrics)
    r = res["MotChallenge2DBox"][a.name]

    def pick(c: dict) -> dict:
        h = c["HOTA"]
        return {"HOTA": round(float(h["HOTA"].mean()) * 100, 2), "DetA": round(float(h["DetA"].mean()) * 100, 2),
                "AssA": round(float(h["AssA"].mean()) * 100, 2), "MOTA": round(float(c["CLEAR"]["MOTA"]) * 100, 2),
                "IDF1": round(float(c["Identity"]["IDF1"]) * 100, 2), "IDSW": int(c["CLEAR"]["IDSW"]),
                "FP": int(c["CLEAR"]["CLR_FP"]), "FN": int(c["CLEAR"]["CLR_FN"])}

    def combine(subset: list[str]) -> dict:  # TrackEval's own sequence combination, on a subset
        return pick({m.get_name(): m.combine_sequences({s: r[s]["pedestrian"][m.get_name()] for s in subset})
                     for m in metrics})

    weather = {}
    for s in seqs:
        gp = Path(a.gt_json) / f"{s}.json"
        if gp.exists():
            weather.setdefault(json.loads(gp.read_text())["attributes"].get("sence_weather"), []).append(s)
    out = {"name": a.name, "sequences": len(seqs), "duplicate_ids_dropped": dup_ids,
           "combined": pick(r["COMBINED_SEQ"]["pedestrian"]),
           "per_weather": {w: {"sequences": len(v), **combine(v)} for w, v in sorted(weather.items())},
           "per_sequence": {s: pick(r[s]["pedestrian"]) for s in seqs}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"mot_{a.name}.json").write_text(json.dumps(out, indent=2))
    print(a.name, json.dumps(out["combined"]))
    for w, v in out["per_weather"].items():
        print(f"  {w}: HOTA {v['HOTA']} MOTA {v['MOTA']} IDF1 {v['IDF1']} ({v['sequences']} seqs)")


if __name__ == "__main__":
    main()
