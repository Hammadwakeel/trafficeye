#!/usr/bin/env python3
"""Compare TrafficEye line counts with UA-DETRAC ground truth (see prepare_detrac.py for the protocol).

Reads results/raw/counting/gt/<seq>.json and <runs>/<engine>/<seq>/events.jsonl, writes
results/raw/counting/counting_<engine>.json with per-sequence and pooled errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def aggregate(rows: list[dict]) -> dict:
    """Pooled counting errors over a set of sequences, overall and per direction."""
    gt_sum = sum(r["gt_total"] for r in rows)
    out = {
        "sequences": len(rows), "gt_total": gt_sum, "pred_total": sum(r["pred_total"] for r in rows),
        "wape_total_pct": round(100 * sum(r["abs_err_total"] for r in rows) / max(1, gt_sum), 2),
        "wape_directional_pct": round(100 * sum(r["abs_err_directional"] for r in rows) / max(1, gt_sum), 2),
        "count_accuracy_pct": round(100 * (1 - sum(r["abs_err_directional"] for r in rows) / max(1, gt_sum)), 2),
    }
    for d in ("down", "up"):
        g = sum(r["gt"][d] for r in rows)
        e = sum(abs(r["pred"][d] - r["gt"][d]) for r in rows)
        out[f"{d}_gt"] = g
        out[f"{d}_pred"] = sum(r["pred"][d] for r in rows)
        out[f"{d}_accuracy_pct"] = round(100 * (1 - e / max(1, g)), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="results/raw/counting/gt")
    ap.add_argument("--runs", required=True, help="directory with one sub-directory per sequence")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out", default="results/raw/counting")
    ap.add_argument("--verbose", action="store_true", help="print one line per sequence")
    a = ap.parse_args()
    rows = []
    for gp in sorted(Path(a.gt).glob("*.json")):
        gt = json.loads(gp.read_text())
        seq = gt["sequence"]
        ev = Path(a.runs) / seq / "events.jsonl"
        pred = {"down": 0, "up": 0}
        for line in ev.read_text().splitlines():
            e = json.loads(line)
            if e["type"] == "count":
                pred["down" if e["direction"] == "forward" else "up"] += 1
        summ = json.loads((Path(a.runs) / seq / "summary.json").read_text())
        g = gt["counts"]
        row = {"sequence": seq, "weather": gt["attributes"].get("sence_weather"), "line_y": gt["line_y"],
               "frames": summ["frames"], "gt": g, "pred": pred,
               "gt_total": g["down"] + g["up"], "pred_total": pred["down"] + pred["up"]}
        row["abs_err_total"] = abs(row["pred_total"] - row["gt_total"])
        row["abs_err_directional"] = abs(pred["down"] - g["down"]) + abs(pred["up"] - g["up"])
        row["err_pct_total"] = round(100 * (row["pred_total"] - row["gt_total"]) / max(1, row["gt_total"]), 1)
        rows.append(row)
    res = {
        "engine": a.engine, "sequences": rows, "pooled": aggregate(rows),
        "per_weather": {w: aggregate([r for r in rows if r["weather"] == w])
                        for w in sorted({r["weather"] for r in rows})},
        "definitions": {
            "wape_total_pct": "sum |pred - gt| over sequences (both directions pooled) / sum gt",
            "wape_directional_pct": "sum over sequences and directions |pred - gt| / sum gt",
            "count_accuracy_pct": "100 - wape_directional_pct",
        },
    }
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"counting_{a.engine}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["pooled"]), a.engine)
    for w, v in res["per_weather"].items():
        print(f"  {w}: {v['count_accuracy_pct']}% of {v['gt_total']} ({v['sequences']} seqs)")
    for r in rows if a.verbose else []:
        print(f"  {r['sequence']} ({r['weather']}): gt {r['gt']} pred {r['pred']} err {r['err_pct_total']}%")


if __name__ == "__main__":
    main()
