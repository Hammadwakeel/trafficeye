#!/usr/bin/env python3
"""Pick tracker / NMS / counting-rule settings on the 6 validation sequences (never on test).

Reads the evaluated validation runs (results/raw/val/counting_<run>.json, counting_rules_<run>.json,
mot_<run>.json) and writes results/raw/val/selection.json: for each model (coco, ft) the run + counting rule
with the best validation count accuracy (ties broken by HOTA).

  for r in runs/detrac_val/*; do  # evaluate every validation run first
    python scripts/eval/eval_counting.py --gt results/raw/counting/gt_val --runs $r --engine $(basename $r) \
        --out results/raw/val
    python scripts/eval/ablate_counting.py --runs $r --name $(basename $r) --gt results/raw/counting/gt_val \
        --configs configs/detrac_val --out results/raw/val
    .venv-eval/Scripts/python scripts/eval/eval_mot.py --runs $r --name $(basename $r) \
        --gt-json results/raw/counting/gt_val --out results/raw/val
  done
  python scripts/eval/select_val.py
"""
from __future__ import annotations

import json
from pathlib import Path

VAL = Path("results/raw/val")


def main() -> None:
    rows = []
    files = {p.stem.removeprefix("counting_rules_"): p for p in VAL.glob("counting_rules_*.json")
             if not p.stem.startswith("counting_rules_stitch_")}
    files.update({p.stem.removeprefix("counting_rules_stitch_"): p for p in VAL.glob("counting_rules_stitch_*.json")})
    for run, rp in sorted(files.items()):
        rules = json.loads(rp.read_text())["results"]
        mp = VAL / f"mot_{run}.json"
        mot = json.loads(mp.read_text())["combined"] if mp.exists() else {}
        for rule, r in rules.items():
            rows.append({"model": run.split("_")[0], "run": run, "rule": rule,
                         "count_acc": r["pooled"]["count_accuracy_pct"], "pred": r["pooled"]["pred_total"],
                         "gt": r["pooled"]["gt_total"], "HOTA": mot.get("HOTA"), "IDF1": mot.get("IDF1")})
    best = {}
    for m in sorted({r["model"] for r in rows}):
        cand = [r for r in rows if r["model"] == m]
        best[m] = max(cand, key=lambda r: (r["count_acc"], r["HOTA"] or 0))
    print("| run | rule | val count acc % | pred / gt | HOTA | IDF1 |\n|---|---|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: (r["model"], -r["count_acc"])):
        print(f"| {r['run']} | {r['rule']} | {r['count_acc']} | {r['pred']} / {r['gt']} | {r['HOTA']} | {r['IDF1']} |")
    print("selected:", json.dumps(best))
    (VAL / "selection.json").write_text(json.dumps({"selected": best, "all": rows}, indent=2))


if __name__ == "__main__":
    main()
