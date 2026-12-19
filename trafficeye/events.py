"""Event log (JSON lines + CSV) and violation snapshots."""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

CSV_FIELDS = ["t", "wall_time", "frame", "type", "lane", "track_id", "cls", "direction", "speed_kmh",
              "snapshot", "detail"]


class EventLog:
    def __init__(self, run_dir: Path, snapshots: bool = True) -> None:
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.snap_dir = run_dir / "snapshots"
        self.snapshots = snapshots
        if snapshots:
            self.snap_dir.mkdir(exist_ok=True)
        self._jsonl = (run_dir / "events.jsonl").open("w", encoding="utf-8")
        self._csv_f = (run_dir / "events.csv").open("w", newline="", encoding="utf-8")
        self._csv = csv.DictWriter(self._csv_f, fieldnames=CSV_FIELDS)
        self._csv.writeheader()
        self.n = 0

    def save_snapshot(self, name: str, image: np.ndarray, box: tuple[float, float, float, float] | None) -> str | None:
        if not self.snapshots:
            return None
        import cv2

        img = image.copy()
        if box is not None:
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        h, w = img.shape[:2]
        if w > 960:
            img = cv2.resize(img, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
        p = self.snap_dir / f"{name}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return f"snapshots/{p.name}"

    def write(self, rec: dict[str, Any]) -> None:
        rec = {"wall_time": round(time.time(), 3), **rec}
        self._jsonl.write(json.dumps(rec) + "\n")
        row = {k: rec.get(k, "") for k in CSV_FIELDS}
        row["detail"] = json.dumps(rec.get("detail", {})) if rec.get("detail") else ""
        self._csv.writerow(row)
        self.n += 1
        if rec.get("type") != "count":
            self._jsonl.flush()
            self._csv_f.flush()

    def close(self) -> None:
        for f in (self._jsonl, self._csv_f):
            try:
                f.close()
            except OSError as e:
                log.warning("closing event log: %s", e)
