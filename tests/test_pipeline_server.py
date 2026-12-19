"""End-to-end pipeline on a synthetic clip with a scripted tracker (no detector), plus the REST API."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import box_at
from fastapi.testclient import TestClient

from trafficeye.config import parse_config
from trafficeye.pipeline import Pipeline
from trafficeye.server import create_app
from trafficeye.types import Track


class ScriptedTracker:
    """Car 1 drives down the lane at 10 px/frame from y=200; the signal is red from the start."""

    def __init__(self) -> None:
        self.i = 0

    def track(self, image: np.ndarray) -> list[Track]:
        y = 200 + 10 * self.i
        self.i += 1
        return [box_at(1, 200, y, "car")] if y < 590 else []


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    p = tmp_path / "synthetic.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (640, 600))
    for i in range(50):
        img = np.full((600, 640, 3), 60, np.uint8)
        cv2.putText(img, str(i), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(img)
    w.release()
    return p


def test_pipeline_end_to_end(tmp_path: Path, clip: Path, base_raw) -> None:
    base_raw["source"] = {"uri": str(clip)}
    base_raw["signals"] = {"mode": "schedule", "groups": {"main": {"schedule": [["red", 100]]}}}
    base_raw["output"] = {"dir": str(tmp_path / "run"), "save_video": True, "video_name": "out.mp4",
                          "log_tracks": True}
    pipe = Pipeline(parse_config(base_raw), tracker=ScriptedTracker())
    s = pipe.run()
    rd = tmp_path / "run"
    assert s["frames"] == 50
    st = json.loads((rd / "state.json").read_text())
    assert st["counts"]["L1"]["forward"] == {"car": 1}
    assert st["rule_totals"] == {"red_light": 1}
    events = [json.loads(x) for x in (rd / "events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events] == ["red_light", "count"]
    snap = events[0]["snapshot"]
    assert snap and (rd / snap).exists()
    assert (rd / "out.mp4").stat().st_size > 0
    assert (rd / "live.jpg").exists()
    assert len((rd / "timings.csv").read_text().splitlines()) == 51
    assert len((rd / "tracks.csv").read_text().splitlines()) > 30

    c = TestClient(create_app(rd))
    assert c.get("/healthz").json()["ok"]
    assert c.get("/api/state").json()["rule_totals"]["red_light"] == 1
    assert len(c.get("/api/events", params={"type": "red_light"}).json()) == 1
    assert c.get("/" + snap).status_code == 200
    assert c.get("/snapshots/..%2Fstate.json").status_code in (400, 404)
    assert c.get("/live.jpg").status_code == 200
    assert "TrafficEye" in c.get("/").text
    # schedule mode: manual updates are refused
    assert c.post("/api/signal", json={"group": "main", "state": "green"}).status_code == 409


def test_manual_signal_api(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text(json.dumps({"signal_mode": "manual", "signal_groups": ["main"]}))
    c = TestClient(create_app(tmp_path))
    r = c.post("/api/signal", json={"group": "main", "state": "red"})
    assert r.status_code == 200
    assert json.loads((tmp_path / "signal_override.json").read_text()) == {"main": "red"}
    assert c.post("/api/signal", json={"group": "nope", "state": "red"}).status_code == 404
    assert c.post("/api/signal", json={"group": "main", "state": "blue"}).status_code == 422


def test_missing_source_raises(tmp_path: Path, base_raw) -> None:
    from trafficeye.source import SourceError

    base_raw["source"] = {"uri": str(tmp_path / "nope.mp4")}
    base_raw["output"] = {"dir": str(tmp_path / "run"), "save_video": False}
    with pytest.raises(SourceError):
        Pipeline(parse_config(base_raw), tracker=ScriptedTracker()).run()
