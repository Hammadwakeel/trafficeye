from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trafficeye.types import Track  # noqa: E402


def box_at(tid: int, x: float, y: float, cls: str = "car", w: float = 40, h: float = 30) -> Track:
    """Track whose anchor (bottom-centre) is exactly (x, y)."""
    return Track(tid, x - w / 2, y - h, x + w / 2, y, cls, 0.9)


@pytest.fixture
def base_raw() -> dict[str, Any]:
    """A one-lane approach: vehicles drive downwards (increasing y) towards a stop line at y=300."""
    return {
        "source": {"uri": "dummy.mp4"},
        "lanes": [{
            "name": "L1",
            "polygon": [[100, 0], [300, 0], [300, 600], [100, 600]],
            "direction": [[200, 50], [200, 550]],
            "count_line": [[100, 400], [300, 400]],
            "stop_line": [[100, 300], [300, 300]],
            "signal_group": "main",
        }],
        "signals": {"mode": "manual", "groups": {"main": {"initial": "green"}}},
        "output": {"dir": "runs/test", "save_video": False},
    }
