"""Traffic-light state input. Three interchangeable providers:

* ``schedule`` - fixed-time plan from the config (cycle of (state, seconds) phases + offset), evaluated
  on the video clock. Use when the controller's timing plan is known (or for simulations).
* ``manual``   - state set through the REST API (``POST /api/signal``) or a controller integration that
  writes ``signal_override.json`` in the run directory.
* ``color``    - simple colour detection in a configured image ROI around the signal head: pixels that
  are bright and saturated are classified by HSV hue into red / yellow / green; the dominant colour
  above ``min_fraction`` of the ROI wins and must persist ``persist_frames`` frames. This is a
  heuristic for a clearly visible, unoccluded signal head, not a trained classifier.

The controller also tracks *when* each group turned red, which the red-light rule needs.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .config import ColorDetectConfig, SignalGroupConfig, SignalsConfig

log = logging.getLogger(__name__)


def schedule_state(schedule: list[tuple[str, float]], offset_s: float, t: float) -> str:
    cycle = sum(d for _, d in schedule)
    if cycle <= 0:
        return "unknown"
    x = (t + offset_s) % cycle
    for state, d in schedule:
        if x < d:
            return state
        x -= d
    return schedule[-1][0]


def classify_light_hsv(hsv: np.ndarray, cfg: ColorDetectConfig) -> tuple[str, dict[str, float]]:
    """Classify an HSV ROI (OpenCV convention: H 0-179, S/V 0-255) as red/yellow/green/unknown."""
    h = hsv[..., 0].astype(np.int32)
    s = hsv[..., 1].astype(np.int32)
    v = hsv[..., 2].astype(np.int32)
    lit = (v >= cfg.min_value) & (s >= cfg.min_saturation)
    n = max(1, h.size)
    frac = {
        "red": float(np.count_nonzero(lit & ((h <= 8) | (h >= 165)))) / n,
        "yellow": float(np.count_nonzero(lit & (h >= 15) & (h <= 35))) / n,
        "green": float(np.count_nonzero(lit & (h >= 45) & (h <= 100))) / n,
    }
    best = max(frac, key=lambda k: frac[k])
    return (best if frac[best] >= cfg.min_fraction else "unknown"), frac


class SignalController:
    """Holds the current state of every signal group and the time each group last turned red."""

    def __init__(self, cfg: SignalsConfig, run_dir: Path | None = None) -> None:
        self.cfg = cfg
        self.mode = cfg.mode
        self.groups: dict[str, SignalGroupConfig] = cfg.groups
        self.state: dict[str, str] = {g: c.initial for g, c in self.groups.items()}
        self.red_since: dict[str, float | None] = {g: None for g in self.groups}
        self._cand: dict[str, tuple[str, int]] = {}
        self.scores: dict[str, dict[str, float]] = {}
        self.override_path = (run_dir / "signal_override.json") if run_dir else None
        self._override_mtime = 0.0

    def _set(self, g: str, s: str, t: float) -> None:
        if s == "red" and self.state.get(g) != "red":
            self.red_since[g] = t
        elif s != "red":
            self.red_since[g] = None
        self.state[g] = s

    def set_manual(self, group: str, state: str, t: float) -> None:
        if group not in self.groups:
            raise KeyError(group)
        self._set(group, state, t)

    def _poll_override(self, t: float) -> None:
        p = self.override_path
        if p is None or not p.exists():
            return
        try:
            m = p.stat().st_mtime
            if m == self._override_mtime:
                return
            self._override_mtime = m
            data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
            for g, s in data.items():
                if g in self.groups and s in ("red", "yellow", "green", "unknown"):
                    self._set(g, s, t)
        except (OSError, ValueError) as e:
            log.warning("could not read signal override %s: %s", p, e)

    def update(self, t: float, frame_bgr: np.ndarray | None = None) -> dict[str, str]:
        if self.mode == "schedule":
            for g, c in self.groups.items():
                self._set(g, schedule_state(c.schedule, c.offset_s, t), t)
        elif self.mode == "manual":
            self._poll_override(t)
        elif self.mode == "color" and frame_bgr is not None:
            import cv2

            for g, c in self.groups.items():
                assert c.roi is not None
                x1, y1, x2, y2 = c.roi
                roi = frame_bgr[max(0, y1):y2, max(0, x1):x2]
                if roi.size == 0:
                    continue
                s, frac = classify_light_hsv(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), self.cfg.color)
                self.scores[g] = frac
                cs, n = self._cand.get(g, (s, 0))
                n = n + 1 if cs == s else 1
                self._cand[g] = (s, n)
                if n >= self.cfg.color.persist_frames and s != self.state.get(g):
                    self._set(g, s, t)
        return dict(self.state)

    def red_for(self, group: str | None, t: float) -> float | None:
        """Seconds the group has been red at time t, or None if it is not red / unknown."""
        if group is None:
            return None
        since = self.red_since.get(group)
        if since is None or self.state.get(group) != "red":
            return None
        return t - since
