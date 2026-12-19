"""Queue detection per lane: vehicles in the lane polygon that have been (nearly) stopped for a while."""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from .config import LaneConfig, QueueConfig
from .geometry import point_segment_distance
from .types import MOTOR_VEHICLES, Point, Track


@dataclass
class LaneQueue:
    vehicles: int
    length_m: float | None  # distance from the stop line to the farthest queued vehicle (calibrated only)


class QueueMonitor:
    def __init__(self, cfg: QueueConfig, lanes: list[LaneConfig], to_plane: Callable[[Point], Point],
                 calibrated: bool) -> None:
        self.cfg = cfg
        self.lanes = lanes
        self.to_plane = to_plane
        self.calibrated = calibrated
        # m/s when calibrated, else px/s
        self.thr = cfg.stop_speed_kmh / 3.6 if calibrated else cfg.stop_px_per_s
        self._slow_since: dict[int, float] = {}
        self._plane_stop = {ln.name: (to_plane(ln.stop_line[0]), to_plane(ln.stop_line[1]))
                            for ln in lanes if ln.stop_line is not None}
        self.current: dict[str, LaneQueue] = {ln.name: LaneQueue(0, None) for ln in lanes}
        # time occupancy: fraction of the last `occupancy_window_s` with >= 1 vehicle in the lane
        self._occ_hist: dict[str, deque[tuple[float, bool]]] = {ln.name: deque() for ln in lanes}
        self.occupancy: dict[str, float] = {ln.name: 0.0 for ln in lanes}

    def update(self, t: float, tracks: list[Track], lane_of_now: dict[int, str | None],
               vel: dict[int, tuple[float, float] | None]) -> dict[str, LaneQueue]:
        per_lane: dict[str, list[Track]] = {ln.name: [] for ln in self.lanes}
        present = {lane_of_now.get(tr.track_id) for tr in tracks if tr.cls in MOTOR_VEHICLES}
        for name, h in self._occ_hist.items():
            h.append((t, name in present))
            while h and t - h[0][0] > self.cfg.occupancy_window_s:
                h.popleft()
            self.occupancy[name] = sum(1 for _, o in h if o) / len(h)
        for tr in tracks:
            if tr.cls not in MOTOR_VEHICLES:
                continue
            v = vel.get(tr.track_id)
            if v is None:
                continue
            if math.hypot(v[0], v[1]) <= self.thr:
                since = self._slow_since.setdefault(tr.track_id, t)
            else:
                self._slow_since.pop(tr.track_id, None)
                continue
            lane = lane_of_now.get(tr.track_id)
            if lane is not None and t - since >= self.cfg.min_stopped_s:
                per_lane[lane].append(tr)
        out: dict[str, LaneQueue] = {}
        for name, trs in per_lane.items():
            length = None
            if self.calibrated and name in self._plane_stop and trs:
                a, b = self._plane_stop[name]
                length = max(point_segment_distance(self.to_plane(tr.anchor), a, b) for tr in trs)
            out[name] = LaneQueue(len(trs), None if length is None else round(length, 1))
        self.current = out
        return out

    def forget(self, track_id: int) -> None:
        self._slow_since.pop(track_id, None)
