"""Frame-by-frame traffic analytics: lanes, counts, speed, queues, signal rules, recommendation.

Pure python/numpy (OpenCV only for the optional colour signal detector), so it is unit-testable on a
CPU without a detector: feed it `Track` lists with timestamps.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import TrafficConfig
from .geometry import convex_hull, point_in_polygon, scale_polygon
from .lanes import CountEvent, LaneCounter
from .queueing import QueueMonitor
from .recommend import Recommendation, phase_map, recommend
from .rules import RedLightRule, RuleEvent, WrongWayRule
from .signals import SignalController
from .speed import Calibration, SpeedEstimator
from .stitch import TrackletStitcher
from .types import Point, Track

SPEED_BINS = list(range(0, 151, 10))  # km/h histogram edges; last bin is 140+


@dataclass
class FrameResult:
    t: float
    counts: list[CountEvent] = field(default_factory=list)
    rule_events: list[RuleEvent] = field(default_factory=list)
    speeds: dict[int, float] = field(default_factory=dict)
    lane_of: dict[int, str | None] = field(default_factory=dict)
    signals: dict[str, str] = field(default_factory=dict)
    tracks: list[Track] = field(default_factory=list)  # tracks after ignore-zone filtering


class TrafficAnalytics:
    def __init__(self, cfg: TrafficConfig, run_dir: Path | None = None, track_ttl_s: float = 3.0) -> None:
        self.cfg = cfg
        self.cal = (Calibration.from_points(cfg.calibration.image_points, cfg.calibration.world_points)
                    if cfg.calibration else None)
        calibrated = self.cal is not None
        self.to_plane = self.cal.to_world if self.cal else (lambda p: p)
        self.speed = SpeedEstimator(self.cal, cfg.speed.window_s, cfg.speed.min_span_s, cfg.speed.max_kmh,
                                    cfg.speed.smoothing, cfg.speed.method, cfg.speed.accel_std, cfg.speed.meas_std)
        c = cfg.counting
        self.lanes = LaneCounter(cfg.lanes, deadband_px=c.deadband_px, confirm_frames=c.confirm_frames,
                                 flow_window_s=cfg.recommend.flow_window_s, min_displacement_px=c.min_displacement_px,
                                 direction_consistent=c.direction_consistent)
        sc = cfg.stitching
        self.stitcher = (TrackletStitcher(sc.max_gap_s, sc.gate_h, sc.gate_growth, sc.size_ratio, sc.min_hist_sim)
                         if sc.enabled else None)
        self.signals = SignalController(cfg.signals, run_dir)
        self.red_rule = RedLightRule(cfg.rules.red_light, cfg.lanes, self.to_plane, calibrated)
        self.wrong_rule = WrongWayRule(cfg.rules.wrong_way, cfg.lanes, self.to_plane, calibrated)
        self.queues = QueueMonitor(cfg.queue, cfg.lanes, self.to_plane, calibrated)
        self.phases = phase_map(cfg.recommend, cfg.lanes)
        # speeds (and the metric wrong-way / queue logic) only where the calibration is trustworthy
        self.speed_zone = None
        if self.cal is not None:
            self.speed_zone = cfg.speed.zone or scale_polygon(convex_hull(cfg.calibration.image_points), 1.1)
        self.speed_hist = [0] * len(SPEED_BINS)
        self.speed_samples: list[float] = []
        self.class_totals: dict[str, int] = defaultdict(int)
        self.rule_totals: dict[str, int] = defaultdict(int)
        self.last_recommendation: Recommendation | None = None
        self._last_seen: dict[int, float] = {}
        self.track_ttl_s = track_ttl_s
        self.t = 0.0

    def _bin(self, kmh: float) -> int:
        return min(int(kmh // 10), len(SPEED_BINS) - 1)

    def update(self, t: float, tracks: list[Track], frame_bgr: np.ndarray | None = None) -> FrameResult:
        self.t = t
        if self.cfg.ignore_zones:
            tracks = [tr for tr in tracks if not any(point_in_polygon(tr.anchor, z) for z in self.cfg.ignore_zones)]
        if self.stitcher is not None:
            tracks = self.stitcher.update(t, tracks, frame_bgr)
        res = FrameResult(t)
        res.tracks = tracks
        res.signals = self.signals.update(t, frame_bgr)
        pos: dict[int, Point] = {}
        vel: dict[int, tuple[float, float] | None] = {}
        for tr in tracks:
            self._last_seen[tr.track_id] = t
            if self.speed_zone is not None and not point_in_polygon(tr.anchor, self.speed_zone):
                self.speed.forget(tr.track_id)  # restart the filter when it (re-)enters the zone
                continue
            kmh = self.speed.update(tr.track_id, t, tr.anchor)
            if kmh is not None:
                res.speeds[tr.track_id] = kmh
            vel[tr.track_id] = self.speed.velocity(tr.track_id)
            try:
                pos[tr.track_id] = self.to_plane(tr.anchor)
            except ValueError:
                pass
        res.counts = self.lanes.update(t, tracks)
        for tr in tracks:
            res.lane_of[tr.track_id] = self.lanes.lane_of(tr.anchor)
        sticky_lane = self.lanes.track_lane
        for ev in res.counts:
            if ev.direction == "forward":
                self.class_totals[ev.cls] += 1
            kmh = self.speed.speed_kmh(ev.track_id)
            if kmh is not None and ev.direction == "forward":
                self.speed_hist[self._bin(kmh)] += 1
                self.speed_samples.append(kmh)
        res.rule_events = self.red_rule.update(t, tracks, sticky_lane, self.signals)
        cur_lane = {k: v for k, v in res.lane_of.items() if v is not None}
        res.rule_events += self.wrong_rule.update(t, tracks, cur_lane, pos, vel)  # type: ignore[arg-type]
        for ev in res.rule_events:
            self.rule_totals[ev.type] += 1
        self.queues.update(t, tracks, res.lane_of, vel)
        self._expire(t)
        return res

    def _expire(self, t: float) -> None:
        for tid in [k for k, v in self._last_seen.items() if t - v > self.track_ttl_s]:
            self._last_seen.pop(tid, None)
            self.speed.forget(tid)
            self.lanes.forget(tid)
            self.red_rule.forget(tid)
            self.wrong_rule.forget(tid)
            self.queues.forget(tid)

    def recommendation(self) -> Recommendation | None:
        if not self.cfg.recommend.enabled or not self.phases:
            return None
        q = {k: v.vehicles for k, v in self.queues.current.items()}
        f = {ln.name: self.lanes.flow_per_min(ln.name, self.t) for ln in self.lanes.lanes}
        self.last_recommendation = recommend(self.cfg.recommend, self.phases, q, f)
        return self.last_recommendation

    def snapshot(self) -> dict[str, Any]:
        """JSON-serialisable state for the dashboard."""
        rec = self.recommendation()
        speeds = self.speed_samples
        return {
            "t": round(self.t, 2),
            "calibrated": self.cal is not None,
            "counts": self.lanes.totals(),
            "class_totals": dict(self.class_totals),
            "rule_totals": dict(self.rule_totals),
            "queues": {k: {"vehicles": v.vehicles, "length_m": v.length_m} for k, v in self.queues.current.items()},
            "occupancy_pct": {k: round(100 * v, 1) for k, v in self.queues.occupancy.items()},
            "flow_per_min": {ln.name: round(self.lanes.flow_per_min(ln.name, self.t), 1) for ln in self.lanes.lanes},
            "signals": dict(self.signals.state),
            "signal_mode": self.signals.mode,
            "speed_hist": {"edges_kmh": SPEED_BINS, "counts": list(self.speed_hist)},
            "speed_stats": ({"n": len(speeds), "median_kmh": round(float(np.median(speeds)), 1),
                             "p85_kmh": round(float(np.percentile(speeds, 85)), 1)} if speeds else {"n": 0}),
            "recommendation": (None if rec is None else
                               {"green_s": rec.green_s, "demand": rec.demand, "cycle_s": rec.cycle_s,
                                "flow_ratio": rec.flow_ratio, "method": rec.method, "note": rec.note}),
        }
