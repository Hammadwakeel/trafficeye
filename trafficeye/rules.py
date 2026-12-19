"""Stop-line (red-light) and wrong-way rules with persistence.

Both rules work in "plane" coordinates: metres on the road if a calibration exists, otherwise
pixels (thresholds switch to their `_px` variants). The red-light rule fires once per track when a
vehicle that was observed *before* the stop line is observed *past* it while its signal group has
been red for at least `grace_s`; the state is sampled at the first frame past the line, and the
crossing is only confirmed after `confirm_frames` frames past the line and `min_past_*` travel, so
box jitter at the line cannot trigger it. Yellow is never a violation.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import LaneConfig, RedLightRuleConfig, WrongWayRuleConfig
from .geometry import normalize, point_segment_distance, projection_param, side_of_line
from .signals import SignalController
from .types import Point, Track


@dataclass
class RuleEvent:
    t: float
    type: str  # "red_light" | "wrong_way"
    lane: str
    track_id: int
    cls: str
    detail: dict[str, float | str | None] = field(default_factory=dict)


@dataclass
class _Pending:
    t_cross: float
    red_for: float | None
    state: str
    frames: int = 1


class RedLightRule:
    def __init__(self, cfg: RedLightRuleConfig, lanes: list[LaneConfig],
                 to_plane: Callable[[Point], Point], calibrated: bool) -> None:
        self.cfg = cfg
        self.lanes = [ln for ln in lanes if ln.stop_line is not None and ln.signal_group is not None]
        self.to_plane = to_plane
        self.min_past = cfg.min_past_m if calibrated else cfg.min_past_px
        self.classes = set(cfg.classes)
        self._seen_upstream: set[tuple[str, int]] = set()
        self._pending: dict[tuple[str, int], _Pending] = {}
        self._fired: set[int] = set()
        self._down: dict[str, int] = {}
        self._plane_line: dict[str, tuple[Point, Point]] = {}
        for ln in self.lanes:
            a, b = ln.stop_line  # type: ignore[misc]
            s = side_of_line(ln.direction[1], a, b)
            if s == 0:
                raise ValueError(f"lane {ln.name}: direction end point lies on the stop line")
            self._down[ln.name] = 1 if s > 0 else -1
            self._plane_line[ln.name] = (to_plane(a), to_plane(b))

    def update(self, t: float, tracks: list[Track], lane_of: dict[int, str],
               signals: SignalController) -> list[RuleEvent]:
        if not self.cfg.enabled:
            return []
        out: list[RuleEvent] = []
        for tr in tracks:
            if tr.cls not in self.classes or tr.track_id in self._fired:
                continue
            p = tr.anchor
            for ln in self.lanes:
                key = (ln.name, tr.track_id)
                if lane_of.get(tr.track_id) != ln.name and key not in self._pending:
                    continue
                a, b = ln.stop_line  # type: ignore[misc]
                tpar = projection_param(p, a, b)
                if tpar < -0.15 or tpar > 1.15:
                    continue
                side = side_of_line(p, a, b) * self._down[ln.name]
                if side < 0:
                    self._seen_upstream.add(key)
                    self._pending.pop(key, None)  # moved back before the line: jitter, reset
                    continue
                if key not in self._seen_upstream:
                    continue
                pend = self._pending.get(key)
                if pend is None:
                    self._pending[key] = _Pending(t, signals.red_for(ln.signal_group, t),
                                                  signals.state.get(ln.signal_group or "", "unknown"))
                    continue
                pend.frames += 1
                pa, pb = self._plane_line[ln.name]
                past = point_segment_distance(self.to_plane(p), pa, pb)
                if pend.frames < self.cfg.confirm_frames or past < self.min_past:
                    continue
                self._pending.pop(key, None)
                self._seen_upstream.discard(key)
                if pend.red_for is not None and pend.red_for >= self.cfg.grace_s:
                    self._fired.add(tr.track_id)
                    out.append(RuleEvent(pend.t_cross, "red_light", ln.name, tr.track_id, tr.cls,
                                         {"red_for_s": round(pend.red_for, 2), "signal_group": ln.signal_group}))
        return out

    def forget(self, track_id: int) -> None:
        for ln in self.lanes:
            self._pending.pop((ln.name, track_id), None)
            self._seen_upstream.discard((ln.name, track_id))


class WrongWayRule:
    def __init__(self, cfg: WrongWayRuleConfig, lanes: list[LaneConfig],
                 to_plane: Callable[[Point], Point], calibrated: bool) -> None:
        self.cfg = cfg
        self.lanes = {ln.name: ln for ln in lanes}
        self.min_dist = cfg.min_distance_m if calibrated else cfg.min_distance_px
        self.min_speed = 1.0 if calibrated else 15.0  # m/s or px/s: ignore near-stationary jitter
        self.classes = set(cfg.classes)
        self.dir: dict[str, Point] = {}
        self.img_dir: dict[str, Point] = {}
        for ln in lanes:
            ia, ib = ln.direction
            self.img_dir[ln.name] = normalize((ib[0] - ia[0], ib[1] - ia[1]))
            a, b = to_plane(ln.direction[0]), to_plane(ln.direction[1])
            self.dir[ln.name] = normalize((b[0] - a[0], b[1] - a[1]))
        self._since: dict[int, tuple[float, Point, Point, Point]] = {}
        self._fired: set[int] = set()

    def update(self, t: float, tracks: list[Track], lane_of: dict[int, str], pos: dict[int, Point],
               vel: dict[int, tuple[float, float] | None]) -> list[RuleEvent]:
        if not self.cfg.enabled:
            return []
        out: list[RuleEvent] = []
        for tr in tracks:
            tid = tr.track_id
            if tr.cls not in self.classes or tid in self._fired:
                continue
            lane = lane_of.get(tid)
            v = vel.get(tid)
            if lane is None or v is None or tid not in pos:
                continue
            sp = math.hypot(v[0], v[1])
            d = self.dir[lane]
            cos = (v[0] * d[0] + v[1] * d[1]) / sp if sp > 0 else 0.0
            if sp < self.min_speed or cos > self.cfg.cos_threshold:
                self._since.pop(tid, None)
                continue
            if tid not in self._since:
                self._since[tid] = (t, pos[tid], tr.center, tr.anchor)
                continue
            t0, p0, c0, a0 = self._since[tid]
            p1 = pos[tid]
            back = -((p1[0] - p0[0]) * d[0] + (p1[1] - p0[1]) * d[1])  # travel against the lane direction
            # occlusion guard: a box whose bottom edge jumps (partial occlusion, box growth) fakes backward
            # motion of the anchor (the centre then moves only about half as far). Require rigid motion: the
            # box centre moves against the lane by >= 75% of the anchor's image displacement and by >= half
            # a box height.
            idr = self.img_dir[lane]
            c1, a1 = tr.center, tr.anchor
            back_c = -((c1[0] - c0[0]) * idr[0] + (c1[1] - c0[1]) * idr[1])
            back_a = -((a1[0] - a0[0]) * idr[0] + (a1[1] - a0[1]) * idr[1])
            rigid = back_c >= 0.75 * back_a and back_c >= 0.5 * (tr.y2 - tr.y1)
            if t - t0 >= self.cfg.min_duration_s and back >= self.min_dist and rigid:
                self._fired.add(tid)
                out.append(RuleEvent(t, "wrong_way", lane, tid, tr.cls,
                                     {"cos": round(cos, 3), "distance": round(back, 2),
                                      "duration_s": round(t - t0, 2)}))
        return out

    def forget(self, track_id: int) -> None:
        self._since.pop(track_id, None)
