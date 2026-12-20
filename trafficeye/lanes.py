"""Lane membership and directional line counting with hysteresis.

A crossing is only accepted when (a) the track's anchor moves from one side of the line to the
other by more than `deadband_px` (so box jitter around the line is ignored), (b) the new side is
held for `confirm_frames` consecutive observations, and (c) the crossing happens within the
segment's extent (plus a margin). Direction is "forward" when the anchor moves to the downstream
side defined by the lane's `direction` vector, "reverse" otherwise.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

from .config import LaneConfig
from .geometry import dist, point_in_polygon, projection_param, side_of_line
from .types import Point, Track


@dataclass
class _SideState:
    side: int = 0  # last confirmed side (-1/+1), 0 = unknown
    candidate: int = 0
    run: int = 0
    last_confirmed_pt: Point | None = None
    first_d: float | None = None  # signed distance to the line when the track was first seen


class LineCrossingDetector:
    """Detects confirmed crossings of one line segment for many tracks."""

    def __init__(self, a: Point, b: Point, downstream_ref: Point, deadband_px: float = 3.0,
                 confirm_frames: int = 2, margin: float = 0.15, min_displacement_px: float = 0.0,
                 direction_consistent: bool = False) -> None:
        self.a, self.b = a, b
        self.direction_consistent = direction_consistent
        self.min_displacement_px = min_displacement_px
        self.deadband_px = deadband_px
        self.confirm_frames = max(1, confirm_frames)
        self.margin = margin
        self.length = max(dist(a, b), 1e-9)
        ds = side_of_line(downstream_ref, a, b)
        if ds == 0:
            raise ValueError("direction end point lies on the line; cannot tell downstream side")
        self.downstream = 1 if ds > 0 else -1
        self._st: dict[int, _SideState] = {}

    def signed_distance(self, p: Point) -> float:
        return side_of_line(p, self.a, self.b) / self.length

    def side(self, p: Point) -> int:
        d = self.signed_distance(p)
        if abs(d) <= self.deadband_px:
            return 0
        return 1 if d > 0 else -1

    def update(self, track_id: int, p: Point) -> int:
        """Feed one anchor observation. Returns +1 forward crossing, -1 reverse crossing, 0 none."""
        st = self._st.setdefault(track_id, _SideState())
        d = self.signed_distance(p)
        if st.first_d is None:
            st.first_d = d
        s = self.side(p)
        if s == 0:
            return 0
        if st.side == 0:
            st.side, st.last_confirmed_pt = s, p
            return 0
        if s == st.side:
            st.candidate, st.run = 0, 0
            st.last_confirmed_pt = p
            return 0
        if s != st.candidate:
            st.candidate, st.run = s, 0
        st.run += 1
        if st.run < self.confirm_frames:
            return 0
        prev_pt = st.last_confirmed_pt or p
        st.side, st.candidate, st.run, st.last_confirmed_pt = s, 0, 0, p
        # where along the segment did it cross? use the midpoint of the jump
        mid = ((prev_pt[0] + p[0]) / 2.0, (prev_pt[1] + p[1]) / 2.0)
        t = projection_param(mid, self.a, self.b)
        if t < -self.margin or t > 1 + self.margin:
            return 0
        if abs(d - st.first_d) < self.min_displacement_px:  # e.g. a box jittering on the line
            return 0
        if self.direction_consistent and (d - st.first_d) * s <= 0:  # net travel since birth disagrees
            return 0
        return 1 if s == self.downstream else -1

    def has_passed(self, track_id: int) -> bool:
        st = self._st.get(track_id)
        return bool(st and st.side == self.downstream)

    def forget(self, track_id: int) -> None:
        self._st.pop(track_id, None)


@dataclass
class CountEvent:
    t: float
    lane: str
    track_id: int
    cls: str
    direction: str  # "forward" | "reverse"
    point: Point


@dataclass
class Lane:
    cfg: LaneConfig
    counter: LineCrossingDetector | None
    counted: set[tuple[int, str]] = field(default_factory=set)

    @property
    def name(self) -> str:
        return self.cfg.name

    def contains(self, p: Point) -> bool:
        return point_in_polygon(p, self.cfg.polygon)


class LaneCounter:
    """Per-lane, per-class, per-direction counts at each lane's count line."""

    def __init__(self, lanes: list[LaneConfig], deadband_px: float = 3.0, confirm_frames: int = 2,
                 flow_window_s: float = 60.0, min_displacement_px: float = 0.0,
                 direction_consistent: bool = False) -> None:
        self.lanes: list[Lane] = []
        for lc in lanes:
            det = None
            if lc.count_line is not None:
                det = LineCrossingDetector(lc.count_line[0], lc.count_line[1], lc.direction[1],
                                           deadband_px=deadband_px, confirm_frames=confirm_frames,
                                           min_displacement_px=min_displacement_px,
                                           direction_consistent=direction_consistent)
            self.lanes.append(Lane(lc, det))
        self.counts: dict[str, dict[str, dict[str, int]]] = {
            ln.name: {"forward": defaultdict(int), "reverse": defaultdict(int)} for ln in self.lanes}  # type: ignore[misc]
        self.flow_window_s = flow_window_s
        self._recent: dict[str, deque[float]] = {ln.name: deque() for ln in self.lanes}
        self.track_lane: dict[int, str] = {}

    def lane_of(self, p: Point) -> str | None:
        for ln in self.lanes:
            if ln.contains(p):
                return ln.name
        return None

    def update(self, t: float, tracks: list[Track]) -> list[CountEvent]:
        events: list[CountEvent] = []
        for tr in tracks:
            p = tr.anchor
            cur = self.lane_of(p)
            if cur is not None:
                self.track_lane[tr.track_id] = cur
            for ln in self.lanes:
                if ln.counter is None:
                    continue
                r = ln.counter.update(tr.track_id, p)
                if r == 0:
                    continue
                # attribute the crossing to this lane only if the track is (or just was) in it
                if cur != ln.name and self.track_lane.get(tr.track_id) != ln.name:
                    continue
                d = "forward" if r > 0 else "reverse"
                key = (tr.track_id, d)
                if key in ln.counted:
                    continue
                ln.counted.add(key)
                self.counts[ln.name][d][tr.cls] += 1
                if d == "forward":
                    self._recent[ln.name].append(t)
                events.append(CountEvent(t, ln.name, tr.track_id, tr.cls, d, p))
        for q in self._recent.values():
            while q and t - q[0] > self.flow_window_s:
                q.popleft()
        return events

    def flow_per_min(self, lane: str, t: float) -> float:
        """Forward crossings per minute over the last flow window (or the elapsed time if shorter)."""
        q = self._recent[lane]
        span = min(self.flow_window_s, max(t, 1e-6))
        return len(q) * 60.0 / span

    def totals(self) -> dict[str, dict[str, dict[str, int]]]:
        return {ln: {d: dict(c) for d, c in dd.items()} for ln, dd in self.counts.items()}

    def forget(self, track_id: int) -> None:
        self.track_lane.pop(track_id, None)
        for ln in self.lanes:
            if ln.counter:
                ln.counter.forget(track_id)
