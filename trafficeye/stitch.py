"""Online tracklet stitching: re-attach a new tracker ID to a recently lost track.

Trackers fragment a vehicle into several IDs when it is occluded (a bus passes in front), when the
detector misses it for longer than the tracker's buffer, or in dense queues. Each fragment that crosses
a count line is counted again. The stitcher keeps every lost track for `max_gap_s` and, when a new ID is
born, matches it to the lost track whose constant-velocity prediction is closest, inside a gate that
scales with the box size and the gap. Matched IDs are rewritten to the old (canonical) ID, so the line
counters, speed filters and rules see one continuous track. Optional appearance check: cosine similarity
of HSV colour histograms of the box (needs the frame).

Matching is one-to-one and greedy by normalised distance. Pure python, O(lost x born) per frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .types import Track


@dataclass
class _Lost:
    tid: int  # canonical id
    t: float  # last time seen
    anchor: tuple[float, float]
    vel: tuple[float, float]  # px/s
    w: float
    h: float
    cls: str
    hist: np.ndarray | None = None


@dataclass
class _Hist:
    pts: list[tuple[float, float, float]] = field(default_factory=list)  # (t, x, y) of the anchor


def color_hist(frame: np.ndarray, tr: Track, bins: int = 8) -> np.ndarray | None:
    """Normalised hue-saturation histogram of the central part of the box (None if the box is empty)."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = tr.x1, tr.y1, tr.x2, tr.y2
    dx, dy = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
    xa, ya, xb, yb = int(max(0, x1 + dx)), int(max(0, y1 + dy)), int(min(w, x2 - dx)), int(min(h, y2 - dy))
    if xb - xa < 4 or yb - ya < 4:
        return None
    hsv = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256]).ravel()
    n = float(np.linalg.norm(hist))
    return hist / n if n > 0 else None


class TrackletStitcher:
    def __init__(self, max_gap_s: float = 2.5, gate_h: float = 1.0, gate_growth: float = 0.5,
                 size_ratio: float = 1.8, min_hist_sim: float = 0.0, vel_window_s: float = 0.6) -> None:
        """
        max_gap_s: how long a lost track may be re-attached.
        gate_h: gate radius in box heights at zero gap; grows by gate_growth box heights per second of gap.
        size_ratio: max ratio between the old and new box width / height.
        min_hist_sim: minimum colour-histogram cosine similarity (0 = appearance not used).
        """
        self.max_gap_s = max_gap_s
        self.gate_h = gate_h
        self.gate_growth = gate_growth
        self.size_ratio = size_ratio
        self.min_hist_sim = min_hist_sim
        self.vel_window_s = vel_window_s
        self.alias: dict[int, int] = {}  # tracker id -> canonical id
        self._active: dict[int, Track] = {}  # canonical id -> last box
        self._hist: dict[int, _Hist] = {}
        self._app: dict[int, np.ndarray] = {}
        self._lost: dict[int, _Lost] = {}
        self._seen_raw: set[int] = set()
        self._last_t: dict[int, float] = {}
        self.n_stitched = 0

    def _velocity(self, cid: int) -> tuple[float, float]:
        pts = self._hist.get(cid)
        if not pts or len(pts.pts) < 2:
            return (0.0, 0.0)
        t1, x1, y1 = pts.pts[-1]
        t0, x0, y0 = next(((t, x, y) for t, x, y in pts.pts if t1 - t <= self.vel_window_s), pts.pts[0])
        dt = t1 - t0
        return ((x1 - x0) / dt, (y1 - y0) / dt) if dt > 1e-6 else (0.0, 0.0)

    def update(self, t: float, tracks: list[Track], frame: np.ndarray | None = None) -> list[Track]:
        """Return the tracks with stitched (canonical) IDs."""
        born = [tr for tr in tracks if tr.track_id not in self._seen_raw]
        # 1. re-attach new IDs to lost tracks
        if born and self._lost:
            cands = []
            for tr in born:
                hist = color_hist(frame, tr) if (frame is not None and self.min_hist_sim > 0) else None
                for lo in self._lost.values():
                    gap = t - lo.t
                    if gap <= 0 or gap > self.max_gap_s:
                        continue
                    w, h = tr.x2 - tr.x1, tr.y2 - tr.y1
                    if not (1 / self.size_ratio <= w / max(lo.w, 1e-6) <= self.size_ratio
                            and 1 / self.size_ratio <= h / max(lo.h, 1e-6) <= self.size_ratio):
                        continue
                    px, py = lo.anchor[0] + lo.vel[0] * gap, lo.anchor[1] + lo.vel[1] * gap
                    ax, ay = tr.anchor
                    dist = ((ax - px) ** 2 + (ay - py) ** 2) ** 0.5
                    gate = max(lo.h, h) * (self.gate_h + self.gate_growth * gap)
                    if dist > gate:
                        continue
                    if self.min_hist_sim > 0:
                        if hist is None or lo.hist is None or float(hist @ lo.hist) < self.min_hist_sim:
                            continue
                    cands.append((dist / gate, tr.track_id, lo.tid))
            used_new: set[int] = set()
            used_old: set[int] = set()
            for _, new, old in sorted(cands):
                if new in used_new or old in used_old:
                    continue
                used_new.add(new)
                used_old.add(old)
                self.alias[new] = old
                self._lost.pop(old, None)
                self.n_stitched += 1
        for tr in born:
            self._seen_raw.add(tr.track_id)
        # 2. rewrite IDs, update histories
        out: list[Track] = []
        present: set[int] = set()
        raw_ids = {tr.track_id for tr in tracks}
        for tr in tracks:
            cid = self.alias.get(tr.track_id, tr.track_id)
            # the tracker revived the old ID itself (still inside its own buffer) or both are visible:
            # the old ID keeps its identity and the new ID becomes a separate track again
            if cid != tr.track_id and (cid in raw_ids or cid in present):
                cid = tr.track_id
                self.alias.pop(tr.track_id, None)
            present.add(cid)
            ntr = tr if cid == tr.track_id else Track(track_id=cid, x1=tr.x1, y1=tr.y1, x2=tr.x2, y2=tr.y2,
                                                       cls=tr.cls, conf=tr.conf)
            out.append(ntr)
            self._active[cid] = ntr
            self._last_t[cid] = t
            hh = self._hist.setdefault(cid, _Hist())
            hh.pts.append((t, *ntr.anchor))
            if len(hh.pts) > 64:
                del hh.pts[:-64]
            if frame is not None and self.min_hist_sim > 0 and (len(hh.pts) % 5 == 1 or cid not in self._app):
                h_ = color_hist(frame, ntr)
                if h_ is not None:
                    self._app[cid] = h_
        # 3. tracks that disappeared this frame become "lost"
        for cid in [c for c in self._active if c not in present]:
            tr = self._active.pop(cid)
            self._lost[cid] = _Lost(cid, self._last_t.get(cid, t), tr.anchor, self._velocity(cid),
                                    tr.x2 - tr.x1, tr.y2 - tr.y1, tr.cls, self._app.get(cid))
        for cid in [c for c, lo in self._lost.items() if t - lo.t > self.max_gap_s]:
            self._lost.pop(cid)
            self._hist.pop(cid, None)
            self._app.pop(cid, None)
            self._last_t.pop(cid, None)
        return out
