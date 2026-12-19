"""Homography-based ground-plane speed estimation.

Method
------
1. Calibration: >= 4 image points with known road-plane coordinates in metres (e.g. lane-marking
   corners) give a 3x3 homography H (normalised DLT, least squares for > 4 points).
2. Each track's anchor (bottom-centre of its box, i.e. roughly where the vehicle touches the road)
   is mapped to metres with H at every frame, with the frame timestamp.
3. Speed = magnitude of the least-squares velocity fitted to the positions in the last
   `window_s` seconds (needs at least `min_span_s` of history), optionally EMA-smoothed.

Error sources (see README "Speed estimation accuracy"): calibration error of the reference
distances, the flat-road assumption, the box bottom not being the exact ground-contact point
(it moves with vehicle height/pose and with detector jitter), and timestamp error. The relative
speed error equals the relative distance error of the calibration over the measured stretch, so the
held-out distance checks reported by `trafficeye calibrate` bound the systematic part.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .types import Point


def _normalise(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = math.sqrt(2) / d if d > 0 else 1.0
    t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    ph = np.c_[pts, np.ones(len(pts))] @ t.T
    return ph, t


def fit_homography(src: Sequence[Point], dst: Sequence[Point]) -> np.ndarray:
    """Homography H with dst ~ H @ src (normalised DLT). Needs >= 4 non-degenerate points."""
    s = np.asarray(src, dtype=float)
    d = np.asarray(dst, dtype=float)
    if s.shape != d.shape or s.shape[0] < 4 or s.shape[1] != 2:
        raise ValueError("need >= 4 matching 2D points")
    sh, ts = _normalise(s)
    dh, td = _normalise(d)
    rows = []
    for (x, y, _), (u, v, _) in zip(sh, dh):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    a = np.asarray(rows)
    _, sv, vt = np.linalg.svd(a)
    if sv[-2] < 1e-9 * sv[0]:
        raise ValueError("degenerate calibration points (collinear?)")
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ hn @ ts
    return h / h[2, 2]


def apply_homography(h: np.ndarray, p: Point) -> Point:
    v = h @ np.array([p[0], p[1], 1.0])
    if abs(v[2]) < 1e-12:
        raise ValueError("point maps to infinity (above the horizon?)")
    return (float(v[0] / v[2]), float(v[1] / v[2]))


@dataclass
class Calibration:
    """Image (pixels) -> road plane (metres)."""

    h: np.ndarray

    @classmethod
    def from_points(cls, image_points: Sequence[Point], world_points: Sequence[Point]) -> Calibration:
        return cls(fit_homography(image_points, world_points))

    def to_world(self, p: Point) -> Point:
        return apply_homography(self.h, p)

    def distance_m(self, a: Point, b: Point) -> float:
        wa, wb = self.to_world(a), self.to_world(b)
        return math.hypot(wa[0] - wb[0], wa[1] - wb[1])

    def reprojection_errors_m(self, image_points: Sequence[Point], world_points: Sequence[Point]) -> list[float]:
        out = []
        for p, w in zip(image_points, world_points):
            q = self.to_world(p)
            out.append(math.hypot(q[0] - w[0], q[1] - w[1]))
        return out


def fit_velocity(samples: Sequence[tuple[float, float, float]]) -> tuple[float, float]:
    """Least-squares (vx, vy) in units/s from (t, x, y) samples."""
    t = np.array([s[0] for s in samples])
    x = np.array([s[1] for s in samples])
    y = np.array([s[2] for s in samples])
    tc = t - t.mean()
    den = float((tc * tc).sum())
    if den <= 0:
        return (0.0, 0.0)
    return (float((tc * (x - x.mean())).sum() / den), float((tc * (y - y.mean())).sum() / den))


class KalmanCV:
    """Constant-velocity Kalman filter on the road plane, state [x, y, vx, vy]."""

    def __init__(self, t: float, x: float, y: float, accel_std: float, meas_std: float) -> None:
        self.t = t
        self.s = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([meas_std ** 2, meas_std ** 2, 100.0, 100.0])
        self.q = accel_std ** 2
        self.R = np.eye(2) * meas_std ** 2
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def update(self, t: float, x: float, y: float) -> None:
        dt = max(t - self.t, 1e-3)
        self.t = t
        f = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.s = f @ self.s
        self.P = f @ self.P @ f.T + g @ g.T * self.q
        innov = np.array([x, y]) - self.H @ self.s
        sm = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(sm)
        self.s = self.s + k @ innov
        self.P = (np.eye(4) - k @ self.H) @ self.P

    @property
    def velocity(self) -> tuple[float, float]:
        return (float(self.s[2]), float(self.s[3]))


class SpeedEstimator:
    """Per-track speed in km/h from timestamped anchor positions (Kalman filter or windowed LS fit)."""

    def __init__(self, calibration: Calibration | None, window_s: float = 1.0, min_span_s: float = 0.4,
                 max_kmh: float = 250.0, smoothing: float = 0.5, method: str = "window",
                 accel_std: float = 3.0, meas_std: float = 0.5) -> None:
        if method not in ("window", "kalman"):
            raise ValueError("speed method must be 'window' or 'kalman'")
        self.method = method
        self.accel_std = accel_std
        self.meas_std = meas_std
        self._kf: dict[int, KalmanCV] = {}
        self._t0: dict[int, float] = {}
        self.cal = calibration
        self.window_s = window_s
        self.min_span_s = min_span_s
        self.max_kmh = max_kmh
        self.smoothing = smoothing
        self._hist: dict[int, deque[tuple[float, float, float]]] = {}
        self._kmh: dict[int, float] = {}
        self._vel: dict[int, tuple[float, float]] = {}

    @property
    def calibrated(self) -> bool:
        return self.cal is not None

    def update(self, track_id: int, t: float, anchor: Point) -> float | None:
        """Add one observation; return the current speed estimate in km/h (None if not yet known).

        Without a calibration the 'speed' is in pixels/s and is not reported as km/h (returns None),
        but the pixel velocity is still available through `velocity()` for queue/wrong-way logic.
        """
        try:
            x, y = self.cal.to_world(anchor) if self.cal else anchor
        except ValueError:
            return self._kmh.get(track_id)
        if self.method == "kalman":
            return self._update_kalman(track_id, t, x, y)
        hist = self._hist.setdefault(track_id, deque())
        hist.append((t, x, y))
        while hist and t - hist[0][0] > self.window_s:
            hist.popleft()
        if len(hist) < 3 or hist[-1][0] - hist[0][0] < self.min_span_s:
            return self._kmh.get(track_id)
        vx, vy = fit_velocity(hist)
        self._vel[track_id] = (vx, vy)
        if self.cal is None:
            return None
        kmh = math.hypot(vx, vy) * 3.6
        if kmh > self.max_kmh:  # implausible (ID switch or box jump): keep the previous value
            return self._kmh.get(track_id)
        prev = self._kmh.get(track_id)
        if prev is not None and self.smoothing > 0:
            kmh = self.smoothing * prev + (1 - self.smoothing) * kmh
        self._kmh[track_id] = kmh
        return kmh

    def _update_kalman(self, track_id: int, t: float, x: float, y: float) -> float | None:
        kf = self._kf.get(track_id)
        if kf is None:
            self._kf[track_id] = KalmanCV(t, x, y, self.accel_std, self.meas_std)
            self._t0[track_id] = t
            return None
        prev = self._kmh.get(track_id)
        kf.update(t, x, y)
        if t - self._t0[track_id] < self.min_span_s:
            return prev
        vx, vy = kf.velocity
        self._vel[track_id] = (vx, vy)
        if self.cal is None:
            return None
        kmh = math.hypot(vx, vy) * 3.6
        if kmh > self.max_kmh:
            return prev
        self._kmh[track_id] = kmh
        return kmh

    def speed_kmh(self, track_id: int) -> float | None:
        return self._kmh.get(track_id)

    def velocity(self, track_id: int) -> tuple[float, float] | None:
        """Last fitted velocity: m/s on the road plane if calibrated, else pixels/s."""
        return self._vel.get(track_id)

    def forget(self, track_id: int) -> None:
        self._hist.pop(track_id, None)
        self._kmh.pop(track_id, None)
        self._vel.pop(track_id, None)
        self._kf.pop(track_id, None)
        self._t0.pop(track_id, None)
