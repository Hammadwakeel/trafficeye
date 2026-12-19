from __future__ import annotations

import math

import numpy as np
import pytest

from trafficeye.speed import Calibration, SpeedEstimator, apply_homography, fit_homography


def _camera_h() -> np.ndarray:
    """A plausible road->image homography (pinhole camera looking down a road at ~25 degrees)."""
    f, cx, cy = 1000.0, 960.0, 540.0
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    pitch = math.radians(25)
    # world: X right, Y forward along the road, Z up; camera 8 m high
    r = np.array([[1, 0, 0],
                  [0, -math.sin(pitch), -math.cos(pitch)],
                  [0, math.cos(pitch), -math.sin(pitch)]])
    c = np.array([0, 0, 8.0])
    t = -r @ c
    # plane Z=0: [X, Y, 1] -> K [r1 r2 t]
    h = k @ np.c_[r[:, 0], r[:, 1], t]
    return h / h[2, 2]


def test_fit_homography_recovers_exact_mapping() -> None:
    w2i = _camera_h()
    world = [(-1.75, 10), (1.75, 10), (1.75, 40), (-1.75, 40)]
    img = [apply_homography(w2i, p) for p in world]
    cal = Calibration.from_points(img, world)
    for p, w in zip(img, world):
        q = cal.to_world(p)
        assert math.hypot(q[0] - w[0], q[1] - w[1]) < 1e-6
    # a point not used for fitting
    probe_w = (0.5, 25.0)
    q = cal.to_world(apply_homography(w2i, probe_w))
    assert math.hypot(q[0] - probe_w[0], q[1] - probe_w[1]) < 1e-6


def test_degenerate_points_rejected() -> None:
    with pytest.raises(ValueError):
        fit_homography([(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 0), (1, 1), (2, 2), (3, 3)])


@pytest.mark.parametrize("kmh", [20.0, 50.0, 100.0])
def test_speed_of_vehicle_at_constant_speed(kmh: float) -> None:
    w2i = _camera_h()
    world = [(-1.75, 10), (1.75, 10), (1.75, 40), (-1.75, 40)]
    cal = Calibration.from_points([apply_homography(w2i, p) for p in world], world)
    est = SpeedEstimator(cal, window_s=1.0, min_span_s=0.4, smoothing=0.0)
    v = kmh / 3.6
    fps = 25.0
    last = None
    for i in range(50):
        t = i / fps
        y = 12.0 + v * t
        last = est.update(1, t, apply_homography(w2i, (0.0, y)))
    assert last is not None
    assert abs(last - kmh) / kmh < 1e-6


def test_speed_with_pixel_jitter_is_bounded() -> None:
    """2 px Gaussian jitter on the anchor -> error stays small after the 1 s window fit."""
    rng = np.random.default_rng(0)
    w2i = _camera_h()
    world = [(-1.75, 10), (1.75, 10), (1.75, 40), (-1.75, 40)]
    cal = Calibration.from_points([apply_homography(w2i, p) for p in world], world)
    est = SpeedEstimator(cal, window_s=1.0, min_span_s=0.4, smoothing=0.5)
    kmh, fps = 50.0, 25.0
    vals = []
    for i in range(75):
        t = i / fps
        x, y = apply_homography(w2i, (0.0, 12.0 + kmh / 3.6 * t))
        s = est.update(1, t, (x + rng.normal(0, 2), y + rng.normal(0, 2)))
        if s is not None and t > 1.0:
            vals.append(s)
    assert vals and abs(np.median(vals) - kmh) / kmh < 0.05


def test_uncalibrated_reports_no_kmh_but_has_velocity() -> None:
    est = SpeedEstimator(None)
    for i in range(30):
        assert est.update(1, i / 10, (100.0, 100.0 + 10 * i)) is None
    v = est.velocity(1)
    assert v is not None and abs(v[1] - 100.0) < 1e-6


def test_implausible_speed_rejected() -> None:
    cal = Calibration(np.eye(3))  # 1 px = 1 m
    est = SpeedEstimator(cal, max_kmh=200, smoothing=0.0)
    for i in range(10):
        est.update(1, i * 0.1, (0.0, i * 1.0))  # 10 m/s = 36 km/h
    good = est.speed_kmh(1)
    assert good is not None and abs(good - 36.0) < 1e-6
    for i in range(10, 13):
        est.update(1, i * 0.1, (0.0, 1000.0 * i))  # teleport (ID switch)
    assert est.speed_kmh(1) == good


@pytest.mark.parametrize("kmh", [30.0, 80.0])
def test_kalman_speed_with_jitter(kmh: float) -> None:
    rng = np.random.default_rng(1)
    w2i = _camera_h()
    world = [(-1.75, 10), (1.75, 10), (1.75, 40), (-1.75, 40)]
    cal = Calibration.from_points([apply_homography(w2i, p) for p in world], world)
    est = SpeedEstimator(cal, method="kalman", accel_std=2.0, meas_std=0.3, min_span_s=0.5)
    vals = []
    for i in range(75):
        t = i / 25.0
        x, y = apply_homography(w2i, (0.0, 12.0 + kmh / 3.6 * t))
        s = est.update(1, t, (x + rng.normal(0, 1.5), y + rng.normal(0, 1.5)))
        if s is not None and t > 1.5:
            vals.append(s)
    assert vals and abs(np.median(vals) - kmh) / kmh < 0.05
