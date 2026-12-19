from __future__ import annotations

from conftest import box_at

from trafficeye.analytics import TrafficAnalytics
from trafficeye.config import parse_config


def _drive(an: TrafficAnalytics, tid: int, ys, t0: float, dt: float = 0.1, x: float = 200, cls: str = "car"):
    events = []
    t = t0
    for y in ys:
        events += an.update(t, [box_at(tid, x, y, cls)]).rule_events
        t += dt
    return events, t


def _set(an: TrafficAnalytics, state: str, t: float) -> None:
    an.signals.set_manual("main", state, t)


def test_red_light_violation_fires_once(base_raw) -> None:
    an = TrafficAnalytics(parse_config(base_raw))
    _set(an, "red", 0.0)
    ev, _ = _drive(an, 1, range(250, 380, 10), t0=1.0)
    assert [e.type for e in ev] == ["red_light"]
    assert ev[0].lane == "L1" and ev[0].track_id == 1
    assert ev[0].detail["red_for_s"] is not None and ev[0].detail["red_for_s"] >= 1.0


def test_no_violation_on_green_or_yellow(base_raw) -> None:
    an = TrafficAnalytics(parse_config(base_raw))
    _set(an, "green", 0.0)
    ev, t = _drive(an, 1, range(250, 380, 10), t0=0.0)
    assert ev == []
    _set(an, "yellow", t)
    ev, _ = _drive(an, 2, range(250, 380, 10), t0=t)
    assert ev == []


def test_grace_period(base_raw) -> None:
    base_raw["rules"] = {"red_light": {"grace_s": 1.0}}
    an = TrafficAnalytics(parse_config(base_raw))
    an.update(0.0, [box_at(1, 200, 250)])
    _set(an, "red", 0.0)
    # crosses the line ~0.5 s after red onset -> inside the clearance grace -> no event
    ev, _ = _drive(an, 1, range(260, 380, 10), t0=0.1)
    assert ev == []


def test_vehicle_first_seen_past_line_not_flagged(base_raw) -> None:
    an = TrafficAnalytics(parse_config(base_raw))
    _set(an, "red", 0.0)
    ev, _ = _drive(an, 1, range(320, 450, 10), t0=1.0)
    assert ev == []


def test_jitter_at_stop_line_not_flagged(base_raw) -> None:
    """A queued car whose box bottom jitters around the stop line must not be a violation."""
    an = TrafficAnalytics(parse_config(base_raw))
    _set(an, "red", 0.0)
    ev, _ = _drive(an, 1, [290, 296, 302, 297, 303, 298, 301, 296, 304, 299] * 3, t0=1.0)
    assert ev == []


def test_pedestrians_ignored(base_raw) -> None:
    an = TrafficAnalytics(parse_config(base_raw))
    _set(an, "red", 0.0)
    ev, _ = _drive(an, 1, range(250, 380, 10), t0=1.0, cls="person")
    assert ev == []


def test_wrong_way_detected_with_persistence(base_raw) -> None:
    base_raw["rules"] = {"wrong_way": {"min_duration_s": 1.0, "min_distance_px": 40}}
    an = TrafficAnalytics(parse_config(base_raw))
    # drives up the lane (against direction) at 100 px/s for 2 s
    ev, _ = _drive(an, 5, range(500, 300, -10), t0=0.0)
    ww = [e for e in ev if e.type == "wrong_way"]
    assert len(ww) == 1 and ww[0].track_id == 5
    assert ww[0].detail["duration_s"] >= 1.0


def test_wrong_way_not_triggered_by_short_reverse_or_legal_travel(base_raw) -> None:
    base_raw["rules"] = {"wrong_way": {"min_duration_s": 1.0, "min_distance_px": 40}}
    an = TrafficAnalytics(parse_config(base_raw))
    ev, t = _drive(an, 1, range(100, 500, 10), t0=0.0)  # legal direction
    assert [e for e in ev if e.type == "wrong_way"] == []
    ev, _ = _drive(an, 2, [400, 395, 390, 385, 380], t0=t)  # brief backwards roll (0.5 s)
    assert [e for e in ev if e.type == "wrong_way"] == []


def test_queue_and_recommendation(base_raw) -> None:
    base_raw["lanes"].append({
        "name": "L2", "polygon": [[300, 0], [500, 0], [500, 600], [300, 600]],
        "direction": [[400, 50], [400, 550]], "count_line": [[300, 400], [500, 400]], "phase": "B"})
    base_raw["lanes"][0]["phase"] = "A"
    base_raw["queue"] = {"stop_px_per_s": 5, "min_stopped_s": 1.0}
    an = TrafficAnalytics(parse_config(base_raw))
    t = 0.0
    for _ in range(30):  # three stopped cars in L1 for 3 s
        an.update(t, [box_at(1, 200, 290), box_at(2, 200, 250), box_at(3, 200, 210)])
        t += 0.1
    assert an.queues.current["L1"].vehicles == 3
    assert an.queues.current["L2"].vehicles == 0
    rec = an.recommendation()
    assert rec is not None
    assert rec.green_s["A"] > rec.green_s["B"]
    assert rec.green_s["B"] >= base_raw.get("recommend", {}).get("min_green_s", 10.0)


def test_lane_time_occupancy(base_raw) -> None:
    base_raw["queue"] = {"occupancy_window_s": 10.0}
    an = TrafficAnalytics(parse_config(base_raw))
    for i in range(100):  # 10 s: a vehicle present during the first 4 s only
        trs = [box_at(1, 200, 250)] if i < 40 else []
        an.update(i * 0.1, trs)
    assert abs(an.queues.occupancy["L1"] - 0.4) < 0.02


def test_wrong_way_occlusion_guard(base_raw) -> None:
    """Bottom edge creeps up (box shrinks from below, e.g. occlusion) while the centre stays: no event."""
    from trafficeye.types import Track

    base_raw["rules"] = {"wrong_way": {"min_duration_s": 0.5, "min_distance_px": 20}}
    an = TrafficAnalytics(parse_config(base_raw))
    ev = []
    for i in range(30):
        y2 = 400 - 4 * i
        ev += an.update(i * 0.1, [Track(9, 180, 200, 220, y2, "truck")]).rule_events
    assert [e for e in ev if e.type == "wrong_way"] == []


def test_speed_zone_limits_speed_estimates(base_raw) -> None:
    base_raw["calibration"] = {"image_points": [[100, 300], [300, 300], [300, 500], [100, 500]],
                               "world_points": [[0, 0], [10, 0], [10, 10], [0, 10]]}
    an = TrafficAnalytics(parse_config(base_raw))
    for i in range(20):  # far outside the calibrated area (y < 280)
        res = an.update(i * 0.1, [box_at(1, 200, 50 + 5 * i)])
    assert res.speeds == {}
