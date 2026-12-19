from __future__ import annotations

from conftest import box_at

from trafficeye.config import parse_config
from trafficeye.geometry import point_in_polygon, segments_intersect
from trafficeye.lanes import LaneCounter, LineCrossingDetector


def test_point_in_polygon() -> None:
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((15, 5), sq)
    tri = [(0, 0), (10, 0), (0, 10)]
    assert point_in_polygon((2, 2), tri)
    assert not point_in_polygon((8, 8), tri)


def test_segments_intersect() -> None:
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (1, 1), (5, 0), (5, 10))


def test_forward_and_reverse_crossing() -> None:
    det = LineCrossingDetector((0, 100), (200, 100), downstream_ref=(100, 200), deadband_px=2, confirm_frames=2)
    ys = [80, 90, 98, 105, 110, 120]
    out = [det.update(1, (100, y)) for y in ys]
    assert out.count(1) == 1 and out.count(-1) == 0
    out2 = [det.update(2, (100, y)) for y in reversed(ys)]
    assert out2.count(-1) == 1 and out2.count(1) == 0


def test_jitter_around_line_is_not_counted() -> None:
    det = LineCrossingDetector((0, 100), (200, 100), downstream_ref=(100, 200), deadband_px=3, confirm_frames=2)
    # oscillates within +-2 px of the line (inside the deadband) and one single-frame excursion
    ys = [90, 99, 101, 98, 102, 99, 104, 97, 99, 101]
    assert all(det.update(1, (100, y)) == 0 for y in ys)


def test_crossing_outside_segment_is_ignored() -> None:
    det = LineCrossingDetector((0, 100), (200, 100), downstream_ref=(100, 200), deadband_px=2, confirm_frames=1)
    assert [det.update(1, (500, y)) for y in (80, 120)] == [0, 0]


def test_lane_counter_counts_once_per_class_and_direction(base_raw) -> None:
    cfg = parse_config(base_raw)
    lc = LaneCounter(cfg.lanes, confirm_frames=2)
    t = 0.0
    for y in range(340, 470, 10):  # car 1 drives down through y=400
        lc.update(t, [box_at(1, 200, y, "car")])
        t += 0.1
    for y in range(340, 470, 10):  # truck 2 as well
        lc.update(t, [box_at(2, 220, y, "truck")])
        t += 0.1
    for y in range(470, 330, -10):  # car 3 drives up (wrong direction)
        lc.update(t, [box_at(3, 180, y, "car")])
        t += 0.1
    for y in (400, 380, 420, 390, 410):  # car 1 again jittering (same id) must not double count
        lc.update(t, [box_at(1, 200, y, "car")])
        t += 0.1
    tot = lc.totals()["L1"]
    assert tot["forward"] == {"car": 1, "truck": 1}
    assert tot["reverse"] == {"car": 1}


def test_crossing_in_other_lane_not_attributed(base_raw) -> None:
    base_raw["lanes"].append({
        "name": "L2", "polygon": [[300, 0], [500, 0], [500, 600], [300, 600]],
        "direction": [[400, 50], [400, 550]], "count_line": [[300, 400], [500, 400]]})
    cfg = parse_config(base_raw)
    lc = LaneCounter(cfg.lanes, confirm_frames=1)
    for i, y in enumerate(range(350, 460, 10)):
        lc.update(i * 0.1, [box_at(7, 400, y, "bus")])
    tot = lc.totals()
    assert tot["L2"]["forward"] == {"bus": 1}
    assert tot["L1"]["forward"] == {}


def test_flow_per_min(base_raw) -> None:
    cfg = parse_config(base_raw)
    lc = LaneCounter(cfg.lanes, confirm_frames=1, flow_window_s=60)
    t = 0.0
    for tid in range(6):
        for y in (380, 420):
            lc.update(t, [box_at(tid, 200, y)])
            t += 1.0
    # 6 vehicles within 12 s -> 30 veh/min
    assert abs(lc.flow_per_min("L1", t) - 6 * 60 / t) < 1e-9


def test_ignore_zone_drops_tracks(base_raw) -> None:
    from trafficeye.analytics import TrafficAnalytics

    base_raw["ignore_zones"] = [[[150, 300], [250, 300], [250, 500], [150, 500]]]
    an = TrafficAnalytics(parse_config(base_raw))
    for i, y in enumerate(range(340, 470, 10)):
        res = an.update(i * 0.1, [box_at(1, 200, y, "car")])
    assert an.lanes.totals()["L1"]["forward"] == {}
    assert res.tracks == []


def test_min_displacement_rejects_track_born_on_the_line() -> None:
    # a box that appears 5 px before the line and settles 6 px past it (e.g. a parked car whose box grows)
    det = LineCrossingDetector((0, 100), (200, 100), downstream_ref=(100, 200), deadband_px=3, confirm_frames=2,
                               min_displacement_px=20)
    out = [det.update(1, (100, y)) for y in [95, 95, 106, 106, 106]]
    assert 1 not in out
    # a real pass that starts far upstream still counts
    out = [det.update(2, (100, y)) for y in [40, 70, 95, 106, 120]]
    assert out.count(1) == 1


def test_counting_config_section() -> None:
    raw = {"source": {"uri": "x.mp4"}, "counting": {"deadband_px": 4, "confirm_frames": 3, "min_displacement_px": 15}}
    c = parse_config(raw).counting
    assert (c.deadband_px, c.confirm_frames, c.min_displacement_px) == (4, 3, 15)
    import pytest

    from trafficeye.config import ConfigError
    with pytest.raises(ConfigError):
        parse_config({"source": {"uri": "x.mp4"}, "counting": {"confirm_frames": 0}})
