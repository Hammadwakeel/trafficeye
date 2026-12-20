from __future__ import annotations

from trafficeye.lanes import LineCrossingDetector
from trafficeye.stitch import TrackletStitcher
from trafficeye.types import Track


def box(tid: int, x: float, y: float, w: float = 40, h: float = 30) -> Track:
    return Track(track_id=tid, x1=x - w / 2, y1=y - h, x2=x + w / 2, y2=y, cls="car", conf=0.9)


def test_fragment_is_reattached_after_occlusion() -> None:
    st = TrackletStitcher(max_gap_s=2.5)
    ids = []
    t = 0.0
    for k in range(10):  # id 1 moves down at 100 px/s
        ids += [tr.track_id for tr in st.update(t, [box(1, 100, 100 + 4 * k)])]
        t += 0.04
    for _ in range(15):  # occluded 0.6 s
        st.update(t, [])
        t += 0.04
    # tracker gives it a new id 7 where the prediction says it should be
    y = 100 + 4 * 9 + 100 * (0.04 * 16)
    out = st.update(t, [box(7, 100, y)])
    assert out[0].track_id == 1 and st.n_stitched == 1


def test_far_away_or_different_size_is_not_stitched() -> None:
    st = TrackletStitcher(max_gap_s=2.5)
    for k in range(5):
        st.update(0.04 * k, [box(1, 100, 100)])
    st.update(0.3, [])
    assert st.update(0.4, [box(2, 400, 300)])[0].track_id == 2  # outside the gate
    assert st.update(0.5, [box(3, 100, 100, w=120, h=90)])[0].track_id == 3  # 3x larger box
    st.update(3.5, [])
    assert st.update(3.6, [box(4, 100, 100)])[0].track_id == 4  # gap longer than max_gap_s


def test_concurrent_tracks_are_never_merged() -> None:
    st = TrackletStitcher(max_gap_s=2.5)
    st.update(0.0, [box(1, 100, 100)])
    out = st.update(0.04, [box(1, 100, 102), box(2, 104, 102)])  # two vehicles side by side
    assert sorted(tr.track_id for tr in out) == [1, 2]


def test_stitched_track_is_counted_once() -> None:
    st = TrackletStitcher(max_gap_s=2.5)
    det = LineCrossingDetector((0, 200), (300, 200), downstream_ref=(150, 300))
    counts = 0
    seq = [(1, y) for y in range(150, 196, 5)] + [(None, 0)] * 5 + [(9, y) for y in range(215, 260, 5)]
    t = 0.0
    for tid, y in seq:
        tracks = st.update(t, [] if tid is None else [box(tid, 150, y)])
        for tr in tracks:
            counts += det.update(tr.track_id, tr.anchor) == 1
        t += 0.04
    assert counts == 1 and st.n_stitched == 1


def test_direction_consistent_rule() -> None:
    det = LineCrossingDetector((0, 100), (200, 100), downstream_ref=(100, 200), deadband_px=2, confirm_frames=1,
                               direction_consistent=True)
    # born below the line, drifts up across it and back down: the down-crossing has no net downward travel
    out = [det.update(1, (100, y)) for y in [110, 104, 96, 90, 104, 108]]
    assert 1 not in out


def test_revived_old_id_never_duplicates() -> None:
    # tracker loses id 1, gives id 5 (stitched to 1), then revives id 1 while 5 is still alive
    st = TrackletStitcher(max_gap_s=2.5)
    t = 0.0
    for k in range(5):
        st.update(t, [box(1, 100, 100 + 4 * k)])
        t += 0.04
    st.update(t, [])
    t += 0.04
    assert st.update(t, [box(5, 100, 124)])[0].track_id == 1
    t += 0.04
    out = st.update(t, [box(1, 100, 128), box(5, 100, 129)])
    assert sorted(tr.track_id for tr in out) == [1, 5]
    t += 0.04
    out = st.update(t, [box(5, 100, 133), box(1, 100, 132)])  # order must not matter
    assert sorted(tr.track_id for tr in out) == [1, 5]
