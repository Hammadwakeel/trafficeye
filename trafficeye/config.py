"""Per-camera YAML configuration: source, model, lanes/lines, calibration, signals, rules, outputs.

All image coordinates are pixels of the *source* frame (after the optional `source.resize_width`).
World coordinates for the speed calibration are metres on the road plane.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .types import KNOWN_CLASSES, Point


class ConfigError(ValueError):
    """Raised for an invalid configuration, with the offending key in the message."""


def _pt(v: Any, key: str) -> Point:
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise ConfigError(f"{key}: expected [x, y], got {v!r}")
    return (float(v[0]), float(v[1]))


def _pts(v: Any, key: str, n: int | None = None, min_n: int = 1) -> list[Point]:
    if not isinstance(v, (list, tuple)):
        raise ConfigError(f"{key}: expected a list of points")
    pts = [_pt(p, f"{key}[{i}]") for i, p in enumerate(v)]
    if n is not None and len(pts) != n:
        raise ConfigError(f"{key}: expected {n} points, got {len(pts)}")
    if len(pts) < min_n:
        raise ConfigError(f"{key}: expected at least {min_n} points, got {len(pts)}")
    return pts


def _line(v: Any, key: str) -> tuple[Point, Point] | None:
    if v is None:
        return None
    p = _pts(v, key, n=2)
    return (p[0], p[1])


@dataclass
class ReconnectConfig:
    max_retries: int = 0  # 0 = retry forever (live streams); files never reconnect
    backoff_s: float = 2.0
    max_backoff_s: float = 30.0


@dataclass
class SourceConfig:
    uri: str
    name: str = "cam1"
    loop: bool = False
    realtime: bool = False  # pace file playback to its native fps (simulates a camera)
    start_s: float = 0.0
    duration_s: float | None = None
    resize_width: int | None = None
    fps: float | None = None  # override (needed for image sequences such as data/seq/img%05d.jpg)
    reconnect: ReconnectConfig = field(default_factory=ReconnectConfig)

    @property
    def is_live(self) -> bool:
        return self.uri.startswith(("rtsp://", "rtsps://", "http://", "https://")) or self.uri.isdigit()


@dataclass
class ModelConfig:
    weights: str = "models/yolo11n_fp16.engine"
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.7
    classes: list[str] = field(default_factory=lambda: ["car", "bus", "truck", "motorcycle", "bicycle", "person"])
    device: str = "0"
    half: bool = False  # only for .pt weights; engines carry their precision
    tracker: str = "bytetrack.yaml"
    agnostic_nms: bool = False  # one box per object across classes (e.g. car vs van on the same vehicle)
    infer_width: int | None = None  # downscale frames to this width before the detector (boxes are mapped back)



@dataclass
class LaneConfig:
    name: str
    polygon: list[Point]
    direction: tuple[Point, Point]  # upstream -> downstream (legal travel direction)
    count_line: tuple[Point, Point] | None = None
    stop_line: tuple[Point, Point] | None = None
    signal_group: str | None = None
    phase: str | None = None


@dataclass
class DistanceCheck:
    a: Point
    b: Point
    distance_m: float
    note: str = ""


@dataclass
class CalibrationConfig:
    image_points: list[Point]
    world_points: list[Point]
    checks: list[DistanceCheck] = field(default_factory=list)
    note: str = ""


@dataclass
class SpeedConfig:
    method: str = "kalman"  # kalman (constant-velocity Kalman filter in metres) | window (LS fit)
    accel_std: float = 3.0  # Kalman process noise: acceleration std, m/s^2 (px/s^2 if uncalibrated)
    meas_std: float = 0.5  # Kalman measurement noise: position std, m (px if uncalibrated)
    zone: list[Point] | None = None  # image polygon where speeds are trusted; default: hull of calibration points
    window_s: float = 1.0
    min_span_s: float = 0.4
    max_kmh: float = 250.0
    smoothing: float = 0.5  # EMA factor on successive estimates (0 = none)


@dataclass
class CountingConfig:
    """Line-crossing rules (see trafficeye.lanes.LineCrossingDetector)."""
    deadband_px: float = 3.0  # hysteresis band around the line; positions inside it are ignored
    confirm_frames: int = 2  # consecutive frames on the new side before a crossing is confirmed
    min_displacement_px: float = 0.0  # track must have moved this far across the line since first seen
    direction_consistent: bool = False  # net travel since first seen must point to the side it crossed to

    def __post_init__(self) -> None:
        if self.deadband_px < 0 or self.min_displacement_px < 0 or self.confirm_frames < 1:
            raise ConfigError("counting: deadband_px and min_displacement_px >= 0, confirm_frames >= 1")


@dataclass
class StitchingConfig:
    """Online tracklet stitching (trafficeye.stitch.TrackletStitcher)."""
    enabled: bool = False
    max_gap_s: float = 2.5
    gate_h: float = 1.0  # gate radius in box heights at zero gap
    gate_growth: float = 0.5  # extra box heights per second of gap
    size_ratio: float = 1.8
    min_hist_sim: float = 0.0  # colour-histogram cosine similarity; 0 = motion and size only

    def __post_init__(self) -> None:
        if self.max_gap_s <= 0 or self.gate_h <= 0 or self.size_ratio < 1:
            raise ConfigError("stitching: max_gap_s > 0, gate_h > 0, size_ratio >= 1")


@dataclass
class QueueConfig:
    occupancy_window_s: float = 60.0  # time-occupancy window per lane
    stop_speed_kmh: float = 5.0
    stop_px_per_s: float = 10.0  # used when no calibration is configured
    min_stopped_s: float = 1.0


@dataclass
class SignalGroupConfig:
    name: str
    schedule: list[tuple[str, float]] = field(default_factory=list)  # [(state, seconds), ...]
    offset_s: float = 0.0
    initial: str = "unknown"
    roi: tuple[int, int, int, int] | None = None  # x1, y1, x2, y2 for colour detection


@dataclass
class ColorDetectConfig:
    min_value: int = 150
    min_saturation: int = 90
    min_fraction: float = 0.01
    persist_frames: int = 3


@dataclass
class SignalsConfig:
    mode: str = "none"  # none | schedule | manual | color
    groups: dict[str, SignalGroupConfig] = field(default_factory=dict)
    color: ColorDetectConfig = field(default_factory=ColorDetectConfig)


@dataclass
class RedLightRuleConfig:
    enabled: bool = True
    grace_s: float = 0.0  # seconds after red onset before a crossing counts (all-red clearance)
    confirm_frames: int = 3
    min_past_m: float = 1.0
    min_past_px: float = 8.0
    classes: list[str] = field(default_factory=lambda: ["car", "bus", "truck", "motorcycle", "bicycle"])


@dataclass
class WrongWayRuleConfig:
    enabled: bool = True
    min_duration_s: float = 1.0
    min_distance_m: float = 3.0
    min_distance_px: float = 40.0
    cos_threshold: float = -0.5
    classes: list[str] = field(default_factory=lambda: ["car", "bus", "truck", "motorcycle"])


@dataclass
class RulesConfig:
    red_light: RedLightRuleConfig = field(default_factory=RedLightRuleConfig)
    wrong_way: WrongWayRuleConfig = field(default_factory=WrongWayRuleConfig)


@dataclass
class RecommendConfig:
    enabled: bool = True
    method: str = "webster"  # webster (optimal cycle + split from flow ratios) | proportional
    saturation_flow_vph: float = 1800.0  # per lane
    min_cycle_s: float = 40.0
    max_cycle_s: float = 150.0
    cycle_s: float = 90.0
    lost_time_s: float = 12.0
    min_green_s: float = 10.0
    max_green_s: float = 70.0
    weight_queue: float = 1.0
    weight_flow: float = 1.0
    flow_window_s: float = 60.0
    phases: dict[str, list[str]] = field(default_factory=dict)  # phase -> lane names


@dataclass
class OutputConfig:
    dir: str = "runs/default"
    save_video: bool = True
    video_name: str = "annotated.mp4"
    video_crf: int = 23
    snapshots: bool = True
    state_every_s: float = 0.5
    live_jpeg: bool = True
    log_tracks: bool = False  # write every track box to tracks.csv (for offline evaluation)


@dataclass
class TrafficConfig:
    source: SourceConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    lanes: list[LaneConfig] = field(default_factory=list)
    ignore_zones: list[list[Point]] = field(default_factory=list)  # tracks whose anchor is inside are dropped
    calibration: CalibrationConfig | None = None
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    stitching: StitchingConfig = field(default_factory=StitchingConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    signals: SignalsConfig = field(default_factory=SignalsConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    recommend: RecommendConfig = field(default_factory=RecommendConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _fill(cls: type, raw: dict[str, Any] | None, key: str, skip: tuple[str, ...] = ()) -> Any:
    raw = dict(raw or {})
    names = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
    unknown = set(raw) - names
    if unknown:
        raise ConfigError(f"{key}: unknown keys {sorted(unknown)}")
    kwargs = {k: v for k, v in raw.items() if k not in skip}
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise ConfigError(f"{key}: {e}") from e


VALID_STATES = {"red", "yellow", "green", "unknown"}


def parse_config(raw: dict[str, Any]) -> TrafficConfig:
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    allowed = set(TrafficConfig.__dataclass_fields__)
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"unknown top-level keys {sorted(unknown)}")
    if "source" not in raw:
        raise ConfigError("source: required")

    src_raw = dict(raw["source"])
    rec = _fill(ReconnectConfig, src_raw.pop("reconnect", None), "source.reconnect")
    source = _fill(SourceConfig, src_raw, "source")
    source.uri = str(source.uri)
    source.reconnect = rec

    model = _fill(ModelConfig, raw.get("model"), "model")
    for c in model.classes:
        if c not in KNOWN_CLASSES:
            raise ConfigError(f"model.classes: unsupported class {c!r} (supported: {sorted(KNOWN_CLASSES)})")

    lanes: list[LaneConfig] = []
    for i, lr in enumerate(raw.get("lanes") or []):
        k = f"lanes[{i}]"
        lr = dict(lr)
        unknown = set(lr) - set(LaneConfig.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"{k}: unknown keys {sorted(unknown)}")
        if "name" not in lr or "polygon" not in lr or "direction" not in lr:
            raise ConfigError(f"{k}: name, polygon and direction are required")
        direction = _line(lr["direction"], f"{k}.direction")
        assert direction is not None
        if direction[0] == direction[1]:
            raise ConfigError(f"{k}.direction: the two points must differ")
        lanes.append(LaneConfig(
            name=str(lr["name"]), polygon=_pts(lr["polygon"], f"{k}.polygon", min_n=3), direction=direction,
            count_line=_line(lr.get("count_line"), f"{k}.count_line"),
            stop_line=_line(lr.get("stop_line"), f"{k}.stop_line"),
            signal_group=lr.get("signal_group"), phase=lr.get("phase")))
    names = [ln.name for ln in lanes]
    if len(set(names)) != len(names):
        raise ConfigError("lanes: lane names must be unique")

    calibration = None
    if raw.get("calibration"):
        cr = dict(raw["calibration"])
        checks = [DistanceCheck(a=_pt(c["a"], "calibration.checks.a"), b=_pt(c["b"], "calibration.checks.b"),
                                distance_m=float(c["distance_m"]), note=str(c.get("note", "")))
                  for c in cr.get("checks") or []]
        calibration = CalibrationConfig(
            image_points=_pts(cr.get("image_points"), "calibration.image_points", min_n=4),
            world_points=_pts(cr.get("world_points"), "calibration.world_points", min_n=4),
            checks=checks, note=str(cr.get("note", "")))
        if len(calibration.image_points) != len(calibration.world_points):
            raise ConfigError("calibration: image_points and world_points must have the same length")

    sr = dict(raw.get("signals") or {})
    groups: dict[str, SignalGroupConfig] = {}
    for gname, gr in (sr.pop("groups", None) or {}).items():
        gr = dict(gr or {})
        sched_raw = gr.pop("schedule", None) or []
        sched = [(str(s), float(d)) for s, d in sched_raw]
        for s, d in sched:
            if s not in VALID_STATES or d <= 0:
                raise ConfigError(f"signals.groups.{gname}.schedule: bad phase ({s}, {d})")
        roi = gr.pop("roi", None)
        g = _fill(SignalGroupConfig, {**gr, "name": gname}, f"signals.groups.{gname}")
        g.schedule = sched
        g.roi = tuple(int(v) for v in roi) if roi is not None else None  # type: ignore[assignment]
        if g.initial not in VALID_STATES:
            raise ConfigError(f"signals.groups.{gname}.initial: must be one of {sorted(VALID_STATES)}")
        groups[gname] = g
    color = _fill(ColorDetectConfig, sr.pop("color", None), "signals.color")
    signals = _fill(SignalsConfig, sr, "signals")
    signals.groups, signals.color = groups, color
    if signals.mode not in {"none", "schedule", "manual", "color"}:
        raise ConfigError("signals.mode: must be none | schedule | manual | color")
    for g in groups.values():
        if signals.mode == "schedule" and not g.schedule:
            raise ConfigError(f"signals.groups.{g.name}: schedule mode needs a schedule")
        if signals.mode == "color" and g.roi is None:
            raise ConfigError(f"signals.groups.{g.name}: color mode needs a roi")
    for ln in lanes:
        if ln.signal_group is not None and ln.signal_group not in groups:
            raise ConfigError(f"lane {ln.name}: unknown signal_group {ln.signal_group!r}")

    rr = dict(raw.get("rules") or {})
    rules = RulesConfig(red_light=_fill(RedLightRuleConfig, rr.pop("red_light", None), "rules.red_light"),
                        wrong_way=_fill(WrongWayRuleConfig, rr.pop("wrong_way", None), "rules.wrong_way"))
    if rr:
        raise ConfigError(f"rules: unknown keys {sorted(rr)}")

    recommend = _fill(RecommendConfig, raw.get("recommend"), "recommend")
    for ph, lane_names in recommend.phases.items():
        for n in lane_names:
            if n not in names:
                raise ConfigError(f"recommend.phases.{ph}: unknown lane {n!r}")

    zones = [_pts(z, f"ignore_zones[{i}]", min_n=3) for i, z in enumerate(raw.get("ignore_zones") or [])]

    return TrafficConfig(
        source=source, model=model, lanes=lanes, ignore_zones=zones, calibration=calibration,
        speed=_fill(SpeedConfig, raw.get("speed"), "speed"),
        counting=_fill(CountingConfig, raw.get("counting"), "counting"),
        stitching=_fill(StitchingConfig, raw.get("stitching"), "stitching"),
        queue=_fill(QueueConfig, raw.get("queue"), "queue"),
        signals=signals, rules=rules, recommend=recommend,
        output=_fill(OutputConfig, raw.get("output"), "output"))


def load_config(path: str | Path) -> TrafficConfig:
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {p}") from e
    return parse_config(raw)
