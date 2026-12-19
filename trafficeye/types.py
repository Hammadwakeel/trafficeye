"""Shared data types."""
from __future__ import annotations

from dataclasses import dataclass

# COCO class ids used by the stock YOLO11 models.
COCO_IDS: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}
COCO_NAMES: dict[int, str] = {v: k for k, v in COCO_IDS.items()}
# "van" and "others" are UA-DETRAC classes (fine-tuned model)
VEHICLE_CLASSES: frozenset[str] = frozenset({"car", "bus", "truck", "motorcycle", "bicycle", "van", "others"})
MOTOR_VEHICLES: frozenset[str] = frozenset({"car", "bus", "truck", "motorcycle", "van", "others"})
KNOWN_CLASSES: frozenset[str] = frozenset(COCO_IDS) | {"van", "others"}

Point = tuple[float, float]


@dataclass(frozen=True)
class Track:
    """One tracked object in one frame (pixel coordinates of the source frame)."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str
    conf: float = 1.0

    @property
    def anchor(self) -> Point:
        """Ground-contact point used for lanes, lines and speed: bottom-centre of the box."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def center(self) -> Point:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def is_vehicle(self) -> bool:
        return self.cls in VEHICLE_CLASSES
