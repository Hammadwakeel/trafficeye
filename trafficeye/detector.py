"""Detector + tracker: Ultralytics YOLO11 (PyTorch .pt, ONNX or TensorRT .engine) with ByteTrack.

The Ultralytics import is deferred so the rest of the package (and the unit tests) run without it.
Any object with a ``track(image) -> list[Track]`` method can replace this class (see tests).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import ModelConfig
from .types import Track

log = logging.getLogger(__name__)


class TrackerProtocol(Protocol):
    def track(self, image: np.ndarray) -> list[Track]: ...


class YoloByteTracker:
    def __init__(self, cfg: ModelConfig) -> None:
        from ultralytics import YOLO

        if not Path(cfg.weights).exists() and not cfg.weights.endswith(".pt"):
            raise FileNotFoundError(f"model weights not found: {cfg.weights} "
                                    "(build TensorRT engines on the device: scripts/jetson/export_engines.py)")
        self.cfg = cfg
        self.model = YOLO(cfg.weights, task="detect")
        # class names come from the model (COCO for stock YOLO11, car/bus/van/others for the UA-DETRAC model)
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        wanted = set(cfg.classes)
        self.classes = [i for i, n in self.names.items() if n in wanted]
        if not self.classes:
            raise ValueError(f"none of model.classes {cfg.classes} exist in the model ({sorted(self.names.values())})")
        log.info("loaded %s (imgsz %d, conf %.2f, classes %s)", cfg.weights, cfg.imgsz, cfg.conf, cfg.classes)

    def warmup(self, image: np.ndarray, n: int = 3) -> None:
        for _ in range(n):
            self.model.predict(image, imgsz=self.cfg.imgsz, conf=self.cfg.conf, device=self.cfg.device,
                               half=self.cfg.half, verbose=False)

    def track(self, image: np.ndarray) -> list[Track]:
        scale = 1.0
        iw = self.cfg.infer_width
        if iw and image.shape[1] > iw:
            import cv2

            scale = image.shape[1] / iw
            image = cv2.resize(image, (iw, int(round(image.shape[0] / scale))), interpolation=cv2.INTER_LINEAR)
        r = self.model.track(image, persist=True, tracker=self.cfg.tracker, imgsz=self.cfg.imgsz,
                             conf=self.cfg.conf, iou=self.cfg.iou, classes=self.classes,
                             device=self.cfg.device, half=self.cfg.half, agnostic_nms=self.cfg.agnostic_nms,
                             verbose=False)[0]
        b = r.boxes
        if b is None or b.id is None or len(b) == 0:
            return []
        xyxy = b.xyxy.cpu().numpy() * scale
        ids = b.id.cpu().numpy().astype(int)
        cls = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        return [Track(int(i), float(x1), float(y1), float(x2), float(y2), self.names.get(int(c), str(c)), float(p))
                for (x1, y1, x2, y2), i, c, p in zip(xyxy, ids, cls, conf)]
