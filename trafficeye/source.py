"""Video input: files, image sequences and live streams (RTSP/HTTP/USB) with reconnection.

* Files / image sequences are read frame by frame; the timestamp is ``frame_index / fps`` (the
  video clock), so analytics are reproducible and independent of processing speed.
* Live streams are read by a background thread that keeps only the newest frame (a slow consumer
  never builds latency), timestamps are monotonic wall-clock seconds since start, and a dropped
  connection is retried with exponential backoff (``source.reconnect``). RTSP uses TCP transport.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from .config import SourceConfig

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: np.ndarray
    t: float  # seconds (video clock for files, monotonic wall clock for live)
    index: int


class SourceError(RuntimeError):
    pass


def _open(uri: str) -> cv2.VideoCapture:
    if uri.startswith(("rtsp://", "rtsps://")):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
        return cv2.VideoCapture(uri, cv2.CAP_FFMPEG)
    if uri.isdigit():
        return cv2.VideoCapture(int(uri))
    return cv2.VideoCapture(uri)


def _resize(img: np.ndarray, width: int | None) -> np.ndarray:
    if not width or img.shape[1] == width:
        return img
    h = int(round(img.shape[0] * width / img.shape[1]))
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)


class VideoSource:
    def __init__(self, cfg: SourceConfig) -> None:
        self.cfg = cfg
        self.fps: float = 0.0
        self.width = 0
        self.height = 0
        self.frames_total: int | None = None
        self.reconnects = 0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    # ---------------------------------------------------------------- files
    def _iter_file(self) -> Iterator[Frame]:
        cap = _open(self.cfg.uri)
        if not cap.isOpened():
            raise SourceError(f"cannot open video source {self.cfg.uri!r}")
        fps = self.cfg.fps or cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (0 < fps < 1000):
            log.warning("source reports fps=%s; assuming 25", fps)
            fps = 25.0
        self.fps = float(fps)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frames_total = n if n > 0 else None
        start = int(round(self.cfg.start_s * self.fps))
        end = start + int(round(self.cfg.duration_s * self.fps)) if self.cfg.duration_s else None
        idx = 0
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            idx = start
        out_idx = 0
        t_wall0 = time.monotonic()
        try:
            while not self._stop.is_set():
                if end is not None and idx >= end:
                    break
                ok, img = cap.read()
                if not ok:
                    if self.cfg.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                        idx = start
                        continue
                    break
                img = _resize(img, self.cfg.resize_width)
                self.height, self.width = img.shape[:2]
                t = out_idx / self.fps
                if self.cfg.realtime:
                    delay = t_wall0 + t - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                yield Frame(img, t, out_idx)
                idx += 1
                out_idx += 1
        finally:
            cap.release()

    # ----------------------------------------------------------------- live
    def _iter_live(self) -> Iterator[Frame]:
        latest: list[tuple[np.ndarray, float] | None] = [None]
        cond = threading.Condition()
        failed = threading.Event()
        rc = self.cfg.reconnect
        t0 = time.monotonic()

        def reader() -> None:
            attempts = 0
            backoff = rc.backoff_s
            while not self._stop.is_set():
                cap = _open(self.cfg.uri)
                if not cap.isOpened():
                    attempts += 1
                    if rc.max_retries and attempts > rc.max_retries:
                        log.error("giving up on %s after %d attempts", self.cfg.uri, attempts - 1)
                        failed.set()
                        with cond:
                            cond.notify_all()
                        return
                    log.warning("cannot open %s (attempt %d); retrying in %.1f s", self.cfg.uri, attempts, backoff)
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, rc.max_backoff_s)
                    continue
                if attempts or self.reconnects:
                    log.info("connected to %s", self.cfg.uri)
                attempts, backoff = 0, rc.backoff_s
                self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                while not self._stop.is_set():
                    ok, img = cap.read()
                    if not ok:
                        log.warning("stream %s dropped; reconnecting", self.cfg.uri)
                        self.reconnects += 1
                        break
                    with cond:
                        latest[0] = (img, time.monotonic() - t0)
                        cond.notify_all()
                cap.release()

        th = threading.Thread(target=reader, name=f"src-{self.cfg.name}", daemon=True)
        th.start()
        idx = 0
        end_t = self.cfg.duration_s
        try:
            while not self._stop.is_set():
                with cond:
                    while latest[0] is None and not failed.is_set() and not self._stop.is_set():
                        cond.wait(timeout=1.0)
                    if failed.is_set() and latest[0] is None:
                        raise SourceError(f"stream {self.cfg.uri!r} unavailable")
                    item = latest[0]
                    latest[0] = None
                if item is None:
                    continue
                img, t = item
                if end_t is not None and t > end_t:
                    break
                img = _resize(img, self.cfg.resize_width)
                self.height, self.width = img.shape[:2]
                yield Frame(img, t, idx)
                idx += 1
        finally:
            self._stop.set()
            th.join(timeout=5)

    def __iter__(self) -> Iterator[Frame]:
        return self._iter_live() if self.cfg.is_live else self._iter_file()
