"""End-to-end loop: source -> detector+tracker -> analytics -> events / annotated video / dashboard state."""
from __future__ import annotations

import csv
import json
import logging
import os
import signal
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .analytics import TrafficAnalytics
from .annotate import Annotator, VideoWriter
from .config import TrafficConfig
from .detector import TrackerProtocol
from .events import EventLog
from .source import VideoSource

log = logging.getLogger(__name__)

WARMUP_FRAMES = 10  # excluded from latency statistics


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 2) if xs else None


class Pipeline:
    def __init__(self, cfg: TrafficConfig, tracker: TrackerProtocol | None = None,
                 max_frames: int | None = None, annotate: bool | None = None) -> None:
        self.cfg = cfg
        self.run_dir = Path(cfg.output.dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.max_frames = max_frames
        self.annotate = (cfg.output.save_video or cfg.output.live_jpeg) if annotate is None else annotate
        self._tracker = tracker
        self.source = VideoSource(cfg.source)
        self.analytics = TrafficAnalytics(cfg, self.run_dir)
        self.annotator = Annotator(cfg)
        self.events = EventLog(self.run_dir, cfg.output.snapshots)
        self.violations: deque[dict[str, Any]] = deque(maxlen=50)
        self.stop_event = threading.Event()

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def handler(signum: int, _frame: Any) -> None:
            log.info("signal %d received; stopping", signum)
            self.stop_event.set()
            self.source.stop()

        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(s, handler)
            except (ValueError, OSError):
                pass

    def run(self) -> dict[str, Any]:
        self._install_signal_handlers()
        cfg = self.cfg
        if self._tracker is None:
            from .detector import YoloByteTracker

            self._tracker = YoloByteTracker(cfg.model)
        tracker = self._tracker
        (self.run_dir / "config.json").write_text(json.dumps(_cfg_dict(cfg), indent=2, default=str), encoding="utf-8")

        tim_f = (self.run_dir / "timings.csv").open("w", newline="", encoding="utf-8")
        tim = csv.writer(tim_f)
        tim.writerow(["frame", "t", "n_tracks", "read_ms", "infer_ms", "analytics_ms", "annotate_ms", "write_ms",
                      "e2e_ms"])
        trk_f = trk = None
        if cfg.output.log_tracks:
            trk_f = (self.run_dir / "tracks.csv").open("w", newline="", encoding="utf-8")
            trk = csv.writer(trk_f)
            trk.writerow(["frame", "t", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])

        writer: VideoWriter | None = None
        stats: dict[str, list[float]] = {k: [] for k in ("read", "infer", "analytics", "annotate", "write", "e2e")}
        fps_win: deque[float] = deque(maxlen=30)
        last_state_t = -1e9
        n = 0
        t_start = time.perf_counter()
        t_prev_end = t_start
        warmed = False
        try:
            for fr in self.source:
                t0 = time.perf_counter()
                read_ms = (t0 - t_prev_end) * 1000
                if not warmed and hasattr(tracker, "warmup"):
                    tracker.warmup(fr.image)  # type: ignore[attr-defined]
                    warmed = True
                    t0 = time.perf_counter()
                tracks = tracker.track(fr.image)
                t1 = time.perf_counter()
                res = self.analytics.update(fr.t, tracks, fr.image)
                tracks = res.tracks
                for ev in res.counts:
                    self.events.write({"t": round(ev.t, 3), "frame": fr.index, "type": "count", "lane": ev.lane,
                                       "track_id": ev.track_id, "cls": ev.cls, "direction": ev.direction,
                                       "speed_kmh": _r(self.analytics.speed.speed_kmh(ev.track_id))})
                for ev in res.rule_events:
                    self.annotator.flagged[ev.track_id] = ev.type
                    box = next(((t.x1, t.y1, t.x2, t.y2) for t in tracks if t.track_id == ev.track_id), None)
                    snap = self.events.save_snapshot(f"{ev.type}_{fr.index:06d}_id{ev.track_id}", fr.image, box)
                    rec = {"t": round(ev.t, 3), "frame": fr.index, "type": ev.type, "lane": ev.lane,
                           "track_id": ev.track_id, "cls": ev.cls,
                           "speed_kmh": _r(self.analytics.speed.speed_kmh(ev.track_id)), "snapshot": snap,
                           "detail": ev.detail}
                    self.events.write(rec)
                    self.violations.appendleft(rec)
                    log.info("%s lane=%s track=%d cls=%s t=%.2f", ev.type, ev.lane, ev.track_id, ev.cls, ev.t)
                t2 = time.perf_counter()
                if trk is not None:
                    for t in tracks:
                        trk.writerow([fr.index, round(fr.t, 3), t.track_id, t.cls, round(t.conf, 3),
                                      round(t.x1, 1), round(t.y1, 1), round(t.x2, 1), round(t.y2, 1)])
                fps = len(fps_win) / max(sum(fps_win), 1e-9) if fps_win else 0.0
                state_due = fr.t - last_state_t >= cfg.output.state_every_s
                state = self.analytics.snapshot() if (self.annotate or state_due) else None
                ann = None
                if self.annotate and state is not None:
                    ann = self.annotator.draw(fr.image, tracks, res.speeds, state, fps,
                                              np.mean(stats["e2e"][-30:]) if stats["e2e"] else None)
                t3 = time.perf_counter()
                if ann is not None and cfg.output.save_video:
                    if writer is None:
                        writer = VideoWriter(self.run_dir / cfg.output.video_name, self.source.fps or 25.0,
                                             (ann.shape[1], ann.shape[0]), cfg.output.video_crf)
                    writer.write(ann)
                if state_due and state is not None:
                    last_state_t = fr.t
                    self._write_state(state, fps, n, ann)
                t4 = time.perf_counter()
                e2e = (t4 - t0) * 1000 + read_ms
                fps_win.append(t4 - t_prev_end)
                t_prev_end = t4
                row = [read_ms, (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, (t4 - t3) * 1000, e2e]
                tim.writerow([fr.index, round(fr.t, 3), len(tracks)] + [round(x, 2) for x in row])
                if n >= WARMUP_FRAMES:
                    for k, v in zip(stats, row):
                        stats[k].append(v)
                n += 1
                if self.max_frames and n >= self.max_frames or self.stop_event.is_set():
                    break
        finally:
            wall = time.perf_counter() - t_start
            if writer is not None:
                writer.close()
            tim_f.close()
            if trk_f is not None:
                trk_f.close()
            self.events.close()
        state = self.analytics.snapshot()
        self._write_state(state, n / wall if wall > 0 else 0.0, n, None, final=True)
        measured = len(stats["e2e"])
        summary = {
            "frames": n, "wall_s": round(wall, 2),
            "fps_overall": round(n / wall, 2) if wall > 0 else None,
            "fps_steady": round(measured / (sum(stats["e2e"]) / 1000), 2) if measured else None,
            "warmup_frames_excluded": min(n, WARMUP_FRAMES),
            "latency_ms": {k: {"p50": _pct(v, 50), "p95": _pct(v, 95),
                               "mean": round(float(np.mean(v)), 2) if v else None}
                           for k, v in stats.items()},
            "source": {"uri": self.cfg.source.uri, "fps": self.source.fps, "width": self.source.width,
                       "height": self.source.height, "reconnects": self.source.reconnects},
            "model": {"weights": self.cfg.model.weights, "imgsz": self.cfg.model.imgsz, "conf": self.cfg.model.conf},
            "annotate": self.annotate, "save_video": self.cfg.output.save_video,
            "events": self.events.n, "final_state": state,
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log.info("done: %d frames in %.1f s (%.1f FPS overall)", n, wall, n / wall if wall else 0)
        return summary

    def _write_state(self, state: dict[str, Any], fps: float, frames: int, ann: np.ndarray | None,
                     final: bool = False) -> None:
        state = {**state, "fps": round(fps, 2), "frames": frames, "final": final,
                 "violations": list(self.violations)[:20], "source": self.cfg.source.name,
                 "lanes": [ln.name for ln in self.cfg.lanes], "signal_groups": list(self.cfg.signals.groups)}
        _atomic_write(self.run_dir / "state.json", json.dumps(state))
        if ann is not None and self.cfg.output.live_jpeg:
            import cv2

            img = ann
            if img.shape[1] > 1280:
                img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                tmp = self.run_dir / "live.jpg.tmp"
                tmp.write_bytes(buf.tobytes())
                os.replace(tmp, self.run_dir / "live.jpg")


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


def _cfg_dict(cfg: TrafficConfig) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(cfg)
