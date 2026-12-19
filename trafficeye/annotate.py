"""Overlay drawing and annotated-video writing (H.264 through ffmpeg when available)."""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import TrafficConfig
from .types import Track

log = logging.getLogger(__name__)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (255, 180, 0), "truck": (0, 165, 255), "bus": (0, 220, 255), "motorcycle": (255, 0, 200),
    "bicycle": (120, 255, 120), "person": (200, 200, 200)}
SIGNAL_COLORS = {"red": (0, 0, 255), "yellow": (0, 215, 255), "green": (0, 200, 0), "unknown": (160, 160, 160)}
LANE_COLORS = [(255, 128, 0), (0, 200, 255), (200, 0, 255), (0, 255, 128), (255, 0, 128), (128, 255, 0)]


def _ipt(p: tuple[float, float]) -> tuple[int, int]:
    return (int(round(p[0])), int(round(p[1])))


def _text(img: np.ndarray, s: str, org: tuple[int, int], scale: float, color=(255, 255, 255), th: int = 1,
          bg: tuple[int, int, int] | None = (0, 0, 0)) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    if bg is not None:
        (w, h), base = cv2.getTextSize(s, font, scale, th)
        cv2.rectangle(img, (org[0] - 2, org[1] - h - 3), (org[0] + w + 2, org[1] + base), bg, -1)
    cv2.putText(img, s, org, font, scale, color, th, cv2.LINE_AA)


class Annotator:
    def __init__(self, cfg: TrafficConfig) -> None:
        self.cfg = cfg
        self.flagged: dict[int, str] = {}  # track id -> rule type (stays red on screen)

    def draw(self, img: np.ndarray, tracks: list[Track], speeds: dict[int, float], state: dict[str, Any],
             fps: float, frame_ms: float | None = None) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        s = w / 1280.0
        th = max(1, int(round(2 * s)))
        overlay = out.copy()
        signals = state.get("signals", {})
        for i, ln in enumerate(self.cfg.lanes):
            col = LANE_COLORS[i % len(LANE_COLORS)]
            pts = np.array([_ipt(p) for p in ln.polygon], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], col)
        cv2.addWeighted(overlay, 0.12, out, 0.88, 0, out)
        for i, ln in enumerate(self.cfg.lanes):
            col = LANE_COLORS[i % len(LANE_COLORS)]
            pts = np.array([_ipt(p) for p in ln.polygon], dtype=np.int32)
            cv2.polylines(out, [pts], True, col, th, cv2.LINE_AA)
            a, b = ln.direction
            cv2.arrowedLine(out, _ipt(a), _ipt(b), col, th, cv2.LINE_AA, tipLength=0.04)
            if ln.count_line:
                cv2.line(out, _ipt(ln.count_line[0]), _ipt(ln.count_line[1]), (255, 255, 255), th, cv2.LINE_AA)
            if ln.stop_line:
                sc = SIGNAL_COLORS.get(signals.get(ln.signal_group or "", "unknown"), SIGNAL_COLORS["unknown"])
                cv2.line(out, _ipt(ln.stop_line[0]), _ipt(ln.stop_line[1]), sc, th * 2, cv2.LINE_AA)
            fwd = sum(state.get("counts", {}).get(ln.name, {}).get("forward", {}).values())
            px = min(ln.polygon, key=lambda p: p[1])
            _text(out, f"{ln.name}: {fwd}", (int(px[0]), int(px[1]) + int(18 * s)), 0.55 * s, col, th)
        if self.cfg.signals.mode == "color":
            for g in self.cfg.signals.groups.values():
                if g.roi:
                    col = SIGNAL_COLORS.get(signals.get(g.name, "unknown"), SIGNAL_COLORS["unknown"])
                    cv2.rectangle(out, (g.roi[0], g.roi[1]), (g.roi[2], g.roi[3]), col, th)
        for tr in tracks:
            col = CLASS_COLORS.get(tr.cls, (255, 255, 255))
            flag = self.flagged.get(tr.track_id)
            if flag:
                col = (0, 0, 255)
            cv2.rectangle(out, (int(tr.x1), int(tr.y1)), (int(tr.x2), int(tr.y2)), col, th, cv2.LINE_AA)
            label = f"{tr.cls} #{tr.track_id}"
            if tr.track_id in speeds:
                label += f" {speeds[tr.track_id]:.0f} km/h"
            if flag:
                label += f" {flag.upper().replace('_', '-')}"
            _text(out, label, (int(tr.x1), max(int(14 * s), int(tr.y1) - 4)), 0.45 * s, (255, 255, 255), 1,
                  bg=col if flag else (40, 40, 40))
        self._hud(out, state, fps, frame_ms, s)
        return out

    def _hud(self, img: np.ndarray, state: dict[str, Any], fps: float, frame_ms: float | None, s: float) -> None:
        lines = [f"TrafficEye  {fps:5.1f} FPS" + (f"  {frame_ms:5.1f} ms" if frame_ms is not None else "")]
        ct = state.get("class_totals", {})
        if ct:
            lines.append("  ".join(f"{k}:{v}" for k, v in sorted(ct.items())))
        for ln, q in state.get("queues", {}).items():
            fl = state.get("flow_per_min", {}).get(ln, 0.0)
            qs = f"queue {q['vehicles']}" + (f" ({q['length_m']:.0f} m)" if q.get("length_m") else "")
            lines.append(f"{ln}: {fl:.0f} veh/min  {qs}")
        sig = state.get("signals", {})
        if sig:
            lines.append("signal " + " ".join(f"{g}={v}" for g, v in sig.items()) + f" [{state.get('signal_mode')}]")
        rt = state.get("rule_totals", {})
        lines.append(f"red-light {rt.get('red_light', 0)}  wrong-way {rt.get('wrong_way', 0)}")
        rec = state.get("recommendation")
        if rec:
            lines.append("rec. green (sim): " + " ".join(f"{p}={g:.0f}s" for p, g in rec["green_s"].items()))
        sc = 0.5 * s
        lh = int(22 * s)
        wmax = max(cv2.getTextSize(x, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0] for x in lines)
        x0, y0 = int(10 * s), int(10 * s)
        sub = img[y0:y0 + lh * len(lines) + int(8 * s), x0:x0 + wmax + int(14 * s)]
        sub[:] = (sub * 0.35).astype(np.uint8)
        for i, x in enumerate(lines):
            _text(img, x, (x0 + int(6 * s), y0 + lh * (i + 1) - int(4 * s)), sc,
                  (0, 255, 255) if i == 0 else (255, 255, 255), 1, bg=None)


class VideoWriter:
    """Writes BGR frames to H.264 MP4 via an ffmpeg pipe; falls back to OpenCV mp4v if ffmpeg is absent."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], crf: int = 23) -> None:
        self.path = path
        self.size = size
        self.proc: subprocess.Popen[bytes] | None = None
        self.cv: cv2.VideoWriter | None = None
        ff = shutil.which("ffmpeg")
        if ff:
            cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                   "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            log.info("writing H.264 video %s via ffmpeg", path)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            log.warning("ffmpeg not found; writing mp4v video %s (not H.264)", path)

    def write(self, img: np.ndarray) -> None:
        if img.shape[1] != self.size[0] or img.shape[0] != self.size[1]:
            img = cv2.resize(img, self.size)
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
        elif self.cv is not None:
            self.cv.write(img)

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=120)
        if self.cv is not None:
            self.cv.release()
