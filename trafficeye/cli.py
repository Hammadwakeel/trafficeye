"""Command line interface: ``trafficeye run | serve | calibrate | validate``."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from pathlib import Path

from .config import ConfigError, load_config

log = logging.getLogger("trafficeye")


def _setup_logging(level: str, run_dir: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(run_dir / "trafficeye.log", encoding="utf-8"))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _serve(run_dir: Path, host: str, port: int) -> None:
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(run_dir), host=host, port=port, log_level="warning")


def cmd_run(a: argparse.Namespace) -> int:
    cfg = load_config(a.config)
    if a.output_dir:
        cfg.output.dir = a.output_dir
    if a.weights:
        cfg.model.weights = a.weights
    if a.tracker:
        cfg.model.tracker = a.tracker
    if a.classes:
        cfg.model.classes = a.classes.split(",")
    if a.agnostic_nms:
        cfg.model.agnostic_nms = True
    if a.stitch:
        cfg.stitching.enabled = True
    for k in ("max_gap_s", "gate_h", "min_hist_sim"):
        if getattr(a, f"stitch_{k}") is not None:
            setattr(cfg.stitching, k, getattr(a, f"stitch_{k}"))
    for k in ("deadband_px", "confirm_frames", "min_displacement_px"):
        if getattr(a, k) is not None:
            setattr(cfg.counting, k, getattr(a, k))
    if a.no_video:
        cfg.output.save_video = False
    if a.headless:
        cfg.output.save_video = False
        cfg.output.live_jpeg = False
    run_dir = Path(cfg.output.dir)
    _setup_logging(a.log_level, run_dir)
    from .pipeline import Pipeline

    if a.serve:
        th = threading.Thread(target=_serve, args=(run_dir, a.host, a.serve), daemon=True)
        th.start()
        log.info("dashboard on http://%s:%d", a.host, a.serve)
    summary = Pipeline(cfg, max_frames=a.max_frames).run()
    keys = ("frames", "fps_overall", "fps_steady", "latency_ms", "events")
    print(json.dumps({k: summary[k] for k in keys}, indent=2))
    if a.serve and a.keep_serving:
        log.info("pipeline finished; dashboard keeps serving (Ctrl+C to stop)")
        th.join()
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    _setup_logging(a.log_level)
    _serve(Path(a.dir), a.host, a.port)
    return 0


def cmd_validate(a: argparse.Namespace) -> int:
    cfg = load_config(a.config)
    print(f"OK: source={cfg.source.uri} lanes={[ln.name for ln in cfg.lanes]} signals={cfg.signals.mode} "
          f"calibrated={cfg.calibration is not None}")
    return 0


def cmd_calibrate(a: argparse.Namespace) -> int:
    """Fit the homography and report residuals and held-out distance checks (optionally draw a grid)."""
    from .speed import Calibration

    cfg = load_config(a.config)
    if cfg.calibration is None:
        print("no calibration section in config", file=sys.stderr)
        return 2
    c = cfg.calibration
    cal = Calibration.from_points(c.image_points, c.world_points)
    res = {"homography": cal.h.round(8).tolist(),
           "fit_residuals_m": [round(x, 4) for x in cal.reprojection_errors_m(c.image_points, c.world_points)],
           "checks": []}
    for ch in c.checks:
        est = cal.distance_m(ch.a, ch.b)
        res["checks"].append({"note": ch.note, "known_m": ch.distance_m, "estimated_m": round(est, 3),
                              "error_pct": round(100 * (est - ch.distance_m) / ch.distance_m, 2)})
    print(json.dumps(res, indent=2))
    if a.image:
        import cv2
        import numpy as np

        img = cv2.imread(a.image)
        if img is None:
            print(f"cannot read {a.image}", file=sys.stderr)
            return 2
        hinv = np.linalg.inv(cal.h)
        ws = np.array(c.world_points)
        x0, y0 = ws.min(axis=0) - a.grid_margin
        x1, y1 = ws.max(axis=0) + a.grid_margin

        def to_img(x: float, y: float) -> tuple[int, int]:
            v = hinv @ np.array([x, y, 1.0])
            return (int(v[0] / v[2]), int(v[1] / v[2]))

        for x in np.arange(np.floor(x0), x1 + 1e-9, a.grid_step):
            cv2.line(img, to_img(x, y0), to_img(x, y1), (0, 255, 255), 1, cv2.LINE_AA)
        for y in np.arange(np.floor(y0), y1 + 1e-9, a.grid_step):
            cv2.line(img, to_img(x0, y), to_img(x1, y), (0, 255, 255), 1, cv2.LINE_AA)
        for p in c.image_points:
            cv2.circle(img, (int(p[0]), int(p[1])), 6, (0, 0, 255), 2)
        for ch in c.checks:
            cv2.line(img, (int(ch.a[0]), int(ch.a[1])), (int(ch.b[0]), int(ch.b[1])), (255, 0, 255), 2)
        cv2.imwrite(a.out, img)
        print(f"grid overlay -> {a.out}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="trafficeye", description="Edge traffic analytics for NVIDIA Jetson")
    ap.add_argument("--log-level", default="INFO")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline on one camera config")
    r.add_argument("--config", required=True)
    r.add_argument("--max-frames", type=int, default=None)
    r.add_argument("--output-dir", default=None, help="override output.dir")
    r.add_argument("--weights", default=None, help="override model.weights")
    r.add_argument("--tracker", default=None, help="override model.tracker (bytetrack.yaml, botsort.yaml or a file)")
    r.add_argument("--classes", default=None, help="override model.classes, comma-separated")
    r.add_argument("--agnostic-nms", action="store_true", help="class-agnostic NMS (override model.agnostic_nms)")
    r.add_argument("--stitch", action="store_true", help="enable tracklet stitching (override stitching.enabled)")
    r.add_argument("--stitch-max-gap-s", type=float, default=None, help="override stitching.max_gap_s")
    r.add_argument("--stitch-gate-h", type=float, default=None, help="override stitching.gate_h")
    r.add_argument("--stitch-min-hist-sim", type=float, default=None, help="override stitching.min_hist_sim")
    r.add_argument("--deadband-px", type=float, default=None, help="override counting.deadband_px")
    r.add_argument("--confirm-frames", type=int, default=None, help="override counting.confirm_frames")
    r.add_argument("--min-displacement-px", type=float, default=None, help="override counting.min_displacement_px")
    r.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    r.add_argument("--headless", action="store_true", help="no drawing at all (benchmark mode)")
    r.add_argument("--serve", type=int, default=0, metavar="PORT", help="also serve the dashboard on PORT")
    r.add_argument("--host", default="0.0.0.0")
    r.add_argument("--keep-serving", action="store_true", help="keep the dashboard up after the run ends")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="serve the dashboard for a run directory")
    s.add_argument("--dir", required=True)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=cmd_serve)

    v = sub.add_parser("validate", help="validate a config file")
    v.add_argument("--config", required=True)
    v.set_defaults(func=cmd_validate)

    c = sub.add_parser("calibrate", help="fit the speed homography, report residuals and distance checks")
    c.add_argument("--config", required=True)
    c.add_argument("--image", default=None, help="frame to draw a metric grid on")
    c.add_argument("--out", default="calibration_grid.jpg")
    c.add_argument("--grid-step", type=float, default=2.0)
    c.add_argument("--grid-margin", type=float, default=0.0)
    c.set_defaults(func=cmd_calibrate)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return int(a.func(a))
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
