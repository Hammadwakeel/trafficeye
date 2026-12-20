# TrafficEye: edge traffic analytics on NVIDIA Jetson Orin Nano

TrafficEye turns an existing traffic camera (RTSP or a recorded file) into lane-level traffic data
**on the device**: vehicle detection and classification, per-lane directional counts, speed from a
ground-plane homography, queue length, stop-line (red-light) and wrong-way events with snapshots, and
an adaptive green-split *recommendation*. An operator dashboard shows it live. Only counts, events and
optional snapshots leave the box. It reads **no licence plates and no faces**.

![demo](media/demo.gif)

Full demo (55 s, real Jetson output): [`media/demo.mp4`](media/demo.mp4)

<!-- RESULTS-HEADLINE -->

## Who it is for

- **City / road authorities and ITS integrators** who want counts, speeds and queues per approach from
  cameras they already have, without streaming video to a cloud.
- **Traffic engineering consultants** doing turning-movement and speed surveys from recorded footage
  (file input, CSV/JSON-lines output).
- **Smart-junction pilots** that need a red-light / stop-line event feed and a data-driven green split
  to evaluate before touching the controller (the split is a simulation output; TrafficEye never drives
  a signal).

## Architecture

```mermaid
flowchart LR
  subgraph Jetson["Jetson Orin Nano (Docker, JetPack 6)"]
    SRC["VideoSource<br/>file / image seq / RTSP<br/>reconnect + latest-frame reader"] --> DET["YOLO11n/s TensorRT<br/>FP16 or INT8"]
    DET --> TRK["ByteTrack"]
    TRK --> AN["TrafficAnalytics<br/>lanes + line counts, homography speed,<br/>queues, signal state, red-light and<br/>wrong-way rules, green split (sim)"]
    AN --> EV["events.jsonl / .csv<br/>+ snapshots"]
    AN --> VID["annotated H.264<br/>+ FPS HUD"]
    AN --> ST["state.json + live.jpg"]
    ST --> API["FastAPI :8080"]
    EV --> API
  end
  API --> UI["Dashboard (browser)"]
  CTRL["Signal controller / operator"] -- "POST /api/signal (manual mode)" --> API
```

Package layout (`trafficeye/`): `config.py` (typed, validated per-camera YAML), `source.py`,
`detector.py`, `lanes.py`, `speed.py`, `queueing.py`, `signals.py`, `rules.py`, `recommend.py`,
`analytics.py` (pure python: unit-testable without a detector), `events.py`, `annotate.py`,
`pipeline.py`, `server.py` + `dashboard/index.html`, `cli.py`.

## Quick start (Jetson, JetPack 6.0)

```bash
git clone <this repo> trafficeye && cd trafficeye
scripts/download_media.sh                       # two Pexels clips -> media_in/raw (or use your camera)
docker compose build
docker compose run --rm --entrypoint bash trafficeye scripts/make_inputs.sh          # 1080p camera inputs
docker compose run --rm --entrypoint python3 trafficeye \
    scripts/jetson/export_engines.py --models yolo11n --precisions fp16             # TensorRT engine (once)
docker compose up                                # pipeline + dashboard on http://<jetson-ip>:8080
TRAFFICEYE_CONFIG=configs/junction_london.yaml docker compose up                    # another camera
```

INT8 engines need the COCO calibration images: `python3 scripts/eval/prepare_coco.py` (after downloading
`val2017.zip` and `annotations_trainval2017.zip` to `data/coco/`), then `--precisions int8`.

CLI (inside the container or any Python >= 3.10 environment with `pip install .[detector]`):

```bash
trafficeye validate  --config configs/highway_uk.yaml
trafficeye calibrate --config configs/highway_uk.yaml --image frame.png --out grid.jpg
trafficeye run       --config configs/highway_uk.yaml --serve 8080      # pipeline + live dashboard
trafficeye run       --config cam.yaml --headless --max-frames 3000     # benchmark mode
trafficeye serve     --dir runs/highway_uk --port 8080                  # replay a finished run
```

Live camera: copy `configs/example_rtsp.yaml`, set `source.uri` (keep credentials out of the file, e.g.
inject the URL from your secrets store), draw lanes on a frame of that camera. Streams are read over
TCP by a background thread that keeps only the newest frame, with exponential-backoff reconnects.

## Configuration

One YAML per camera: source, model, lanes (polygon, legal direction, count line, stop line, signal
group, phase), ignore zones, speed calibration (image points + metric points + held-out checks),
signal input, rule thresholds, recommendation and outputs. Every key is validated and unknown keys are
rejected. Full reference: [`docs/CONFIG.md`](docs/CONFIG.md); examples in [`configs/`](configs).

### How the analytics work

| feature | method |
|---|---|
| detection | YOLO11n / YOLO11s, COCO weights (car, bus, truck, motorcycle, bicycle, person) or YOLO11s fine-tuned on UA-DETRAC (car, bus, van, others); TensorRT FP16 or INT8, 640x640; optional class-agnostic NMS |
| tracking | ByteTrack or BoT-SORT (Ultralytics implementations); tracker YAMLs in `configs/trackers/` |
| lane counting | box bottom-centre crosses the lane's count line; side is first fixed when the track appears, a 3 px hysteresis band and 2-frame confirmation reject jitter, optional minimum travel across the line; forward / reverse from the lane's direction vector; one count per track and direction (`counting:` section) |
| speed | homography from >= 4 road points (lane-marking geometry, normalised DLT, held-out distance checks), constant-velocity Kalman filter on the ground point in metres, only inside the calibrated zone (convex hull of the points, +10 %) |
| queue and occupancy | vehicles in the lane below 5 km/h for >= 1 s; queue length = farthest queued vehicle from the stop line (metres when calibrated); time occupancy % per lane over 60 s |
| signal state | `schedule` (fixed-time plan), `manual` (REST API / controller integration), or `color` (HSV classifier on a signal-head ROI, 3-frame persistence; a heuristic, not a trained model) |
| red-light rule | vehicle seen before the stop line, then past it for >= 3 frames and >= 1 m (or px) while its group had been red for >= `grace_s`; state sampled at the first frame past the line; yellow never counts |
| wrong-way rule | ground-plane velocity against the lane direction (cos < -0.5) for >= 1 s and >= 3 m, inside the speed zone; a rigid-motion check rejects boxes whose bottom edge moves while the top does not (occlusion) |
| signal plan | Webster cycle C0 = (1.5 L + 5) / (1 - Y) from per-approach flow ratios (flow / saturation flow), clamped to min/max cycle; green split proportional to flow ratio, queue-weighted. **Recommendation only, never sent to a controller.** |

## Results

<!-- RESULTS -->

## Limitations

<!-- LIMITATIONS -->

## Tests and CI

`pytest` runs 47 CPU-only tests (no GPU, no detector): geometry and lane counting with jitter, homography
recovery and speed on a synthetic camera (exact and with 2 px noise), red-light and wrong-way rules
(green / yellow / grace period / jitter at the line / first-seen-past-line / pedestrians), queues and the
green split, signal providers and colour classification, config validation, and an end-to-end pipeline
run on a synthetic clip with a scripted tracker plus the REST API. GitHub Actions runs `ruff` and
`pytest` on Python 3.10-3.12 and validates every config.

```bash
pip install -e ".[dev]" && ruff check . && pytest -q
```

## Licences

- TrafficEye source code: MIT (`LICENSE`).
- **Ultralytics YOLO11 (weights and the `ultralytics` package) is AGPL-3.0.** The Docker image and any
  deployment that bundles Ultralytics are subject to AGPL-3.0 (source availability for network use) unless
  you hold an Ultralytics Enterprise licence. The detector sits behind a small interface
  (`trafficeye/detector.py`, `TrackerProtocol`), so another detector can be swapped in.
- NVIDIA base image / JetPack components: NVIDIA licence terms.
- Demo footage: Pexels License; evaluation data: UA-DETRAC (CC BY-NC-SA 3.0) and COCO (CC BY 4.0
  annotations). Details and URLs: [`media/SOURCES.md`](media/SOURCES.md). Raw clips and datasets are not
  committed.
