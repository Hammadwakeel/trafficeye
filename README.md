# TrafficEye: edge traffic analytics on NVIDIA Jetson Orin Nano

TrafficEye turns an existing traffic camera (RTSP or a recorded file) into lane-level traffic data
**on the device**: vehicle detection and classification, per-lane directional counts, speed from a
ground-plane homography, queue length, stop-line (red-light) and wrong-way events with snapshots, and
an adaptive green-split *recommendation*. An operator dashboard shows it live. Only counts, events and
optional snapshots leave the box. It reads **no licence plates and no faces**.

![demo](media/demo.gif)

Full demo (55 s, real Jetson output): [`media/demo.mp4`](media/demo.mp4)

**Measured on a Jetson Orin Nano 8 GB (15 W mode), UA-DETRAC test split (all 40 sequences, 55,021 frames,
1,468 line crossings):** line-count accuracy **91.8 %** (YOLO11s COCO, FP16, ByteTrack), event-level F1 93.4 %,
HOTA 65.8 / MOTA 71.6 / IDF1 78.2; fine-tuning YOLO11s on the UA-DETRAC train split raises class-agnostic
mAP50-95 from 0.579 to 0.628 but does **not** improve counting (83.9-89.9 % across 6 tracker settings; more false and duplicate crossings), and neither did tracker tuning or tracklet stitching chosen on validation. Throughput
20.4 FPS (YOLO11s FP16) / 23.9 FPS (INT8) for 1080p headless, 2 streams 36.8-39.3 FPS total at 6-9.5 W board
power. Full tables: [`results/summary.md`](results/summary.md).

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

All numbers below are produced by `scripts/make_summary.py` from the raw logs in `results/raw/` (generated
tables: [`results/summary.md`](results/summary.md)). Hardware: Jetson Orin Nano 8 GB devkit, L4T R36.3 /
JetPack 6.0, TensorRT 8.6.2, `nvpmodel` 15 W mode, one board, no other load during the benchmarks.

### Evaluation protocol (UA-DETRAC)

- **Data**: UA-DETRAC (CC BY-NC-SA 3.0; frames from the Hugging Face mirror, official XML annotations), not
  committed. **Test** = all 40 official test sequences. **Validation** = 6 train sequences held out from
  fine-tuning (MVI_20012, 39801, 39861, 40141, 40752, 63525; 326 crossings), used for every tracker / NMS /
  counting-rule / stitching choice. Test was run once per chosen configuration.
- **Counting ground truth**: DETRAC has no lane or line annotations, so each sequence gets one horizontal count
  line (chosen automatically from the GT tracks, `scripts/eval/prepare_detrac.py`); a GT crossing is a GT track
  whose box bottom-centre crosses it (down / up). DETRAC ignored regions are ignore zones.
- **Count accuracy** = 100 - sum over sequences and directions of |pred - GT| / total GT crossings.
  **Event-level** precision / recall / F1 match every predicted crossing to a GT crossing (no cancellation).
- **Tracking**: TrackEval (HOTA, CLEAR, Identity), class-agnostic, predictions in ignored regions removed.
- **Detection**: class-agnostic vehicle mAP on every 10th test frame (5,625 images, ignored regions masked).

### Detection (UA-DETRAC test, class-agnostic mAP50-95)

| model | sunny | cloudy | rainy | night | all |
|---|---:|---:|---:|---:|---:|
| YOLO11n COCO | 0.543 | 0.559 | 0.503 | 0.553 | 0.536 |
| YOLO11s COCO | 0.570 | 0.597 | 0.554 | 0.605 | 0.579 |
| YOLO11s fine-tuned (PyTorch) | **0.686** | **0.668** | **0.572** | **0.620** | **0.628** |
| YOLO11s fine-tuned (TensorRT INT8) | 0.672 | 0.654 | 0.526 | 0.580 | 0.597 |

Fine-tuning: COCO YOLO11s, UA-DETRAC train split minus validation (54 sequences, every 10th frame, 7,509 frames
+ 35 % synthetic night / rain / blur copies), 4 classes, batch 4, 640 px, SGD, on the Jetson (12.8 min/epoch);
best validation epoch 2 of 8 (early stop). COCO traffic subset mAP (6 classes) and FP16/INT8 deltas:
`results/summary.md`.

### Counting and tracking (UA-DETRAC test, 40 sequences, 1,468 crossings)

| detector + tracker (settings) | count acc % | sunny | cloudy | rainy | night | event F1 % | HOTA | MOTA | IDF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n COCO FP16 + ByteTrack (defaults) | 90.4 | 93.6 | 90.2 | 82.9 | 92.0 | 91.9 | 62.0 | 66.7 | 73.6 |
| **YOLO11s COCO FP16 + ByteTrack (defaults)** | **91.8** | 94.1 | 91.1 | 84.2 | **95.2** | **93.4** | 65.8 | 71.6 | 78.2 |
| YOLO11s fine-tuned FP16 + ByteTrack (defaults) | 87.5 | 91.8 | 89.2 | 76.9 | 87.7 | 90.3 | 63.9 | 66.9 | 74.4 |
| YOLO11s fine-tuned FP16 + BoT-SORT | 87.5 | 92.8 | 90.2 | 73.5 | 87.2 | 90.7 | 65.9 | 68.7 | 75.6 |
| YOLO11s COCO FP16, val-selected (ByteTrack b90, agnostic NMS, naive rule) | 85.3 | 91.5 | 91.1 | 72.2 | 79.7 | 93.6 | 66.4 | **72.7** | **79.1** |
| YOLO11s fine-tuned FP16, val-selected (BoT-SORT, agnostic NMS) | 88.0 | 92.8 | 90.4 | 75.6 | 87.7 | 90.8 | **66.4** | 70.4 | 76.4 |
| YOLO11s fine-tuned INT8, val-selected (BoT-SORT, agnostic NMS) | 89.9 | **94.1** | **91.7** | 82.5 | 87.7 | 91.9 | 65.1 | 68.2 | 75.6 |
| YOLO11s COCO FP16, final val pick: + live tracklet stitching (2.5 s) | 85.0 | 91.0 | 90.4 | 71.8 | 80.0 | 93.1 | 66.6 | 72.7 | 79.9 |
| YOLO11s fine-tuned FP16, final val pick (BoT-SORT match 0.9, agnostic NMS) | 83.9 | 90.5 | 88.1 | 65.8 | 83.2 | 89.2 | 66.2 | 69.8 | 76.3 |
| YOLO11s fine-tuned INT8, same settings | 88.2 | 93.1 | 92.1 | 73.9 | 86.9 | 90.8 | 64.7 | 68.0 | 75.0 |

Count accuracy and per-weather columns are the live pipeline output with each row's settings; event F1 re-counts
each run's logged tracks with the default rule; tracking metrics use the logged IDs (after stitching when enabled).

What the ablations show (details in `results/summary.md`):

- **Fine-tuned vs COCO detector.** The fine-tuned model finds more of the GT crossings (event recall 94.7 % vs
  92.4 %) but adds false ones (precision 87.3 % vs 94.4 %): 65 crossings with no GT box, 83 by GT vehicles whose
  GT track does not cross, 55 counted twice. Net, counting is worse.
- **Counting rules** (same tracks re-counted): the hysteresis band + 2-frame confirmation is worth +6 points
  over a naive side-change rule for COCO (85.7 -> 91.8 %) and +17 for the fine-tuned model (70.2 -> 87.5 %); a
  15 px minimum-displacement rule helps the fine-tuned model (+2.9 to +3.9) and hurts COCO (-3.2 to -3.8).
- **Tracklet stitching** (online: a new ID is re-attached to a track lost <= 1.5-2.5 s ago if it appears inside a
  gate around the constant-velocity prediction with a similar box size; optional HSV colour-histogram check)
  moved validation count accuracy by at most +1.5 points (colour-histogram check: no gain, measured before the fix below) and costs 0.1-0.2 ms per frame
  (FP16 20.40 -> 20.28 FPS, INT8 23.87 -> 23.87 FPS). On test it does not help: COCO 91.5 -> 92.3 % in replay
  (+0.8) but 85.0 % live with the val-picked naive rule; for the fine-tuned model it lowers accuracy (87.5-87.7 ->
  75.7-84.3 % in replay), because joined fragments add crossings to a model that already over-counts and, likely, dense queues
  give wrong joins. A first version had an ID-revival bug (the tracker re-found an ID that had already been
  stitched, giving duplicate IDs); it was fixed and all stitching numbers here are from the fixed version (the
  buggy runs are kept as `*.stitchbug.json`).
- **Tracker tuning for the fine-tuned detector** (BoT-SORT buffer 60/90, match 0.9, low threshold 0.05, ByteTrack
  variants, class-agnostic NMS; 10 configurations on validation) changed validation count accuracy by <= 2
  points. The validation pick (BoT-SORT match 0.9) reached 83.9 % on test, below the defaults.
- **Validation-based selection did not transfer**: with 326 validation crossings (56 % in one sequence)
  differences of 1-2 points are noise. Both picks lost on test (COCO 91.8 -> 85.0-85.3 %, fine-tuned 87.5 ->
  83.9 %). The best test configuration is the default one, fixed before any test run.
- **Where the errors are** (event-level, COCO YOLO11s defaults): 1,357 of 1,468 GT crossings found (recall
  92.4 %); 80 extra crossings: 35 with no GT box, 27 by GT vehicles whose GT track does not cross the line, 18
  counted twice. Rain is the hardest condition for every configuration (72-84 %).

### Speed estimation

No speed ground truth was available (BrnoCompSpeed needs a signed research-licence request, not obtained), so
km/h error is **not measured**. Calibration check only: the highway homography is fitted to 8 lane-marking points
(UK 9 m dash period, 3.65 m lane width); five held-out marking distances are reproduced within ±1 % and the
lane width within 2.5 % (`results/raw/speed/calibration_highway_uk.json`, `docs/img/calibration_grid.jpg`). In the
demo the median count-line speed is 47.7 km/h (85th percentile 80.5) for slow, dense traffic; single outliers
up to ~165 km/h occur.

### Jetson throughput, latency, power (1080p highway clip, 1,800 frames)

| engine | mode | FPS | detect+track ms p50 / p95 | end-to-end ms p50 / p95 | board power W (mean) |
|---|---|---:|---:|---:|---:|
| YOLO11n FP16 | headless | 24.5 | 32.4 / 33.6 | 40.7 / 42.7 | 6.0 |
| YOLO11n INT8 | headless | 25.9 | 30.1 / 31.2 | 38.5 / 40.2 | 5.8 |
| YOLO11s FP16 | headless | 20.4 | 40.4 / 41.8 | 48.9 / 51.1 | 6.3 |
| YOLO11s INT8 | headless | 23.9 | 33.6 / 34.6 | 41.8 / 43.5 | 5.9 |
| YOLO11s FP16 | full (overlay + H.264 + dashboard) | 12.5 | 42.2 / 45.9 | 75.4 / 103.8 | 6.6 |
| YOLO11s INT8 | full | 14.4 | 35.4 / 38.5 | 67.7 / 92.0 | 6.5 |
| YOLO11s FP16 | 2 streams | 18.4 + 18.4 = 36.8 | | 55.1 / 60.0 (worst) | 8.4 |
| YOLO11s INT8 | 2 streams | 19.7 + 19.6 = 39.3 | | 51.7 / 54.7 (worst) | 7.5 |

Board power = tegrastats VDD_IN (500 ms), idle 3.1 W. Fine-tuned engines have the same architecture and input
size as YOLO11s, so their speed is the same. With two streams decode (CPU) rather than the GPU is the limit.


## Limitations

- **Counting accuracy is 91.8 %, not >= 95 %.** Fine-tuning, tracker tuning, tracklet stitching and rule
  changes, all chosen on validation, did not beat the default COCO YOLO11s + ByteTrack + hysteresis rule on test.
- **Line-count protocol is ours.** DETRAC has no count lines; one automatic horizontal line per sequence, GT
  crossings from GT tracks with the same rule. Crossings near frame edges or at track starts/ends are noisy,
  and the GT definition shares the default rule (which favours it in the rule ablation).
- **Small validation set** (6 sequences, 326 crossings): differences of 1-2 points are noise; selection on it
  did not transfer to test.
- **Per-lane counting is not evaluated on DETRAC** (no lane annotations); per-lane logic is covered by unit tests
  and the demo only.
- **Speed error not measured** (no licensed speed GT); calibration verified on held-out marking distances only.
- **Signal state from colour is an HSV heuristic** with a hand-placed ROI, no accuracy figure; red-light and
  wrong-way rules have unit tests but no labelled evaluation set.
- **Fine-tuned weights are not distributed**: they derive from UA-DETRAC (CC BY-NC-SA 3.0, non-commercial).
- OC-SORT was not evaluated (not in Ultralytics 8.3.51); ByteTrack and BoT-SORT were.
- All measurements in the 15 W power mode on one board; MAXN would be faster.


![dashboard](docs/img/dashboard.png)

## Tests and CI

`pytest` runs 52 CPU-only tests (no GPU, no detector): geometry and lane counting with jitter, homography
recovery and speed on a synthetic camera (exact and with 2 px noise), red-light and wrong-way rules
(tracklet stitching, green / yellow / grace period / jitter at the line / first-seen-past-line / pedestrians), queues and the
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
