# Camera configuration reference

One YAML file per camera. Image coordinates are pixels of the source frame (after
`source.resize_width`); world coordinates are metres on the road plane. Unknown keys are rejected with
the offending key in the error (`trafficeye validate --config cam.yaml`).

```yaml
source:
  uri: rtsp://192.0.2.10:554/stream1   # file, image sequence (img%06d.jpg), rtsp/http URL or USB index "0"
  name: cam-01
  resize_width: 1920                   # optional downscale before everything else
  fps: null                            # override (required for image sequences)
  loop: false                          # files: restart at the end
  realtime: false                      # files: pace playback to native fps (camera simulation)
  start_s: 0
  duration_s: null
  reconnect: {max_retries: 0, backoff_s: 2, max_backoff_s: 30}   # live streams; 0 = retry forever

model:
  weights: models/yolo11n_fp16.engine  # .engine (TensorRT), .onnx or .pt
  imgsz: 640
  conf: 0.25
  iou: 0.7
  classes: [car, bus, truck, motorcycle, bicycle, person]
  device: "0"
  tracker: bytetrack.yaml              # Ultralytics ByteTrack settings

lanes:                                 # any number of lanes
  - name: in-L1
    polygon: [[x, y], ...]             # lane area (>= 3 points); lane membership uses the box bottom-centre
    direction: [[x, y], [x, y]]        # upstream -> downstream (legal travel direction)
    count_line: [[x, y], [x, y]]       # optional: directional counting line
    stop_line: [[x, y], [x, y]]        # optional: stop line for the red-light rule and queue length
    signal_group: main                 # optional: which signal group controls this lane
    phase: A                           # optional: phase name for the green-split recommendation

ignore_zones:                          # optional polygons; tracks whose anchor is inside are dropped
  - [[x, y], ...]

calibration:                           # optional; enables km/h speeds and queue length in metres
  image_points: [[x, y], ...]          # >= 4 points on the road plane (least squares for > 4)
  world_points: [[X, Y], ...]          # the same points in metres
  checks:                              # optional held-out distances, reported by `trafficeye calibrate`
    - {a: [x, y], b: [x, y], distance_m: 9, note: "lane dash period"}

speed: {window_s: 1.0, min_span_s: 0.4, max_kmh: 250, smoothing: 0.5}
counting: {deadband_px: 3, confirm_frames: 2, min_displacement_px: 0}   # line-crossing rules (optional section)
queue: {stop_speed_kmh: 5, stop_px_per_s: 10, min_stopped_s: 1.0}

signals:
  mode: none | schedule | manual | color
  groups:
    main:
      schedule: [[green, 30], [yellow, 3], [red, 40]]   # schedule mode, seconds, on the video clock
      offset_s: 0
      initial: unknown                                   # manual mode start state
      roi: [x1, y1, x2, y2]                              # color mode: box around the signal head
  color: {min_value: 150, min_saturation: 90, min_fraction: 0.01, persist_frames: 3}

rules:
  red_light: {enabled: true, grace_s: 0.0, confirm_frames: 3, min_past_m: 1.0, min_past_px: 8,
              classes: [car, bus, truck, motorcycle, bicycle]}
  wrong_way: {enabled: true, min_duration_s: 1.0, min_distance_m: 3.0, min_distance_px: 40,
              cos_threshold: -0.5, classes: [car, bus, truck, motorcycle]}

recommend:                             # simulation output only, never sent to a controller
  enabled: true
  cycle_s: 90
  lost_time_s: 12
  min_green_s: 10
  max_green_s: 70
  weight_queue: 1.0
  weight_flow: 1.0
  flow_window_s: 60
  phases: {A: [in-L1, in-L2], B: [out]}   # default: grouped by lane.phase / signal_group / lane name

output:
  dir: runs/cam-01
  save_video: true                     # annotated H.264 MP4 (ffmpeg) with FPS HUD
  video_name: annotated.mp4
  video_crf: 23
  snapshots: true                      # JPEG per rule event
  state_every_s: 0.5                   # dashboard state.json + live.jpg cadence
  live_jpeg: true
  log_tracks: false                    # tracks.csv with every box (offline evaluation)
```

## Run directory

| file | content |
|---|---|
| `events.jsonl`, `events.csv` | one record per count / red_light / wrong_way event (time, lane, track, class, direction, speed, snapshot) |
| `state.json` | latest dashboard state (atomic writes) |
| `live.jpg` | latest annotated frame |
| `summary.json` | frames, FPS, latency p50/p95 per stage, final state |
| `timings.csv` | per-frame stage timings |
| `snapshots/` | violation snapshots |
| `signal_override.json` | written by `POST /api/signal` (manual signal mode) |
| `trafficeye.log` | log |

## Drawing lanes and calibrating

1. Grab a frame: `ffmpeg -i rtsp://... -frames:v 1 frame.png`.
2. Read pixel coordinates in any image viewer and write the lanes.
3. For speed, pick >= 4 road points with known metric positions (lane-marking corners, dash starts with
   a known marking standard, measured distances), add held-out `checks`, then
   `trafficeye calibrate --config cam.yaml --image frame.png --out grid.jpg` prints the fit residuals and
   check errors and draws a metric grid for a visual sanity check.
