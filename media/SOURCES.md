# Media and data sources

Raw input clips and datasets are **not** committed (see `.gitignore`). `media/demo.mp4` and
`media/demo.gif` are TrafficEye's annotated output (modified works) produced on a Jetson Orin Nano.

## Demo / benchmark footage (Pexels License)

| Clip | Source | Creator | Original file | Used for |
|---|---|---|---|---|
| UK dual carriageway, elevated fixed camera | https://www.pexels.com/video/traffic-flow-in-the-highway-2103099/ | Mike Bird | 2560x1440, 30 fps, 60.0 s | demo part 1, all FPS / latency / power benchmarks, speed calibration check |
| London junction approach with signals, road-level fixed camera | https://www.pexels.com/video/vehicles-on-driving-at-an-intersection-5030848/ | George Morina | 2560x1440, 29.97 fps, 20.1 s | demo part 2 (colour-detected signal, stop line, queue) |

Licence: [Pexels License](https://www.pexels.com/license/): free to use, modification allowed,
attribution not required (given here anyway); do not sell unaltered copies, do not redistribute
unaltered copies on stock platforms, do not imply endorsement, do not show identifiable people in a bad
light. Both clips were transcoded to 1920x1080 H.264 as the "camera" input (`scripts/make_inputs.sh`);
download with `scripts/download_media.sh`.

**Privacy and disclaimer.** TrafficEye does not read licence plates or faces and stores no identity
data; number plates are legible in the original stock footage and remain visible in the annotated demo
only because the source clips show them. Lanes, stop lines and signal ROIs were drawn by us for the
demo. Any red-light or wrong-way overlay is an automatic model output for a technical demonstration,
not a claim that a driver committed an offence.

## Datasets (downloaded by scripts, never committed)

| Dataset | Licence | Used for | Script |
|---|---|---|---|
| UA-DETRAC training sequences MVI_40201, MVI_63544, MVI_20035, MVI_39821 (https://sites.google.com/view/daweidu/projects/ua-detrac); frames fetched from the public Hugging Face mirror `abhineet123/ua_detrac` (`ua_detrac_training_set.zip`), annotations (DETRAC-Train-Annotations-XML) from the official Google Drive | CC BY-NC-SA 3.0 (research use; the mirror's own tag says CC BY 4.0, we follow the original terms) | counting accuracy against ground-truth tracks | `scripts/eval/fetch_detrac.py`, `scripts/eval/prepare_detrac.py` |
| COCO val2017 images + instances annotations (https://cocodataset.org) | annotations CC BY 4.0; images under their Flickr licences | INT8 calibration (300 images) and FP16 / INT8 / PyTorch mAP (remaining traffic-subset images) | `scripts/eval/prepare_coco.py` |
| YOLO11n / YOLO11s weights (https://github.com/ultralytics/assets) | AGPL-3.0 (Ultralytics) | detector | `scripts/jetson/export_engines.py` |

Committed derived data: `results/raw/counting/gt/*.json` and `configs/detrac/*.yaml` contain line
positions, ground-truth crossing counts and the ignored-region rectangles derived from the UA-DETRAC
annotations (attribution above, same CC BY-NC-SA 3.0 terms).

UA-DETRAC citation: L. Wen, D. Du, Z. Cai, Z. Lei, M.-C. Chang, H. Qi, J. Lim, M.-H. Yang, S. Lyu,
"UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking", Computer Vision
and Image Understanding, 2020 (arXiv:1511.04136).

Road-marking reference for the speed calibration: UK Department for Transport, *Traffic Signs Manual,
Chapter 5: Road Markings* (2018), table 7-3: lane line diagram 1005.1 = 2 m mark, 7 m gap
(https://assets.publishing.service.gov.uk/media/5c4ace6ded915d38a0611abc/traffic-signs-manual-chapter-05.pdf).
