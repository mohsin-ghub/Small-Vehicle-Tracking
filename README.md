# Small vehicle detection and tracking

This Python pipeline detects bicycles and motorcycles in fixed-camera video, assigns IDs to moving vehicles and suppresses parked ones. The assignment calls for 1280×720 video at 10 FPS for at least 30 seconds, genuinely small targets, a tracking challenge such as occlusion and a custom tracker.

| Demonstration | Evidence | Result |
| --- | --- | --- |
| Vietnam street · primary | 455 frames, 45.5 s · [metrics](outputs/metrics.json) · [tracks](outputs/tracks.csv) · [detections](outputs/detections.json) | 17 IDs, 216 public boxes. **0 of 1,277 detections** had both sides below 40 px. |
| Taipei Bridge · supplementary | 300 frames, 30 s · [input](data/input.mp4) · [archived output](outputs/previous_experiments/tracked_old.mp4) · [scores](evaluation/results.json) | **7/9 small public-track matches**. Eight annotations show the same scooter. |

**Availability and limits.** The local submission includes `data/vehicle_tracking_demo.mp4` and `outputs/tracked.mp4`. GitHub omits both because the original source and redistribution permission are unverified. A clone can run the Taipei example below. The primary clip does not satisfy the small-target requirement. See the [compliance report](COMPLIANCE.md).

## Run on Windows

Use 64-bit Python 3.13 and PowerShell from the project root. Setup downloads the CPU packages and pretrained checkpoint.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe --fail --location --output yolo11n.pt 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Checkpoint SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` · [Ultralytics terms](https://www.ultralytics.com/license).

**GitHub or local package.** Recompute the archived scores without inference, then optionally run the current tracker on Taipei in a separate directory.

```powershell
.\.venv\Scripts\python.exe -B evaluate.py --labels evaluation/labels.csv --detections evaluation/detections.json --tracks outputs/previous_experiments/tracks.csv
.\.venv\Scripts\python.exe -B main.py --input data/input.mp4 --output rerun/taipei/tracked.mp4 --road-tiles --cache rerun/taipei/detections.json
```

**Local primary input required.** The following command uses the default Vietnam input and replaces the primary MP4, CSV, metrics and cache. Omit `--cache` to leave the cache untouched.

```powershell
.\.venv\Scripts\python.exe -B main.py --cache outputs/detections.json
```

## Architecture and results

1. **Detection.** OpenCV reads frames. PyTorch runs pretrained YOLO11n for its small CPU footprint. Full-frame inference uses a 960 px long side and 0.20 confidence. Taipei alone adds 960 and 1280 px road crops at 0.12 and 0.07 confidence. These recover distant riders but can increase false positives. Duplicate boxes are merged by overlap and containment.
2. **Association.** The custom NumPy tracker predicts centers with smoothed constant velocity. SciPy's Hungarian assignment prioritizes predicted distance because fast riders can lose overlap between frames. Size and distance gates exclude implausible pairs. Overlap, direction, scale and time gaps also affect cost.
3. **Motion and lifecycle.** Unmatched detections start candidates. Confirmation requires four observations over at least 0.29 s, size-relative displacement and speed, consistent forward steps and travel of both opposing box edges. This reduces false motion from resizing. Sustained stops hide IDs. Missing candidates expire after 0.45 s and confirmed tracks after 0.9 s, sooner on predicted exit.

On an Intel Core i7-8665U with four CPU threads and 15.81 GiB RAM, the [primary benchmark](outputs/previous_experiments/vietnam_benchmark.json) took **84.45 s at 5.39 FPS**. The [latest run](outputs/metrics.json) took 122.13 s at 3.73 FPS with identical video, tracks and detections. Both rates exclude startup and fall below 10 FPS. All 13 tests passed. No parked IDs or switches were seen in reviewed primary sequences. The right post hides exits, slow starts can delay confirmation and camera movement can mimic vehicle motion. I would next label distinct distant riders and stopped vehicles across independent cameras.

## Layout and credits

`main.py` runs inference and annotation. `tracker.py` handles motion and IDs. `evaluate.py` scores the Taipei records. `tests/` holds regression tests. `data/` holds inputs, `outputs/` primary records, `outputs/previous_experiments/` the Taipei archive and `evaluation/` its labels, detections and scores.

The user supplied the Vietnam montage. Its 455 displayed frames were re-encoded at 10 FPS without spatial changes or audio. The output adds overlays.

Tze Chiang Hao filmed [Taipei Bridge](https://commons.wikimedia.org/wiki/File:June_2023_motorcycle_waterfall_on_Taipei_Bridge_by_rush_hour_commuters_08.webm) on 9 June 2023. The excerpt uses seconds 2–32, every sixth frame at 60 FPS, resized from 782×782 to 720×720 with 280 px padding per side and no audio. The output adds overlays. Both Taipei adaptations use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain credit and license links, identify changes and share further adaptations under the same or a compatible license.
