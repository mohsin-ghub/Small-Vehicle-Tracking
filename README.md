# Small vehicle detection and tracking

This CPU pipeline detects bicycles and motorcycles and assigns persistent IDs to moving vehicles in 720p video at 10 FPS. The delivered input shows heavy scooter traffic on Taipei Bridge. Riders overlap in depth and leave the frame toward the camera.

## Run on Windows

Clone this repository and run these commands from its root with 64-bit Python 3.13 installed. Setup downloads the exact checkpoint used for the measured run.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe --fail --location --output yolo11n.pt 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt'
.\.venv\Scripts\python.exe main.py --input data/input.mp4 --output outputs/tracked.mp4 --road-tiles
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The downloaded `yolo11n.pt` should have SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. The Ultralytics model is distributed under its upstream AGPL-3.0 terms. See the [upstream model terms](https://www.ultralytics.com/license) and [Ultralytics source](https://github.com/ultralytics/ultralytics). [YOLO11n COCO checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt). The supplied [input video](data/input.mp4) and [annotated output](outputs/tracked.mp4) are available in the repository. The pipeline writes the output MP4, per-frame `tracks.csv` and `metrics.json`. CSV frames start at zero and on-video frame labels start at one. The road crop is calibrated for the supplied clip. Omit `--road-tiles` for another camera.

## Input and methods

Tze Chiang Hao filmed the original fixed-view clip on 9 June 2023. The input uses source time [2, 32) s, samples every sixth frame from the 60 FPS original, scales 782×782 to 720×720, and adds 280 px of padding on each side. Audio was removed. The output also adds tracking overlays. The CC BY-SA 4.0 notice applies to the two adapted MP4s. When sharing further adaptations, carry forward the attribution and license, state your changes, and apply the same or a compatible license. [Wikimedia Commons source](https://commons.wikimedia.org/wiki/File:June_2023_motorcycle_waterfall_on_Taipei_Bridge_by_rush_hour_commuters_08.webm) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

YOLO11n is a lightweight pretrained detector small enough for CPU inference. COCO IDs 1 and 3 were verified against the checkpoint's class names. Full-frame inference uses a 960-pixel long side and 0.20 confidence. A 960-pixel pass magnifies the distant road with a 0.12 threshold. A supplemental 1280-pixel pass over the same region uses 0.07 confidence and adds only detections that pass the existing duplicate check against accepted boxes. The code restores crop offsets, drops cut-off and oversized crop detections, and merges duplicates in original-frame coordinates by overlap and containment.

The custom tracker uses a smoothed constant-velocity predictor in pixels and seconds. Gated Hungarian association weights predicted center distance most heavily, with smaller IoU, direction and size penalties. Size, speed and observation age expand the allowed center displacement. A dummy assignment lets a track go unmatched. Public IDs require at least four observations, consistent progress and size-aware displacement and velocity thresholds. Unconfirmed tracks expire after 0.45 s and confirmed tracks after 0.9 s of missing observations, with earlier removal after a predicted exit. Recovered tracks keep their IDs. A sustained stop hides the track while retaining its ID internally. The overlay uses observed detections.

## Measurements and limitations

The 40 manually labeled observations and matching rules are unchanged. Both box sides must be below 40 px to count as small. Matches are one-to-one at visible-box IoU ≥ 0.30. The nine small annotations include eight views of the same heavily occluded red scooter, so the sample measures repeated coverage more directly than vehicle-level recall.

| Metric | Baseline | Final |
| --- | ---: | ---: |
| Detection matches | 33/40 | 39/40 (97.5%) |
| Small detection matches | 3/9 | 9/9 (100%) |
| Public track matches | 30/40 | 37/40 (92.5%) |
| Small public track matches | 0/9 | 7/9 (77.8%) |
| ID switches on contiguous labeled frames | 0 | 0 |
| Processing FPS | 0.82 | 0.85 |
| Tracker tests | 11 passed, 0 failed | 11 passed, 0 failed |

The baseline supplied eligible detections at frames 60, 119 and 121. Those tracks had one, one and two observations at the time, below the four needed for confirmation. Five of the six missing observations reappeared below the original crop confidence threshold at 960 px. Frame 124 was recovered in the higher-resolution trial. The supplemental crop improved coverage in the 41-frame replay while preserving the existing motion gates and stationary checks. In the full run the red scooter held ID 64 for all seven matched small observations. Probe results and per-observation traces are in `evaluation/followup.json`.

The final run processed all 300 frames in 351.3 s on a four-thread PyTorch CPU run on an Intel Core i7-8665U with 15.81 GiB RAM. Detection and tracking averaged 1134.1 and 17.9 ms/frame. Load and warm-up took 0.10 and 6.59 s separately. Independent decoding verified both videos at 1280×720, 10 FPS and 300 frames.

Occlusion causes missed observations, the 0.07 crop threshold recovers faint scooters but can accept false positives or boxes that combine nearby scooters, and a tentative target can leave the view before confirmation. The real parked false-track rate remains unmeasured. The stationary jitter and stop/resume tests passed. With another week, I would label more distinct small vehicles and a fixed-view parked example before tuning further.

Recompute the final evaluation from the bundled labels, detections and track records without running inference.

```powershell
.\.venv\Scripts\python.exe evaluate.py --detections evaluation/detections.json --tracks outputs/tracks.csv
```

The precision audit CSV records the baseline review. The supplemental-crop review is in `evaluation/followup.json`.
