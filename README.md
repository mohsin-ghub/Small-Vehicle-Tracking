# Small vehicle detection and tracking

The [30 s Taipei Bridge clip](data/input.mp4) shows approaching scooters, heavy occlusion and exits at 1280 × 720 and 10 FPS. The [annotated video](outputs/tracked.mp4) shows observed moving boxes and IDs. Frame numbers in the CSV and report start at zero. The video counter starts at one.

## Run on Windows

Use 64-bit Python 3.13 and PowerShell in the extracted project root. Internet access is needed for setup. The last four commands run tests, regenerate the demo, score it and rebuild the evidence panels.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe --fail --location --output yolo11n.pt 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B main.py --road-tiles --cache outputs/detections.json
.\.venv\Scripts\python.exe -B evaluate.py | Set-Content -Encoding utf8 evaluation/results.json
.\.venv\Scripts\python.exe -B evidence.py
~~~

The checkpoint SHA-256 is `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. See [Ultralytics model terms](https://www.ultralytics.com/license). The video command replaces the MP4, tracks, metrics and requested cache. For other 720p, 10 FPS clips of at least 30 seconds, pass --input, --output and --no-road-tiles. The road crop is camera-specific.

## Method

- **Small** means both visible box dimensions are below 40 px in the submitted frame. Pretrained YOLO11n keeps inference feasible on a CPU. It predicts COCO bicycles and motorcycles at 960 px and confidence 0.20. Two zoomed passes on the distant road use 960/0.12 and 1280/0.07. Overlap and containment suppress duplicates. Zoom helps recover distant vehicles but can merge occluded scooters or accept false alarms.
- **Association** uses smoothed constant velocity. Distance to the predicted center dominates the Hungarian cost because fast objects can lose overlap. IoU, heading, scale and age refine the cost. A weak-overlap match cannot abruptly collapse the area of an established track. Recovery after 0.45 s requires predicted overlap and compatible proportions.
- **Moving** requires displacement, speed, consistent forward steps and translation of both opposing edges. Candidates need four observations over at least 0.29 s, or three for small smoothed boxes where sightings are sparse. This reduces parked-box jitter. Sustained stops hide IDs. Unmatched candidates expire after 0.45 s and confirmed tracks after 0.9 s, sooner on predicted exit.

## Results and limits

On an Intel Core i7-8665U, 15.81 GiB RAM, four Torch CPU threads, 300 frames took **395.68 s at 0.758 FPS**, excluding startup and warm-up. The final run produced 168 IDs and 2,038 rows. [Runtime](outputs/metrics.json) · [Tracks](outputs/tracks.csv) · [Detailed comparison](COMPLIANCE.md)

At IoU 0.30, the tracker matched 39/67 labeled observations, including 8/29 small ones. At 0.50 it matched 31/67 and 1/29. All eight small matches cover one of ten labeled small vehicles. [Exit sequence](outputs/exit.png) · [Small examples](outputs/small.png)

Long occlusions can transfer identities. Camera motion can resemble object motion. Faint distant scooters often lack enough consistent detections. Next I would label complete trajectories through crowded exits and measure how camera motion affects recovery before further tuning.

## Video credit

[Original footage](https://commons.wikimedia.org/wiki/File:June_2023_motorcycle_waterfall_on_Taipei_Bridge_by_rush_hour_commuters_08.webm) by Tze Chiang Hao, 9 June 2023. The existing excerpt uses seconds 2–32, every sixth frame at 60 FPS, resized uniformly from 782 × 782 to 720 × 720 with 280 px of padding on each side, without audio. The annotated video and diagnostic crops add overlays. These video and image adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain the credit, license link and description of changes when redistributing.
