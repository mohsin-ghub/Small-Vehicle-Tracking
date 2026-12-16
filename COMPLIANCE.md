# Assignment review

**Decision.** The street demonstration and Taipei evidence address different questions. The primary clip lacks qualifying small detections and its upstream origin remains unverified. The small sample cannot establish performance on a meaningful number of distinct small vehicles.

| Assignment item | Assessment | Evidence |
|---|---|---|
| 1280×720 at 10 FPS | Verified | Both inputs and annotated outputs decoded completely at this size and rate. |
| At least 30 seconds | Verified | Street 455 frames (45.5 s), Taipei 300 frames (30.0 s). |
| Moving bikes and motorbikes | Observed | The primary run showed 17 moving IDs and 216 public boxes. |
| Meaningful number of targets under roughly 40×40 | Unmet on primary | 0/1,277 detector boxes and 0/216 public boxes had both sides below 40. Taipei adds nine labeled observations of two small vehicles. |
| At least one challenging condition | Verified | Overlapping riders, partial occlusion, parked bikes and entry/exit. |
| Supply footage and say where it came from | Partial | Both clips are in the local package. Only Taipei footage is on GitHub. README credits Taipei. Primary download source unknown. Confirm provenance and sharing permission before distribution. |
| Stable identity | Limited evidence | All 17 primary IDs are contiguous. No observed switches in reviewed sequences. No exhaustive primary labels. |
| Ignore parked and stopped vehicles | Limited evidence | At least four parked motorcycles reviewed, no remaining public IDs observed on them. Stop/resume passed synthetically. No sustained stop/resume verified on video. |
| Original association, motion model and lifecycle | Verified | Local tracker.py uses NumPy and SciPy linear assignment. No external tracker or tracking API. |
| Detector selection and rationale | Verified | Pretrained YOLO11n for modest CPU cost, prediction only. No training. |
| Single commodity processor | Verified | PyTorch CPU, Intel Core i7-8665U, four threads. |
| Measured throughput and hardware | Verified | Primary benchmark 5.39 FPS, repeat 3.73 FPS. Historical Taipei 0.85 FPS (351.31 s), same CPU. The [local timing record](outputs/previous_experiments/metrics.json) is from a separate Taipei run (310.90 s, 0.965 FPS). |
| Runnable code and setup | Checked locally | Python 3.13.5, pinned packages, CPU wheels and checkpoint instructions in README. |
| Annotated output | Verified | Both MP4s show observed boxes and IDs. CSV frame numbers are zero-based, video counters one-based. |
| README | Included | Definitions, detection, small-target strategy, association, motion, lifecycle, timing, sources, failure cases and next work. |

## What the results measure

The download metadata identifies a delivery service but provides no upstream credit or license. The 12.8 s edit changed parked vehicles while no rider was crossing. No false track appeared at the cut. This does not test identity continuity for a rider spanning an edit. Some riders disappear behind the right post before fully leaving the scene. The primary clip was used to refine confirmation, so these observations are development evidence.

Taipei uses one-to-one visible-box matching at IoU ≥ 0.30. The archived detector matched 39/40 annotations and 9/9 small annotations. Public tracks matched 37/40 and 7/9 respectively. Eight small annotations show one red scooter, which accounts for all seven small public matches. The contiguous labeled segments showed zero switches and zero fragments. No full-video accuracy or recall is claimed.

The Taipei MP4, CSV and evaluation are an earlier snapshot (168 IDs, 2,158 public rows). Replaying its cached detections with the frozen tracker yielded 160 IDs and 2,076 rows, with the same 37/40 and 7/9 sampled matches. The README evaluation command reproduces the archived scores. To run current inference on Taipei separately, use

```powershell
.\.venv\Scripts\python.exe -B main.py --input data/input.mp4 --output rerun/taipei/tracked.mp4 --road-tiles --cache rerun/taipei/detections.json
```

## Source and reproducibility review

Reviewed main.py, tracker.py, evaluate.py and the test suite. The fixed 720p, 10 FPS and 300-frame minimum reflect the brief. The optional Taipei crop (540,150)–(960,610) is camera-specific and disabled by default. No vehicle IDs, expected results, machine paths, credentials or prohibited tracking calls were found in the submission source. No implementation defect requiring a change was identified.

All 13 tests passed and pip reported no broken dependencies. Replay reproduced all 216 primary records including IDs, labels, scores and coordinates. The supplied Taipei CSV and detections reproduced results.json exactly. Detector spot checks matched cached predictions at street frame 106 and Taipei frame 124. Verification used the existing environment and local checkpoint. Packaging used the existing installation. A separate repeat run finished during review. Its video, CSV and cache matched the initial benchmark byte for byte. The initial timing is in outputs/previous_experiments/vietnam_benchmark.json and the repeat timing in outputs/metrics.json.
