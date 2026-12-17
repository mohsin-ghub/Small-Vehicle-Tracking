# Verification and limitations

## Requirements

| Brief item | Status | Evidence |
| --- | --- | --- |
| 720p, 10 FPS, at least 30 s | Pass | Input and output each decoded completely, 300 frames at 1280 × 720. |
| Downsample a faster source | Pass | The submitted file is unchanged. Compared all 300 frames to the credited 60 FPS source at 2.0, 2.1, …, 31.9 s. Mean absolute pixel difference in the resized image region was 2.86/255. |
| Genuinely small two-wheelers and challenging traffic | Pass for footage | Dense overlap and exits. Ten labeled vehicles have at least one visible box with both sides below 40 px. The detector returned 206 such boxes. Repeated detections do not count as distinct vehicles. |
| Supply and credit the clip | Pass | data/input.mp4, README source, changes and license. |
| Detect and track moving two-wheelers | Implemented, limited coverage | 3,115 detections, 2,038 public rows, 67 small public boxes. Small-object coverage is weak on the added sample. |
| Keep identities stable | Partial | The audited exit handoff and two problematic returns are fixed. Other low-confidence associations remain uncertain. See the sequence review below. |
| Ignore stationary objects | Tested with limits | Synthetic jitter, one-sided box changes, stop/resume, and sparse stationary detections pass. No clear parked row or sustained stop/resume was established in Taipei. An independent private parked-row replay yielded no public centers in the checked region. This is not a full false-positive estimate. |
| Implement association, motion and lifecycle | Pass | tracker.py implements all three. SciPy provides only linear assignment. No ByteTrack, DeepSORT, SORT, Norfair, OpenCV tracker, detector tracking API or equivalent is used. |
| Detector choice and rationale | Pass | YOLO11n for CPU cost, prediction only. No training or fine-tuning. |
| One commodity processor and measured throughput | Pass | Intel Core i7-8665U, four Torch threads, 15.81 GiB RAM. 395.68 s, 0.758 processing FPS. Mean detector and tracker times were 1279.45 and 19.77 ms/frame. The brief sets the input rate, with no minimum processing rate. |
| Runnable source, setup, README and annotated output | Pass | README covers assumptions, design, setup, lifecycle, timing, weaknesses and next steps. outputs/tracked.mp4 shows observed boxes and IDs. |

## Paired comparison

The baseline is the pre-fix implementation at [e67f5e7](https://github.com/mohsin-ghub/Small-Vehicle-Tracking/tree/e67f5e789b21cf8ade8abee973e31b8e442c55ed), run on Taipei with road tiles. The archived experimental video in that revision used an even earlier tracker. Its rows are excluded here. evaluation/baseline.csv preserves the comparison run. The final full inference produced identical detector records in all 300 frames. The two trackers were evaluated with the same labels and detections.

| Observations | IoU | Detector | Baseline | Final |
| --- | ---: | ---: | ---: | ---: |
| Original 40, eight vehicles | 0.30 | 39 | 37 | 38 |
| Original nine small, two vehicles | 0.30 | 9 | 7 | 8 |
| Original 40 | 0.50 | 30 | 29 | 30 |
| Original nine small | 0.50 | 1 | 0 | 1 |
| Expanded 67, 17 vehicles | 0.30 | 49 | 38 | 39 |
| Expanded 29 small, ten vehicles | 0.30 | 15 | 7 | 8 |
| Expanded 67 | 0.50 | 39 | 30 | 31 |
| Expanded 29 small | 0.50 | 6 | 0 | 1 |

All original annotations remain in labels.csv. The separate additional.csv contains 27 manual visible-box observations of nine more scooters. They cover central and far-lane traffic at frames 120, 122, 124, 258, 260, 262 and 284–286. Boxes were read on magnified frames and recorded in the input coordinate system. Frames 120, 122 and 124 already had labels for different vehicles. There are 16 distinct frames in the union. No frame/vehicle pair repeats. These development samples include difficult cases and incomplete labels. They do not measure full-video precision or recall.

A vehicle counts as small in a given frame if both annotated sides are below 40 pixels. Hungarian matching first maximizes the number of eligible one-to-one pairs, then their summed IoU. The evaluator checks continuity only across consecutive labeled frames. It found no switches or fragments in those short samples at either threshold. Missing labels outside them leave real failures uncounted. The [full results](evaluation/results.json) include per-vehicle histories. To reproduce the original subset, run the same evaluator with --labels evaluation/labels.csv.

## What changed

**Exit handoff.** At zero-based frame 160, a partially occluded detection extended upward and disturbed the estimated velocity. At frame 161 the predicted center was (311, 535). The competing box near (404, 472) occupied about 27% of the smoothed area. Its predicted IoU was only 0.085. Scale and distance gates admitted it. Its cost of 0.558 beat the 0.78 unmatched option after competing assignments. Baseline ID 86 passed from the exiting pink rider to another scooter and then to a burgundy rider by frame 168.

Confirmed tracks now reject a match below 0.35 predicted IoU if the candidate area, even allowing four pixels of uncertainty per edge, is below 40% of the smoothed area. Same-size rapid motion can still have zero overlap at short intervals. In the [comparison](outputs/exit.png), final ID 88 ends at frame 160 and the burgundy rider has ID 92 at frame 168. The first row reconstructs baseline boxes from CSV. The second row shows crops from the final MP4.

**Recovery.** Screening consecutive observations of every ID across the full clip highlighted abrupt appearance and position changes. Each pair was ranked by the Euclidean change in mean BGR color plus 110 times center travel divided by the later box diagonal. I reviewed high-ranked sequences, including the red scooter at 177 and the black one at 184. A track returning after the motion history expires must overlap its prediction and preserve aspect ratio within a factor of 1.6. Baseline ID 91 attached to both vehicles. The final IDs are 93 and 95. Another disjoint reassignment from 178 to 183 no longer occurs. These are regression cases, not an exhaustive count of correct identities.

**Small boxes.** Public coordinates come directly from detections. The old seven small hits on red_behind had IoU about 0.39–0.49. The predictions spanned about 56–67 px vertically and the visible labels spanned 34–37 px. Prediction affects association, not the output box. Cropping every prediction to match one annotation convention would distort other vehicles. No artificial box resizing was applied. A third consistent observation now suffices for small smoothed candidates if both steps advance, both edges translate and all time, displacement and speed checks pass. This recovers the frame 119 detection at IoU about 0.51. It does not correct the other seven localizations. All eight small public matches still come from one scooter. The additional 20 small observations yielded zero public matches. [Label comparison](outputs/small.png)

| Whole clip | Baseline | Final |
| --- | ---: | ---: |
| Public IDs | 160 | 168 |
| Public rows | 2,076 | 2,038 |
| Small public rows | 66 | 67 |
| Frames with tracks | 297 | 297 |
| IDs with gaps | 94 | 89 |
| Gaps between public observations | 252 | 236 |
| IDs shorter than four public observations | 40 | 47 |

The final tracker emits 1.8% fewer rows and seven more short IDs. Fewer gaps do not prove a lower fragmentation rate. A terminated trajectory may resume under a new ID. Dense traffic, the moving camera and weak detections remain difficult. In particular, ID 103 includes low-confidence boxes over different riders around frames 188–198. ID 112 also has an uncertain recovery between 222 and 231. Neither complete identity stability nor accurate localization of every distant scooter is established.

## Reproduction

The packaged tests cover the audited exit, two returns after occlusion, sparse motion, stationary jitter, crossings, missed observations, lifecycle, geometry and scoring. All 20 passed on Python 3.13.5 with the pinned CPU setup. Frame numbers above and in the evidence panels are zero-based. The video counter is one-based. Timing excludes model load and warm-up and varies with system load.
