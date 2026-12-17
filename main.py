"""Detect, track, and annotate every frame of a 720p/10 FPS clip."""
import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

# Keep model settings local to the project when running on a fresh machine.
ROOT = Path(__file__).resolve().parent
(ROOT / ".yolo").mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO
from tracker import Detection, Tracker, iou

SIZE, FPS = (1280, 720), 10
FIELDS = ("frame", "time_s", "id", "class", "confidence", "x1", "y1", "x2", "y2")


def video_info(cap):
    return (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))


def predict_region(model, frame, imgsz, conf, region):
    x1, y1, x2, y2 = region
    result = model.predict(frame[y1:y2, x1:x2], imgsz=imgsz, conf=conf, iou=0.55,
                           classes=[1, 3], device="cpu", rect=True, verbose=False)[0]
    for row in result.boxes.data.cpu().numpy():
        box = row[:4].astype(float) + np.array([x1, y1, x1, y1])
        box[::2] = np.clip(box[::2], 0, SIZE[0] - 1)
        box[1::2] = np.clip(box[1::2], 0, SIZE[1] - 1)
        if np.all(box[2:] > box[:2]):
            yield Detection(box, model.names[int(row[5])], float(row[4]))


ROAD_TILES = ((540, 150, 960, 610),)


def duplicate(a, b):
    if iou(a.box, b.box) > 0.52:
        return True
    overlap = np.maximum(0, np.minimum(a.box[2:], b.box[2:]) - np.maximum(a.box[:2], b.box[:2]))
    smaller = min(np.prod(a.box[2:] - a.box[:2]), np.prod(b.box[2:] - b.box[:2]))
    same_center = np.linalg.norm(a.center - b.center) < 0.22 * np.sqrt(smaller)
    return same_center and np.prod(overlap) > 0.82 * smaller


def road_detections(model, frame, imgsz, conf):
    for region in ROAD_TILES:
        for det in predict_region(model, frame, imgsz, conf, region):
            if (np.all(det.box[:2] > np.array(region[:2]) + 3)
                    and np.all(det.box[2:] < np.array(region[2:]) - 3)
                    and np.all(det.box[2:] - det.box[:2] < (86, 105))):
                yield det


def extend_detections(selected, candidates):
    for det in candidates:
        if not any(duplicate(det, kept) for kept in selected):
            selected.append(det)


def detect(model, frame, imgsz, conf, road_tiles=False):
    found = list(predict_region(model, frame, imgsz, conf, (0, 0, *SIZE)))
    if road_tiles:
        found.extend(road_detections(model, frame, 960, min(conf, 0.12)))
    selected = []
    extend_detections(selected, sorted(found, key=lambda item: -item.score))
    if road_tiles:
        # Keep the baseline box when the higher-resolution pass sees the same vehicle.
        extend_detections(selected, road_detections(model, frame, 1280, min(conf, 0.07)))
    return selected


def label(frame, text, x, y, color):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.42
    (w, h), baseline = cv2.getTextSize(text, font, scale, 1)
    x = min(max(x, 0), SIZE[0] - w - 8)
    y = min(max(y, h + 5), SIZE[1] - baseline - 4)
    cv2.rectangle(frame, (x, y-h-4), (x+w+6, y+baseline+2), color, -1)
    cv2.putText(frame, text, (x+3, y), font, scale, (14, 16, 18), 1, cv2.LINE_AA)


def run(args):
    temp = args.output.with_name(args.output.stem + ".partial.mp4")
    paths = [args.input, args.weights, args.output, temp,
             args.output.parent / "tracks.csv", args.output.parent / "metrics.json"]
    if args.cache:
        paths.append(args.cache)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Input, weights, output, temporary file, reports and cache must use separate paths.")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Output must be an .mp4 path.")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(args.input))
    expected = video_info(cap)
    if not cap.isOpened() or expected[:3] != (*SIZE, FPS) or expected[3] < 300:
        cap.release()
        raise ValueError(f"Expected 1280x720, 10 FPS, at least 300 frames. Read {expected}.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    rows, raw = [], []
    det_time = track_time = 0.0
    count = 0
    try:
        start = perf_counter()
        model = YOLO(str(args.weights))
        if (model.names.get(1), model.names.get(3)) != ("bicycle", "motorcycle"):
            raise ValueError("The detector must use COCO classes 1=bicycle and 3=motorcycle.")
        loaded = perf_counter()
        list(detect(model, np.zeros((720, 1280, 3), np.uint8), args.imgsz, args.conf, args.road_tiles))
        warmup = perf_counter() - loaded
        tracker = Tracker()
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        if not writer.isOpened():
            raise RuntimeError("Could not open the MP4 encoder.")
        start_loop = perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = count / FPS
            t = perf_counter()
            detections = list(detect(model, frame, args.imgsz, args.conf, args.road_tiles))
            det_time += perf_counter() - t
            t = perf_counter()
            visible = tracker.update(detections, now)
            track_time += perf_counter() - t
            if args.cache:
                raw.append([[*d.box.tolist(), d.label, d.score] for d in detections])
            for track in visible:
                det = track.last
                x1, y1, x2, y2 = np.rint(det.box).astype(int)
                name = track.labels.most_common(1)[0][0]
                color = tuple(95 + (track.id * multiplier) % 145 for multiplier in (37, 67, 101))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                label(frame, f"#{track.id}", x1, y1 - 4, color)
                rows.append([count, f"{now:.1f}", track.id, name, round(det.score, 4),
                             *np.round(det.box, 2).tolist()])
            label(frame, f"Moving: {len(visible)}  |  Frame: {count + 1}", 12, 24, (237, 237, 237))
            writer.write(frame)
            count += 1
            if count % 50 == 0:
                print(f"Processed {count}/{expected[3]} frames", flush=True)
        writer.release()
        elapsed = perf_counter() - start_loop
        if count != expected[3]:
            raise RuntimeError(f"Decoded {count} of {expected[3]} frames.")
        check = cv2.VideoCapture(str(temp))
        encoded = video_info(check)
        check.release()
        if encoded != (*SIZE, FPS, count):
            raise RuntimeError(f"Encoded video verification failed: {encoded}.")
        temp.replace(args.output)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        temp.unlink(missing_ok=True)

    with (args.output.parent / "tracks.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(FIELDS)
        table.writerows(rows)
    if args.cache:
        args.cache.write_text(json.dumps(raw), encoding="utf-8")
    cpu = os.environ.get("PROCESSOR_IDENTIFIER", platform.processor())
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    metrics = dict(model=args.weights.name, imgsz=args.imgsz, confidence=args.conf, road_tiles=args.road_tiles,
                   road_passes=[dict(imgsz=960, confidence=min(args.conf, 0.12)),
                                dict(imgsz=1280, confidence=min(args.conf, 0.07))] if args.road_tiles else [],
                   backend=f"PyTorch {torch.__version__} CPU", cpu=cpu,
                   logical_cpus=os.cpu_count(), ram_gib=round(psutil.virtual_memory().total / 2**30, 2),
                   threads=args.threads, python=platform.python_version(), frames=count, fps=FPS,
                   duration_s=count/FPS, processing_s=elapsed, processing_fps=count/elapsed,
                   ms_per_frame=1000*elapsed/count, detector_ms=1000*det_time/count,
                   tracker_ms=1000*track_time/count, load_s=loaded-start, warmup_s=warmup,
                   public_ids=tracker.next_id-1, public_rows=len(rows))
    summary = json.dumps(metrics, indent=2)
    (args.output.parent / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=Path("data/input.mp4"), type=Path)
    parser.add_argument("--output", default=Path("outputs/tracked.mp4"), type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--road-tiles", action=argparse.BooleanOptionalAction, default=True,
                        help="Add two zoomed passes over the distant Taipei lanes (disable for other scenes).")
    parser.add_argument("--cache", type=Path, help="Optional JSON file for detection observations.")
    args = parser.parse_args()
    if args.imgsz <= 0 or args.threads <= 0 or not 0 < args.conf < 1:
        parser.error("Use a positive image size and thread count, and confidence between zero and one.")
    try:
        run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

