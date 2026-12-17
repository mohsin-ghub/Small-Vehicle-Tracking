"""Score manually marked visible boxes and sampled track continuity."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from tracker import iou


def score(ground, predictions, threshold=0.30):
    history = defaultdict(list)
    small_total = small_hits = hits = 0
    for frame, objects in sorted(ground.items()):
        predicted = predictions.get(frame, [])
        overlaps = np.zeros((len(objects), len(predicted)))
        for row, (_, expected) in enumerate(objects):
            for col, (_, found) in enumerate(predicted):
                overlaps[row, col] = iou(expected, found)
        # Give cardinality priority over IoU among eligible matches.
        eligible = overlaps >= threshold
        matched = {r: predicted[c][0] for r, c in zip(*linear_sum_assignment(
            -((len(objects) + 1) * eligible + overlaps * eligible)
        )) if eligible[r, c]}
        for index, (vehicle, box) in enumerate(objects):
            small = bool(np.all(box[2:] - box[:2] < 40))
            small_total += small
            small_hits += small and index in matched
            hits += index in matched
            history[vehicle].append((frame, matched.get(index)))
    return dict(matched=hits, annotated=sum(map(len, ground.values())),
                small_matched=small_hits, small_annotated=small_total, histories=dict(history))


def identity_counts(histories):
    switches = fragments = 0
    for observations in histories.values():
        last_frame = -2
        last_id = None
        gap = False
        for frame, ident in observations:
            if frame != last_frame + 1:
                last_id, gap = None, False
            last_frame = frame
            if ident is None:
                gap = last_id is not None
                continue
            if last_id is not None:
                switches += ident != last_id
                fragments += gap
            last_id, gap = ident, False
    return dict(id_switches_in_contiguous_samples=switches,
                fragments_in_contiguous_samples=fragments)


def load_ground(path):
    ground = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            ground[int(row["frame"])].append((row["vehicle"], coords(row)))
    return ground


def coords(row):
    return np.array([float(row[key]) for key in ("x1", "y1", "x2", "y2")])


def load_tracks(path):
    predictions = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            predictions[int(row["frame"])].append((int(row["id"]), coords(row)))
    return predictions


def continuity(predictions):
    histories = defaultdict(list)
    small = 0
    for frame, entries in sorted(predictions.items()):
        for ident, box in entries:
            histories[ident].append(frame)
            small += int(np.all(box[2:] - box[:2] < 40))
    gaps = [sum(b > a + 1 for a, b in zip(seq, seq[1:])) for seq in histories.values()]
    return dict(rows=sum(map(len, histories.values())), ids=len(histories),
                small_rows=small, frames_with_tracks=len(predictions),
                ids_with_gaps=sum(x > 0 for x in gaps), gaps=sum(gaps),
                ids_under_four_rows=sum(len(seq) < 4 for seq in histories.values()))


def assess(ground, predictions, threshold, tracking):
    result = score(ground, predictions, threshold)
    histories = result.pop("histories")
    if tracking:
        result.update(identity_counts(histories))
    small_hits = set()
    for frame, objects in ground.items():
        for name, box in objects:
            if np.all(box[2:] - box[:2] < 40) and dict(histories[name])[frame] is not None:
                small_hits.add(name)
    result["small_vehicles_hit"] = sorted(small_hits)
    if tracking:
        result["histories"] = histories
    return result


def evaluate(labels, detections, baseline, tracks):
    ground = defaultdict(list)
    seen = set()
    for path in labels:
        for frame, objects in load_ground(path).items():
            for name, box in objects:
                if (frame, name) in seen or not np.all(box[2:] > box[:2]):
                    raise ValueError(f"Duplicate or invalid label at {frame} for {name}")
                seen.add((frame, name))
                ground[frame].append((name, box))
    raw = json.loads(detections.read_text(encoding="utf-8-sig"))
    detector = {i: [(j, np.array(row[:4])) for j, row in enumerate(rows)]
                for i, rows in enumerate(raw)}
    if not ground or not set(ground).issubset(detector):
        raise ValueError("Missing labels or labeled frames outside the detection cache")
    sources = {"detector": detector, "baseline": load_tracks(baseline), "final": load_tracks(tracks)}
    report = dict(vehicles=len({name for _, name in seen}), instances=len(seen),
                  labeled_frames=len(ground),
                  small_vehicles=len({name for objects in ground.values() for name, box in objects
                                      if np.all(box[2:] - box[:2] < 40)}),
                  detections=sum(map(len, raw)),
                  small_detections=sum(int(np.all(b[2:] - b[:2] < 40))
                                       for entries in detector.values() for _, b in entries),
                  continuity={key: continuity(value) for key, value in sources.items() if key != "detector"})
    for threshold in (0.30, 0.50):
        report[f"iou_{threshold:.2f}"] = {
            key: assess(ground, value, threshold, key != "detector") for key, value in sources.items()
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, nargs="+",
                        default=[Path("evaluation/labels.csv"), Path("evaluation/additional.csv")])
    parser.add_argument("--detections", type=Path, default=Path("outputs/detections.json"))
    parser.add_argument("--baseline", type=Path, default=Path("evaluation/baseline.csv"))
    parser.add_argument("--tracks", type=Path, default=Path("outputs/tracks.csv"))
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))


if __name__ == "__main__":
    main()

