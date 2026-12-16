"""Score manually marked visible boxes and sampled track continuity."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from tracker import iou


def score(ground, predictions):
    history = defaultdict(list)
    small_total = small_hits = hits = 0
    for frame, objects in sorted(ground.items()):
        predicted = predictions.get(frame, [])
        overlaps = np.zeros((len(objects), len(predicted)))
        for row, (_, expected) in enumerate(objects):
            for col, (_, found) in enumerate(predicted):
                overlaps[row, col] = iou(expected, found)
        # Give cardinality priority over IoU among eligible matches.
        eligible = overlaps >= 0.30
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("evaluation/labels.csv"))
    parser.add_argument("--detections", type=Path, action="append", default=[])
    parser.add_argument("--tracks", type=Path)
    args = parser.parse_args()
    ground = load_ground(args.labels)
    results = {}
    for source in args.detections:
        records = json.loads(source.read_text(encoding="utf-8-sig"))
        details = {}
        if isinstance(records, dict):
            details["detector_ms"] = records["detector_ms"]
            records = {int(frame): rows for frame, rows in records["frames"].items()}
        else:
            records = dict(enumerate(records))
        predictions = {frame: [(index, np.array(row[:4])) for index, row in enumerate(rows)]
                       for frame, rows in records.items()}
        result = score(ground, predictions)
        result.pop("histories")
        results[source.stem] = details | result
    if args.tracks:
        predictions = defaultdict(list)
        with args.tracks.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                predictions[int(row["frame"])].append((int(row["id"]), coords(row)))
        result = score(ground, predictions)
        results["public_tracks"] = result | identity_counts(result["histories"])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()


