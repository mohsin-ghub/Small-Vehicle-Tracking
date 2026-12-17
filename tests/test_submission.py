"""Regression tests for the bundled sequence and scoring rules."""
from pathlib import Path
import json
import unittest

import numpy as np

from evaluate import score, identity_counts
from tracker import Tracker, Detection, iou


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use full-scene detections, including the competing assignments.
        path = Path(__file__).resolve().parents[1] / "outputs/detections.json"
        tracker = Tracker()
        seen = {}
        for frame, rows in enumerate(json.loads(path.read_text())[:190]):
            detections = [Detection(np.array(row[:4]), *row[4:]) for row in rows]
            visible = tracker.update(detections, frame / 10)
            seen[frame] = {t.id: t.last.box.copy() for t in visible}
        cls.seen = seen

    def test_exit_does_not_inherit_another_vehicle(self):
        seen = self.seen
        reference = np.array([281., 471., 440., 714.])
        target, = [k for k, box in seen[159].items() if iou(reference, box) > .9]
        self.assertIn(target, seen[160])
        for frame in range(161, 170):
            self.assertNotIn(target, seen[frame])
        self.assertTrue(any(iou(box, np.array([306., 351., 424., 533.])) > .8
                            for box in seen[168].values()))

    def test_distinct_scooters_after_occlusion(self):
        def identify(frame, reference):
            ident, = [k for k, box in self.seen[frame].items()
                      if iou(box, np.array(reference)) > .85]
            return ident
        red = identify(177, [496, 327, 582, 564])
        black = identify(177, [455, 320, 534, 456])
        self.assertNotEqual(red, black)
        self.assertEqual(black, identify(184, [330, 344, 439, 498]))

    def test_disjoint_return_after_long_gap(self):
        target, = [k for k, box in self.seen[178].items()
                   if iou(box, np.array([810, 267, 855, 304])) > .85]
        self.assertNotIn(target, self.seen[183])

    def test_sparse_small_motion_and_stationary_jitter(self):
        def detections(x):
            return [Detection(np.array([x, 100., x+20, 126.]), "motorcycle", .4)]
        for offsets, expected in [([0, 5, 11], 1), ([0, 1, 0], 0), ([0, 0, 12], 0)]:
            tracker = Tracker()
            for time, offset in zip((0., .2, .5), offsets):
                visible = tracker.update(detections(100 + offset), time)
            self.assertEqual(len(visible), expected)

    def test_minimum_time_for_small_tracks(self):
        tracker = Tracker()
        for i in range(3):
            d = Detection(np.array([100.+6*i, 80., 120.+6*i, 104.]), "bicycle", .9)
            self.assertEqual(tracker.update([d], i/10), [])

    def test_one_prediction_cannot_match_twice(self):
        box = np.array([0., 0., 10., 10.])
        ground = {0: [("a", box), ("b", box+1)]}
        pred = {0: [(8, np.array([0., 0., 10., 25.]))]}
        self.assertEqual(score(ground, pred, .30)["small_matched"], 1)
        self.assertEqual(score(ground, pred, .50)["matched"], 0)

    def test_continuous_labels_only(self):
        result = identity_counts({"a": [(1, 9), (2, None), (3, 10), (7, 11)]})
        self.assertEqual(result["id_switches_in_contiguous_samples"], 1)
        self.assertEqual(result["fragments_in_contiguous_samples"], 1)
