import unittest

import numpy as np
from tracker import Detection, Tracker


def bike(x, y=100, label="motorcycle", score=0.8):
    return Detection(np.array([x-5, y-5, x+5, y+5], dtype=float), label, score)


class TrackerTest(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker()

    def step(self, frame, *detections):
        return self.tracker.update(detections, frame / 10)

    def establish(self, speed=6):
        for t in range(8):
            tracks = self.step(t, bike(100 + speed*t))
        self.assertEqual(len(tracks), 1)
        return tracks[0].id

    def test_moving(self):
        self.assertEqual(self.establish(), 1)

    def test_parked_jitter(self):
        for t in range(100):
            self.assertEqual(self.step(t, bike(100+(t%3)-1, 100+(t%5)/2)), [])
        self.assertEqual(self.tracker.next_id, 1)

    def test_stationary_box_shrinks_from_one_side(self):
        for frame in range(5):
            box = np.array([50 + 10*frame, 50, 130, 110], dtype=float)
            self.assertEqual(self.step(frame, Detection(box, "motorcycle", 0.8)), [])

    def test_two_isolated_jumps_do_not_confirm_motion(self):
        for frame, x in enumerate([100, 100, 100, 103, 103, 106]):
            self.assertEqual(self.step(frame, bike(x)), [])

    def test_crossing(self):
        for t in range(24):
            tracks = self.step(t, bike(100+6*t, 100), bike(242-6*t, 106))
            if t == 4:
                initial = {track.last.center[1]: track.id for track in tracks}
        self.assertEqual(initial, {track.last.center[1]: track.id for track in tracks})
        self.assertEqual(len(initial), 2)

    def test_zero_overlap(self):
        self.assertEqual(self.establish(15), 1)

    def test_missed_frames(self):
        ident = self.establish()
        for t in (8, 9, 10):
            self.assertEqual(self.step(t), [])
        self.assertEqual(self.step(11, bike(166))[0].id, ident)

    def test_recovery_after_longer_gap(self):
        ident = self.establish()
        for t in range(8, 15):
            self.assertEqual(self.step(t), [])
        self.assertEqual(self.step(15, bike(190))[0].id, ident)

    def test_entry_and_exit(self):
        for t in range(7):
            tracks = self.step(t, bike(1201+12*t))
        ident = tracks[0].id
        for t in range(7, 20):
            self.assertEqual(self.step(t), [])
        self.assertEqual(self.tracker.tracks, [])
        for t in range(20, 28):
            tracks = self.step(t, bike(8+6*(t-20)))
        self.assertGreater(tracks[0].id, ident)

    def test_empty(self):
        for t in range(20):
            self.assertEqual(self.step(t), [])

    def test_duplicate(self):
        for t in range(10):
            tracks = self.step(t, bike(100+5*t), bike(100.2+5*t, label="bicycle", score=0.4))
        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(self.tracker.tracks), 1)

    def test_stop_and_resume(self):
        ident = self.establish()
        for t in range(8, 26):
            tracks = self.step(t, bike(142))
        self.assertEqual(tracks, [])
        for t in range(26, 36):
            tracks = self.step(t, bike(142+6*(t-25)))
        self.assertEqual(tracks[0].id, ident)

    def test_impossible_association(self):
        ident = self.establish()
        self.assertEqual(self.step(8, bike(650)), [])
        for t in range(9, 16):
            tracks = self.step(t, bike(650+6*(t-8)))
        self.assertNotEqual(tracks[0].id, ident)


if __name__ == "__main__":
    unittest.main()

