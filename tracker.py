"""Motion-only multi-object association in original-frame pixel coordinates."""
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    area = np.prod(overlap)
    return float(area / max(1e-9, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - area))


@dataclass
class Detection:
    box: np.ndarray
    label: str
    score: float

    @property
    def center(self):
        return (self.box[:2] + self.box[2:]) / 2


@dataclass
class Track:
    last: Detection
    seen: float
    center: np.ndarray
    size: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    history: deque = field(default_factory=lambda: deque(maxlen=24))
    labels: Counter = field(default_factory=Counter)
    id: int | None = None
    moving: bool = False

    def predict(self, now):
        return self.center + self.velocity * (now - self.seen)

    def observe(self, det, now):
        point = det.center
        if self.history:
            elapsed = now - self.seen
            measured = (point - self.last.center) / elapsed
            residual = point - self.predict(now)
            self.velocity = 0.45 * self.velocity + 0.55 * measured
            self.center = point - 0.18 * residual
            self.size = 0.7 * self.size + 0.3 * (det.box[2:] - det.box[:2])
        if now - self.seen > 0.45:
            self.history.clear()
        self.last, self.seen = det, now
        self.labels[det.label] += 1
        self.history.append((now, point, det.box))
        while now - self.history[0][0] > 0.9:
            self.history.popleft()
        # Distant detections are intermittent. Three observations still
        # require both steps to advance and the same minimum elapsed time.
        minimum = 3 if self.id is None and max(self.size) < 40 else 4
        if len(self.history) < minimum:
            return
        elapsed = now - self.history[0][0]
        if elapsed < 0.29:
            return
        points = np.array([p for _, p, _ in self.history])
        delta = points[-1] - points[0]
        net = np.linalg.norm(delta)
        steps = np.diff(points, axis=0)
        threshold = max(4.0, 0.17 * np.linalg.norm(self.size))
        speed = np.linalg.norm(self.velocity)
        # Changing only one edge can move the center of a stationary box.
        # Check that both edges advance along the main direction of travel.
        axis = int(np.argmax(np.abs(delta)))
        shift = (det.box - self.history[0][2]) * np.sign(delta[axis])
        translated = min(shift[axis], shift[axis + 2]) >= 0.25 * threshold
        forward = steps @ delta / max(net, 1e-9)
        sustained = np.count_nonzero(forward > max(0.6, threshold / len(steps))) > len(steps) / 2
        if net >= threshold and speed >= threshold and sustained and translated:
            self.moving = True
        elif elapsed >= 0.65 and (net < threshold or speed < 0.55 * threshold):
            self.moving = False


class Tracker:
    def __init__(self, recovery_seconds=0.9):
        self.tracks = []
        self.next_id = 1
        self.recovery_seconds = recovery_seconds

    @staticmethod
    def cost(track, det, now):
        gap = now - track.seen
        predicted = track.predict(now)
        delta = det.center - predicted
        distance = np.linalg.norm(delta)
        speed = np.linalg.norm(track.velocity)
        gate = max(17, 0.7 * np.linalg.norm(track.size)) + min(31, speed * gap * 0.24) + 24 * max(0, gap - 0.1)
        size_change = np.max(np.abs(np.log((det.box[2:] - det.box[:2]) / track.size)))
        if distance > gate or size_change > 0.95:
            return np.inf
        displacement = det.center - track.last.center
        travel = np.linalg.norm(displacement)
        direction = 0.0
        if speed > 12 and travel > 3:
            cosine = np.clip(displacement @ track.velocity / (travel * speed), -1, 1)
            direction = (1 - cosine) / 2
        predicted_box = np.r_[predicted - track.size / 2, predicted + track.size / 2]
        overlap = iou(predicted_box, det.box)
        # After a gap that resets motion history, require a plausible return.
        # Uniform approach changes scale while preserving aspect ratio.
        observed = det.box[2:] - det.box[:2]
        if track.id is not None and gap > 0.45:
            scale = observed / track.size
            if overlap == 0 or max(scale) > 1.6 * min(scale):
                return np.inf
        # An abrupt loss of area needs spatial support. Fast, same-size
        # vehicles may still move more than a box width between frames.
        if track.id is not None and overlap < 0.35:
            # Allow four pixels of uncertainty on each side for tiny boxes.
            upper_size = observed + 8
            if np.prod(upper_size) < 0.4 * np.prod(track.size):
                return np.inf
        return (0.66 * distance / gate + 0.12 * (1 - overlap)
                + 0.12 * direction + 0.10 * size_change + 0.06 * max(0, gap - 0.1))

    def update(self, detections, now, width=1280, height=720):
        filtered = []
        for det in sorted(detections, key=lambda item: -item.score):
            if not np.isfinite(det.box).all() or np.any(det.box[2:] <= det.box[:2]):
                continue
            if not any(iou(det.box, accepted.box) > 0.78 for accepted in filtered):
                filtered.append(det)
        candidates = []
        for track in self.tracks:
            age = now - track.seen
            if age > (self.recovery_seconds if track.id else 0.45) + 1e-9:
                continue
            x, y = track.predict(now)
            w, h = track.size
            if age > 0.11 and (x < -w or y < -h or x > width + w or y > height + h):
                continue
            candidates.append(track)
        self.tracks = candidates
        n, m = len(self.tracks), len(filtered)
        # Each track has a dummy assignment, so infeasible edges always lose.
        cost = np.full((n, m + n), 0.78)
        for row, track in enumerate(self.tracks):
            for col, det in enumerate(filtered):
                cost[row, col] = self.cost(track, det, now)
        used = set()
        visible = []
        if n:
            for row, col in zip(*linear_sum_assignment(cost)):
                if col >= m:
                    continue
                track = self.tracks[row]
                track.observe(filtered[col], now)
                used.add(col)
                if track.moving:
                    if track.id is None:
                        track.id = self.next_id
                        self.next_id += 1
                    visible.append(track)
        for col, det in enumerate(filtered):
            if col not in used:
                track = Track(det, now, det.center, det.box[2:] - det.box[:2])
                track.observe(det, now)
                self.tracks.append(track)
        return visible

