"""Build diagnostic panels from the submitted MP4s, labels and CSVs."""
from pathlib import Path

import cv2
import numpy as np

from evaluate import load_ground, load_tracks

OUTPUT = Path("outputs")


def caption(image, text):
    strip = np.full((34, image.shape[1], 3), (51, 39, 23), dtype=np.uint8)
    cv2.putText(strip, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                .52, (245, 249, 251), 1, cv2.LINE_AA)
    return np.vstack([strip, image])


def read_frames(path, wanted):
    capture = cv2.VideoCapture(str(path))
    frames = {}
    for index in range(max(wanted) + 1):
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"Missing frame {index} in {path}")
        if index in wanted:
            frames[index] = image
    capture.release()
    return frames


def save(name, image):
    if not cv2.imwrite(str(OUTPUT / name), image):
        raise OSError(f"Cannot save {name}")


def main():
    exit_frames = [159, 161, 168]
    samples = [119, 122, 260, 285]
    originals = read_frames(Path("data/input.mp4"), exit_frames + samples)
    actual = read_frames(OUTPUT / "tracked.mp4", exit_frames)
    baseline = load_tracks(Path("evaluation/baseline.csv"))
    final = load_tracks(OUTPUT / "tracks.csv")
    before, after = [], []
    for frame in exit_frames:
        view = originals[frame].copy()
        for ident, box in baseline[frame]:
            a, b, c, d = np.rint(box).astype(int)
            color = (170, 225, 253)
            cv2.rectangle(view, (a, b), (c, d), color, 2)
            cv2.putText(view, f"#{ident}", (a, b-5), 0, .55, color, 2, cv2.LINE_AA)
        before.append(caption(view[260:720, 260:620], f"Baseline   /   frame {frame}"))
        after.append(caption(actual[frame][260:720, 260:620], f"Final   /   frame {frame}"))
    save("exit.png", np.vstack([np.hstack(before), np.hstack(after)]))

    labels = load_ground(Path("evaluation/labels.csv"))
    for frame, objects in load_ground(Path("evaluation/additional.csv")).items():
        labels[frame].extend(objects)
    panels = []
    for frame, (x, y) in zip(samples, [(760, 210), (680, 222), (630, 160), (770, 150)]):
        view = cv2.resize(originals[frame][y:y+120, x:x+200], (600, 360),
                          interpolation=cv2.INTER_NEAREST)
        for records, color in [(labels, (70, 232, 255)), (final, (247, 215, 36))]:
            for _, box in records[frame]:
                a, b, c, d = np.rint((box - [x, y, x, y]) * 3).astype(int)
                cv2.rectangle(view, (a, b), (c, d), color, 2)
        panels.append(caption(view, f"Frame {frame}    /    yellow = label     cyan = public track"))
    save("small.png", np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))


if __name__ == "__main__":
    main()
