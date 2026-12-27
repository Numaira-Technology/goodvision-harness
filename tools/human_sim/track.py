"""Body landmarks of one person in a stereo recording: track.py CLIP.json MODEL OUT

CLIP.json: recording, start (s in the recording), t0, t1, disparity and boxes,
a list of [t, centre x, centre y] in left-eye pixels that follows the person.
Another figure stands in the picture, and the detector locks onto it otherwise.

Every frame is seen at three sizes, upright and turned: the model knows few
people who lie down. All views are kept; solve.py weighs them.
"""

import json
import sys
from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

clip, model, out = sys.argv[1:]
clip = json.loads(Path(clip).read_text(encoding="utf-8"))
boxes = np.array(clip["boxes"], float)
detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=Path(model).read_bytes()),
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
)
VIEWS = [(size, turn) for size in (800, 1000, 1200) for turn in (0, 1, 3)]
LINKS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (0, 11), (0, 12),
]  # fmt: skip


def look(eye, x, y, size, turn):
    """Landmarks as x, y in eye pixels, X, Y, Z in metres and visibility."""
    half = size // 2
    x, y = round(x) - half, round(y) - half
    pad = cv2.copyMakeBorder(eye, size, size, size, size, cv2.BORDER_CONSTANT)
    crop = pad[y + size : y + 2 * size, x + size : x + 2 * size]
    crop = np.ascontiguousarray(np.rot90(crop, turn))
    seen = detector.detect(mp.Image(mp.ImageFormat.SRGB, crop))
    if not seen.pose_landmarks:
        return np.full((33, 6), np.nan)
    p = np.array([(q.x - 0.5, q.y - 0.5) for q in seen.pose_landmarks[0]]) * size
    w = np.array([(q.x, q.y, q.z) for q in seen.pose_world_landmarks[0]])
    a = np.pi / 2 * turn  # rot90 turns the picture anticlockwise, y points down.
    back = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p, w[:, :2] = p @ back.T, w[:, :2] @ back.T
    p += (x + half, y + half)
    v = np.array([q.visibility for q in seen.pose_landmarks[0]])
    return np.column_stack([p, w, v])


times, found, cells = [], [], []
with av.open(clip["recording"]) as source:
    stream = source.streams.video[0]
    begin = clip["start"] + clip["t0"]
    source.seek(int(max(0, begin - 6) / stream.time_base), stream=stream)
    for frame in source.decode(stream):
        t = frame.time - clip["start"]
        if t < clip["t0"]:
            continue
        if t > clip["t1"]:
            break
        both = frame.to_ndarray(format="rgb24")
        wide = both.shape[1] // 2
        x, y = (np.interp(t, boxes[:, 0], boxes[:, k]) for k in (1, 2))
        views = [
            [
                look(
                    both[:, e * wide : (e + 1) * wide], x - e * clip["disparity"], y, *v
                )
                for v in VIEWS
            ]
            for e in (0, 1)
        ]
        times.append(t)
        found.append(views)
        x, y = int(x) - 500, int(y) - 500
        pad = cv2.copyMakeBorder(both[:, :wide], 500, 500, 500, 500, 0)
        cell = np.ascontiguousarray(pad[y + 500 : y + 1500, x + 500 : x + 1500, ::-1])
        for marks in views[0]:
            if np.isnan(marks[0, 0]):
                continue
            for i, j in LINKS:
                ends = [tuple(int(u) for u in marks[k, :2] - (x, y)) for k in (i, j)]
                cv2.line(cell, *ends, (0, 200, 255) if i % 2 else (255, 120, 0), 2)
        cell = cv2.resize(cell, (300, 300))
        cv2.putText(cell, f"{t:.2f}", (4, 20), 0, 0.6, (0, 0, 255), 2)
        cells.append(cell)
found = np.array(found)
np.savez(out + ".npz", t=times, found=found, size=(wide, both.shape[0]))
print("frames", len(times), "views that saw a person, of", len(VIEWS))
print((~np.isnan(found[..., 0, 0])).sum(2).T)
pick = cells[::2]
pick += [np.zeros_like(pick[0])] * (-len(pick) % 6)
rows = [np.hstack(pick[i : i + 6]) for i in range(0, len(pick), 6)]
cv2.imwrite(out + ".jpg", np.vstack(rows))
