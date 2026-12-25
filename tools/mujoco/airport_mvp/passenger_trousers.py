"""Measure how wide the legs of counted travellers are cut, from their pictures.

    python passenger_trousers.py POSE.onnx MATTE.onnx PICTURES LABELS.jsonl OUT.json
        [--device cuda]

People disagree about "straight" and "wide" on one trouser leg in four, and so do
models. So the width is measured: the outline just above the ankle, across the shin,
as a share of the shin's length. Whoever wears shorts shows what a bare leg measures.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_census import pictures
from passenger_matte import cut
from passenger_repaint_check import HALPE

SURE = 0.45
HEM = (0.72, 0.8, 0.88)  # Of the way from knee to ankle: above the shoe's tongue.
APART = 0.3  # Of the shin, between the shins. Closer, the outline holds both legs.
SHORT = 30  # Pixels of shin, below which an edge pixel is a tenth of the width.


def across(matte, middle, side, reach):
    """Pixels of the body on the line through `middle` along `side`."""
    steps = np.arange(0, reach, 0.25)
    total = 0.0
    for way in (1, -1):
        x, y = (middle + way * steps[:, None] * side).T.round().astype(int)
        h, w = matte.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        on = np.zeros(len(steps), bool)
        on[inside] = matte[y[inside], x[inside]] > 0.5
        if not on[0]:
            return None
        end = len(steps) if on.all() else int(np.argmin(on))
        if end == len(steps):
            return None  # Runs on into the other leg, a case or somebody else.
        total += end * 0.25
    return total


def leg_width(matte, points):
    """Width above the ankle per shin length, or None where legs hide each other."""
    at = {k: points[HALPE.index(k)] for k in ("l_knee", "r_knee", "l_ankle", "r_ankle")}
    if min(p[2] for p in at.values()) < SURE:
        return None
    knees = {s: at[f"{s}_knee"][:2] for s in "lr"}
    ankles = {s: at[f"{s}_ankle"][:2] for s in "lr"}
    found = []
    for s, o in ("lr", "rl"):
        shin = ankles[s] - knees[s]
        length = float(np.hypot(*shin))
        if length < SHORT:
            continue
        side = np.array([-shin[1], shin[0]]) / length
        widths = []
        for t in HEM:
            here = knees[s] + t * shin
            other = knees[o] + t * (ankles[o] - knees[o])
            gap = float(np.hypot(*(here - other)))
            if gap < APART * length:
                continue
            if (wide := across(matte, here, side, min(0.75 * length, gap))) is not None:
                widths.append(wide / length)
        if widths:
            found.append(float(np.median(widths)))
    return float(np.mean(found)) if found else None


def measure(views, pose, matte):
    widths = []
    for view in views:
        h, w = view.shape[:2]
        points, sure = pose(
            view[:, :, ::-1], bboxes=[[0.05 * w, 0.03 * h, 0.95 * w, h]]
        )
        joints = np.concatenate([points[0], sure[0][:, None]], axis=1)
        if (wide := leg_width(cut(matte, view) / 255, joints)) is not None:
            widths.append(wide)
    return round(float(np.median(widths)), 3) if widths else None


def main():
    import onnxruntime
    from rtmlib import RTMPose

    parser = argparse.ArgumentParser(description=__doc__)
    for place in ("pose", "matte", "folder", "labels", "out"):
        parser.add_argument(place, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run = {"backend": "onnxruntime", "device": args.device}
    pose = RTMPose(str(args.pose), model_input_size=(192, 256), **run)
    wanted = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    matte = onnxruntime.InferenceSession(
        str(args.matte), options, providers=[wanted[args.device]]
    )
    widths = {}
    for r in map(json.loads, args.labels.read_text().splitlines()):
        widths[r["id"]] = measure(pictures(args.folder, r), pose, matte)
    args.out.write_text(json.dumps(widths))
    told = [w for w in widths.values() if w is not None]
    print(len(widths), "people,", len(told), "measured, median", np.median(told or [0]))


if __name__ == "__main__":
    main()
