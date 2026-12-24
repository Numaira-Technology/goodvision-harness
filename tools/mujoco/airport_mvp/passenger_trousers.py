"""Measure how wide the legs of counted travellers are cut, from their strips.

    python passenger_trousers.py POSE.onnx MATTE.onnx STRIPS PEOPLE.json OUT.json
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
from passenger_matte import cut
from passenger_repaint_check import HALPE

SURE = 0.45
HEM = (0.72, 0.8, 0.88)  # Of the way from knee to ankle: above the shoe's tongue.
APART = 0.3  # Of the shin, between the shins. Closer, the outline holds both legs.
SHORT = 30  # Pixels of shin, below which an edge pixel is a tenth of the width.


def panels(strip):
    """The views of a strip, cut at the white bars between them."""
    white = (strip.min(axis=(0, 2)) > 240).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], white, [0]])))
    bars = [(a, b) for a, b in edges.reshape(-1, 2) if 4 <= b - a <= 9]
    starts, ends = [0] + [b for _, b in bars], [a for a, _ in bars] + [strip.shape[1]]
    return [strip[:, a:b] for a, b in zip(starts, ends, strict=True) if b - a > 20]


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


def measure(strip, pose, matte):
    widths = []
    for view in panels(strip):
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
    from PIL import Image
    from rtmlib import RTMPose

    parser = argparse.ArgumentParser(description=__doc__)
    for place in ("pose", "matte", "strips", "people", "out"):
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
    for p in json.loads(args.people.read_text()):
        with Image.open(args.strips / f"{p['id']}.jpg") as image:
            strip = np.array(image.convert("RGB"))
        widths[p["id"]] = measure(strip, pose, matte)
    args.out.write_text(json.dumps(widths))
    told = [w for w in widths.values() if w is not None]
    print(len(widths), "people,", len(told), "measured, median", np.median(told or [0]))


if __name__ == "__main__":
    main()
