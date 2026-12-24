"""Measure the colours that counted travellers wear, from their strips.

    python passenger_colours.py POSE.onnx STRIPS PEOPLE.json OUT.json [--device cuda]

Clothes coloured by hand came out too bright and too clean beside real footage. Here
every garment gets one linear RGB value: the median of the shirt's front, or of the
thighs, against the brightest surfaces of the same picture. That takes out most of the
exposure and the colour of the light, not all of it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_repaint_check import HALPE
from passenger_trousers import SURE, panels

WHITE = 0.8  # What the brightest surfaces of a hall reflect.
TOP = ((0.25, 0.75), (0.2, 0.75))  # Across the shoulders and down to the hips.
LOW = (0.15, 0.5)  # Down the thigh: shorts and skirts still cover this.


def linear(image):
    x = np.asarray(image, float) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def colour(image, spots, white):
    """The median over `spots` (x, y), as if `white` reflected WHITE."""
    h, w = image.shape[:2]
    x, y = np.round(spots).astype(int).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    if inside.mean() < 0.7:
        return None
    return np.median(image[y[inside], x[inside]], axis=0) / white * WHITE


def garments(view, points):
    """Linear RGB of the shirt and of what covers the thighs, None if unseen."""
    names = ("l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee")
    at = {n: points[HALPE.index(n)] for n in names}
    light = linear(view)
    white = np.maximum(np.percentile(light, 97, axis=(0, 1)), 0.05)
    out = {"top": None, "low": None}
    if min(at[n][2] for n in names[:4]) >= SURE:
        u, v = np.meshgrid(np.linspace(*TOP[0], 15), np.linspace(*TOP[1], 21))
        u, v = u.ravel()[:, None], v.ravel()[:, None]
        high = at["l_shoulder"][:2] * (1 - u) + at["r_shoulder"][:2] * u
        low = at["l_hip"][:2] * (1 - u) + at["r_hip"][:2] * u
        out["top"] = colour(light, high * (1 - v) + low * v, white)
    if min(at[n][2] for n in names[2:]) >= SURE:
        t = np.linspace(*LOW, 25)[:, None]
        legs = [
            at[f"{s}_hip"][:2] * (1 - t) + at[f"{s}_knee"][:2] * t + [d, 0]
            for s in "lr"
            for d in (-2, 0, 2)
        ]
        out["low"] = colour(light, np.concatenate(legs), white)
    return out


def measure(strip, pose):
    found = {"top": [], "low": []}
    for view in panels(strip):
        h, w = view.shape[:2]
        points, sure = pose(
            view[:, :, ::-1], bboxes=[[0.05 * w, 0.03 * h, 0.95 * w, h]]
        )
        joints = np.concatenate([points[0], sure[0][:, None]], axis=1)
        for key, value in garments(view, joints).items():
            if value is not None:
                found[key].append(value)
    return {
        k: np.median(v, axis=0).clip(0.01, WHITE).round(3).tolist() if v else None
        for k, v in found.items()
    }


def main():
    from PIL import Image
    from rtmlib import RTMPose

    parser = argparse.ArgumentParser(description=__doc__)
    for place in ("pose", "strips", "people", "out"):
        parser.add_argument(place, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run = {"backend": "onnxruntime", "device": args.device}
    pose = RTMPose(str(args.pose), model_input_size=(192, 256), **run)
    out = {}
    for p in json.loads(args.people.read_text()):
        with Image.open(args.strips / f"{p['id']}.jpg") as image:
            out[p["id"]] = measure(np.array(image.convert("RGB")), pose)
    args.out.write_text(json.dumps(out))
    told = [sum(v[k] is not None for v in out.values()) for k in ("top", "low")]
    print(len(out), "people; shirts and lower garments measured:", *told)


if __name__ == "__main__":
    main()
