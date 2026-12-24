r"""Measure real travellers and ours with the same ruler.

    python passenger_real.py OUT DETECT.onnx POSE.onnx \
        --set real A.jpg... --set ours B.png...

Writes one row per person to OUT/people.json and prints how the sets differ.

DETECT is YOLOX-m trained on HumanArt, POSE is RTMPose-m with Halpe-26 points
(both Apache-2.0). Clothes are read inside the joints and need no matte, so a
press photograph and a render go the same way.

Press photographs are brightened. Compare tones only as `of_white`, the share of
the picture's own white, or between people of one picture.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from passenger_repaint_check import HALPE, SURE, torso_patch

SMALL = 110  # Pixels from head to heel. Below it a sleeve is a few pixels wide.
LIGHT, DARK = 0.45, 0.06  # Of the picture's white: a white shirt, black trousers.
WHITE = 97  # Percentile. Lamps and screens take the last few percent.
PARTS = ("l_shoulder r_shoulder l_hip r_hip l_knee r_knee l_ankle r_ankle").split()


def linear(rgb):
    """Light, from the 0..255 sRGB numbers of a picture."""
    c = np.asarray(rgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def luminance(rgb):
    return linear(rgb) @ (0.2126, 0.7152, 0.0722)


def legs_patch(image, points, size=24):
    """Both legs from below the hip to above the ankle, along the bones."""
    rows = []
    for side in "lr":
        hip, knee, ankle = (
            points[HALPE.index(f"{side}_{j}"), :2] for j in ("hip", "knee", "ankle")
        )
        t = np.linspace(0.25, 0.9, size)[:, None]
        rows += [hip + t * (knee - hip), knee + (t - 0.15) * (ankle - knee)]
    x, y = np.concatenate(rows).round().astype(int).T
    h, w = image.shape[:2]
    return image[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)].astype(float)


def floor_patch(image, points):
    """The floor beside the feet, clear of the shoes and of the reflection."""
    feet = points[[HALPE.index(f"{s}_ankle") for s in "lr"], :2]
    tall = np.ptp(points[:, 1])
    y = round(feet[:, 1].max() + 0.03 * tall)
    out = []
    for x in (feet[:, 0].min() - 0.3 * tall, feet[:, 0].max() + 0.3 * tall):
        a, b = round(x - 0.06 * tall), round(x + 0.06 * tall)
        if a >= 0 and b < image.shape[1] and 0 <= y < image.shape[0] - 3:
            out.append(image[y : y + 3, a:b].reshape(-1, 3))
    return np.concatenate(out).astype(float) if out else None


def person(image, points, white):
    """One traveller's clothes, or None if too small or partly hidden."""
    tall = np.ptp(points[points[:, 2] > SURE, 1]) if (points[:, 2] > SURE).any() else 0
    if tall < SMALL or (points[[HALPE.index(k) for k in PARTS], 2] < SURE).any():
        return None
    top = luminance(torso_patch(image, points)) / white
    legs = luminance(legs_patch(image, points)) / white
    floor = floor_patch(image, points)
    low, high = np.percentile(top, [10, 90])
    colour = np.median(torso_patch(image, points).reshape(-1, 3), axis=0)
    return {
        "tall": round(float(tall)),
        "top": round(float(np.median(top)), 3),
        "legs": round(float(np.median(legs)), 3),
        "folds": round(float(np.log2((high + 0.01) / (low + 0.01))), 2),  # Stops.
        "colour": round(float(np.ptp(colour) / max(colour.max(), 1)), 2),
        "floor": None
        if floor is None
        else round(float(np.median(luminance(floor)) / white), 3),
    }


def summary(rows):
    def middle(key):
        values = [r[key] for r in rows if r[key] is not None]
        return [round(float(v), 2) for v in np.percentile(values, [10, 50, 90])]

    share = lambda test: round(float(np.mean([test(r) for r in rows])), 2)  # noqa: E731
    return {
        "people": len(rows),
        "light_tops": share(lambda r: r["top"] > LIGHT),
        "black_legs": share(lambda r: r["legs"] < DARK),
        "top_against_legs": share(
            lambda r: abs(np.log2((r["top"] + 0.01) / (r["legs"] + 0.01))) > 2
        ),
        **{k: middle(k) for k in ("top", "legs", "folds", "colour", "floor")},
    }


def measure(path, detect, pose):
    image = np.asarray(Image.open(path).convert("RGB"))
    white = max(float(np.percentile(luminance(image), WHITE)), 0.05)
    boxes = detect(image[..., ::-1])
    if not len(boxes):
        return []
    points, sure = pose(image[..., ::-1], bboxes=boxes)
    rows = [
        person(image, np.c_[p, s], white) for p, s in zip(points, sure, strict=True)
    ]
    return [r | {"picture": Path(path).name} for r in rows if r]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("detect", type=Path)
    parser.add_argument("pose", type=Path)
    parser.add_argument("--set", nargs="+", action="append", required=True)
    args = parser.parse_args()
    from rtmlib import YOLOX, RTMPose

    detect = YOLOX(str(args.detect), model_input_size=(640, 640), backend="onnxruntime")
    pose = RTMPose(str(args.pose), model_input_size=(192, 256), backend="onnxruntime")
    args.out.mkdir(parents=True, exist_ok=True)
    everyone = {}
    for name, *pictures in args.set:
        everyone[name] = [r for p in pictures for r in measure(p, detect, pose)]
        print(name, json.dumps(summary(everyone[name])))
    (args.out / "people.json").write_text(json.dumps(everyone, indent=1))


if __name__ == "__main__":
    main()
