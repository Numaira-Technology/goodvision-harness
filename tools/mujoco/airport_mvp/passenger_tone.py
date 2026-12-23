"""Hold the brightness of a repainted shirt steady over time and between cameras.

    python passenger_tone.py FRAMES WORK OUT EVEN --level 0.85

The model lets a shirt drift: next to the render, one light grey polo went from
0.86 to 0.50 in four seconds, and another camera kept it at 0.9. The render has the
hall's true light in both, so the shirt follows it here at one LEVEL, painted over
rendered. EVEN gets a painted.npz for passenger_repaint.py restore.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_reflection import blur, display, linear
from passenger_repaint import glide

LUMA = np.array([0.2126, 0.7152, 0.0722])
# Beyond this the picture shows noise and flat highlights.
MOST = 1.8
XYZ = np.array(
    [[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]
)


def lab(light):
    ratio = light @ XYZ / (0.9505, 1, 1.089)
    f = np.where(ratio > 0.008856, np.cbrt(ratio), 7.787 * ratio + 16 / 116)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def chest(points, size):
    """Slice of a patch in the middle of the shirt."""
    middle = 0.3 * (points["l_shoulder"] + points["r_shoulder"])
    middle = middle + 0.2 * (points["l_hip"] + points["r_hip"])
    reach = max(3, round(0.03 * np.linalg.norm(points["nose"] - points["r_heel"])))
    x, y = np.clip(middle.round().astype(int), reach, np.array(size) - reach)
    return np.s_[y - reach : y + reach, x - reach : x + reach]


def shirt(light, body, points):
    """Soft mask of the shirt, by its hue between the chin and the thighs.

    Skin, hair and trousers next to it must keep their brightness.
    """
    h, w = body.shape
    colour = lab(light)
    seed = np.median(colour[chest(points, (w, h))].reshape(-1, 3), axis=0)
    away = np.linalg.norm((colour - seed)[..., 1:], axis=-1)
    rows = np.arange(h)[:, None]
    chin = 0.4 * points["nose"][1] + 0.6 * points["neck"][1]
    hip = (points["l_hip"][1] + points["r_hip"][1]) / 2
    knee = (points["l_knee"][1] + points["r_knee"][1]) / 2
    near = np.clip((12 - away) / 5, 0, 1) * np.clip((colour[..., 0] - 8) / 8, 0, 1)
    span = (rows > chin) & (rows < 0.6 * hip + 0.4 * knee)
    return blur(near * span * body, 1.5) * body


def even(frames, work, out, target, level):
    data = np.load(work / "control.npz")
    painted = np.load(out / "painted.npz")["frames"]
    joints = json.loads((frames / "joints.json").read_text(encoding="utf-8"))
    video, bodies = data["video"], data["depth"] > 0
    h, w = bodies.shape[1:]
    lights, spots, ratios = [], [], []
    for i, image in enumerate(painted):
        x0, y0, x1, y1 = data["windows"][i]
        at = np.array(joints["frames"][f"{i:04d}"])[:, :2]
        at = (at - (x0, y0)) * (w / (x1 - x0), h / (y1 - y0))
        points = dict(zip(joints["names"], at, strict=True))
        patch = chest(points, (w, h))
        light = linear(image)
        seen = [(v[patch] @ LUMA).mean() for v in (light, linear(video[i]))]
        ratios.append(seen[0] / seen[1])
        lights.append(light)
        spots.append(points)
    # An arm in front of the chest must not dim the shirt for a moment.
    gains = np.clip(level / np.exp(glide(np.log(ratios), 12)), 1 / MOST, MOST)
    fresh = []
    for light, body, points, gain in zip(lights, bodies, spots, gains, strict=True):
        weight = shirt(light, body, points)[..., None]
        fresh.append(display(light * (1 + (gain - 1) * weight)).round().astype("u1"))
    target.mkdir(exist_ok=True)
    np.savez_compressed(target / "painted.npz", frames=fresh)
    shutil.copy(out / "run.json", target)
    note = {"level": level, "ratio": np.round(ratios, 3).tolist()}
    note["gain"] = np.round(gains, 3).tolist()
    (target / "tone.json").write_text(json.dumps(note), encoding="utf-8")
    print("EVENED gain", gains.min().round(2), "to", gains.max().round(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for place in ("frames", "work", "out", "target"):
        parser.add_argument(place, type=Path)
    parser.add_argument("--level", type=float, default=0.85)
    even(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
