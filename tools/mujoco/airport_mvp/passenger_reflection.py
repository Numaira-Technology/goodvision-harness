"""Give the floor's reflection the repainted passenger's colours.

    python passenger_reflection.py FRAMES OUT [--view front]

The repaint stops at the passenger's outline, so the polished floor still mirrors
the old clothes. Every visible point of the body has a depth, and the floor is
flat: mirrored below the floor and projected again, the point lands where the
floor shows it. There the change of colour is added, scaled by how strongly this
floor reflects. OUT/full is read and OUT/mirror is written.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

BLURS = (0.6, 1.2, 2.5, 5.0)


class Camera:
    def __init__(self, eye, target, fovy, size):
        self.eye = np.asarray(eye, float)
        ahead = np.asarray(target, float) - self.eye
        self.ahead = ahead / np.linalg.norm(ahead)
        right = np.cross(self.ahead, (0, 0, 1))
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.ahead)
        self.size = size
        self.focal = size[1] / 2 / math.tan(math.radians(fovy) / 2)

    def rays(self):
        """Per pixel, the step in metres for one metre of depth."""
        w, h = self.size
        x, y = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        return (
            self.ahead
            + (x / self.focal)[..., None] * self.right
            - (y / self.focal)[..., None] * self.up
        )

    def project(self, points):
        rel = points - self.eye
        z = rel @ self.ahead
        w, h = self.size
        x = w / 2 + self.focal * (rel @ self.right) / z
        y = h / 2 - self.focal * (rel @ self.up) / z
        return x, y, z


def linear(image):
    c = np.asarray(image, np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def display(light):
    c = np.clip(light, 0, 1)
    return 255 * np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def blur(image, sigma):
    radius = max(1, math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    out = np.asarray(image, np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        wide = np.pad(out, pad)
        out = sum(
            k * np.take(wide, np.arange(i, i + out.shape[axis]), axis=axis)
            for i, k in enumerate(kernel)
        )
    return out


def mirror(values, solid, depth, camera):
    """Splat values of solid pixels to where a flat floor at z = 0 mirrors them."""
    w, h = camera.size
    rays = camera.rays()
    points = camera.eye + depth[solid][:, None] * rays[solid]
    points[:, 2] *= -1
    x, y, z = camera.project(points)
    x, y = np.floor(x).astype(int), np.floor(y).astype(int)
    seen = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)
    # Far points first, so that the nearest one stays.
    order = np.argsort(-z[seen])
    x, y = x[seen][order], y[seen][order]
    out = np.zeros((h, w, values.shape[-1]), np.float32)
    hit = np.zeros((h, w), np.float32)
    out[y, x] = values[solid][seen][order]
    hit[y, x] = 1
    # Close the gaps between splats before any wider blur.
    weight = blur(hit, 0.8)
    full = blur(out, 0.8) / np.maximum(weight, 1e-4)[..., None]
    return np.where((weight > 0.2)[..., None], full, 0), weight > 0.2


def floor_mask(index, depth, camera, *, tolerance=0.02):
    """Pixels where the camera sees the floor itself."""
    fall = camera.rays()[..., 2]
    reach = np.where(fall < -1e-4, -camera.eye[2] / np.minimum(fall, -1e-4), np.inf)
    return (index == 0) & (np.abs(depth - reach) < tolerance * np.minimum(reach, 1e3))


def reflectance(shots):
    """How much of the mirrored colour this floor returns, and how blurred.

    Fine detail is compared, because the tiles' own brightness hides the level.
    """
    best = (0, 0.0, BLURS[0])
    for sigma in BLURS:
        xs, ys = [], []
        for floor, image, hit, where in shots:
            soft = blur(image, sigma)
            inside = where & (blur(hit.astype(np.float32), 6) > 0.98)
            xs.append((soft - blur(soft, 12))[inside].ravel())
            ys.append((floor - blur(floor, 12))[inside].ravel())
        x, y = np.concatenate(xs), np.concatenate(ys)
        if len(x) < 500 or x.std() < 1e-5:
            raise ValueError("The floor shows too little of the passenger to measure")
        match = float(np.corrcoef(x, y)[0, 1])
        if match > best[0]:
            best = (match, float((x @ y) / (x @ x)), sigma)
    return best


def recolour(frames, out, view, every=16):
    import OpenImageIO as oiio
    from passenger_repaint import PERSON, layers, save_png
    from passenger_walk import VIEWS

    names = sorted((out / "full").glob("*.png"))
    camera, shots = None, []
    for i in range(0, len(names), every):
        colour, index, depth = layers(frames, i)
        if camera is None:
            camera = Camera(*VIEWS[view], (index.shape[1], index.shape[0]))
        light = linear(colour)
        image, hit = mirror(light, index > 0, depth, camera)
        shots.append((light, image, hit, floor_mask(index, depth, camera)))
    match, strength, sigma = reflectance(shots)
    print(f"FLOOR match {match:.2f} strength {strength:.3f} blur {sigma} px")
    folder = out / "mirror"
    folder.mkdir(exist_ok=True)
    moved = []
    for i, name in enumerate(names):
        colour, index, depth = layers(frames, i)
        painted = oiio.ImageBuf(str(name)).get_pixels(oiio.UINT8)[..., :3]
        # The case hides part of the reflected legs, with no change of its own.
        change = (linear(painted) - linear(colour)) * (index == PERSON)[..., None]
        image, _ = mirror(change, index > 0, depth, camera)
        floor = floor_mask(index, depth, camera)
        add = strength * blur(image, sigma) * floor[..., None]
        fresh = display(linear(painted) + add)
        save_png(folder / name.name, np.where(floor[..., None], fresh, painted))
        moved.append(np.abs(fresh - painted)[floor].max(initial=0))
    note = {"match": match, "strength": strength, "blur": sigma}
    note["largest_change"] = round(float(max(moved)), 1)
    (out / "mirror.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print("MIRRORED", len(names), "frames, largest change", note["largest_change"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--view", default="front")
    recolour(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
