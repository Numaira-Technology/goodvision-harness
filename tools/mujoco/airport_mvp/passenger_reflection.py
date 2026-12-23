"""Give the floor's reflection the repainted passenger's colours.

    python passenger_reflection.py FRAMES OUT [--view front]

The repaint stops at the passenger's outline, so the polished floor still mirrors
the old clothes. Every visible point of the body has a depth, and the floor is
flat: mirrored below the floor and projected again, the point lands where the
floor shows it. There the old colour is exchanged for the new one, as strongly as
the stone reflects at that angle. OUT/full is read and OUT/mirror is written. The
run fails if the old clothes can still be seen in the floor.
"""

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

# Polished stone mirrors sharply, with a soft lobe around it. In pixels.
LOBES = (1.2, 5.0)
# Share of the old clothes' colour that may stay in the floor.
LEFTOVER = 0.2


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


def tint(light):
    """Colour without brightness.

    The passenger also hides the bright hall from the floor. That changes the
    brightness more than the colour, and one strength fitted to both came out
    twice too high.
    """
    return light - light.mean(axis=-1, keepdims=True)


class Floor:
    """What a clip tells about the stone: its own tint and how it reflects."""

    def __init__(self, camera):
        rays = camera.rays()
        slope = -rays[..., 2] / np.linalg.norm(rays, axis=-1)
        graze = 1 - np.clip(slope, 0, 1)
        # Reflection rises towards grazing angles: 0.6 far away, 0.1 at the feet.
        self.angles = np.stack([graze**0, graze**3, graze**6], axis=-1)
        self.camera = camera

    def fit(self, shots):
        """Each shot has light, mirrored light, hit and floor."""
        rows, seen = [], []
        for light, image, hit, floor in shots:
            inside = floor & (blur(hit.astype(np.float32), 8) > 0.97)
            soft = [tint(blur(image, s))[inside] for s in LOBES]
            gain = self.angles[inside]
            rows.append(
                np.concatenate([c[..., None] * gain[:, None] for c in soft], axis=-1)
            )
            seen.append(tint(light)[inside])
        x, y = np.concatenate(rows), np.concatenate(seen).ravel()
        if len(x) < 500 or x.std() < 1e-5:
            raise ValueError("The floor shows too little of the passenger to measure")
        stone = np.tile(np.eye(3), (len(x), 1))
        x = np.concatenate([x.reshape(-1, x.shape[-1]), stone], axis=1)
        calm = len(y) * np.diag([2e-5] * (x.shape[1] - 3) + [1e-9] * 3)
        found = np.linalg.solve(x.T @ x + calm, x.T @ y)
        self.gains, self.stone = np.split(found, [-3])
        self.match = float(1 - np.var(y - x @ found) / np.var(y))

    def strength(self, slope):
        powers = (1 - slope) ** np.array([0, 3, 6])
        return float(sum(g @ powers for g in np.split(self.gains, len(LOBES))))

    def reflect(self, image):
        parts = zip(LOBES, np.split(self.gains, len(LOBES)), strict=True)
        return sum(blur(image, s) * (self.angles @ g)[..., None] for s, g in parts)


def exchange(floor, light, painted, index, depth, where):
    """The painted frame with the new clothes in the floor, as linear light."""
    camera = floor.camera
    old, hit = mirror(light, index > 0, depth, camera)
    # The case hides part of the reflected legs, with no change of its own.
    change = (painted - light) * (index == 1)[..., None]
    change, _ = mirror(change, index > 0, depth, camera)
    # The finish varies from tile to tile, so correct the fit where it shows.
    want, got = tint(floor.reflect(old)), tint(light) - floor.stone
    inside = where & (blur(hit.astype(np.float32), 4) > 0.9)
    known = blur((want * got).sum(axis=-1) * inside, 10) + 2e-5
    local = known / (blur((want**2).sum(axis=-1) * inside, 10) + 2e-5)
    change = floor.reflect(change) * np.clip(local, 0.4, 1.8)[..., None]
    # Adding would push the dark grains of the stone below black.
    area = np.maximum(blur(where.astype(np.float32), 3), 0.02)[..., None]
    base = np.maximum(blur(light * where[..., None], 3) / area, 1e-4)
    ratio = np.clip((base + change) / base, 0.15, 6)
    return np.where(where[..., None], painted * ratio, painted)


def leftover(shots, camera):
    """Share of the old clothes' tint still in the floor: 1 untouched, 0 gone.

    Each shot has the rendered, repainted and finished frame in linear light, the
    object index, depth and floor. It looks only where the old tint should vanish
    and measures along the part of it that the new clothes do not have. None
    means that the old clothes were too grey to tell.
    """
    tops = []
    for light, painted, _, index, _, _ in shots:
        rows = np.nonzero((index == 1).any(axis=1))[0]
        first, tall = rows[0], np.ptp(rows)
        top = np.zeros(index.shape, bool)
        top[int(first + 0.2 * tall) : int(first + 0.42 * tall)] = True
        top &= index == 1
        tops.append([tint(v[top]).mean(axis=0) for v in (light, painted)])
    old, new = np.mean(tops, axis=0)
    way = old - new * (old @ new) / max(new @ new, 1e-9)
    if np.linalg.norm(way) < 0.05:
        return None
    way /= np.linalg.norm(way)
    before, after, x, y = [], [], [], []
    for light, painted, done, index, depth, where in shots:
        body = (index == 1)[..., None]
        was, hit = mirror(light, index > 0, depth, camera)
        will, _ = mirror(painted * body + light * ~body, index > 0, depth, camera)
        was, will = (blur(tint(v) @ way, 4) for v in (was, will))
        inside = where & (blur(hit.astype(np.float32), 4) > 0.97)
        soft = [blur(tint(v) @ way, 4) for v in (light, done)]
        x.append(was[inside])
        y.append(soft[0][inside])
        gone = inside & (was > 0.05) & (np.abs(will) < 0.2 * was)
        before.append(soft[0][gone])
        after.append(soft[1][gone])
    # The stone's own tint is what is left where nothing of that tint mirrors.
    stone = np.polyfit(np.concatenate(x), np.concatenate(y), 1)[1]
    before, after = np.concatenate(before) - stone, np.concatenate(after) - stone
    if len(before) < 500:
        return None
    return float(np.abs(after).sum() / np.abs(before).sum())


def recolour(frames, out, view, every=4):
    import OpenImageIO as oiio
    from passenger_repaint import layers, save_png
    from passenger_walk import VIEWS

    names = sorted((out / "full").glob("*.png"))
    first = layers(frames, 0)[1]
    camera = Camera(*VIEWS[view], (first.shape[1], first.shape[0]))
    folder = out / "mirror"
    folder.mkdir(exist_ok=True)

    def read(name):
        colour, index, depth = layers(frames, int(name.stem))
        painted = oiio.ImageBuf(str(name)).get_pixels(oiio.UINT8)[..., :3]
        where = floor_mask(index, depth, camera)
        return linear(colour), linear(painted), index, depth, where

    def sample(name):
        light, _, index, depth, where = read(name)
        return light, *mirror(light, index > 0, depth, camera), where

    def finish(name):
        light, painted, index, depth, where = read(name)
        fresh = exchange(floor, light, painted, index, depth, where)
        save_png(folder / name.name, display(fresh))
        return light, painted, linear(np.round(display(fresh))), index, depth, where

    def keep(name):
        shot = finish(name)
        return shot if int(name.stem) % every == 0 else None

    floor = Floor(camera)
    with ThreadPoolExecutor(6) as pool:
        floor.fit(list(pool.map(sample, names[::every])))
        shots = [s for s in pool.map(keep, names) if s]
    untouched = [(light, new, new, *rest) for light, new, _, *rest in shots]
    before, after = leftover(untouched, camera), leftover(shots, camera)
    note = {"match": round(floor.match, 3)}
    note["strength"] = {c: round(floor.strength(c), 3) for c in (0.1, 0.3, 0.6)}
    note["leftover_before"] = before and round(before, 3)
    note["leftover"] = after and round(after, 3)
    (out / "mirror.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print("MIRRORED", len(names), "frames", json.dumps(note))
    if after is not None and after > LEFTOVER:
        raise SystemExit("The old clothes still show in the floor")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--view", default="front")
    recolour(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
