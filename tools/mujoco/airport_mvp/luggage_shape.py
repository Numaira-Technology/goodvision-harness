"""Surfaces of cases and bags as plain NumPy arrays, in metres.

X is the depth and points to the side with the rails, Y the width, Z up. Every
function returns (vertices, faces) and knows nothing of Blender.
"""

import math
from typing import NamedTuple

import numpy as np


class Skin(NamedTuple):
    """A closed surface with outward normals."""

    points: np.ndarray
    faces: np.ndarray  # (F, 4), outward.
    normals: np.ndarray


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def ticks(half, fillet, step, fine, extra=()):
    """Symmetric grid lines, fine inside the fillet at both ends."""
    flat = np.linspace(0, half - fillet, max(2, math.ceil((half - fillet) / step) + 1))
    bend = np.linspace(half - fillet, half, max(4, math.ceil(fillet / fine) + 1))
    one = np.concatenate([flat, bend, np.abs(np.asarray(extra, float))])
    return np.unique(np.round(np.concatenate([-one, one]), 7))


def lattice(axes):
    """The surface of a box grid: points and outward quads, welded."""
    n = [len(a) for a in axes]
    quads = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        a, b = np.meshgrid(np.arange(n[u] - 1), np.arange(n[v] - 1), indexing="ij")
        a, b = a.ravel(), b.ravel()
        for side in (0, n[axis] - 1):
            ring = [(a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)]
            if side == 0:
                ring.reverse()
            corner = []
            for i, j in ring:
                at = [None] * 3
                at[axis], at[u], at[v] = np.full(len(a), side), i, j
                corner.append((at[0] * n[1] + at[1]) * n[2] + at[2])
            quads.append(np.stack(corner, 1))
    used, faces = np.unique(np.concatenate(quads), return_inverse=True)
    i, rest = np.divmod(used, n[1] * n[2])
    j, k = np.divmod(rest, n[2])
    return np.stack([axes[0][i], axes[1][j], axes[2][k]], 1), faces.reshape(-1, 4)


def moulded(size, outline, edge, *, step=0.004, fine=0.002, extra=((), (), ())):
    """A box whose YZ outline has one radius and whose X edges have another.

    A suitcase has large corners seen from the front and a tighter bend from
    there to its sides. One radius for both looks like a bar of soap.
    """
    half = np.asarray(size, float) / 2
    if edge > outline or outline >= half[1:].min() or edge >= half[0]:
        raise ValueError(f"Radii {outline}, {edge} do not fit a box of {size}")
    fillets = (edge, outline, outline)
    axes = [
        ticks(h, f, step, fine, e) for h, f, e in zip(half, fillets, extra, strict=True)
    ]
    box, faces = lattice(axes)
    inner = np.clip(box[:, 1:], outline - half[1:], half[1:] - outline)
    out = box[:, 1:] - inner
    far = np.linalg.norm(out, axis=1, keepdims=True)
    inner = inner + out * np.minimum(1, (outline - edge) / np.maximum(far, 1e-12))
    core = np.column_stack([np.clip(box[:, 0], edge - half[0], half[0] - edge), inner])
    normals = unit(box - core)
    return Skin(core + edge * normals, faces, normals)


def normals_of(points, faces):
    a, b, c, d = (points[faces[:, i]] for i in range(4))
    each = np.cross(c - a, d - b)
    out = np.zeros_like(points)
    for i in range(4):
        np.add.at(out, faces[:, i], each)
    return unit(out)


def pushed(skin, offset):
    """Move a skin along its normals."""
    points = skin.points + skin.normals * np.asarray(offset)[:, None]
    return Skin(points, skin.faces, normals_of(points, skin.faces))


def kept(skin, wanted):
    """The faces that touch a wanted vertex, without unused vertices."""
    faces = skin.faces[wanted[skin.faces].any(1)]
    used, new = np.unique(faces, return_inverse=True)
    return Skin(skin.points[used], new.reshape(-1, 4), skin.normals[used])


def cover(skin, level, thick, *, soft=0.35, under=0.0015):
    """A thin part lying on a skin where `level` (-1 to 1 around its rim) > 0.

    It dives below the skin at the rim, so the rim you see follows the smooth
    zero line of `level` and not the squares of the grid.
    """
    rise = ease(np.asarray(level) / soft + 0.5)
    lifted = pushed(skin, -under + (thick + under) * rise)
    return kept(lifted, np.asarray(level) > -0.6)


def groove(at, pitch, count, wide, past=0.0):
    """1 along each of `count` lines around zero, falling to 0 at half `wide`.

    `past` is how far a point lies beyond the end of its line, which rounds the
    ends as a moulding tool does.
    """
    first = -(count - 1) / 2
    nth = np.clip(np.round(np.asarray(at) / pitch - first), 0, count - 1) + first
    off = np.hypot(np.asarray(at) - nth * pitch, np.maximum(past, 0))
    return ease(1.25 * (1 - off / (wide / 2)))


def rounded_rect(half, radius, *, step=0.01, arc=10):
    """Points and outward normals around a rounded rectangle, without a repeat."""
    a, b = half[0] - radius, half[1] - radius
    points, normals = [], []
    for k, (sa, sb) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        angle = math.pi / 2 * (k + np.linspace(0, 1, arc))
        way = np.stack([np.cos(angle), np.sin(angle)], 1)
        points.append(np.array([sa * a, sb * b]) + radius * way)
        normals.append(way)
        across = 2 * (a if k % 2 == 0 else b)
        run = np.arange(1, max(1, round(across / step))) / max(1, round(across / step))
        end = np.array([-way[-1][1], way[-1][0]])
        points.append(points[-1][-1] + run[:, None] * across * end)
        normals.append(np.tile(way[-1], (len(run), 1)))
    return np.concatenate(points), np.concatenate(normals)


def tube(path, outward, profile, *, closed=False, scale=1.0):
    """Sweep a profile of (across, outward) pairs along a path.

    `scale` may hold one factor per path point, for parts that taper.

    `across` is the direction of travel times `outward`. Profiles run
    counterclockwise with `across` to the right and `outward` up.
    """
    path, outward = np.asarray(path, float), unit(outward)
    profile = np.asarray(profile, float)
    if closed:
        way = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    else:
        way = np.gradient(path, axis=0)
    way = unit(way)
    outward = unit(outward - way * (outward * way).sum(1, keepdims=True))
    scale = np.broadcast_to(np.asarray(scale, float), len(path))[:, None]
    across, outward = np.cross(way, outward) * scale, outward * scale
    points = (
        path[:, None]
        + across[:, None] * profile[None, :, :1]
        + outward[:, None] * profile[None, :, 1:]
    )
    k, n = points.shape[:2]
    i, j = np.meshgrid(np.arange(k if closed else k - 1), np.arange(n), indexing="ij")
    i, j = i.ravel(), j.ravel()
    up, side = (i + 1) % k, (j + 1) % n
    faces = [np.stack([i * n + j, up * n + j, up * n + side, i * n + side], 1)]
    points = points.reshape(-1, 3)
    if not closed:
        # Each end is a fan of quads around one extra point.
        for ring, flip in ((0, False), (k - 1, True)):
            middle = len(points)
            points = np.vstack([points, points[ring * n : (ring + 1) * n].mean(0)])
            a = np.arange(0, n - 1, 2)
            fan = np.stack(
                [
                    np.full(len(a), middle),
                    ring * n + a,
                    ring * n + a + 1,
                    ring * n + (a + 2) % n,
                ],
                1,
            )
            faces.append(fan[:, ::-1] if flip else fan)
            if n % 2:
                raise ValueError("An open tube needs an even number of profile points")
    return points, np.concatenate(faces)


def oval(wide, high, *, power=2.0, count=16):
    """A superellipse profile. Power 2 is an ellipse, 5 almost a rectangle."""
    a = math.tau * np.arange(count) / count
    c, s = np.cos(a), np.sin(a)
    return np.stack(
        [
            wide / 2 * np.sign(c) * np.abs(c) ** (2 / power),
            high / 2 * np.sign(s) * np.abs(s) ** (2 / power),
        ],
        1,
    )


def pebble(size, *, power=4.0, count=40):
    """A superellipsoid: every small moulded part that is not worth more."""
    u = math.tau * np.arange(count) / count
    v = math.pi * ((np.arange(count // 2) + 0.5) / (count // 2) - 0.5)
    v, u = (x.ravel() for x in np.meshgrid(v, u, indexing="ij"))

    def curve(t):
        return np.sign(t) * np.abs(t) ** (2 / power)

    points = np.stack(
        [
            size[0] / 2 * curve(np.cos(v)) * curve(np.cos(u)),
            size[1] / 2 * curve(np.cos(v)) * curve(np.sin(u)),
            size[2] / 2 * curve(np.sin(v)),
        ],
        1,
    )
    return points, revolved_faces(count // 2, count)


def revolved_faces(rings, count):
    """Quads of `rings` rings going up, with a cap at both ends."""
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(count), indexing="ij")
    i, j = i.ravel(), j.ravel()
    side = (j + 1) % count
    faces = [
        np.stack(
            [
                i * count + j,
                i * count + side,
                (i + 1) * count + side,
                (i + 1) * count + j,
            ],
            1,
        )
    ]
    a = np.arange(1, count // 2)
    for ring in (0, rings - 1):
        at = ring * count
        cap = np.stack([at + a - 1, at + a, at + count - 1 - a, at + (-a) % count], 1)
        faces.append(cap[:, ::-1] if ring == 0 else cap)
    return np.concatenate(faces)


def turned(profile, *, count=48):
    """Turn (radius, height) pairs, going up, around the Z axis."""
    profile = np.asarray(profile, float)
    a = math.tau * np.arange(count) / count
    ring = np.stack([np.cos(a), np.sin(a), np.zeros(count)], 1)
    points = ring[None] * np.array([1, 1, 0]) * profile[:, None, :1]
    points = points + np.array([0, 0, 1]) * profile[:, None, 1:]
    return points.reshape(-1, 3), revolved_faces(len(profile), count)


def lumps(points, scale, seed):
    """Smooth random values around 0, mostly within -1 to 1."""
    rng = np.random.default_rng(seed)
    total = np.zeros(len(points))
    for _ in range(14):
        wave = unit(rng.normal(size=3)) * math.tau / (scale * rng.uniform(0.7, 1.6))
        total += np.sin(points @ wave + rng.uniform(0, math.tau))
    return total / math.sqrt(14 / 2) / 1.6
