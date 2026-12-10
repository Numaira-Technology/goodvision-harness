"""A granite dock wall and the boulders at its foot, as Xiang'an's either
side of security (photo 31): courses of split-face blocks in mortar under a
coping, weathered boulders half sunk along its foot with clipped shrubs
between.

Local frame (assets/kit.py): origin on the floor at the wall's face; x
along the wall, +y into it, z up. A layout gives the wall as spans of x
(and the height each starts at, for a span over an opening), and the
boulders as runs of x along the foot. Both take a random.Random of their
own, so the pattern is the same every seed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import materials
from hall import Hall

from assets.kit import Builder, Pose


@dataclass(frozen=True)
class DockWall:
    """The wall's dimensions and stone. Defaults are Xiang'an T1's."""

    top: float = 5.0  # the mezzanine's floor it holds up
    course: float = 0.42
    block: tuple[float, float] = (0.6, 1.5)  # lengths, drawn per block
    joint: float = 0.005
    mortar_recess: float = 0.02
    mortar: str = "0.33 0.31 0.27 1"
    stone_rgb: tuple[float, float, float] = (0.47, 0.44, 0.38)
    coping: tuple[float, float] = (0.3, 0.06)  # high, proud


@dataclass(frozen=True)
class Boulders:
    """The boulders along the wall's foot. Defaults are Xiang'an T1's."""

    half_length: tuple[float, float] = (1.0, 2.0)
    height: tuple[float, float] = (0.6, 1.0)  # semi-axis
    sink: float = 0.4  # the centre's height, in semi-axes: mostly buried
    shrub_chance: float = 0.7  # a clump of six in the gap after a boulder


def dock_wall(
    hall: Hall,
    at: Pose,
    spec: DockWall,
    spans: list[tuple[float, float, float]],
    rng: random.Random,
) -> None:
    """The wall over each span (x0, x1, z_from), as parts wall_dock_<n>."""
    kit = Builder(hall, "wall_dock", at)
    n = 0
    courses = round(spec.top / spec.course)
    rise, proud = spec.coping
    for x0, x1, z_from in spans:
        kit.box(  # the mortar behind the blocks
            str(n),
            ((x0 + x1) / 2, spec.mortar_recess + 0.2, (z_from + spec.top) / 2),
            ((x1 - x0) / 2, 0.2, (spec.top - z_from) / 2),
            ("granite_wall", spec.mortar),
            cls="wall",
        )
        n += 1
        kit.box(
            str(n),
            ((x0 + x1) / 2, 0.25 - proud / 2, spec.top - rise / 2),
            ((x1 - x0) / 2, 0.25 + proud / 2, rise / 2),
            ("granite_wall", _rgba(v * 1.08 for v in spec.stone_rgb)),
            cls="wall",
        )
        n += 1
        for c in range(courses):
            h = (spec.top - rise) / courses
            z0 = c * h
            if z0 < z_from - 1e-6:
                continue
            x = x0 - rng.uniform(0, spec.block[1]) if c % 2 else x0
            while x < x1:
                length = rng.uniform(*spec.block)
                a, b = max(x, x0), min(x + length, x1)
                if b - a > 0.1:
                    shade = rng.uniform(0.82, 1.15)
                    warm = rng.uniform(-0.03, 0.03)
                    r, g, bl = spec.stone_rgb
                    rgb = (r * shade * (1 + warm), g * shade, bl * shade * (1 - warm))
                    out = rng.uniform(0.0, 0.04)
                    kit.box(
                        str(n),
                        ((a + b) / 2, 0.15 - out / 2, z0 + h / 2),
                        ((b - a) / 2 - spec.joint, 0.15 + out / 2, h / 2 - spec.joint),
                        ("granite_wall", _rgba(rgb)),
                        cls="wall",
                    )
                    n += 1
                x += length


def _rgba(rgb) -> str:
    return " ".join(f"{v:.3f}" for v in rgb) + " 1"


def boulders(
    hall: Hall,
    at: Pose,
    spec: Boulders,
    runs: list[tuple[float, float]],
    rng: random.Random,
    keep_clear: tuple[float, ...] = (),
) -> None:
    """Boulders from each run's start toward its end (either way along x),
    each three or four overlapping ellipsoids so its outline is lumpy, not
    an oval, leaving 2 m clear round each x in keep_clear. Parts are
    dock_boulder_<n> and dock_shrub_<n>."""
    kit = Builder(hall, "dock", at)
    base = [float(v) for v in materials.MATERIALS["boulder"].rgba.split()[:3]]
    n = s = 0
    for start, end in runs:
        side = 1 if end > start else -1
        x = start
        while side * (end - x) > 0:
            a = rng.uniform(*spec.half_length)
            cx = x + side * a
            if any(abs(cx - lx) < a + 2.0 for lx in keep_clear):
                x += side * (2 * a + 1.0)
                continue
            b = rng.uniform(0.5, 0.75) * a
            c = rng.uniform(*spec.height)
            shade = rng.uniform(0.8, 1.15)
            rgb = " ".join(f"{v * shade:.3f}" for v in base) + " 1"
            yaw = rng.uniform(-20, 20)
            y = -b * 0.8
            lobes = [((0.0, 0.0, 0.0), (a, b, c))] + [
                (
                    (rng.uniform(-0.7, 0.7) * a, rng.uniform(-0.4, 0.4) * b, 0.0),
                    (
                        a * rng.uniform(0.35, 0.65),
                        b * rng.uniform(0.5, 0.9),
                        c * rng.uniform(0.6, 1.05),
                    ),
                )
                for _ in range(rng.randint(2, 3))
            ]
            for (ox, oy, _), radii in lobes:
                kit.ellipsoid(
                    f"boulder_{n}",
                    (cx + ox, y + oy, radii[2] * spec.sink),
                    radii,
                    ("boulder", rgb),
                    yaw_deg=yaw + rng.uniform(-25, 25),
                    cls="rock",
                )
                n += 1
            x += side * (2 * a * rng.uniform(0.7, 0.95))
            if rng.random() < spec.shrub_chance:
                r = rng.uniform(0.3, 0.5)
                for _ in range(6):
                    q = r * rng.uniform(0.45, 0.8)
                    kit.ellipsoid(
                        f"shrub_{s}",
                        (
                            x + side * rng.uniform(-0.6, 0.6),
                            -rng.uniform(0.3, 0.7),  # behind, on the rocks
                            rng.uniform(0.5, 1.2),
                        ),
                        (q * 1.2, q, q * 0.85),
                        ("shrub", None),
                        cls="plant",
                    )
                    s += 1
                x += side * r
