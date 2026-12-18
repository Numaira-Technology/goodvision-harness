"""A granite dock wall and the boulders at its foot, as Xiang'an's either
side of security (photo 31): courses of split-face blocks in mortar under a
coping, planted slots in the larger stones and trailing foliage at the rim.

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
    stone_rgb: tuple[float, float, float] = (0.55, 0.505, 0.43)
    coping: tuple[float, float] = (0.3, 0.06)  # high, proud


@dataclass(frozen=True)
class Boulders:
    """The boulders along the wall's foot. Defaults are Xiang'an T1's."""

    half_length: tuple[float, float] = (1.0, 2.0)
    height: tuple[float, float] = (1.15, 2.65)  # exposed height
    shrub_chance: float = 0.58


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
                    shade = rng.uniform(0.885, 1.105)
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
    """S03, S04 and the pan at 02:54 show irregular, upright slabs with
    inclined tops. Some gaps go down to the floor. Leave room for lifts.
    Footprints are the same for rendering and collision geometry.
    """
    kit = Builder(hall, "dock", at)
    base = [float(v) for v in materials.MATERIALS["boulder"].rgba.split()[:3]]
    n = 0
    for start, end in runs:
        side = 1 if end > start else -1
        x = start
        while side * (end - x) > 1.6:
            a = min(rng.uniform(*spec.half_length), abs(end - x) / 2)
            cx = x + side * a
            x += side * (2 * a + rng.uniform(0.0, 0.27))
            if any(abs(cx - lx) < a + 2.2 for lx in keep_clear):
                continue
            if rng.random() < 0.19:
                x += side * rng.uniform(0.8, 2.7)
            b = rng.uniform(0.38, 0.71)
            h = rng.uniform(*spec.height)
            shade = rng.uniform(1.16, 1.48)
            lean = rng.uniform(-7, 7)
            kit.box(
                f"boulder_{n}",
                (cx, -b + 0.025, h / 2 - 0.14),
                (a, b, h / 2 + 0.14),
                ("boulder", _rgba(v * shade for v in base)),
                cls="rock",
                euler_deg=(rng.uniform(-6, -1), lean, rng.uniform(-3, 3)),
            )
            if rng.random() < spec.shrub_chance:
                # Leaves emerge from the fissure between the stone and wall.
                for j in range(6):
                    dx = a * (j - 2.5) * 0.22
                    q = rng.uniform(0.105, 0.21)
                    kit.ellipsoid(
                        f"shrub_{n}_{j}",
                        (cx + dx, -0.24, h - 0.06 - dx * lean * 0.01745),
                        (0.33, q, q),
                        ("shrub", ".058 .135 .046 1" if j % 2 else ".037 .092 .023 1"),
                        cls="plant",
                        yaw_deg=rng.uniform(-26, 26),
                    )
            n += 1


def ledge_plants(hall: Hall, at: Pose, runs, rng: random.Random) -> None:
    """Intermittent planters behind the glazed rail, with vines over the cap.
    The runs and height are supplied by the mezzanine layout.
    """
    kit = Builder(hall, "ledge", at)
    greens = (".039 .094 .021 1", ".016 .052 .023 1", ".078 .16 .054 1")
    i = 0
    for start, end in runs:
        x = start + 1.1
        while x + 2.9 < end:
            length = min(rng.uniform(2.7, 6.8), end - x)
            kit.box(
                f"bed_{i}",
                (x + length / 2, 0.63, 0.27),
                (length / 2, 0.32, 0.27),
                ("plaster", ".41 .38 .31 1"),
                cls="planter",
            )
            for j in range(int(length * 2.4)):
                dx = x + 0.22 + j / 2.4
                w = rng.uniform(0.27, 0.48)
                height = rng.uniform(0.49, 1.35)
                kit.ellipsoid(
                    f"crown_{i}_{j}",
                    (dx, 0.57, 0.48 + height * 0.41),
                    (w, 0.39, height / 2),
                    ("shrub", rng.choice(greens)),
                    cls="plant",
                )
                if rng.random() < 0.32:
                    drop = rng.uniform(0.28, 1.08)
                    kit.ellipsoid(
                        f"spray_{i}_{j}",
                        (dx, 0.06, 0.57),
                        (0.35, 0.45, 0.24),
                        ("shrub", greens[0]),
                        cls="plant",
                    )
                    for k in range(3):
                        h = drop * rng.uniform(0.55, 1.0)
                        kit.ellipsoid(
                            f"vine_{i}_{j}_{k}",
                            (dx + 0.135 * (k - 1), -0.19, 0.52 - h / 2),
                            (0.112, 0.15, h / 2 + 0.05),
                            ("shrub", rng.choice(greens)),
                            cls="plant",
                        )
            x += length + rng.uniform(1.0, 3.85)
            i += 1
