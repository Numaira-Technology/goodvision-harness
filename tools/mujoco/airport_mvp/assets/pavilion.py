"""A timber pavilion, as those on Xiang'an's mezzanine (photo 31): posts and
beams under a tiled gable roof whose ridge sweeps up at both ends into
swallowtails, timber boards on rafters under the tiles.

Local frame (assets/kit.py): origin at the middle of its floor; x along the
ridge, y across it, z up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from hall import Hall, frange

from assets.kit import Builder, Pose


@dataclass(frozen=True)
class Pavilion:
    """A pavilion's dimensions and timber. Defaults are Xiang'an T1's."""

    length: float = 12.0  # along the ridge
    depth: float = 5.0
    eave: float = 3.4
    pitch_deg: float = 27.0
    overhang: float = 1.0
    rafter_pitch: float = 0.6  # assumed
    timber: str = "0.42 0.28 0.17 1"  # posts, beams, rafters (photo 31)
    boards: str = "0.55 0.40 0.26 1"  # the boards between, paler

    shop_back: bool = False
    tail_run: float = 1.4
    tail_rise: float = 0.9


def pavilion(hall: Hall, k: int, at: Pose, spec: Pavilion) -> None:
    kit = Builder(hall, f"pavilion_{k}", at)
    length, depth, eave = spec.length, spec.depth, spec.eave
    timber = ("oak", spec.timber)
    n = 0
    for x in frange(-length / 2, length / 2 + 1e-6, length / 4):
        for y in (-depth / 2, depth / 2):
            kit.box(f"post_{n}", (x, y, eave / 2), (0.13, 0.13, eave / 2), timber,
                    cls="pillar")  # fmt: skip
            n += 1
    for j, y in enumerate((-depth / 2, depth / 2)):
        kit.box(f"beam_{j}", (0, y, eave - 0.2), (length / 2 + 0.3, 0.15, 0.2),
                timber, cls="pillar")  # fmt: skip
    if spec.shop_back:
        kit.box(
            "back",
            (0, depth / 2, eave / 2),
            (length / 2, 0.08, eave / 2),
            ("plaster", None),
            cls="shopfront",
        )
    pitch = math.radians(spec.pitch_deg)
    run = depth / 2 + spec.overhang
    rise = run * math.tan(pitch)
    slope = run / math.cos(pitch) / 2
    below = 0.1 / math.cos(pitch)  # the boards under the tiles
    wide = length / 2 + spec.overhang
    for j, side in enumerate((-1, 1)):
        tilt = (round(-side * spec.pitch_deg, 3), 0.0, 0.0)
        mid = (side * run / 2, eave + rise / 2)
        kit.box(f"roof_{j}", (0, *mid), (wide, slope, 0.08), ("roof_tile", None),
                euler_deg=tilt, cls="roof")  # fmt: skip
        kit.box(f"soffit_{j}", (0, mid[0], mid[1] - below), (wide, slope, 0.015),
                ("oak", spec.boards), euler_deg=tilt, cls="roof")  # fmt: skip
        xs = frange(-wide + 0.1, wide - 0.04, spec.rafter_pitch)
        for i, x in enumerate(xs):
            kit.box(f"rafter_{j * 1000 + i}", (x, mid[0], mid[1] - below - 0.06),
                    (0.04, slope, 0.05), timber, euler_deg=tilt,
                    cls="roof")  # fmt: skip
    ridge = eave + rise + 0.1
    span = wide - 0.2
    kit.box("ridge", (0, 0, ridge), (span, 0.15, 0.18),
            ("roof_tile", None), cls="roof")  # fmt: skip
    for j, side in enumerate((-1, 1)):
        end = side * span
        kit.strut(f"swallowtail_{j}", (end, 0, ridge),
                  (end + side * spec.tail_run, 0, ridge + spec.tail_rise),
                  min(0.12, spec.tail_run / 5), ("roof_tile", None),
                  cls="roof")  # fmt: skip


def swept_parapet(
    hall: Hall, key: str, at: Pose, width: float, height: float, lift: float
) -> None:
    """Low white shop returns in H03. The coping rises at the ends."""
    kit = Builder(hall, key, at)
    finish = ("plaster", None)
    kit.box(
        "wall",
        (0, 0, height / 2),
        (width / 2, 0.16, height / 2),
        finish,
        cls="shopfront",
    )
    # Divide each rising shoulder into short chords, with solid infill below.
    shoulder = width * 0.24
    flat = width / 2 - shoulder
    kit.box("crown", (0, 0, height), (flat, 0.21, 0.08), finish, cls="roof")
    for side, sign in enumerate((-1, 1)):
        for i in range(6):
            a, b = i / 6, (i + 1) / 6
            z0, z1 = lift * a**2, lift * b**2
            run = shoulder / 6
            x = sign * (flat + run * (i + 0.5))
            tag = f"{side}_{i}"
            kit.box(
                f"fill_{tag}",
                (x, 0, height + z1 / 2),
                (run / 2, 0.16, z1 / 2),
                finish,
                cls="shopfront",
            )
            tilt = -sign * math.degrees(math.atan2(z1 - z0, run))
            kit.box(
                f"cap_{tag}",
                (x, 0, height + (z0 + z1) / 2),
                (math.hypot(run, z1 - z0) / 2, 0.21, 0.08),
                finish,
                cls="roof",
                euler_deg=(0, tilt, 0),
            )
