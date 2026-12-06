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
        xs = frange(-length / 2 - 0.9, length / 2 + 1.0, spec.rafter_pitch)
        for i, x in enumerate(xs):
            kit.box(f"rafter_{j * 1000 + i}", (x, mid[0], mid[1] - below - 0.06),
                    (0.04, slope, 0.05), timber, euler_deg=tilt,
                    cls="roof")  # fmt: skip
    ridge = eave + rise + 0.1
    kit.box("ridge", (0, 0, ridge), (length / 2 + 0.8, 0.15, 0.18),
            ("roof_tile", None), cls="roof")  # fmt: skip
    for j, side in enumerate((-1, 1)):
        end = side * (length / 2 + 0.8)
        kit.strut(f"swallowtail_{j}", (end, 0, ridge),
                  (end + side * 1.4, 0, ridge + 0.9), 0.12, ("roof_tile", None),
                  cls="roof")  # fmt: skip
