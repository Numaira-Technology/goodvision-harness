"""The dragon boat, as Xiang'an's 同舟竞渡 (photos 60, 172, 277): an upturned
hull of wood-grain aluminium battens over the hall.

Along the middle, open glazing on a white grid, with a white spine and V
ribs under it. On each flank battens run across the boat from the glazing's
edge down to the gunwale, which bows out to mid-length and dives toward
the tips, and dips over each tree column.

Local frame (assets/kit.py): origin on the boat's axis at its mid-length,
on the floor; x along the boat, y across it, z up. Flank -1 (y < 0) is
named "l" (landside), +1 "a" (airside).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from hall import Hall, frange

from assets.kit import Builder, Pose

WHITE = "0.93 0.93 0.92 1"
FLANK = {-1: "l", 1: "a"}


@dataclass(frozen=True)
class DragonBoat:
    """The boat's dimensions. Defaults are Xiang'an T1's."""

    half_length: float = 125.0  # measured: about 250 m tip to tip
    half_width: float = 16.5  # measured: about 33 m at mid-length
    battens_per_side: int = 301  # stated: 602 battens; 0.83 m apart
    batten_inner: float = 0.3  # the glazing's edge, a share of the half width
    batten_half: tuple[float, float] = (0.10, 0.08)  # across, deep
    # The gunwale, the battens' lowest point across the boat, is lowest over
    # the tree columns (one every dip_pitch, at dip_x) and highest midway.
    gunwale_z_at_tree: float = 5.5
    gunwale_z_between: float = 10.0
    dip_pitch: float = 36.0
    dip_x: float = 18.0
    spine_half: float = 0.6  # the white spine under the keel skylight
    spine_drop: float = 0.6
    rib_reach: float = 4.0  # a V rib runs this far along to a flank's edge
    mullion_pitch: float = 1.5  # the glazing's white grid

    def lens(self, x: float) -> float:
        """1 at mid-length, 0 at the tips: an ellipse in plan."""
        return math.sqrt(max(0.0, 1 - (x / self.half_length) ** 2))

    def half(self, x: float) -> float:
        """The boat's half width at x."""
        return self.half_width * self.lens(x)

    def gunwale_z(self, x: float) -> float:
        phase = 2 * math.pi * (x - self.dip_x) / self.dip_pitch
        dip = (1 + math.cos(phase)) / 2  # 1 over a tree column, 0 between
        return (
            self.gunwale_z_between
            - (self.gunwale_z_between - self.gunwale_z_at_tree) * dip
        )

    def hull_z(self, d: float, x: float, top: float) -> float:
        """Height of the battens' underside at d from the axis, x along it,
        under a roof at top: straight from the glazing's edge down to the
        gunwale."""
        half = self.half(x)
        ridge = top - self.spine_drop
        inner = self.batten_inner * half
        f = min(1.0, max(0.0, (d - inner) / max(half - inner, 1e-6)))
        return ridge - f * (ridge - self.gunwale_z(x))


def dragon_boat(
    hall: Hall,
    at: Pose,
    spec: DragonBoat,
    top: float,
    reach: float,
    rib_xs: list[float],
) -> None:
    """The boat under a roof at top, cut at reach either side of its middle
    (the hall's end walls), with V ribs at rib_xs (local x)."""
    kit = Builder(hall, "boat", at)
    white = ("plaster", WHITE)
    H = top
    kit.box(
        "spine",
        (0, 0, H - spec.spine_drop / 2),
        (reach, spec.spine_half, spec.spine_drop / 2),
        white,
        cls="beam",
    )
    pitch = 2 * spec.half_length / spec.battens_per_side
    for n in range(spec.battens_per_side):
        x = -spec.half_length + (n + 0.5) * pitch
        if abs(x) > reach - 0.3:
            continue
        db = spec.half(x)
        da = spec.batten_inner * db
        za, zb = spec.hull_z(da, x, H), spec.hull_z(db, x, H)
        for side in (-1, 1):
            tilt = math.degrees(math.atan2(side * (zb - za), db - da))
            across, deep = spec.batten_half
            kit.box(
                f"batten_{FLANK[side]}_{n}_0",
                (x, side * (da + db) / 2, (za + zb) / 2),
                (across, math.hypot(db - da, za - zb) / 2, deep),
                ("wood_slat", None),
                euler_deg=(round(tilt, 3), 0.0, 0.0),
                cls="ceiling_slat",
            )
    # Two continuous supports follow the ends of the slats. Use their
    # actual end points so the rails meet the same changing roof profile.
    for side in (-1, 1):
        previous = None
        for n in range(spec.battens_per_side):
            x = -spec.half_length + (n + 0.5) * pitch
            if abs(x) > reach - 0.3:
                continue
            width = spec.half(x)
            ends = []
            for k, distance in enumerate((width, spec.batten_inner * width)):
                z = spec.hull_z(distance, x, H)
                point = (x, side * distance, z + 0.056)
                ends.append(point)
                if previous:
                    kit.strut(
                        f"rail_{FLANK[side]}_{k}_{n}",
                        previous[k],
                        point,
                        0.082,
                        ("plaster", "0.69 .63 .56 1"),
                        cls="beam",
                    )
            previous = ends
    # V ribs: from the spine along and out to each flank's edge.
    for k, x in enumerate(rib_xs):
        x_end = x + spec.rib_reach
        edge = spec.batten_inner * spec.half(x_end)  # the glazing's edge
        for side in (-1, 1):
            kit.strut(
                f"frame_{FLANK[side]}_{k}",
                (x, 0, H - spec.spine_drop),
                (x_end, side * edge, H - spec.spine_drop),
                0.12,
                white,
                cls="beam",
            )
    # The glazing's grid, white against the sky.
    n = 0
    W = spec.half_width
    for d in frange(-W, W + 1e-6, spec.mullion_pitch):
        # where the lens is d wide: the mullion's half length
        length = spec.half_length * math.sqrt(max(0.0, 1 - (d / W) ** 2))
        length = min(length - 2, reach)
        if length <= 0:
            continue
        kit.box(
            f"mullion_{n}",
            (0, d, H - 0.12),
            (length, 0.03, 0.06),
            white,
            cls="beam",
        )
        n += 1
