"""A glass lift tower, as Xiang'an's by door 4 (frame 0059 of the entrance
walk): a teal steel frame glazed all round, landing doors on its front.

Local frame (assets/kit.py): origin at the front-left corner of its
footprint as one faces it; x across the front, y into it, z up.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from hall import Hall

from assets.kit import Builder, Pose

LIFT_FRAME = "0.19 0.40 0.35 1"  # teal-painted steel (0059: sRGB ~120,170,160)
LIFT_GLASS = "0.04 0.09 0.08 0.25"  # thick, green-edged laminated glass
LIFT_GREEN = "0.10 0.45 0.08 1"  # the printed green strip beside a door
LIFT_DOOR = "0.55 0.56 0.57 1"  # brushed stainless leaves, a shade darker
LIFT_YELLOW = "0.75 0.50 0.02 1"  # a traction machine's paint
SIGN_BLACK = "0.10 0.11 0.12 1"


@dataclass(frozen=True)
class Door:
    """A landing door on the lift's front: its left edge and the strip of
    jamb and printed panel beside it, in metres along local x."""

    left: float
    jamb: float  # stainless jamb with the call button, beside the door
    width: float  # the opening's two leaves
    green: float  # printed green strip
    green_first: bool  # strip, jamb, door (else jamb, door, strip)

    @property
    def span(self) -> float:
        return self.jamb + self.width + self.green


def glass_lift(
    hall: Hall,
    k: int,
    at: Pose,
    width: float,
    depth: float,
    top: float,
    doors: tuple[Door, ...],
    beams_z: tuple[tuple[float, float], ...] = ((3.4, 4.0), (6.0, 6.4)),
    door_top: float = 2.45,
    sign_z: tuple[float, float] = (2.5, 3.1),
) -> None:
    """A glass lift tower as Xiang'an's by door 4 (frame 0059): a teal steel
    frame with box beams, glazed all round; on its front, a black header sign
    ("电梯 Elevator") over each landing door, the door's stainless leaves and
    jamb, a printed green strip; between doors a black floor directory; inside,
    each car at the landing, its guide rails and the traction machine above.
    """
    w, d = width, depth
    kit = Builder(hall, f"lift_{k}", at)

    def box(name, x0, x1, y0, y1, z0, z1, material, color=None, screen=None,
            cls="elevator"):  # fmt: skip
        centre = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
        half = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
        kit.box(name, centre, half, (material, color), cls=cls, screen=screen)

    post = 0.075
    # Frame: corner posts, posts at each door's edges, box beams all round.
    xs = sorted({0.0, w, *(e for dr in doors for e in (dr.left, dr.left + dr.span))})
    n = 0
    for x in xs:
        for y in (0.0, d):
            box(f"post_{n}", x - post, x + post, y - post, y + post, 0, top,
                "steel", LIFT_FRAME)  # fmt: skip
            n += 1
    for j, (z0, z1) in enumerate((*beams_z, (top - 0.3, top))):
        for side, (x0, x1, y0, y1) in enumerate(
            ((0, w, -0.1, 0.1), (0, w, d - 0.1, d + 0.1),
             (-0.1, 0.1, 0, d), (w - 0.1, w + 0.1, 0, d))
        ):  # fmt: skip
            box(f"beam_{j}_{side}", x0, x1, y0, y1, z0, z1, "steel", LIFT_FRAME)
    box("roof", 0, w, 0, d, top, top + 0.15, "steel", LIFT_FRAME)
    # Glass all round; on the front, above the doors only where doors are.
    glass = [
        (0, w, d - 0.01, d + 0.01, 0, top),
        (-0.01, 0.01, 0, d, 0, top),
        (w - 0.01, w + 0.01, 0, d, 0, top),
        (0, w, -0.01, 0.01, door_top, top),
    ]
    edges = [0.0, *(e for dr in doors for e in (dr.left, dr.left + dr.span)), w]
    for x0, x1 in zip(edges[0::2], edges[1::2], strict=True):
        if x1 > x0:
            glass.append((x0, x1, -0.01, 0.01, 0, door_top))
    for j, g in enumerate(glass):
        box(f"glass_{j}", *g, "glass", LIFT_GLASS)
    # Landing doors, proud of the glass by 5 cm.
    y0, y1 = -0.06, -0.01
    for i, dr in enumerate(doors):
        parts = (
            ["green", "jamb", "door"] if dr.green_first else ["jamb", "door", "green"]
        )
        x = dr.left
        for part in parts:
            size = {"green": dr.green, "jamb": dr.jamb, "door": dr.width}[part]
            if part == "green":
                box(f"strip_{i}", x, x + size, y0, y1, 0, door_top, "panel", LIFT_GREEN)
            elif part == "jamb":
                box(f"jamb_{i}", x, x + size, y0, y1, 0, door_top, "steel")
                box(f"button_{i}", x + size / 2 - 0.06, x + size / 2 + 0.06,
                    y0 - 0.02, y0, 1.05, 1.25, "screen")  # fmt: skip
            else:
                for leaf in range(2):
                    lx = x + leaf * size / 2
                    box(f"door_{i}_{leaf}", lx + 0.005, lx + size / 2 - 0.005,
                        y0, y1, 0, door_top - 0.1, "steel", LIFT_DOOR)  # fmt: skip
                box(f"lintel_{i}", x, x + size, y0, y1, door_top - 0.1, door_top,
                    "steel")  # fmt: skip
                # The car waiting behind the door.
                box(f"car_{i}", x - 0.2, x + size + 0.2, 0.3, d * 0.6, 0, 2.6,
                    "machine")  # fmt: skip
                for r, rx in enumerate((x - 0.3, x + size + 0.3)):
                    box(f"rail_{i}_{r}", rx - 0.04, rx + 0.04, d * 0.35 - 0.04,
                        d * 0.35 + 0.04, 0, top, "steel")  # fmt: skip
                box(f"machine_{i}", x, x + size, d * 0.4, d * 0.8, 4.4, 5.0,
                    "machine")  # fmt: skip
                box(f"motor_{i}", x + size * 0.55, x + size, d * 0.45, d * 0.75,
                    5.0, 5.5, "steel", LIFT_YELLOW)  # fmt: skip
            x += size
        box(f"sign_{i}", dr.left, dr.left + dr.span, -0.12, -0.02, *sign_z,
            "display", SIGN_BLACK, cls="sign",
            screen={"content": "lift", "width_m": dr.span,
                    "height_m": sign_z[1] - sign_z[0]})  # fmt: skip
    for i, (a, b) in enumerate(itertools.pairwise(doors)):
        mid = (a.left + a.span + b.left) / 2
        box(f"board_{i}", mid - 0.22, mid + 0.22, -0.06, -0.01, 0.8, 2.55,
            "sign", SIGN_BLACK)  # fmt: skip


def glass_shaft(hall: Hall, k: int, at: Pose, half: float, top: float) -> None:
    """A plain glass lift shaft, half wide each way of at, from the floor to
    top: steel corner posts, four glass walls, a roof and the car at the
    bottom. Parts are lift_<k>_post_<j>, _glass_<j>, _roof, _car."""
    kit = Builder(hall, f"lift_{k}", at)
    glass = ("glass", "0.03 0.04 0.04 0.12")  # low-iron, as the balustrades
    for j, (dx, dy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        kit.box(f"post_{j}", (dx * half, dy * half, top / 2), (0.06, 0.06, top / 2),
                ("steel", None), cls="elevator")  # fmt: skip
    walls = ((0, -1, half, 0.01), (0, 1, half, 0.01), (-1, 0, 0.01, half),
             (1, 0, 0.01, half))  # fmt: skip
    for j, (dx, dy, hx, hy) in enumerate(walls):
        kit.box(f"glass_{j}", (dx * half, dy * half, top / 2), (hx, hy, top / 2),
                glass, cls="elevator")  # fmt: skip
    kit.box("roof", (0, 0, top + 0.1), (half, half, 0.1), ("steel", None),
            cls="elevator")  # fmt: skip
    kit.box("car", (0, 0, 1.25), (half - 0.25, half - 0.25, 1.25), ("machine", None),
            cls="elevator")  # fmt: skip
