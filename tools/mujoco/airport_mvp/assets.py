"""Modular assets: a building element built once, in its own coordinates, and
placed by the layout with a position and a heading.

An asset is a function that adds its parts to a Hall. It is authored in a
local frame: x across its front, from its left as one faces it; y into it,
from its front; z up from the floor. place() turns local points into the
hall's; every part keeps the asset's heading, so a screen on a part's -y
face looks out of the asset's front.

The parts are the layout's boxes and cylinders, so every reader of
layout.json (MuJoCo, Filament, Blender, the class pass, the labels' rays)
sees the asset without new code; the details live in the parts' materials
and screen pictures (screen_content), not in more geometry.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from generate_terminal import Hall

LIFT_FRAME = "0.19 0.40 0.35 1"  # teal-painted steel (0059: sRGB ~120,170,160)
LIFT_GLASS = "0.04 0.09 0.08 0.25"  # thick, green-edged laminated glass
LIFT_GREEN = "0.10 0.45 0.08 1"  # the printed green strip beside a door
LIFT_DOOR = "0.55 0.56 0.57 1"  # brushed stainless leaves, a shade darker
LIFT_YELLOW = "0.75 0.50 0.02 1"  # a traction machine's paint
SIGN_BLACK = "0.10 0.11 0.12 1"


@dataclass(frozen=True)
class Placement:
    """Where an asset stands: its footprint's centre and heading.

    heading_deg turns the asset's local x toward the hall's: 0 faces the
    asset's front toward the hall's -y, -90 toward -x.
    """

    centre: tuple[float, float]
    heading_deg: float
    width: float  # along local x
    depth: float  # along local y

    def place(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """The hall point of local (x, y, z)."""
        u, v = x - self.width / 2, y - self.depth / 2
        c = math.cos(math.radians(self.heading_deg))
        s = math.sin(math.radians(self.heading_deg))
        return (self.centre[0] + c * u - s * v, self.centre[1] + s * u + c * v, z)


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
    at: Placement,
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
    w, d = at.width, at.depth

    def box(name, x0, x1, y0, y1, z0, z1, material, color=None, screen=None):
        centre = at.place((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
        half = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
        hall.box(
            f"lift_{k}_{name}",
            centre,
            half,
            material,
            color,
            yaw_deg=at.heading_deg,
            screen=screen,
        )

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
            "display", SIGN_BLACK,
            screen={"content": "lift", "width_m": dr.span,
                    "height_m": sign_z[1] - sign_z[0]})  # fmt: skip
    for i, (a, b) in enumerate(itertools.pairwise(doors)):
        mid = (a.left + a.span + b.left) / 2
        box(f"board_{i}", mid - 0.22, mid + 0.22, -0.06, -0.01, 0.8, 2.55,
            "sign", SIGN_BLACK)  # fmt: skip
