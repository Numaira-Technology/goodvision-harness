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

LIFT_FRAME = "0.32 0.54 0.48 1"  # teal-painted steel (0059: sRGB ~120,170,160)
LIFT_GLASS = "0.04 0.09 0.08 0.25"  # thick, green-edged laminated glass
LIFT_GREEN = "0.10 0.45 0.08 1"  # the printed green strip beside a door
LIFT_DOOR = "0.36 0.42 0.41 1"  # brushed stainless leaves, a shade darker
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
    # Box rails bridge the frame, tying the overhead equipment to the posts.
    # The top is inferred from the walk at 02:14.7. The internal layout is an
    # approximation of the visible silhouettes, not a construction drawing.
    dark = "0.059 0.08 0.083 1"
    trim = "0.29 0.34 0.33 1"
    # The view across door 4 shows the pane edges and the small returns
    # of the fascia. Estimate the folds and gaskets within the glass line.
    for j, (z0, z1) in enumerate((*beams_z, (top - 0.3, top))):
        for side, (x0, x1, y0, y1) in enumerate(
            (
                (0, w, -0.104, -0.099),
                (0, w, d + 0.099, d + 0.104),
                (-0.104, -0.099, 0, d),
                (w + 0.099, w + 0.104, 0, d),
            )
        ):
            box(
                f"reveal_{j}_{side}",
                x0,
                x1,
                y0,
                y1,
                z0 + 0.012,
                z0 + 0.034,
                "panel",
                dark,
            )
            box(
                f"arris_{j}_{side}",
                x0,
                x1,
                y0,
                y1,
                z1 - 0.019,
                z1 - 0.008,
                "steel",
                trim,
            )
        for axis, y in enumerate((-0.102, d + 0.102)):
            for k, x in enumerate(xs[1:-1]):
                box(
                    f"joint_{j}_{axis}_{k}",
                    x - 0.006,
                    x + 0.006,
                    y - 0.002,
                    y + 0.002,
                    z0 + 0.034,
                    z1 - 0.019,
                    "panel",
                    dark,
                )
    for j, x in enumerate((-0.102, w + 0.102)):
        for k, y in enumerate((0.04, d - 0.04)):
            box(
                f"edge_seal_{j}_{k}",
                x - 0.002,
                x + 0.002,
                y - 0.012,
                y + 0.012,
                0,
                top,
                "rubber",
                dark,
            )
        for i, z in enumerate((1.48, 3.21, 5.1)):
            for k, y in enumerate((0.041, d - 0.041)):
                kit.strut(
                    f"corner_button_{j}_{i}_{k}",
                    (x - 0.042, y, z),
                    (x + 0.042, y, z),
                    0.039,
                    ("steel", trim),
                    cls="elevator",
                )
    for j, x in enumerate(xs):
        box(
            f"header_{j}",
            x - post,
            x + post,
            0,
            d,
            top - 0.29,
            top,
            "steel",
            LIFT_FRAME,
        )
        for z_id, z in enumerate((1.48, 3.21, 5.1)):
            for face, y in enumerate((-0.113, d + 0.119)):
                kit.strut(
                    f"fixing_{j}_{z_id}_{face}",
                    (x, y - 0.036, z),
                    (x, y + 0.036, z),
                    0.044,
                    ("steel", trim),
                    cls="elevator",
                )
    for j, x in enumerate((0, w)):
        box(
            f"post_side_{j}",
            x - post,
            x + post,
            d * 0.5 - post,
            d * 0.5 + post,
            0,
            top,
            "steel",
            LIFT_FRAME,
        )
        box(
            f"gasket_{j}",
            x - 0.117,
            x + 0.117,
            d * 0.5 - 0.009,
            d * 0.5 + 0.009,
            0,
            top,
            "panel",
            dark,
        )
        for z_id, z in enumerate((1.48, 3.21, 5.1)):
            kit.strut(
                f"bolt_{j}_{z_id}",
                (x - 0.149, d * 0.5, z),
                (x + 0.149, d * 0.5, z),
                0.046,
                ("steel", trim),
                cls="elevator",
            )
        box(f"base_{j}", x - 0.12, x + 0.12, 0, d, 0, 0.115, "steel", trim)
    for j, y in enumerate((0, d)):
        box(f"sill_{j}", 0, w, y - 0.116, y + 0.116, 0, 0.092, "steel", trim)
    box("roof", 0, w, 0, d, top, top + 0.06, "glass", LIFT_GLASS)
    # Point-fixed outer skin just clear of the steel frame.
    glass = [
        (0, w, d + 0.105, d + 0.125, 0, top),
        (-0.125, -0.105, 0, d, 0, top),
        (w + 0.105, w + 0.125, 0, d, 0, top),
        (0, w, -0.125, -0.105, door_top, top),
    ]
    edges = [0.0, *(e for dr in doors for e in (dr.left, dr.left + dr.span)), w]
    for j, (x0, x1) in enumerate(zip(edges[0::2], edges[1::2], strict=True)):
        if x1 <= x0:
            continue
        glass.append((x0, x1, -0.125, -0.105, 0, door_top))
        if x1 - x0 > 0.9:
            # Low stainless guard in front of each fixed light.
            for z in (0.25, 1.01) if j == 0 else (0.25,):
                kit.strut(
                    f"bar_{j}_{int(z * 100)}",
                    (x0, -0.24, z),
                    (x1, -0.24, z),
                    0.028,
                    ("steel", None),
                    cls="elevator",
                )
                for side, x in enumerate((x0 + 0.07, x1 - 0.07)):
                    kit.strut(
                        f"bar_end_{j}_{int(z * 100)}_{side}",
                        (x, -0.24, z),
                        (x, -0.09, z),
                        0.021,
                        ("steel", None),
                        cls="elevator",
                    )
    for j, g in enumerate(glass):
        box(f"glass_{j}", *g, "glass", LIFT_GLASS)
    y0, y1 = -0.176, -0.092
    for i, dr in enumerate(doors):
        parts = (
            ["green", "jamb", "door"] if dr.green_first else ["jamb", "door", "green"]
        )
        x = dr.left
        for part in parts:
            size = {"green": dr.green, "jamb": dr.jamb, "door": dr.width}[part]
            if part == "green":
                box(
                    f"strip_{i}",
                    x,
                    x + size,
                    y0,
                    y1,
                    0,
                    door_top,
                    "display",
                    LIFT_GREEN,
                    screen=dict(content="lift_level", width_m=size, height_m=door_top),
                )
            elif part == "jamb":
                box(f"jamb_{i}", x, x + size, y0, y1, 0, door_top, "shutter")
                bx = x + size * (0.23 if not dr.green_first else 0.77)
                box(
                    f"bezel_{i}",
                    bx - 0.079,
                    bx + 0.079,
                    y0 - 0.028,
                    y0,
                    1.015,
                    1.36,
                    "steel",
                )
                box(
                    f"button_{i}",
                    bx - 0.059,
                    bx + 0.059,
                    y0 - 0.031,
                    y0 - 0.028,
                    1.036,
                    1.34,
                    "panel",
                    dark,
                )
                for j, z in enumerate((1.115, 1.251)):
                    for rim, (r, c) in enumerate(((0.035, None), (0.027, trim))):
                        kit.strut(
                            f"key_{i}_{j}_{rim}",
                            (bx, y0 - 0.032, z),
                            (bx, y0 - 0.039 - 0.003 * rim, z),
                            r,
                            ("steel", c),
                            cls="elevator",
                        )
            else:
                # Half-glazed doors. Keep sight lines through the upper panes,
                # with a continuous steel perimeter and a recessed threshold.
                for leaf in range(2):
                    a = x + leaf * size / 2 + 0.005
                    b = a + size / 2 - 0.01
                    box(
                        f"door_{i}_{leaf}",
                        a,
                        b,
                        y0 + 0.024,
                        y1,
                        0.015,
                        1.07,
                        "shutter",
                        LIFT_DOOR,
                    )
                    for side, edge in enumerate((a, b - 0.043)):
                        box(
                            f"stile_{i}_{leaf}_{side}",
                            edge,
                            edge + 0.043,
                            y0 + 0.013,
                            y1,
                            0.015,
                            door_top - 0.095,
                            "steel",
                            trim,
                        )
                    box(
                        f"window_{i}_{leaf}",
                        a + 0.043,
                        b - 0.043,
                        y0 + 0.044,
                        y0 + 0.062,
                        1.07,
                        door_top - 0.095,
                        "glass",
                        LIFT_GLASS,
                    )
                    box(
                        f"divider_{i}_{leaf}",
                        a,
                        b,
                        y0 + 0.018,
                        y1,
                        1.04,
                        1.085,
                        "steel",
                        trim,
                    )
                box(f"tread_{i}", x, x + size, -0.246, 0.16, 0, 0.016, "steel", trim)
                box(
                    f"lintel_{i}",
                    x,
                    x + size,
                    y0,
                    y1,
                    door_top - 0.1,
                    door_top,
                    "steel",
                )
                cx = x + size / 2
                a, b = x - 0.21, x + size + 0.21
                for j, z in enumerate((0, 2.52)):
                    box(
                        f"car_plate_{i}_{j}",
                        a,
                        b,
                        0.12,
                        d * 0.68,
                        z,
                        z + 0.113,
                        "steel",
                        trim,
                    )
                box(f"car_{i}", a, b, d * 0.66, d * 0.68, 0.113, 2.52, "shutter", trim)
                for r, rx in enumerate((a, b)):
                    box(
                        f"car_side_{i}_{r}",
                        rx - 0.03,
                        rx + 0.03,
                        0.13,
                        d * 0.66,
                        0.12,
                        2.52,
                        "glass",
                        LIFT_GLASS,
                    )
                    for j, y in enumerate((0.14, d * 0.65)):
                        box(
                            f"car_edge_{i}_{r}_{j}",
                            rx - 0.05,
                            rx + 0.05,
                            y,
                            y + 0.08,
                            0.11,
                            2.52,
                            "steel",
                        )
                    box(
                        f"rail_{i}_{r}",
                        rx - 0.055,
                        rx + 0.055,
                        d * 0.36 - 0.055,
                        d * 0.36 + 0.055,
                        0,
                        top,
                        "steel",
                        trim,
                    )
                    box(
                        f"girder_{i}_{r}",
                        rx - 0.082,
                        rx + 0.082,
                        0,
                        d,
                        3.61,
                        3.94,
                        "steel",
                        LIFT_FRAME,
                    )
                    for j, z in enumerate((2.7, 4.36)):
                        box(
                            f"brace_{i}_{r}_{j}",
                            rx - 0.06,
                            rx + 0.06,
                            0.07,
                            d - 0.07,
                            z,
                            z + 0.1,
                            "steel",
                            LIFT_FRAME,
                        )
                kit.strut(
                    f"handrail_{i}",
                    (a, d * 0.63, 1.13),
                    (b, d * 0.63, 1.13),
                    0.021,
                    ("steel", None),
                    cls="elevator",
                )
                for j, dx in enumerate((-0.19, -0.14, -0.09, 0.09, 0.14, 0.19)):
                    kit.cylinder(
                        f"cable_{i}_{j}",
                        cx + dx,
                        d * 0.32,
                        0.012,
                        top - 2.63,
                        ("steel", dark),
                        cls="elevator",
                        z0=2.63,
                    )
                box(
                    f"support_{i}",
                    a - 0.06,
                    b + 0.06,
                    d * 0.4,
                    d * 0.83,
                    3.925,
                    4.035,
                    "steel",
                    trim,
                )
                box(
                    f"machine_{i}",
                    a + 0.05,
                    cx,
                    d * 0.44,
                    d * 0.78,
                    4.035,
                    4.64,
                    "machine",
                )
                for j in range(6):
                    box(
                        f"vent_{i}_{j}",
                        a + 0.13,
                        cx - 0.07,
                        d * 0.44 - 0.018,
                        d * 0.44,
                        4.15 + 0.06 * j,
                        4.18 + 0.06 * j,
                        "panel",
                        dark,
                    )
                box(
                    f"foot_{i}",
                    cx + 0.06,
                    b - 0.08,
                    d * 0.48,
                    d * 0.74,
                    4.035,
                    4.157,
                    "steel",
                    dark,
                )
                kit.strut(
                    f"motor_{i}",
                    (cx + 0.06, d * 0.61, 4.34),
                    (b - 0.08, d * 0.61, 4.34),
                    0.238,
                    ("steel", LIFT_YELLOW),
                    cls="elevator",
                )
                for j, xx in enumerate((cx + 0.08, b - 0.1)):
                    kit.strut(
                        f"band_{i}_{j}",
                        (xx - 0.02, d * 0.61, 4.34),
                        (xx + 0.02, d * 0.61, 4.34),
                        0.245,
                        ("steel", trim),
                        cls="elevator",
                    )
            x += size
        box(
            f"sign_frame_{i}",
            dr.left - 0.036,
            dr.left + dr.span + 0.036,
            -0.235,
            -0.076,
            sign_z[0] - 0.028,
            sign_z[1] + 0.028,
            "steel",
            trim,
        )
        box(
            f"sign_{i}",
            dr.left,
            dr.left + dr.span,
            -0.247,
            -0.236,
            *sign_z,
            "display",
            SIGN_BLACK,
            cls="sign",
            screen={
                "content": "lift",
                "width_m": dr.span,
                "height_m": sign_z[1] - sign_z[0],
            },
        )
    for i, (a, b) in enumerate(itertools.pairwise(doors)):
        mid = (a.left + a.span + b.left) / 2
        box(
            f"board_{i}",
            mid - 0.22,
            mid + 0.22,
            -0.175,
            -0.126,
            0.8,
            2.55,
            "display",
            SIGN_BLACK,
            screen=dict(content="lift_directory", width_m=0.44, height_m=1.75),
        )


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
