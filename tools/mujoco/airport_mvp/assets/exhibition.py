"""Public display gallery and the free-standing FIDS at the F approach.

Shape and finishes from BV16Y8C6eEWG at 02:17. The rounded return, fascia
steps and curtain are estimates within the registered plan. Local +X runs
along the glazed facade. The visitor entrance faces +X.
"""

from __future__ import annotations

import math
import random

from hall import Hall

from assets.kit import Builder, Pose

PLASTER = ("plaster", "0.83 0.81 0.76 1")
GLAZING = ("glass", "0.045 0.052 0.052 0.19")
SATIN = ("steel", "0.53 0.50 0.43 1")
REVEAL = ("panel", "0.08 0.073 0.064 1")
GALLERY_INSET_M = 0.70


def exhibition_gallery(
    hall: Hall,
    at: Pose,
    width: float,
    depth: float,
    height: float,
    planting: tuple[float, float],
) -> None:
    kit = Builder(hall, "entrance", at)
    radius = min(2.13, depth * 0.43)
    straight = width - radius
    kit.box(
        "shop_wall_0",
        (width / 2, depth, height / 2),
        (width / 2, 0.10, height / 2),
        PLASTER,
        cls="wall",
    )
    kit.box(
        "shop_wall_1",
        (0, depth / 2, height / 2),
        (0.10, depth / 2, height / 2),
        PLASTER,
        cls="wall",
    )
    kit.box(
        "shop_roof",
        (width / 2, (depth + radius) / 2, height - 0.15),
        (width / 2, (depth - radius) / 2, 0.15),
        PLASTER,
        cls="ceiling",
    )
    kit.box(
        "shop_backdrop",
        (straight - 0.1, (depth + radius) / 2, 1.56),
        (0.065, (depth - radius) / 2, 1.56),
        ("oak", None),
        cls="wall",
    )

    # A continuous curved storefront. Generate the sill, inner diffuser,
    # glass, fascia, reveals and stepped crown from one centreline.
    def strip(index, start, end, glazed):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx))

        def course(name, z0, z1, offset, thickness, finish, category="wall"):
            x = (start[0] + end[0]) * 0.5 + dy * offset / length
            y = (start[1] + end[1]) * 0.5 - dx * offset / length
            kit.box(
                f"shop_{name}_{index}",
                (x, y, 0.5 * (z0 + z1)),
                (0.5 * length + 0.002, thickness * 0.5, 0.5 * (z1 - z0)),
                finish,
                cls=category,
                yaw_deg=angle,
            )

        if glazed:
            course("base", 0, 0.16, -0.04, 0.15, PLASTER)
            course("sill", 0.16, 0.205, 0, 0.15, SATIN)
            course("pane", 0.205, 2.987, 0.0, 0.021, GLAZING, "shopfront")
            course(
                "screen",
                0.205,
                2.987,
                -0.153,
                0.016,
                ("fabric", "0.54 0.53 0.50 1"),
                "shopfront",
            )
            course("frame", 2.987, 3.04, 0.0, 0.14, SATIN)
            kit.box(
                f"shop_mullion_{index}",
                (*start, 1.593),
                (0.009, 0.022, 1.39),
                SATIN,
                cls="shopfront",
                yaw_deg=angle,
            )
            for i in range(max(1, round(length / 0.091))):
                u = (i + 0.5) / max(1, round(length / 0.091))
                x = start[0] + dx * u - dy * 0.113 / length
                y = start[1] + dy * u + dx * 0.113 / length
                kit.box(
                    f"shop_fold_{index}_{i}",
                    (x, y, 1.595),
                    (0.035, 0.017, 1.385),
                    ("fabric", "0.68 0.665 0.615 1"),
                    cls="shopfront",
                    yaw_deg=angle - 22,
                )
        course("fascia", 3.04, height - 0.80, 0.018, 0.185, PLASTER)
        course("reveal", height - 0.80, height - 0.76, 0.004, 0.18, REVEAL)
        for k in range(3):
            z = height - 0.76 + k * 0.25
            course(
                f"lip_{k}",
                z,
                z + 0.238,
                0.05 + 0.027 * k,
                0.21,
                ("plaster", "0.64 0.65 0.635 1"),
            )
            course(f"joint_{k}", z + 0.238, z + 0.25, -0.016, 0.15, REVEAL)

    start, end = planting
    for i in range(4):
        strip(
            i,
            (end + (straight - end) * i / 4, 0),
            (end + (straight - end) * (i + 1) / 4, 0),
            True,
        )
    curve = [
        (
            straight + radius * math.sin(math.pi * i / 32),
            radius * (1 - math.cos(math.pi * i / 32)),
        )
        for i in range(17)
    ]
    for i in range(16):
        strip(4 + i, curve[i], curve[i + 1], True)
    strip(20, (width, radius), (width, depth), False)
    centre = (radius + depth) * 0.5
    span = depth - radius
    kit.box(
        "gallery_label",
        (width + 0.118, centre, 3.75),
        (span * 0.46, 0.007, 0.266),
        ("display", None),
        cls="sign",
        yaw_deg=90,
        screen=dict(content="gallery", width_m=span * 0.92, height_m=0.532),
    )
    for index, side in enumerate((-1, 1)):
        y = centre + side * span * 0.214
        kit.box(
            f"gallery_glass_{index}",
            (width - 0.096, y, 1.49),
            (0.014, 0.209 * span, 1.49),
            GLAZING,
            cls="shopfront",
        )
        kit.box(
            f"gallery_stripe_{index}",
            (width - 0.072, y, 1.31),
            (0.007, 0.209 * span, 0.12),
            ("glass", "0.23 0.26 0.24 0.58"),
            cls="shopfront",
        )
        kit.box(
            f"gallery_post_{index}",
            (width, centre + side * span * 0.46, 1.52),
            (0.119, 0.04 * span, 1.52),
            PLASTER,
            cls="wall",
        )
        kit.box(
            f"gallery_jamb_{index}",
            (width, centre + side * span * 0.416, 1.52),
            (0.082, 0.02, 1.52),
            SATIN,
            cls="shopfront",
        )
        kit.strut(
            f"gallery_handle_{index}",
            (width + 0.016, centre + side * 0.091, 0.79),
            (width + 0.016, centre + side * 0.091, 1.61),
            0.017,
            SATIN,
            cls="shopfront",
        )
        for k, z in enumerate((0.84, 1.56)):
            kit.strut(
                f"gallery_return_{index}_{k}",
                (width - 0.09, centre + side * 0.091, z),
                (width + 0.016, centre + side * 0.091, z),
                0.013,
                SATIN,
                cls="shopfront",
            )
    kit.box(
        "green_wall",
        ((start + end) / 2, 0, 2.25),
        ((end - start) / 2, 0.12, 2.25),
        ("shrub", None),
        cls="plant",
    )
    # Deterministic clumps, with vining plants reaching below the substrate.
    rng = random.Random(154)
    for i in range(165):
        x = rng.uniform(start + 0.09, end - 0.09)
        z = rng.uniform(0.16, 4.3)
        dy = rng.uniform(0.128, 0.19)
        colour = rng.choice(
            (
                "0.07 0.19 0.053 1",
                "0.18 0.29 0.09 1",
                "0.04 0.13 0.068 1",
                "0.075 0.24 0.08 1",
            )
        )
        kit.ellipsoid(
            f"leaf_{i}",
            (x, -dy, z),
            (0.12, 0.092, rng.uniform(0.125, min(0.33, z))),
            ("leaf", colour),
            cls="plant",
            yaw_deg=rng.uniform(-40, 40),
        )


def entrance_board(hall: Hall, at: Pose) -> None:
    """Five dark schedule columns above a pale service strip, in a thin frame."""
    kit = Builder(hall, "entrance_fids_0", at)
    kit.box(
        "",
        (0, 0, 2.2),
        (1.5, 0.08, 1.0),
        ("display", None),
        cls="monitor",
        screen=dict(content="entrance_fids", width_m=3.0, height_m=2.0),
    )
    for j, x in enumerate((-1.53, 1.53)):
        kit.box(f"leg_{j}", (x, 0, 1.63), (0.026, 0.063, 1.63), SATIN, cls="stanchion")
        kit.box(
            f"foot_{j}", (x, 0, 0.018), (0.108, 0.23, 0.018), SATIN, cls="stanchion"
        )
    for j, z in enumerate((0.365, 1.173, 3.227)):
        kit.box(f"edge_{j}", (0, 0, z), (1.51, 0.068, 0.025), SATIN, cls="monitor")
    kit.box(
        "service",
        (0, 0, 0.77),
        (1.5, 0.079, 0.369),
        ("display", None),
        cls="monitor",
        screen=dict(content="entrance_service", width_m=3.0, height_m=0.738),
    )


def gallery_return(
    hall: Hall,
    at: Pose,
    length: float,
    depth: float,
    soffit: float,
    pitch: float,
    upper: float,
) -> None:
    """Continue the west gallery, with local X running towards airside.

    F04, H04 and the pan at 02:24 show two fascia bands, clerestory
    and recessed bays behind the columns. Spans and fit-out are estimates.
    """
    kit = Builder(hall, "west_gallery", at)

    def band(name, y, d, z, h, look, category="bulkhead"):
        kit.box(
            name,
            (length / 2, y + d / 2, z + h / 2),
            (length / 2, d / 2, h / 2),
            look,
            cls=category,
        )

    for level, z in enumerate((soffit, upper)):
        inset = 0.0 if not level else 2.4
        band(
            f"slab_{level}",
            inset,
            depth - inset,
            z + 0.05,
            0.6,
            ("panel", None),
            "floor",
        )
        band(f"lip_{level}", inset - 0.08, 0.28, z - 0.15, 0.22, PLASTER)
        band(f"slot_{level}", inset - 0.04, 0.17, z + 0.07, 0.14, REVEAL)
        band(f"fascia_{level}", inset - 0.08, 0.22, z + 0.21, 1.15, PLASTER)
        band(f"sill_{level}", inset - 0.09, 0.25, z + 1.36, 0.044, SATIN)
        band(f"glass_{level}", inset, 0.016, z + 1.404, 0.51, GLAZING, "railing")
        band(f"rail_{level}", inset - 0.02, 0.055, z + 1.914, 0.045, SATIN, "railing")
        for j in range(round(length / 1.5) + 1):
            x = length * j / round(length / 1.5)
            kit.box(
                f"stile_{level}_{j}",
                (x, inset, z + 1.66),
                (0.016, 0.027, 0.26),
                SATIN,
                cls="railing",
            )

    for j in range(round(depth / pitch)):
        band(
            f"batten_{j}",
            pitch * j + 0.12,
            0.06,
            soffit - 0.2,
            0.2,
            ("shutter", None),
            "ceiling_slat",
        )

    # The columns remain behind the rail line, clear of the public aisle.
    for j in range(4):
        x = GALLERY_INSET_M + (length - 2 * GALLERY_INSET_M) * j / 3
        kit.cylinder(f"pillar_{j}", x, 0.71, 0.49, soffit + 0.05, PLASTER, cls="column")
        kit.cylinder(f"skirt_{j}", x, 0.71, 0.497, 0.28, ("steel", None), cls="column")
        kit.cylinder(
            f"pier_{j}",
            x,
            3.18,
            0.43,
            upper - soffit - 0.6,
            PLASTER,
            z0=soffit + 0.65,
            cls="column",
        )

    band("valance", 4.9, 1.4, 4.47, 0.62, REVEAL)
    band("apron", 4.8, 1.55, 4.19, 0.28, PLASTER)
    band("back", 8.4, 0.18, 0, 4.47, PLASTER, "wall")
    band("hood", 6.12, 2.46, 4.31, 0.21, PLASTER, "ceiling")
    bays = 6
    width = length / bays
    for j in range(bays):
        x = (j + 0.5) * width
        finish = ("oak", None) if j in (0, 3) else REVEAL
        kit.box(
            f"pier_back_{j}",
            (x - width / 2, 7.15, 2.11),
            (0.21, 1.38, 2.11),
            PLASTER,
            cls="wall",
        )
        kit.box(
            f"inset_{j}",
            (x, 8.25, 1.82),
            (width / 2 - 0.53, 0.06, 1.68),
            finish,
            cls="shopfront",
        )
        kit.box(
            f"window_{j}",
            (x, 5.86, 2.09),
            (width / 2 - 0.21, 0.018, 2.09),
            GLAZING,
            cls="shopfront",
        )
        kit.box(
            f"transom_{j}",
            (x, 5.85, 3.36),
            (width / 2 - 0.21, 0.05, 0.054),
            SATIN,
            cls="shopfront",
        )
        for i in (-1, 0, 1):
            kit.box(
                f"jamb_{j}_{i + 1}",
                (x + i * width * 0.23, 5.86, 2.09),
                (0.032, 0.054, 2.09),
                SATIN,
                cls="shopfront",
            )
    kit.box("end", (length, 7.15, 2.11), (0.21, 1.38, 2.11), PLASTER, cls="wall")
