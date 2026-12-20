"""Glazed perimeter of the opening beside the departure lift.

The door-4 video at 02:19 and 02:26-02:30 shows the corner return,
paired rails, satin uprights and fascia. The stair beyond the return
is out of scope of this level. Coordinates start at the near left
corner of the clear opening. All dimensions are visual estimates.
"""

import math

from hall import Hall

from assets.kit import Builder, Pose

INOX = ("steel", ".57 .57 .54 1")
PANE = ("glass", ".038 .077 .063 .13")
TRIM = ("panel", ".82 .80 .76 1")


def lightwell(
    hall: Hall, at: Pose, length: float, depth: float, lift_width: float
) -> None:
    """Finish the cut slab. The lift occupies the west side of the well."""
    kit = Builder(hall, "lift_void", at)
    for side in (0, 1):
        x = side * length
        y = side * depth
        for end, cx, cy, w, d in (
            ("across", length / 2, y, length, 0.06),
            ("return", x, depth / 2, 0.06, depth),
        ):
            kit.box(
                f"fascia_{end}_{side}",
                (cx, cy, -0.46),
                (w / 2, d / 2, 0.46),
                TRIM,
                cls="bulkhead",
            )
            kit.box(
                f"reveal_{end}_{side}",
                (cx, cy, -0.96),
                (w / 2, d / 2, 0.04),
                INOX,
                cls="bulkhead",
            )
            # Close the underside provisionally. The footage gives one
            # glimpse of a lower landing but no measured lower-storey plan.
            kit.box(
                f"lining_{end}_{side}",
                (cx, cy, -3.0),
                (w / 2, d / 2, 2.0),
                ("plaster", ".31 .28 .25 1"),
                cls="bulkhead",
            )
    kit.box(
        "landing",
        (length / 2, depth / 2, -5.05),
        (length / 2, depth / 2, 0.05),
        ("panel", ".38 .34 .30 1"),
        cls="floor",
    )

    # Round both west corners out past the lift, then return along the
    # opposite end. Straight runs use one pane per bay. Each rounded pane
    # has several chords and a pair of uprights at its ends.
    radius = 1.32
    x0, x1 = -lift_width, length + radius
    points = [(x0, depth, True)]

    def turn(cx, cy, start):
        for i in range(1, 13):
            t = start - i * math.pi / 24
            points.append(
                (cx + radius * math.cos(t), cy + radius * math.sin(t), i % 6 == 0)
            )

    def line(x, y):
        a, b, _ = points[-1]
        bays = math.ceil(math.hypot(x - a, y - b) / 1.4)
        for j in range(1, bays + 1):
            points.append((a + (x - a) * j / bays, b + (y - b) * j / bays, True))

    turn(x0 + radius, depth, math.pi)
    line(length, depth + radius)
    turn(length, depth, math.pi / 2)
    line(x1, 0.0)
    turn(length, 0, 0)
    line(x0 + radius, -radius)
    turn(x0 + radius, 0, -math.pi / 2)
    for i, (x, y, post) in enumerate(points):
        if post:
            kit.cylinder(f"post_{i}", x, y, 0.042, 1.10, INOX, cls="railing")
            kit.cylinder(f"shoe_{i}", x, y, 0.068, 0.035, INOX, cls="railing")
            kit.cylinder(
                f"cap_{i}",
                x,
                y,
                0.043,
                0.014,
                ("steel", ".25 .25 .23 1"),
                cls="railing",
                z0=1.10,
            )
        if not i:
            continue
        a, b, _ = points[i - 1]
        span = math.hypot(x - a, y - b)
        mid = ((x + a) / 2, (y + b) / 2)
        heading = math.degrees(math.atan2(y - b, x - a))
        kit.box(
            f"pane_{i}",
            (*mid, 0.66),
            (span / 2, 0.011, 0.595),
            PANE,
            cls="railing",
            yaw_deg=heading,
        )
        kit.box(
            f"channel_{i}",
            (*mid, 0.042),
            (span / 2, 0.032, 0.041),
            INOX,
            cls="railing",
            yaw_deg=heading,
        )
        kit.strut(
            f"edge_{i}",
            (a, b, 1.255),
            (x, y, 1.255),
            0.009,
            ("glass", ".045 .15 .12 .65"),
            cls="railing",
        )
        for j, z in enumerate((0.37, 0.88)):
            kit.strut(f"rail_{i}_{j}", (a, b, z), (x, y, z), 0.026, INOX, cls="railing")
