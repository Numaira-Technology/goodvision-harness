"""An illustrative busy moment at F. Anchor passengers to the USD fixtures.

Positions and poses are staged for architectural stills, independent of recorded
simulation actors. Heading is counterclockwise from +X, in degrees.
"""

import itertools
import math
import random

IDLE = (
    "f02",
    "m03",
    "f04",
    "m11",
    "f09",
    "m04",
    "f11",
    "m01",
    "f12",
    "m08",
    "f05",
    "m10",
    "f03",
    "m06",
    "m02",
    "m12",
)


def surface_height(parts, x, y):
    """Stone or the top of a carpet rectangle / circular return."""
    top = parts["floor"]["pos"][2] + parts["floor"]["size"][2]
    for name in ("carpet", "carpet_head", "carpet_tail"):
        p = parts.get("island_5_" + name)
        if not p:
            continue
        px, py, z = p["pos"]
        size = p["size"]
        if p["shape"] == "cylinder":
            inside = math.hypot(x - px, y - py) <= size[0]
        else:
            inside = abs(x - px) <= size[0] and abs(y - py) <= size[1]
        if inside:
            top = max(top, z + size[-1])
    return top


def passengers(parts):
    """One repeatable arrangement shared by every camera, based on F04/F05."""
    rng = random.Random(505)
    fx, fy, _ = parts.get("column_0_2", parts["island_5_pod_wall"])["pos"]
    cast = []
    actors = list(IDLE)
    rng.shuffle(actors)

    def place(x, y, yaw, bag=None, actor=None):
        n = len(cast)
        actor = actor or actors[(n * 7) % len(actors)]
        scale = rng.uniform(0.92, 1.04)
        if actor in IDLE:
            if bag is not None and n % 4 != 3:
                actor += "_hold"
            elif bag is None and n % 4 in (0, 3):
                actor += "_read"
        cast.append(
            dict(
                actor=actor,
                x=x,
                y=y,
                yaw=yaw,
                scale=scale,
                phase=rng.randrange(115),
                tone=bag,
                height=surface_height(parts, x, y),
            )
        )

    # At the worktops and between the actual belt rows. Leave space for
    # a shoulder and a suitcase to the traveller's right.
    for side, sign in (("w", -1), ("e", 1)):
        for j in (0, 1, 3, 4, 5, 7, 8, 10) if sign < 0 else (0, 2, 3, 6, 8):
            desk = parts[f"island_5_desk_{side}_{j}"]
            x, y, _ = desk["pos"]
            place(
                x + sign * (desk["size"][0] + 0.54),
                y + 0.08,
                (0 if sign < 0 else 180) + rng.uniform(-12, 12),
                j % 6 if j % 3 else None,
            )
        prefix = f"island_5_tape_{side}_"
        rows = [
            parts[name]
            for _, name in sorted(
                (int(name[len(prefix) :]), name)
                for name in parts
                if name.startswith(prefix) and name[len(prefix) :].isdigit()
            )
        ]
        for j, (a, b) in enumerate(itertools.pairwise(rows)):
            centre = (a["pos"][0] + b["pos"][0]) / 2
            direction = 1 if j % 2 == 0 else -1
            near = max(r["pos"][1] - r["size"][1] for r in (a, b))
            far = min(r["pos"][1] + r["size"][1] for r in (a, b))
            y = near + rng.uniform(0.2, 1.1) + (3.2 if sign > 0 else 0)
            while y < far - 0.35:
                bag = rng.randrange(6) if rng.random() < 0.48 else None
                x = centre - direction * (
                    0.215 if bag is not None else rng.uniform(-0.09, 0.09)
                )
                place(x, y, 90 * direction + rng.uniform(-12, 12), bag)
                y += rng.uniform(1.15, 1.88) if sign < 0 else rng.uniform(1.85, 2.65)

    for i in (0, 1, 3, 4, 6, 7):
        x, y, _ = parts[f"island_5_kiosk_{i}"]["pos"]
        place(x, y - 0.96, 90 + rng.uniform(-5, 5), i % 6 if i % 2 else None)

    # Travellers checking displays, companions, and cross traffic in the aisle.
    # Values below are offsets from the service pod, not absolute hall positions.
    for dx, dy, yaw, tone, actor in (
        (-2.5, -4.55, 61, 3, None),
        (-1.53, -4.95, 78, None, None),
        (1.5, -4.96, 110, 1, None),
        (2.35, -4.67, 116, None, None),
        (-6.45, -2.41, 100, 2, None),
        (-5.44, -2.48, 114, None, None),
        (7.11, -2.16, 64, None, None),
        (8.05, -2.64, 109, 5, None),
        (10.48, -3.22, 132, 0, None),
        (11.42, -3.48, 155, None, None),
        (-10.97, -2.95, 23, 0, None),
        (-11.76, -3.44, 52, None, None),
        (-13.7, -6.34, 9, 3, "m07"),
        (-7.82, -7.96, 175, 5, "f08"),
        (-4.33, -6.73, 12, None, "f01"),
        (1.27, -7.95, 185, 1, "m05"),
        (5.63, -6.81, 4, None, "m09"),
        (10.75, -9.11, 175, None, "f07"),
        (-10.14, 5.7, 7, 2, None),
        (-10.0, 6.84, -18, None, None),
        (-9.8, 9.09, 7, 0, None),
        (-9.92, 10.36, 13, None, None),
        (-10.5, 11.71, -9, 5, None),
        (-10.12, 13.2, 3, 4, None),
        (-12.18, 14.66, 67, 1, "f08"),
        (-12.1, 20, 93, None, "m09"),
        (-14.62, 4.87, 103, 0, "m07"),
        (-14.28, 8.26, 22, None, None),
        (-14.59, 9.16, -21, 2, None),
        (-15.24, 13.19, -16, 0, None),
        (-15.61, 14.38, 24, None, None),
        (-17.56, 7.25, 72, 1, "m05"),
        (-18.12, 11.97, -78, None, "f07"),
        (-17.81, 15.34, 46, 5, None),
        (-20.1, 4.04, 84, None, "f01"),
        (-20.55, 17.28, 95, None, "m09"),
        (10.79, 6.4, 153, 4, None),
        (11.65, 7.08, 170, None, None),
    ):
        place(fx + dx, fy + dy, yaw, tone, actor)
    # Staff the open positions from the chair anchors. Older captures
    # have solid desks with no space behind the ledge for a seated rig.
    uniforms = ("f02", "m12", "f05", "m11")
    for side, yaw, active in (
        ("w", 180, (0, 1, 3, 4, 5, 7, 8, 10)),
        ("e", 0, (0, 2, 3, 6, 8)),
    ):
        for i, desk in enumerate(active):
            chair = parts.get(f"island_5_operator_seat_{side}_{desk}")
            if chair:
                x, y, _ = chair["pos"]
                cast.append(
                    dict(
                        actor=uniforms[i % len(uniforms)] + "_service",
                        x=x,
                        y=y,
                        yaw=yaw,
                        scale=1,
                        phase=(i * 7 + desk * 2) % 20,
                        tone=None,
                        height=surface_height(parts, x, y),
                    )
                )
    return cast
