"""A seeded departure hall: the placement rules of a generic Chinese
terminal, from which a seed draws the island count, dimensions, zone
positions and colours. The same seed always yields the same hall.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from assets import CheckinIsland, IslandLooks, Pod, Pose, Ring, checkin_island
from hall import COUNTER_FACE_M, Hall, counter_offsets, frange

# Xiamen Xiang'an T1 (2026 photos): white islands, dark wayfinding panels,
# the orange-red of its wood-grain ceiling slats.
XIANGAN_PALETTE = {
    "island": "0.92 0.92 0.91 1",
    "sign": "0.13 0.15 0.16 1",
    "accent": "0.78 0.36 0.22 1",
}
PALETTES = [
    XIANGAN_PALETTE,
    {
        "island": "0.20 0.36 0.62 1",
        "sign": "0.95 0.75 0.10 1",
        "accent": "0.10 0.55 0.45 1",
    },
    {
        "island": "0.55 0.18 0.20 1",
        "sign": "0.95 0.95 0.95 1",
        "accent": "0.85 0.45 0.10 1",
    },
    {
        "island": "0.25 0.25 0.28 1",
        "sign": "0.20 0.70 0.95 1",
        "accent": "0.90 0.80 0.20 1",
    },
    {
        "island": "0.10 0.45 0.35 1",
        "sign": "0.95 0.60 0.15 1",
        "accent": "0.30 0.35 0.70 1",
    },
]


# Xiamen Xiang'an T1, from photos published at its fit-out (2026-01) and
# trial runs (2026-11): white tree columns ("开花柱") branching into the
# ceiling, a band of orange-red wood-grain slats ("602 根木纹方通" shaping a
# dragon boat), a 360-degree LED ring screen over every check-in island and
# rows of white self-service kiosks.
FLOWER_TRUNK_RADIUS_M = 0.55
FLOWER_BRANCH_RADIUS_M = 0.32
FLOWER_SPLIT = 0.62  # of the ceiling height, where the branches start
FLOWER_TILT_DEG = 32.0
COLUMN_WHITE = "0.93 0.93 0.92 1"
SLAT_PITCH_M = 0.4
SLAT_BAND = (1.0, 10.5)  # y range over the landside aisle
SLAT_DEPTH_M = 0.3


def flower_column(
    hall: Hall,
    name: str,
    x: float,
    y: float,
    split_fraction: float = FLOWER_SPLIT,
    top_z: float | None = None,
) -> None:
    """A white trunk opening into four branches that meet the ceiling.

    top_z, if given, is where the branches end instead: the underside of
    whatever the column carries.
    """
    top_z = hall.height if top_z is None else top_z
    split = hall.height * split_fraction
    hall.cylinder(
        name, x, y, FLOWER_TRUNK_RADIUS_M, split, "plaster", COLUMN_WHITE, cls="column"
    )
    reach = (top_z - split) * math.tan(math.radians(FLOWER_TILT_DEG))
    for b in range(4):
        heading = math.radians(45 + 90 * b)
        tip = (x + reach * math.cos(heading), y + reach * math.sin(heading))
        hall.strut(
            f"{name}_branch_{b}",
            (x, y, split - 0.3),
            (*tip, top_z),
            FLOWER_BRANCH_RADIUS_M,
            "plaster",
            COLUMN_WHITE,
            cls="column",
        )


def ceiling_slats(hall: Hall) -> None:
    """Wood-grain slats across the landside aisle, their underside a long wave."""
    x = -hall.length / 2 + SLAT_PITCH_M / 2
    n = 0
    y0, y1 = SLAT_BAND
    while x < hall.length / 2:
        phase = 2 * math.pi * x / hall.length
        bottom = hall.height * (0.66 + 0.08 * math.cos(phase))
        hall.box(
            f"ceiling_slat_{n}",
            (x, (y0 + y1) / 2, (bottom + hall.height) / 2),
            (0.04, (y1 - y0) / 2, (hall.height - bottom) / 2),
            "wood_slat",
            cls="ceiling_slat",
        )
        x += SLAT_PITCH_M
        n += 1


# The landside aisle's centre line, and how far beyond it the islands start:
# room for kiosks at their heads, or for a head pod with its kiosks (as
# Xiang'an's, whose aisle runs 10 m from the island ends).
Y_MAIN = 8.0
HEAD_M = 4.0
HEAD_POD_M = 10.0


def sample_island(hall: Hall, rng: random.Random) -> CheckinIsland:
    """The hall's check-in island, drawn within the ranges real halls show:
    with or without a head pod and an LED ring over it, the ring's size and
    height, the kiosks at its head. Counters and queues follow the hall's."""
    per_side = len(counter_offsets(hall.island_length, hall.counter_pitch))
    ring = None
    if rng.random() < 0.6:
        bottom = round(rng.uniform(3.1, 3.9), 2)
        ring = Ring(
            head_width=round(rng.uniform(2 * COUNTER_FACE_M + 1.0, 13.3), 2),
            z=(bottom, round(bottom + rng.uniform(0.8, 1.1), 2)),
            end_segments=rng.randint(10, 18),
            lit=rng.random() < 0.5,
            letter_z_m=round(bottom + rng.uniform(1.6, 2.2), 2),
        )
    return CheckinIsland(
        length=hall.island_length,
        counter_pitch=hall.counter_pitch,
        counters=2 * per_side,
        counters_west=per_side,
        queue_depth=hall.queue_depth,
        ring=ring,
        pod=Pod() if rng.random() < 0.5 else None,
        kiosks_per_side=rng.randint(2, 5),
        kiosk_pitch=round(rng.uniform(1.0, 1.2), 2),
        oak_posts=rng.random() < 0.5,
        head_sign=ring is None,
    )


def build_hall(hall: Hall, rng: random.Random) -> dict:
    # Half the halls take Xiang'an's colours, the customer's terminal.
    palette = PALETTES[0] if rng.random() < 0.5 else rng.choice(PALETTES[1:])
    L, D, H = hall.length, hall.depth, hall.height
    x0 = -L / 2

    # Shell: floor, ceiling, glass facades, solid end walls.
    hall.box(
        "floor", (0, D / 2, -0.05), (L / 2, D / 2, 0.05), "stone_floor", cls="floor"
    )
    hall.box(
        "ceiling", (0, D / 2, H + 0.1), (L / 2, D / 2, 0.1), "ceiling", cls="ceiling"
    )
    hall.box(
        "facade_landside",
        (0, -0.1, H / 2),
        (L / 2, 0.1, H / 2),
        "glass",
        cls="glass_facade",
    )
    hall.box(
        "facade_airside",
        (0, D + 0.1, H / 2),
        (L / 2, 0.1, H / 2),
        "glass",
        cls="glass_facade",
    )
    hall.box(
        "wall_west", (x0 - 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall", cls="wall"
    )
    hall.box(
        "wall_east", (-x0 + 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall", cls="wall"
    )
    for index, x in enumerate(range(int(x0 + 12), int(-x0), 24)):
        hall.box(
            f"entrance_{index}", (x, 0.15, 1.6), (2.0, 0.05, 1.6), "door", cls="door"
        )

    # Skylight strips under the ceiling, one per column bay along the hall.
    for n, y in enumerate(frange(hall.column_spacing / 2, D, hall.column_spacing)):
        hall.box(
            f"skylight_{n}",
            (0, y, H - 0.05),
            (L / 2 - 4, 1.2, 0.02),
            "skylight",
            cls="skylight",
        )

    ceiling_slats(hall)

    # Check-in islands: perpendicular to the landside facade, one structural
    # bay apart along X. Columns stand on the island centre lines, so the
    # aisles between islands are column-free. Security sits one bay east of
    # the last island.
    bay = hall.island_pitch
    if hall.islands > hall.max_islands():
        raise ValueError(
            f"{hall.islands} islands at {bay:.1f} m pitch do not fit a "
            f"{L:.0f} m hall (at most {hall.max_islands()}); lengthen the hall"
        )
    spec = hall.island
    island_y0 = Y_MAIN + (HEAD_POD_M if spec.pod else HEAD_M)
    shift = island_y0 - (Y_MAIN + HEAD_M)  # how much deeper the zones beyond sit
    column_xs = list(frange(x0 + bay / 2, -x0, bay))
    island_xs = column_xs[: hall.islands]
    looks = IslandLooks(
        panel=palette["island"], letter=palette["sign"], queue_belt=palette["accent"]
    )
    for k, cx in enumerate(island_xs):
        letter = chr(ord("A") + k)
        checkin_island(hall, k, Pose(cx, island_y0), spec, looks, letter)

    # Security checkpoint at the east end.
    sec_x = island_xs[-1] + bay + rng.uniform(-2, 2)
    lanes = rng.randint(4, 7)
    for n in range(lanes):
        y = 14 + n * 5.0
        hall.box(
            f"xray_{n}",
            (sec_x, y, 0.65),
            (2.2, 0.55, 0.65),
            "machine",
            cls="xray_machine",
        )
        hall.box(
            f"xray_belt_{n}",
            (sec_x - 4.5, y, 0.4),
            (2.3, 0.45, 0.04),
            "rubber",
            cls="baggage_belt",
        )
        gate_x, gate_y = sec_x + 3.6, y + 1.6
        hall.box(
            f"gate_{n}_l",
            (gate_x, gate_y - 0.45, 1.05),
            (0.25, 0.06, 1.05),
            "machine",
            "0.85 0.85 0.85 1",
            cls="security_gate",
        )
        hall.box(
            f"gate_{n}_r",
            (gate_x, gate_y + 0.45, 1.05),
            (0.25, 0.06, 1.05),
            "machine",
            "0.85 0.85 0.85 1",
            cls="security_gate",
        )
        hall.box(
            f"gate_{n}_top",
            (gate_x, gate_y, 2.15),
            (0.25, 0.51, 0.06),
            "machine",
            "0.85 0.85 0.85 1",
            cls="security_gate",
        )
    hall.box(
        "security_screen",
        (sec_x + 7, 14 + lanes * 2.5, 2.0),
        (0.2, lanes * 2.5 + 2, 2.0),
        "wall",
        "0.92 0.92 0.92 1",
        cls="partition",
    )

    # Column grid on the island lines, every column_spacing along Y, leaving
    # the landside aisle and the security lanes clear.
    for i, x in enumerate(column_xs):
        for j, y in enumerate(frange(hall.column_spacing + shift, D, hall.column_spacing)):
            if abs(x - sec_x) < 9 and y < 14 + lanes * 5:
                continue
            flower_column(hall, f"column_{i}_{j}", x, y)

    # Seating zones along the landside aisle and an information desk.
    for z in range(rng.randint(2, 4)):
        zx = rng.uniform(x0 + 10, sec_x - 15)
        zy = rng.uniform(48.0, 51.0) + shift
        for r in range(4):
            for c in range(8):
                px, py = zx + c * 0.65, zy + r * 1.6
                hall.box(
                    f"seat_{z}_{r}_{c}",
                    (px, py, 0.45),
                    (0.28, 0.25, 0.04),
                    "panel",
                    palette["accent"],
                    cls="seat",
                )
                hall.box(
                    f"seat_back_{z}_{r}_{c}",
                    (px, py + 0.25, 0.75),
                    (0.28, 0.03, 0.3),
                    "panel",
                    palette["accent"],
                    cls="seat",
                )
            hall.box(
                f"seat_beam_{z}_{r}",
                (zx + 3.5 * 0.65, py, 0.22),
                (2.7, 0.06, 0.22),
                "steel",
                "0.3 0.3 0.3 1",
                cls="seat",
            )
    info_x = rng.uniform(x0 + 20, x0 + 50)
    hall.cylinder(
        "info_desk",
        info_x,
        2.4,
        1.2,
        1.1,
        "laminate",
        palette["sign"],
        cls="information_desk",
    )
    hall.box(
        "info_sign",
        (info_x, 2.4, 4.0),
        (1.2, 0.1, 0.5),
        "sign",
        palette["island"],
        cls="sign",
    )

    # Hanging wayfinding signs, bins and planters.
    for n, x in enumerate(frange(x0 + 15, -x0 - 10, 22)):
        hall.box(
            f"wayfinding_{n}",
            (x, 9.0, 4.6),
            (2.5, 0.08, 0.45),
            "sign",
            palette["sign"],
            cls="sign",
        )
    for n in range(rng.randint(8, 14)):
        hall.cylinder(
            f"bin_{n}",
            rng.uniform(x0 + 4, -x0 - 4),
            rng.choice([3.0, 52.0 + shift]),
            0.25,
            0.9,
            "steel",
            "0.35 0.35 0.37 1",
            cls="bin",
        )
    for n in range(rng.randint(4, 8)):
        x, y = rng.uniform(x0 + 6, -x0 - 6), rng.choice([2.5, 55.0 + shift])
        hall.cylinder(f"planter_{n}", x, y, 0.6, 0.6, "planter", cls="planter")
        hall.cylinder(f"plant_{n}", x, y, 0.5, 1.4, "leaf", z0=0.6, cls="plant")

    return {
        "island_xs": island_xs,
        "island_y0": island_y0,
        "y_main": Y_MAIN,
        "x_east": sec_x - 6,
        "route_end_x": sec_x - 8,
    }


@dataclass
class GeneratedScene:
    """A seeded hall: island count, dimensions, zones and colours vary."""

    length: float | None = None
    depth: float = 60.0  # without a head pod; a pod adds its deeper head
    islands: int | None = None
    name: str = "terminal"

    def hall(self, rng: random.Random) -> Hall:
        """Without a length the hall is as long as its islands and security need."""
        hall = Hall(depth=self.depth)
        hall.counter_pitch = round(rng.uniform(2.0, 2.4), 2)
        hall.queue_depth = round(rng.uniform(4.5, 7.0), 2)
        hall.aisle_width = round(rng.uniform(8.0, 9.5), 2)
        hall.island = sample_island(hall, rng)
        if hall.island.pod:
            hall.depth += HEAD_POD_M - HEAD_M
        if self.length is None:
            hall.islands = self.islands or rng.randint(4, 6)
            hall.length = hall.length_for(hall.islands)
        else:
            hall.length = self.length
            hall.islands = self.islands or rng.randint(4, max(4, hall.max_islands()))
        return hall

    def build(self, hall: Hall, rng: random.Random) -> dict:
        return build_hall(hall, rng)

    def ceiling_z(self, hall: Hall, x: float, y: float) -> float | None:
        return hall.height
