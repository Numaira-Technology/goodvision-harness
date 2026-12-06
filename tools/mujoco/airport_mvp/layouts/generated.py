"""A seeded departure hall: the placement rules of a generic Chinese
terminal, from which a seed draws the island count, dimensions, zone
positions and colours. The same seed always yields the same hall.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from hall import COUNTER_FACE_M, SIDE, Hall, counter_ys, frange, maze_rows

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
RING_Z = (3.9, 4.9)  # bottom and top of the island's LED ring
RING_MARGIN_M = 0.4  # outside the counters' bulkheads
RING_END_SEGMENTS = 9
KIOSK_GAP_M = 0.75  # island front to the kiosk row, clear of events at y_main + 2.3
KIOSK_PITCH_M = 1.1
KIOSKS_PER_ISLAND = 5
# Content of the LED screens, as emissive colour: flight-information blue and
# the scenic pictures' sea blues and whites.
KIOSK_SCREEN = "0.75 0.85 0.95 1"  # a lit, mostly white self-service screen
RING_COLOURS = (
    "0.20 0.45 0.85 1",
    "0.55 0.75 0.95 1",
    "0.90 0.93 0.97 1",
    "0.30 0.60 0.80 1",
)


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


def led_ring(hall: Hall, k: int, cx: float, cy: float, span: float) -> None:
    """A stadium-shaped LED band around the island, above the counters."""
    half_w = COUNTER_FACE_M + RING_MARGIN_M
    zc, hz = sum(RING_Z) / 2, (RING_Z[1] - RING_Z[0]) / 2
    straight = span / 2 - half_w
    n = 0
    for side in (-1, 1):
        hall.box(
            f"island_{k}_ring_{n}",
            (cx + side * half_w, cy, zc),
            (0.05, straight, hz),
            "led_screen",
            RING_COLOURS[n % len(RING_COLOURS)],
            cls="led_screen",
        )
        n += 1
    chord = 2 * half_w * math.sin(math.pi / (2 * RING_END_SEGMENTS))
    for end in (-1, 1):
        for i in range(RING_END_SEGMENTS):
            angle = math.pi * (i + 0.5) / RING_END_SEGMENTS
            ex = cx - half_w * math.cos(angle)
            ey = cy + end * (straight + half_w * math.sin(angle))
            # Along the arc's tangent (sin a, end cos a), as the box's long axis.
            yaw = math.degrees(math.atan2(end * math.cos(angle), math.sin(angle)))
            hall.box(
                f"island_{k}_ring_{n}",
                (ex, ey, zc),
                (chord / 2, 0.05, hz),
                "led_screen",
                RING_COLOURS[n % len(RING_COLOURS)],
                yaw_deg=round(yaw, 3),
                cls="led_screen",
            )
            n += 1


def kiosk_row(hall: Hall, k: int, cx: float, y: float) -> None:
    """White self-service check-in kiosks facing the landside aisle."""
    for n in range(KIOSKS_PER_ISLAND):
        x = cx + (n - (KIOSKS_PER_ISLAND - 1) / 2) * KIOSK_PITCH_M
        hall.box(
            f"island_{k}_kiosk_{n}",
            (x, y, 0.75),
            (0.3, 0.25, 0.75),
            "laminate",
            cls="kiosk",
        )
        hall.box(
            f"island_{k}_kiosk_screen_{n}",
            (x, y - 0.26, 1.25),
            (0.22, 0.01, 0.16),
            "led_screen",
            KIOSK_SCREEN,
            cls="kiosk",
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
    island_y0 = 12.0
    column_xs = list(frange(x0 + bay / 2, -x0, bay))
    island_xs = column_xs[: hall.islands]
    for k, cx in enumerate(island_xs):
        cy = island_y0 + hall.island_length / 2
        w, span = hall.island_width, hall.island_length
        hall.box(
            f"island_{k}_belt",
            (cx, cy, 0.35),
            (0.6, span / 2, 0.35),
            "rubber",
            cls="baggage_belt",
        )
        hall.box(
            f"island_{k}_backboard",
            (cx, cy, 1.9),
            (0.15, span / 2, 1.9),
            "panel",
            palette["island"],
            cls="partition",
        )
        hall.box(
            f"island_{k}_sign",
            (cx, island_y0 - 0.2, 3.4),
            (w / 2, 0.1, 0.6),
            "sign",
            palette["sign"],
            cls="sign",
        )
        led_ring(hall, k, cx, cy, span)
        kiosk_row(hall, k, cx, island_y0 - KIOSK_GAP_M)
        for side in (-1, 1):
            face = cx + side * COUNTER_FACE_M
            # A bulkhead over each counter row carries the counter displays,
            # hung 2.2-2.9 m up as photographed.
            hall.box(
                f"island_{k}_bulkhead_{SIDE[side]}",
                (face - side * 0.5, cy, 3.05),
                (0.5, span / 2, 0.35),
                "panel",
                palette["island"],
                cls="bulkhead",
            )
            for n, y in enumerate(counter_ys(hall, island_y0)):
                hall.box(
                    f"island_{k}_desk_{SIDE[side]}_{n}",
                    (face - side * 0.9, y, 0.53),
                    (0.9, 0.55, 0.53),
                    "laminate",
                    cls="checkin_counter",
                )
                hall.box(
                    f"island_{k}_scale_{SIDE[side]}_{n}",
                    (face - side * 0.45, y + 0.97, 0.18),
                    (0.45, 0.4, 0.18),
                    "rubber",
                    cls="baggage_scale",
                )
                hall.box(
                    f"island_{k}_screen_{SIDE[side]}_{n}",
                    (face - side * 1.5, y, 1.25),
                    (0.03, 0.25, 0.18),
                    "screen",
                    cls="monitor",
                )
                hall.box(
                    f"island_{k}_display_{SIDE[side]}_{n}",
                    (face - side * 0.05, y, 2.45),
                    (0.04, 0.45, 0.25),
                    "display",
                    cls="display",
                )
            # A queue maze in front of each counter row: stanchion rows
            # parallel to the counters, belts open at alternate ends.
            posts = list(frange(island_y0 + 1, island_y0 + span - 0.9, 2.0))
            for r, offset in enumerate(maze_rows(hall)):
                qx = face + side * offset
                for n, y in enumerate(posts):
                    hall.cylinder(
                        f"island_{k}_post_{SIDE[side]}_{r}_{n}",
                        qx,
                        y,
                        0.035,
                        1.0,
                        "steel",
                        cls="stanchion",
                    )
                # The front row opens at the landside end, where people enter.
                y_a, y_b = posts[0], posts[-1]
                if r % 2 == 0:
                    y_a += 2.0
                else:
                    y_b -= 2.0
                hall.box(
                    f"island_{k}_tape_{SIDE[side]}_{r}",
                    (qx, (y_a + y_b) / 2, 0.95),
                    (0.01, (y_b - y_a) / 2, 0.03),
                    "fabric",
                    palette["accent"],
                    cls="queue_belt",
                )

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
        for j, y in enumerate(frange(hall.column_spacing, D, hall.column_spacing)):
            if abs(x - sec_x) < 9 and y < 14 + lanes * 5:
                continue
            flower_column(hall, f"column_{i}_{j}", x, y)

    # Seating zones along the landside aisle and an information desk.
    for z in range(rng.randint(2, 4)):
        zx = rng.uniform(x0 + 10, sec_x - 15)
        zy = rng.uniform(48.0, 51.0)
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
            rng.choice([3.0, 52.0]),
            0.25,
            0.9,
            "steel",
            "0.35 0.35 0.37 1",
            cls="bin",
        )
    for n in range(rng.randint(4, 8)):
        x, y = rng.uniform(x0 + 6, -x0 - 6), rng.choice([2.5, 55.0])
        hall.cylinder(f"planter_{n}", x, y, 0.6, 0.6, "planter", cls="planter")
        hall.cylinder(f"plant_{n}", x, y, 0.5, 1.4, "leaf", z0=0.6, cls="plant")

    return {
        "island_xs": island_xs,
        "island_y0": island_y0,
        "y_main": 8.0,
        "x_east": sec_x - 6,
        "route_end_x": sec_x - 8,
    }


@dataclass
class GeneratedScene:
    """A seeded hall: island count, dimensions, zones and colours vary."""

    length: float | None = None
    depth: float = 60.0
    islands: int | None = None
    name: str = "terminal"

    def hall(self, rng: random.Random) -> Hall:
        """Without a length the hall is as long as its islands and security need."""
        hall = Hall(depth=self.depth)
        hall.counter_pitch = round(rng.uniform(2.0, 2.4), 2)
        hall.queue_depth = round(rng.uniform(4.5, 7.0), 2)
        hall.aisle_width = round(rng.uniform(8.0, 9.5), 2)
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
