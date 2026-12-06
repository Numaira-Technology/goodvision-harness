"""Generate an airport departure hall, its people, events and patrol route.

The hall is built from primitives (boxes and cylinders), so it needs no mesh
files. A seed varies the check-in island count, dimensions, zone positions and
colours; the same seed always yields the same hall and route.

    python tools/mujoco/airport_mvp/generate_terminal.py --seed 7 \
        --out outputs/mujoco/terminal-7

Writes layout.json (the hall as named primitives, each with a semantic class
and a material), people.json (scripts for the walking, queuing and event
people), events.json (the staged fall, fight and weapon events), route.json
and scene.json (bounds and counts). record_world.py turns these, with the
robot's walk, into the world recording every renderer reads. This module needs
only the standard library.

Axes: +X along the hall (landside entrance at -X), +Y from the landside
facade (y = 0) toward airside, +Z up. Units are metres.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import materials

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


LAYOUT_SCHEMA = "goodvision.sim.layout"
DOWN = (0.0, 0.0, -1.0)  # a luminaire's aim unless the scene says otherwise
LAYOUT_VERSION = 5  # 2: every object has a semantic class; 3: lights; 4: screens;
# 5: luminaires aim
SIDE = {-1: "w", 1: "e"}  # counter rows facing west and east, in object names
# Semantic class of every object the generator makes, by name. Classes are
# data in layout.json and the world recording, never inferred by readers.
OBJECT_CLASSES = (
    (r"floor", "floor"),
    (r"ceiling(_\d+|_well_\d+|_canopy)?", "ceiling"),
    (r"ceiling_led_\d+", "luminaire"),
    (r"facade_mullion_\d+", "beam"),
    (r"facade_\w+", "glass_facade"),
    (r"outdoor_(pavement|road)", "ground"),
    (r"wall_\w+", "wall"),
    (r"mezzanine_slab", "floor"),
    (r"mezzanine_(balustrade|rail)_\d+", "railing"),
    (r"pavilion_\d+_(post|beam)_\d+", "pillar"),
    (r"pavilion_\d+_(roof_\d+|ridge|swallowtail_\d+|soffit_\d+|rafter_\d+)", "roof"),
    (r"lift_\d+_(post_\d+|glass_\d+|roof|car)", "elevator"),
    (r"lift_\d+_sign_\d+", "sign"),
    (
        r"lift_\d+_(beam_\d+_\d+|strip_\d+|jamb_\d+|button_\d+|door_\d+_\d+"
        r"|lintel_\d+|car_\d+|rail_\d+_\d+|machine_\d+|motor_\d+|board_\d+)",
        "elevator",
    ),
    (r"entrance_\d+", "door"),
    (r"skylight_(\d+|glazing)", "skylight"),
    (r"column_\d+_\d+(_branch_\d)?", "column"),
    (r"(ceiling_slat_\d+|boat_louvre_[la]_\d+_\d+)", "ceiling_slat"),
    (r"boat_(spine|frame_[la]_\d+|mullion_\d+)", "beam"),
    (r"island_\d+_ring_((fascia|back)_)?\d+", "led_screen"),
    (r"security_banner", "led_screen"),
    (r"island_\d+_pod(_top|_plinth)?", "information_desk"),
    (r"island_\d+_pod_screen", "monitor"),
    (r"island_\d+_soffit_\d+", "bulkhead"),
    (r"island_\d+_cable_\d+", "beam"),
    (
        r"island_\d+_(pod_wall|pod_gap|pod_grille|pod_seam_\d+|oak_[we]_\d+)",
        "partition",
    ),
    (r"island_\d+_(totem|totem_face|letter|letter_face)", "sign"),
    (r"island_\d+_kiosk_((stem|base)_)?\d+", "kiosk"),
    (r"island_\d+_kiosk_screen_\d+", "kiosk"),
    (r"island_\d+_belt", "baggage_belt"),
    (r"island_\d+_backboard", "partition"),
    (r"island_\d+_sign", "sign"),
    (r"island_\d+_bulkhead_[we]", "bulkhead"),
    (r"island_\d+_desk_[we]_\d+", "checkin_counter"),
    (r"island_\d+_scale_[we]_\d+", "baggage_scale"),
    (r"island_\d+_screen_[we]_\d+", "monitor"),
    (r"island_\d+_display_[we]_\d+", "display"),
    (r"island_\d+_post_[we]_\d+_\d+", "stanchion"),
    (r"island_\d+_tape_[we]_\d+", "queue_belt"),
    (r"xray_\d+", "xray_machine"),
    (r"xray_belt_\d+", "baggage_belt"),
    (r"gate_\d+_(l|r|top)", "security_gate"),
    (r"security_screen", "partition"),
    (r"seat(_back)?_\d+_\d+_\d+", "seat"),
    (r"seat_beam_\d+_\d+", "seat"),
    (r"info_desk", "information_desk"),
    (r"(info_sign|wayfinding_\d+|wayfinding_icon_\d+|wayfinding_post_\d+_\d+)", "sign"),
    (r"bin_\d+", "bin"),
    (r"planter_\d+", "planter"),
    (r"plant_\d+", "plant"),
    (r"dock_boulder_\d+", "rock"),
    (r"dock_shrub_\d+", "plant"),
    (r"entrance_mezzanine_slab", "floor"),
    (r"entrance_mezzanine_slat_\d+", "ceiling_slat"),
    (r"entrance_mezzanine_rail", "railing"),
    (r"entrance_shop_(wall|fascia)_\d+", "wall"),
    (r"entrance_shopfront", "shopfront"),
    (r"entrance_green_wall", "plant"),
    (r"entrance_fids_\d+", "monitor"),
    (r"entrance_fids_\d+_leg_\d+", "stanchion"),
    (r"entrance_sign_\d+", "sign"),
)


def object_class(name: str) -> str:
    for pattern, semantic_class in OBJECT_CLASSES:
        if re.fullmatch(pattern, name):
            return semantic_class
    raise ValueError(
        f"{name}: no semantic class; add its name pattern to OBJECT_CLASSES"
    )


COUNTER_FACE_M = 2.8  # island centre line to the passenger side of the desks
SERVICE_ZONE_M = 1.6  # desk face to the first stanchion row: the served passenger
LANE_M = 1.2  # queue lane between stanchion rows
SECURITY_DEPTH_M = 11.2  # security_x to the far side of its screen, with margin


@dataclass
class Hall:
    """The hall's size and its objects, each a primitive with a material."""

    length: float = 144.0
    depth: float = 60.0
    height: float = 14.0
    column_spacing: float = 18.0
    islands: int = 6
    island_length: float = 30.0
    island_width: float = 8.0
    # Measured in terminal-survey-20261204.md ("Dimensions measured from
    # photos"): counters 1.8-2.5 m apart, queues 4.5-6 m deep for single lanes
    # and 8-12 m for mazes; ACRP 25 asks 4.5-7.6 m.
    counter_pitch: float = 2.2
    queue_depth: float = 5.5  # counter face to the front stanchion row
    aisle_width: float = 8.5  # between the front stanchion rows of two islands
    objects: list[dict] = field(default_factory=list)
    # Luminaires a scene fits itself, besides the ceiling grid: (x, y, z) of
    # the lamp, its flux in lumens, its beam's half angle in degrees and the
    # direction its beam's axis points.
    fittings: list[tuple[tuple, float, float, tuple]] = field(default_factory=list)

    @property
    def island_pitch(self) -> float:
        """Centre to centre: two counter rows, two queues and the aisle."""
        return 2 * COUNTER_FACE_M + 2 * self.queue_depth + self.aisle_width

    def max_islands(self) -> int:
        """Islands that fit west of security, which needs a pitch plus 11 m."""
        free = self.length - 1.5 * self.island_pitch - SECURITY_DEPTH_M
        return int(free // self.island_pitch) + 1

    def length_for(self, islands: int) -> float:
        """Shortest hall, in whole 12 m bays, that holds islands and security."""
        needed = (islands + 0.5) * self.island_pitch + SECURITY_DEPTH_M
        return 12.0 * math.ceil(needed / 12.0)

    def box(
        self,
        name: str,
        centre,
        half,
        material: str,
        color: str | None = None,
        yaw_deg: float = 0.0,
        euler_deg: tuple[float, float, float] | None = None,
        screen: dict | None = None,
    ) -> None:
        """screen: what the box's -y face shows (screen_content.image's spec,
        plus u0 and u1, the slice of the picture it shows); the box's colour
        stays for readers that draw no pictures."""
        self._add(name, "box", centre, half, material, color, yaw_deg, euler_deg)
        if screen is not None:
            self.objects[-1]["screen"] = screen

    def downlight(
        self, pos, flux_lm: float, beam_half_angle_deg: float, aim=DOWN
    ) -> None:
        """A luminaire the scene fits itself at pos, its beam's axis along aim
        (straight down unless given: a wall-washer leans toward its wall)."""
        self.fittings.append((tuple(pos), flux_lm, beam_half_angle_deg, _unit(aim)))

    def cylinder(
        self,
        name: str,
        x: float,
        y: float,
        radius: float,
        height: float,
        material: str,
        color: str | None = None,
        z0: float = 0.0,
    ) -> None:
        centre = (x, y, z0 + height / 2)
        self._add(name, "cylinder", centre, (radius, height / 2), material, color, 0.0)

    def ellipsoid(
        self,
        name: str,
        centre,
        radii,
        material: str,
        color: str | None = None,
        yaw_deg: float = 0.0,
    ) -> None:
        """An ellipsoid with semi-axes radii along x, y and z, turned yaw_deg."""
        self._add(name, "ellipsoid", centre, radii, material, color, yaw_deg)

    def strut(
        self,
        name: str,
        start,
        end,
        radius: float,
        material: str,
        color: str | None = None,
    ) -> None:
        """A cylinder from start to end, at any angle."""
        d = [b - a for a, b in zip(start, end, strict=True)]
        length = math.sqrt(sum(v * v for v in d))
        tilt = math.degrees(math.acos(d[2] / length))
        heading = math.degrees(math.atan2(d[1], d[0]))
        centre = [(a + b) / 2 for a, b in zip(start, end, strict=True)]
        self._add(
            name,
            "cylinder",
            centre,
            (radius, length / 2),
            material,
            color,
            0.0,
            (0.0, round(tilt, 3), round(heading, 3)),
        )

    def _add(
        self, name, shape, centre, size, material, color, yaw_deg, euler_deg=None
    ) -> None:
        if material not in materials.MATERIALS:
            raise ValueError(
                f"{name}: unknown material {material!r}; add it to materials.MATERIALS"
            )
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(
                f"{name!r} is not a valid USD prim name; use letters, digits and _"
            )
        obj = {
            "name": name,
            "class": object_class(name),
            "shape": shape,
            "pos": [round(float(v), 3) for v in centre],
            "size": [round(float(v), 3) for v in size],
            "material": material,
        }
        if color is not None:
            obj["rgba"] = [float(v) for v in color.split()]
        if euler_deg is not None and any(euler_deg):
            # About X, then Y, then Z, fixed axes (USD's rotateXYZ).
            obj["euler_deg"] = [float(v) for v in euler_deg]
        elif yaw_deg:
            obj["yaw_deg"] = yaw_deg
        self.objects.append(obj)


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
    hall.cylinder(name, x, y, FLOWER_TRUNK_RADIUS_M, split, "plaster", COLUMN_WHITE)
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
            )
            n += 1


def kiosk_row(hall: Hall, k: int, cx: float, y: float) -> None:
    """White self-service check-in kiosks facing the landside aisle."""
    for n in range(KIOSKS_PER_ISLAND):
        x = cx + (n - (KIOSKS_PER_ISLAND - 1) / 2) * KIOSK_PITCH_M
        hall.box(f"island_{k}_kiosk_{n}", (x, y, 0.75), (0.3, 0.25, 0.75), "laminate")
        hall.box(
            f"island_{k}_kiosk_screen_{n}",
            (x, y - 0.26, 1.25),
            (0.22, 0.01, 0.16),
            "led_screen",
            KIOSK_SCREEN,
        )


def build_hall(hall: Hall, rng: random.Random) -> dict:
    # Half the halls take Xiang'an's colours, the customer's terminal.
    palette = PALETTES[0] if rng.random() < 0.5 else rng.choice(PALETTES[1:])
    L, D, H = hall.length, hall.depth, hall.height
    x0 = -L / 2

    # Shell: floor, ceiling, glass facades, solid end walls.
    hall.box("floor", (0, D / 2, -0.05), (L / 2, D / 2, 0.05), "stone_floor")
    hall.box("ceiling", (0, D / 2, H + 0.1), (L / 2, D / 2, 0.1), "ceiling")
    hall.box(
        "facade_landside",
        (0, -0.1, H / 2),
        (L / 2, 0.1, H / 2),
        "glass",
    )
    hall.box(
        "facade_airside",
        (0, D + 0.1, H / 2),
        (L / 2, 0.1, H / 2),
        "glass",
    )
    hall.box("wall_west", (x0 - 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall")
    hall.box("wall_east", (-x0 + 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall")
    for index, x in enumerate(range(int(x0 + 12), int(-x0), 24)):
        hall.box(f"entrance_{index}", (x, 0.15, 1.6), (2.0, 0.05, 1.6), "door")

    # Skylight strips under the ceiling, one per column bay along the hall.
    for n, y in enumerate(_frange(hall.column_spacing / 2, D, hall.column_spacing)):
        hall.box(f"skylight_{n}", (0, y, H - 0.05), (L / 2 - 4, 1.2, 0.02), "skylight")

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
    column_xs = list(_frange(x0 + bay / 2, -x0, bay))
    island_xs = column_xs[: hall.islands]
    for k, cx in enumerate(island_xs):
        cy = island_y0 + hall.island_length / 2
        w, span = hall.island_width, hall.island_length
        hall.box(
            f"island_{k}_belt",
            (cx, cy, 0.35),
            (0.6, span / 2, 0.35),
            "rubber",
        )
        hall.box(
            f"island_{k}_backboard",
            (cx, cy, 1.9),
            (0.15, span / 2, 1.9),
            "panel",
            palette["island"],
        )
        hall.box(
            f"island_{k}_sign",
            (cx, island_y0 - 0.2, 3.4),
            (w / 2, 0.1, 0.6),
            "sign",
            palette["sign"],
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
            )
            for n, y in enumerate(counter_ys(hall, island_y0)):
                hall.box(
                    f"island_{k}_desk_{SIDE[side]}_{n}",
                    (face - side * 0.9, y, 0.53),
                    (0.9, 0.55, 0.53),
                    "laminate",
                )
                hall.box(
                    f"island_{k}_scale_{SIDE[side]}_{n}",
                    (face - side * 0.45, y + 0.97, 0.18),
                    (0.45, 0.4, 0.18),
                    "rubber",
                )
                hall.box(
                    f"island_{k}_screen_{SIDE[side]}_{n}",
                    (face - side * 1.5, y, 1.25),
                    (0.03, 0.25, 0.18),
                    "screen",
                )
                hall.box(
                    f"island_{k}_display_{SIDE[side]}_{n}",
                    (face - side * 0.05, y, 2.45),
                    (0.04, 0.45, 0.25),
                    "display",
                )
            # A queue maze in front of each counter row: stanchion rows
            # parallel to the counters, belts open at alternate ends.
            posts = list(_frange(island_y0 + 1, island_y0 + span - 0.9, 2.0))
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
                )

    # Security checkpoint at the east end.
    sec_x = island_xs[-1] + bay + rng.uniform(-2, 2)
    lanes = rng.randint(4, 7)
    for n in range(lanes):
        y = 14 + n * 5.0
        hall.box(f"xray_{n}", (sec_x, y, 0.65), (2.2, 0.55, 0.65), "machine")
        hall.box(
            f"xray_belt_{n}",
            (sec_x - 4.5, y, 0.4),
            (2.3, 0.45, 0.04),
            "rubber",
        )
        gate_x, gate_y = sec_x + 3.6, y + 1.6
        hall.box(
            f"gate_{n}_l",
            (gate_x, gate_y - 0.45, 1.05),
            (0.25, 0.06, 1.05),
            "machine",
            "0.85 0.85 0.85 1",
        )
        hall.box(
            f"gate_{n}_r",
            (gate_x, gate_y + 0.45, 1.05),
            (0.25, 0.06, 1.05),
            "machine",
            "0.85 0.85 0.85 1",
        )
        hall.box(
            f"gate_{n}_top",
            (gate_x, gate_y, 2.15),
            (0.25, 0.51, 0.06),
            "machine",
            "0.85 0.85 0.85 1",
        )
    hall.box(
        "security_screen",
        (sec_x + 7, 14 + lanes * 2.5, 2.0),
        (0.2, lanes * 2.5 + 2, 2.0),
        "wall",
        "0.92 0.92 0.92 1",
    )

    # Column grid on the island lines, every column_spacing along Y, leaving
    # the landside aisle and the security lanes clear.
    for i, x in enumerate(column_xs):
        for j, y in enumerate(_frange(hall.column_spacing, D, hall.column_spacing)):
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
                )
                hall.box(
                    f"seat_back_{z}_{r}_{c}",
                    (px, py + 0.25, 0.75),
                    (0.28, 0.03, 0.3),
                    "panel",
                    palette["accent"],
                )
            hall.box(
                f"seat_beam_{z}_{r}",
                (zx + 3.5 * 0.65, py, 0.22),
                (2.7, 0.06, 0.22),
                "steel",
                "0.3 0.3 0.3 1",
            )
    info_x = rng.uniform(x0 + 20, x0 + 50)
    hall.cylinder("info_desk", info_x, 2.4, 1.2, 1.1, "laminate", palette["sign"])
    hall.box(
        "info_sign", (info_x, 2.4, 4.0), (1.2, 0.1, 0.5), "sign", palette["island"]
    )

    # Hanging wayfinding signs, bins and planters.
    for n, x in enumerate(_frange(x0 + 15, -x0 - 10, 22)):
        hall.box(
            f"wayfinding_{n}", (x, 9.0, 4.6), (2.5, 0.08, 0.45), "sign", palette["sign"]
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
        )
    for n in range(rng.randint(4, 8)):
        x, y = rng.uniform(x0 + 6, -x0 - 6), rng.choice([2.5, 55.0])
        hall.cylinder(f"planter_{n}", x, y, 0.6, 0.6, "planter")
        hall.cylinder(f"plant_{n}", x, y, 0.5, 1.4, "leaf", z0=0.6)

    return {
        "island_xs": island_xs,
        "island_y0": island_y0,
        "y_main": 8.0,
        "x_east": sec_x - 6,
        "route_end_x": sec_x - 8,
    }


def counter_ys(hall: Hall, island_y0: float) -> list[float]:
    """Desk centres along an island; each desk has its bag scale on its +Y side."""
    end = island_y0 + hall.island_length - 1.5
    return list(_frange(island_y0 + 1.5, end, hall.counter_pitch))


def maze_rows(hall: Hall) -> list[float]:
    """Stanchion rows' distances from the counter face, the front row first."""
    lanes = max(2, round((hall.queue_depth - SERVICE_ZONE_M) / LANE_M))
    lane = (hall.queue_depth - SERVICE_ZONE_M) / lanes
    return [hall.queue_depth - n * lane for n in range(lanes + 1)]


def corridors(hall: Hall, layout: dict) -> dict:
    """Centre lines the robot patrols; people keep to one side of each.

    The landside aisle runs along y_main, the far aisle along y_far, and the
    island aisles along x = each midpoint between adjacent islands. The scene
    gives y_main and x_east (where the hall ends for patrols) in its layout,
    and may give y_far; by default it runs just past the islands' far ends.
    """
    return {
        "y_main": layout["y_main"],
        "y_far": layout.get("y_far", layout["island_y0"] + hall.island_length + 2.5),
        "aisle_xs": [(a + b) / 2 for a, b in itertools.pairwise(layout["island_xs"])],
        "x_west": -hall.length / 2 + 6,
        "x_east": layout["x_east"],
    }


# Lighting by GB 50034-2013, table 5.3.10: a departure hall needs 200 lx on
# the floor with uniformity U0 >= 0.40 (check-in 300 lx at 0.75 m, security
# 300 lx). Luminaires are sized by the lumen method, E = N * flux * UF * MF / A,
# for a maintained 200 lx: maintenance factor 0.8 and a utilisation factor of
# 0.75 for direct downlights in a hall this large. Section 4.4.4 caps LED
# colour temperature at 4000 K where people stay; 3300-5300 K is the neutral
# range of table 4.4.1.
DEPARTURE_HALL_LUX = 200.0
MAINTENANCE_FACTOR = 0.8
UTILISATION_FACTOR = 0.75
LUMINAIRE_SPACING_M = 6.0
LUMINAIRE_BEAM_HALF_ANGLE_DEG = 30.0
LUMINAIRE_DROP_M = 0.3  # below the ceiling
LED_CCT_K = (3500, 4000)
# Daylight through the facades: a bright overcast to hazy sunny day.
SUN_LUX = 20000.0
SUN_DIRECTION = (0.3, 0.4, -1.0)
SKY_LUX = 15000.0


def luminaire_flux_lm(target_lux: float, spacing_m: float) -> float:
    """Lumens per luminaire on a square grid for a maintained illuminance."""
    return target_lux * spacing_m**2 / (UTILISATION_FACTOR * MAINTENANCE_FACTOR)


def beam_half_angle_deg(mount_z: float) -> float:
    """The luminaire's beam for its mounting height: LUMINAIRE_BEAM_HALF_ANGLE_DEG
    high up, widened low down until the pool reaches the next luminaire, so
    the grid stays even (spacing-to-height ratio above 1 needs a wide beam)."""
    reach = math.degrees(math.atan2(LUMINAIRE_SPACING_M, mount_z))
    return round(max(LUMINAIRE_BEAM_HALF_ANGLE_DEG, reach), 2)


def _unit(v) -> tuple[float, float, float]:
    length = math.sqrt(sum(c * c for c in v))
    if length == 0:
        raise ValueError("a luminaire's aim needs a direction, not (0, 0, 0)")
    return tuple(c / length for c in v)


def spot_candela(flux_lm: float, beam_half_angle_deg: float) -> float:
    """Intensity of a luminaire spreading its flux evenly over its beam cone."""
    solid_angle = 2 * math.pi * (1 - math.cos(math.radians(beam_half_angle_deg)))
    return flux_lm / solid_angle


def floor_illuminance(lights: dict, x: float, y: float) -> float:
    """Direct illuminance in lux on the floor at (x, y) from the luminaires."""
    total = 0.0
    for lum in lights["luminaires"]:
        dx, dy, dz = x - lum["pos"][0], y - lum["pos"][1], -lum["pos"][2]
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        ax, ay, az = lum["aim"]
        off_axis = (dx * ax + dy * ay + dz * az) / distance
        if off_axis < math.cos(math.radians(lum["beam_half_angle_deg"])):
            continue
        intensity = spot_candela(lum["flux_lm"], lum["beam_half_angle_deg"])
        total += intensity * (-dz / distance) / distance**2  # cosine law, floor
    return total


def light_hall(hall: Hall, rng: random.Random, scene: Scene) -> dict:
    """Daylight and a grid of ceiling luminaires, as physical quantities.

    The grid skips where the scene's roof is open, and hangs each luminaire
    under the ceiling above it; the scene's own fittings (Hall.downlight)
    follow, with the grid's colour temperature.
    """
    cct = round(rng.uniform(*LED_CCT_K), -1)
    flux = round(luminaire_flux_lm(DEPARTURE_HALL_LUX, LUMINAIRE_SPACING_M))
    half = LUMINAIRE_SPACING_M / 2
    grid = itertools.product(
        _frange(-hall.length / 2 + half, hall.length / 2, LUMINAIRE_SPACING_M),
        _frange(half, hall.depth, LUMINAIRE_SPACING_M),
    )
    mounts = [(x, y, scene.ceiling_z(hall, x, y)) for x, y in grid]
    luminaires = [
        {
            "name": f"downlight_{n}",
            "pos": [round(x, 3), round(y, 3), round(z - LUMINAIRE_DROP_M, 3)],
            "flux_lm": flux,
            "beam_half_angle_deg": beam_half_angle_deg(z - LUMINAIRE_DROP_M),
            "aim": list(DOWN),
            "cct_k": cct,
        }
        for n, (x, y, z) in enumerate(m for m in mounts if m[2] is not None)
    ]
    for (x, y, z), lumens, beam, aim in hall.fittings:
        luminaires.append(
            {
                "name": f"downlight_{len(luminaires)}",
                "pos": [round(x, 3), round(y, 3), round(z, 3)],
                "flux_lm": round(lumens),
                "beam_half_angle_deg": beam,
                "aim": [round(a, 4) for a in aim],
                "cct_k": cct,
            }
        )
    return {
        "daylight": {
            "sun_lux": SUN_LUX,
            "sun_direction": list(SUN_DIRECTION),
            "sky_lux": SKY_LUX,
        },
        "luminaires": luminaires,
    }


def patrol_route(hall: Hall, layout: dict, speed: float, turn_s: float) -> list[dict]:
    """Main landside aisle west to east, then serpentine through island aisles."""
    lanes = corridors(hall, layout)
    y_main, y_far, aisles = lanes["y_main"], lanes["y_far"], lanes["aisle_xs"]
    points = [(layout.get("route_start_x", -hall.length / 2 + 4), y_main)]
    for n, x in enumerate(aisles):
        near, far = (y_main, y_far) if n % 2 == 0 else (y_far, y_main)
        points += [(x, near), (x, far)]
    points.append((layout["route_end_x"], points[-1][1]))
    return _timed(points, speed, turn_s)


def _timed(
    points: list[tuple[float, float]], speed: float, turn_s: float
) -> list[dict]:
    waypoints: list[dict] = []
    t = 0.0
    yaw = math.degrees(
        math.atan2(points[1][1] - points[0][1], points[1][0] - points[0][0])
    )
    waypoints.append(
        {"t_s": 0.0, "x": points[0][0], "y": points[0][1], "yaw_deg": round(yaw, 2)}
    )
    for (ax, ay), (bx, by) in itertools.pairwise(points):
        heading = math.degrees(math.atan2(by - ay, bx - ax))
        turn = (heading - yaw + 180) % 360 - 180
        if abs(turn) > 1:
            t += turn_s * abs(turn) / 90
            yaw += turn
            waypoints.append(
                {"t_s": round(t, 3), "x": ax, "y": ay, "yaw_deg": round(yaw, 2)}
            )
        t += math.hypot(bx - ax, by - ay) / speed
        waypoints.append(
            {
                "t_s": round(t, 3),
                "x": round(bx, 3),
                "y": round(by, 3),
                "yaw_deg": round(yaw, 2),
            }
        )
    return waypoints


SHIRTS = [
    "0.80 0.20 0.20 1",
    "0.20 0.35 0.75 1",
    "0.95 0.95 0.92 1",
    "0.15 0.15 0.17 1",
    "0.90 0.70 0.15 1",
    "0.25 0.60 0.35 1",
    "0.55 0.30 0.60 1",
    "0.60 0.62 0.65 1",
]
TROUSERS = ["0.12 0.14 0.22 1", "0.20 0.20 0.20 1", "0.45 0.38 0.30 1"]
SKIN = ["0.95 0.80 0.68 1", "0.85 0.65 0.50 1", "0.62 0.44 0.32 1", "0.42 0.30 0.22 1"]


def dresser(rng: random.Random):
    def dress(name: str) -> dict:
        return {
            "name": name,
            "scale": round(rng.uniform(0.92, 1.08), 3),
            "shirt": rng.choice(SHIRTS),
            "trousers": rng.choice(TROUSERS),
            "skin": rng.choice(SKIN),
        }

    return dress


def place_people(hall: Hall, layout: dict, rng: random.Random) -> list[dict]:
    """Walkers loop beside each robot corridor; others queue at counters.

    Walkers keep to the landside side of the main aisle, the airside side of
    the far aisle and the west side of each island aisle, at least 1.5 m from
    the robot's centre line. Everyone on one loop walks at the same speed with
    equal spacing, so nobody meets.
    """
    lanes = corridors(hall, layout)
    xw, xe = lanes["x_west"], lanes["x_east"]
    # Landside of the main aisle and airside of the far aisle.
    y_a, y_b = lanes["y_main"] - 3.4, lanes["y_main"] - 1.8
    y_c, y_d = lanes["y_far"] + 1.8, lanes["y_far"] + 2.7
    x_far = layout["island_xs"][0] - 4
    loops = [
        ([[xw, y_a], [xe, y_a], [xe, y_b], [xw, y_b]], rng.randint(4, 8)),
        ([[x_far, y_c], [xe, y_c], [xe, y_d], [x_far, y_d]], rng.randint(2, 5)),
    ]
    y0, y1 = layout["island_y0"] + 1.0, layout["island_y0"] + hall.island_length - 1
    for x in lanes["aisle_xs"]:
        loops.append(
            (
                [[x - 3.2, y0], [x - 1.8, y0], [x - 1.8, y1], [x - 3.2, y1]],
                rng.randint(1, 3),
            )
        )

    dress = dresser(rng)
    actors: list[dict] = []
    for loop_index, (path, count) in enumerate(loops):
        perimeter = sum(
            math.dist(a, b) for a, b in zip(path, path[1:] + path[:1], strict=True)
        )
        speed = round(rng.uniform(1.0, 1.4), 2)
        start = rng.uniform(0, perimeter)
        for n in range(count):
            actor = dress(f"walker_{loop_index}_{n}")
            actor.update(
                kind="loop",
                path=path,
                speed=speed,
                offset_m=round(start + n * perimeter / count, 3),
            )
            actors.append(actor)

    y0 = layout["island_y0"]
    rows = maze_rows(hall)
    spots = list(_frange(y0 + 2.0, y0 + hall.island_length - 2.0, 0.9))
    for k, cx in enumerate(layout["island_xs"]):
        for side in (-1, 1):
            face = cx + side * COUNTER_FACE_M
            facing = 180.0 if side > 0 else 0.0
            # The served passenger stands 0.7 m from the desk.
            places = [
                (face + side * 0.7, y, facing)
                for y in rng.sample(counter_ys(hall, y0), rng.randint(1, 4))
            ]
            # Others wait in the maze lanes, facing along the lane.
            for front, back in itertools.pairwise(rows):
                lane_x = face + side * (front + back) / 2
                for y in rng.sample(spots, rng.randint(0, 4)):
                    places.append((lane_x, y, rng.choice([90.0, -90.0])))
            for n, (x, y, yaw) in enumerate(places):
                actor = dress(f"queue_{k}_{SIDE[side]}_{n}")
                actor.update(
                    kind="stand",
                    x=round(x, 3),
                    y=round(y, 3),
                    yaw_deg=yaw,
                    sway_seed=round(rng.uniform(0, 6.28), 3),
                )
                actors.append(actor)
    return actors


EVENT_TYPES = ("fall", "fight", "weapon")
FIGHT_S = 8.0
SEE_AHEAD_M = 8.0


def place_events(
    hall: Hall,
    layout: dict,
    waypoints: list[dict],
    kinds: list[str],
    rng: random.Random,
    dress,
) -> tuple[list[dict], list[dict]]:
    """Stage each event on its own straight stretch of the patrol.

    An event sits on the side of the corridor that walkers leave free: north
    of the landside aisle, south of the far aisle, east of an island aisle. It
    starts when the robot is about SEE_AHEAD_M away and approaching, so the
    camera can see it unfold. Fallers and fighters face along the corridor,
    so a fallen body lies along the aisle rather than into the counters.
    """
    lanes = corridors(hall, layout)
    stretches = []
    for a, b in itertools.pairwise(waypoints):
        length = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        if length >= 18:
            stretches.append((a, b, length))
    if len(stretches) < len(kinds):
        raise ValueError(
            f"{len(kinds)} events need as many straight stretches of 18 m; this "
            f"route has {len(stretches)}. Use more islands or fewer events."
        )
    chosen = rng.sample(stretches, len(kinds))
    chosen.sort(key=lambda stretch: stretch[0]["t_s"])
    events, actors = [], []
    for index, (kind, (a, b, length)) in enumerate(zip(kinds, chosen, strict=True)):
        along = rng.uniform(0.55, 0.85) * length
        ux, uy = (b["x"] - a["x"]) / length, (b["y"] - a["y"]) / length
        pass_s = a["t_s"] + (b["t_s"] - a["t_s"]) * along / length
        start_s = round(
            max(a["t_s"], pass_s - SEE_AHEAD_M / (length / (b["t_s"] - a["t_s"]))), 2
        )
        x, y = a["x"] + ux * along, a["y"] + uy * along
        if abs(uy) < 0.5 and abs(y - lanes["y_main"]) < 1:
            y += 2.3
        elif abs(uy) < 0.5:
            y -= 1.6
        else:
            x += 2.5
        facing = math.degrees(math.atan2(uy, ux)) + rng.choice([0.0, 180.0])
        names = []
        if kind == "fight":
            fx, fy = (
                0.45 * math.cos(math.radians(facing)),
                0.45 * math.sin(math.radians(facing)),
            )
            for n, (sign, phase) in enumerate([(-1, 0.0), (1, math.pi)]):
                actor = dress(f"event_{index}_fight_{n}")
                actor.update(
                    kind="stand",
                    x=round(x + sign * fx, 3),
                    y=round(y + sign * fy, 3),
                    yaw_deg=facing if sign < 0 else facing + 180.0,
                    sway_seed=0.0,
                    event={
                        "type": "fight",
                        "start_s": start_s,
                        "end_s": start_s + FIGHT_S,
                        "phase": phase,
                    },
                )
                actors.append(actor)
                names.append(actor["name"])
            end_s = start_s + FIGHT_S
        else:
            actor = dress(f"event_{index}_{kind}")
            actor.update(
                kind="stand",
                x=round(x, 3),
                y=round(y, 3),
                yaw_deg=facing,
                sway_seed=0.0,
            )
            if kind == "fall":
                actor["event"] = {"type": "fall", "start_s": start_s, "duration_s": 1.0}
                end_s = waypoints[-1]["t_s"]
            else:
                actor["event"] = {"type": "weapon"}
                actor["knife"] = True
                start_s, end_s = 0.0, waypoints[-1]["t_s"]
            actors.append(actor)
            names.append(actor["name"])
        events.append(
            {
                "type": kind,
                "actors": names,
                "start_s": start_s,
                "end_s": round(end_s, 2),
                "x": round(x, 3),
                "y": round(y, 3),
                "robot_passes_s": round(pass_s, 2),
            }
        )
    return events, actors


def _frange(start: float, stop: float, step: float):
    value = start
    while value < stop:
        yield value
        value += step


class Scene(Protocol):
    """The static hall a scenario plays in.

    hall() sizes it; build() adds its objects to the hall and returns its
    navigation annotations, which are all the scenario reads: island_xs and
    island_y0 (where islands, counters and queues are), y_main (the landside
    aisle's centre line), optionally y_far (the far aisle's), x_east (where
    patrols and walkers turn back), route_end_x (where the patrol ends) and
    optionally route_start_x (where it starts; default the hall's west end).
    ceiling_z() says where a ceiling luminaire at (x, y) mounts, or None
    where the roof is open to the sky.
    """

    name: str

    def hall(self, rng: random.Random) -> Hall: ...

    def build(self, hall: Hall, rng: random.Random) -> dict: ...

    def ceiling_z(self, hall: Hall, x: float, y: float) -> float | None: ...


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


def generate(
    out: Path,
    seed: int = 0,
    scene: Scene | None = None,
    speed: float = 1.2,
    max_seconds: float | None = None,
    events: tuple[str, ...] = EVENT_TYPES,
) -> dict:
    """Write layout.json, route, people and events; return the report.

    The scene builds the hall (default: a seeded GeneratedScene); the seed
    then places people and events in it.
    """
    scene = scene or GeneratedScene()
    rng = random.Random(seed)
    hall = scene.hall(rng)
    layout = scene.build(hall, rng)
    waypoints = patrol_route(hall, layout, speed, turn_s=1.5)
    if max_seconds is not None:
        waypoints = [w for w in waypoints if w["t_s"] <= max_seconds]
    # People draw from their own stream, so adding them leaves the hall and
    # route of an existing seed unchanged.
    actors = place_people(hall, layout, random.Random(f"{seed}-people"))
    events_rng = random.Random(f"{seed}-events")
    staged, event_actors = place_events(
        hall, layout, waypoints, list(events), events_rng, dresser(events_rng)
    )
    actors += event_actors
    out.mkdir(parents=True, exist_ok=True)
    layout_doc = {
        "schema": LAYOUT_SCHEMA,
        "version": LAYOUT_VERSION,
        "name": f"{scene.name}-{seed}",
        "seed": seed,
        "hall": {"length": hall.length, "depth": hall.depth, "height": hall.height},
        "objects": hall.objects,
        # Its own stream, so lighting leaves the hall, people and route alone.
        "lights": light_hall(hall, random.Random(f"{seed}-lights"), scene),
    }
    (out / "layout.json").write_text(json.dumps(layout_doc, indent=1) + "\n")
    (out / "people.json").write_text(json.dumps({"actors": actors}, indent=2) + "\n")
    (out / "events.json").write_text(json.dumps({"events": staged}, indent=2) + "\n")
    route = {
        "camera_height_m": 0.66,
        "camera_pitch_deg": 15,
        "speed_m_s": speed,
        "waypoints": waypoints,
    }
    (out / "route.json").write_text(json.dumps(route, indent=2) + "\n")
    report = {
        "seed": seed,
        "islands": hall.islands,
        "hall_length_m": hall.length,
        "counter_pitch_m": hall.counter_pitch,
        "queue_depth_m": hall.queue_depth,
        "aisle_width_m": hall.aisle_width,
        "objects": len(hall.objects),
        "people": len(actors),
        "events": [e["type"] for e in staged],
        "route_s": waypoints[-1]["t_s"],
        "bounds_min_m": [-hall.length / 2 - 0.4, -0.2, -0.1],
        "bounds_max_m": [hall.length / 2 + 0.4, hall.depth + 0.2, hall.height + 0.2],
    }
    (out / "scene.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--length",
        type=float,
        help="hall length along X (m; default: fits the islands)",
    )
    parser.add_argument(
        "--depth", type=float, default=60.0, help="hall depth along Y (m)"
    )
    parser.add_argument(
        "--islands", type=int, help="check-in islands (default: seeded, 4-6)"
    )
    parser.add_argument("--speed", type=float, default=1.2, help="patrol speed (m/s)")
    parser.add_argument(
        "--max-seconds", type=float, help="truncate the route to this duration"
    )
    parser.add_argument(
        "--events",
        default=",".join(EVENT_TYPES),
        help="comma-separated events to stage (fall, fight, weapon), or none",
    )
    args = parser.parse_args()
    events = () if args.events == "none" else tuple(args.events.split(","))
    unknown = set(events) - set(EVENT_TYPES)
    if unknown:
        parser.error(f"unknown events {sorted(unknown)}; choose from {EVENT_TYPES}")
    report = generate(
        args.out,
        args.seed,
        GeneratedScene(args.length, args.depth, args.islands),
        args.speed,
        args.max_seconds,
        events,
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
