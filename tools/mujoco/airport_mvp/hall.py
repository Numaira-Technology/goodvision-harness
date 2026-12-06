"""The hall: its size and its objects, each a primitive with a semantic class
and a material, in the units and axes every module shares.

Axes: +X along the hall (landside entrance at -X), +Y from the landside
facade (y = 0) toward airside, +Z up. Units are metres. A Scene (a layout
recipe: layouts/generated.py, layouts/xiangan_t1.py) fills a Hall by placing
assets (assets/); scenario.py plays people, events and the patrol in it.
Needs only the standard library.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Protocol

import materials

DOWN = (0.0, 0.0, -1.0)  # a luminaire's aim unless the scene says otherwise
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


def _unit(v) -> tuple[float, float, float]:
    length = math.sqrt(sum(c * c for c in v))
    if length == 0:
        raise ValueError("a luminaire's aim needs a direction, not (0, 0, 0)")
    return tuple(c / length for c in v)


def counter_ys(hall: Hall, island_y0: float) -> list[float]:
    """Desk centres along an island; each desk has its bag scale on its +Y side."""
    end = island_y0 + hall.island_length - 1.5
    return list(frange(island_y0 + 1.5, end, hall.counter_pitch))


def maze_rows(hall: Hall) -> list[float]:
    """Stanchion rows' distances from the counter face, the front row first."""
    lanes = max(2, round((hall.queue_depth - SERVICE_ZONE_M) / LANE_M))
    lane = (hall.queue_depth - SERVICE_ZONE_M) / lanes
    return [hall.queue_depth - n * lane for n in range(lanes + 1)]


def frange(start: float, stop: float, step: float):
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
