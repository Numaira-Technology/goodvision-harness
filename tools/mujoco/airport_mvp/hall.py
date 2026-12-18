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
# The semantic classes a part may declare (assets/kit.py): data in layout.json
# and the world recording, never inferred by readers. A new kind of element
# adds its class here.
SEMANTIC_CLASSES = frozenset(
    {
        "baggage_belt", "baggage_scale", "beam", "bin", "bulkhead",
        "ceiling", "ceiling_slat", "checkin_counter", "column", "display",
        "door", "elevator", "floor", "glass_facade", "ground",
        "information_desk", "kiosk", "led_screen", "luminaire", "luggage", "monitor",
        "partition", "pillar", "plant", "planter", "queue_belt", "railing",
        "rock", "roof", "seat", "security_gate", "shopfront", "sign",
        "skylight", "stanchion", "wall", "xray_machine",
    }
)  # fmt: skip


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
    # The check-in island every island of the hall is an instance of
    # (assets.CheckinIsland), when the scene has decided it.
    island: object | None = None
    objects: list[dict] = field(default_factory=list)
    # Luminaires a scene fits itself, besides the ceiling grid: (x, y, z) of
    # the lamp, its flux in lumens, its beam's half angle in degrees and the
    # direction its beam's axis points.
    fittings: list[tuple[tuple, float, float, tuple]] = field(default_factory=list)

    @property
    def island_pitch(self) -> float:
        """Centre to centre: two counter rows, two queues and the aisle."""
        face = getattr(self.island, "counter_face_m", COUNTER_FACE_M)
        return 2 * face + 2 * self.queue_depth + self.aisle_width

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
        *,
        cls: str,
    ) -> None:
        """cls: the part's semantic class (SEMANTIC_CLASSES).

        screen: what the box's -y face shows (screen_content.image's spec,
        plus u0 and u1, the slice of the picture it shows); the box's colour
        stays for readers that draw no pictures."""
        self._add(name, cls, "box", centre, half, material, color, yaw_deg, euler_deg)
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
        *,
        cls: str,
    ) -> None:
        centre = (x, y, z0 + height / 2)
        size = (radius, height / 2)
        self._add(name, cls, "cylinder", centre, size, material, color, 0.0)

    def ellipsoid(
        self,
        name: str,
        centre,
        radii,
        material: str,
        color: str | None = None,
        yaw_deg: float = 0.0,
        *,
        cls: str,
        pitch_deg: float = 0.0,
    ) -> None:
        """Pitch the local long axis about Y before turning it about Z."""
        euler = (0.0, pitch_deg, yaw_deg) if pitch_deg else None
        self._add(
            name, cls, "ellipsoid", centre, radii, material, color, yaw_deg, euler
        )

    def strut(
        self,
        name: str,
        start,
        end,
        radius: float,
        material: str,
        color: str | None = None,
        *,
        cls: str,
    ) -> None:
        """A cylinder from start to end, at any angle."""
        d = [b - a for a, b in zip(start, end, strict=True)]
        length = math.sqrt(sum(v * v for v in d))
        tilt = math.degrees(math.acos(d[2] / length))
        heading = math.degrees(math.atan2(d[1], d[0]))
        centre = [(a + b) / 2 for a, b in zip(start, end, strict=True)]
        self._add(
            name,
            cls,
            "cylinder",
            centre,
            (radius, length / 2),
            material,
            color,
            0.0,
            (0.0, round(tilt, 3), round(heading, 3)),
        )

    def _add(
        self, name, cls, shape, centre, size, material, color, yaw_deg, euler_deg=None
    ) -> None:
        if cls not in SEMANTIC_CLASSES:
            raise ValueError(
                f"{name}: unknown semantic class {cls!r}; use one of "
                "hall.SEMANTIC_CLASSES or add the new class there"
            )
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
            "class": cls,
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


def counter_offsets(length: float, pitch: float) -> list[float]:
    """Desk centres from an island's landside end; each desk has its bag
    scale on its +Y side."""
    return list(frange(1.5, length - 1.5, pitch))


def maze_offsets(queue_depth: float) -> list[float]:
    """Stanchion rows' distances from the counter face, the front row first."""
    lanes = max(2, round((queue_depth - SERVICE_ZONE_M) / LANE_M))
    lane = (queue_depth - SERVICE_ZONE_M) / lanes
    return [queue_depth - n * lane for n in range(lanes + 1)]


def maze_rows(hall: Hall) -> list[float]:
    """The hall's islands' stanchion rows' distances from the counter face."""
    return maze_offsets(hall.queue_depth)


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

    A scene with operating states also has operate(hall, layout, profile,
    seed), which fits them and returns the controls, and aim_sun(daylight,
    controls). scenario.generate refuses a profile for a scene without them.
    """

    name: str

    def hall(self, rng: random.Random) -> Hall: ...

    def build(self, hall: Hall, rng: random.Random, variation) -> dict: ...

    def ceiling_z(self, hall: Hall, x: float, y: float) -> float | None: ...
