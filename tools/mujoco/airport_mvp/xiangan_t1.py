"""Xiamen Xiang'an T1's departure hall, built from public photos.

The scene the customer will recognise: six check-in islands of 23 counters,
each under a 360-degree LED ring, either side of the dragon-boat skylight that
runs down the hall's middle to the domestic security entrance. Everything here
comes from xiangan-t1-survey-20261205.md, where each figure is marked stated,
measured from photos or assumed; replace them with the drawings when we get
them. The geometry is fixed; the seed only places people and events and picks
the lights' colour temperature.

    python tools/mujoco/airport_mvp/xiangan_t1.py --seed 7 \
        --out outputs/mujoco/xiangan-7

Writes the same files as generate_terminal.py, which plays the scenario.
Axes as there: +X along the hall, +Y from the landside facade (y = 0) toward
airside, +Z up, metres. The boat's axis is x = 0.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import generate_terminal as terminal
from generate_terminal import COUNTER_FACE_M, SIDE, Hall

ISLANDS = 6  # stated
COUNTERS = 23  # per island, stated (138 in all); 12 on the west row, 11 east
COUNTER_PITCH_M = 2.2  # survey of Chinese halls; consistent with photo 37
QUEUE_DEPTH_M = 5.5
AISLE_WIDTH_M = 8.5
ISLAND_LENGTH_M = 29.0  # holds 12 counters at COUNTER_PITCH_M
ISLAND_Y0 = 18.0  # leaves room for the end pod and kiosks off the main aisle
Y_MAIN = 8.0
# The boat's concourse between islands C and D: wider than an island aisle,
# room for its tree columns and planters.
CENTRE_GAP_M = 36.0
HALL = {"length": 180.0, "depth": 66.0, "height": 16.0}  # assumed

WHITE = "0.93 0.93 0.92 1"
SIGN_BLACK = "0.10 0.11 0.12 1"
SIGN_GREEN = "0.10 0.65 0.30 1"  # departures and check-in pictograms
QUEUE_BELT_BLUE = "0.12 0.20 0.45 1"
# Ring content, as average colour: Xiamen Air blue, welcome text on white,
# China Southern's sky blue and scenic pictures.
RING_COLOURS = (
    "0.10 0.35 0.80 1",
    "0.85 0.90 0.97 1",
    "0.35 0.65 0.90 1",
    "0.55 0.45 0.75 1",
)
RING_Z = (4.0, 5.0)  # measured: about 2.3 and 0.6 adult heights in photo 284
RING_FASCIA_M = 0.4  # white band above the screen
RING_BACK_M = 0.08  # the ring's dark structure behind the screen
RING_SCREEN_M = 0.02
ISLAND_LETTERS = "ABCDEF"  # west to east; assumed, the photos show A-C west
RING_MARGIN_M = 0.6  # outside the counters' bulkheads
RING_END_SEGMENTS = 9
POD_RADIUS_M = 2.6  # measured: about 6 m across in photos 36 and 47
POD_WALL_RADIUS_M = 1.6
KIOSKS_PER_SIDE = 4  # either side of the pod
KIOSK_PITCH_M = 1.0  # measured in photo 39

BOAT_Y = (3.0, 63.0)  # landside facade to security
BOAT_HALF_WIDTH_M = 12.0
BOAT_LOUVRES = 602  # stated: 301 a side
BOAT_DEEPEST_M = 8.0  # below the ceiling at mid-length; assumed
BOAT_SHALLOWEST_M = 2.0  # at the ends
OARS_PER_SIDE = 13  # stated: strip skylights each side
# Louvre half thickness along the axis and half depth: 4 x 8 cm at 0.2 m
# pitch leaves gaps for the skylight to show through, as in photo 283.
LOUVRE_HALF = (0.02, 0.04)
SPINE_HALF_M = 0.6  # the white spine under the keel skylight
SPINE_DROP_M = 0.6
OAR_LENGTH_M = 16.0
STRIP_OFFSET_M = 5.0  # louvred strip skylights either side of an island aisle
STRIP_WIDTH_M = 2.4
TREE_COLUMN_X = 7.0
TREE_COLUMN_YS = (14.0, 26.0, 38.0)
TREE_SPLIT = 0.45  # of the ceiling height: the branches open low (photo 279)
PALM_HEIGHT_M = 4.5
PALM_FRONDS = 8

SECURITY_Y = 58.0
E_GATES = 8
E_GATE_PITCH_M = 3.0


@dataclass
class XiangAnScene:
    name: str = "xiangan-t1"

    def hall(self, rng: random.Random) -> Hall:
        return Hall(
            length=HALL["length"],
            depth=HALL["depth"],
            height=HALL["height"],
            islands=ISLANDS,
            island_length=ISLAND_LENGTH_M,
            counter_pitch=COUNTER_PITCH_M,
            queue_depth=QUEUE_DEPTH_M,
            aisle_width=AISLE_WIDTH_M,
        )

    def build(self, hall: Hall, rng: random.Random) -> dict:
        island_xs = island_positions(hall)
        shell(hall)
        boat(hall)
        for k, cx in enumerate(island_xs):
            island(hall, k, cx)
        ceiling_strips(hall, island_xs)
        columns(hall, island_xs)
        security(hall)
        signs_and_planters(hall, island_xs)
        east = hall.length / 2 - 6
        return {
            "island_xs": island_xs,
            "island_y0": ISLAND_Y0,
            "y_main": Y_MAIN,
            "x_east": east,
            "route_end_x": east - 2,
        }


SCENE = XiangAnScene()


def island_positions(hall: Hall) -> list[float]:
    """Islands A-C west of the boat, D-F east, one island pitch apart."""
    half = ISLANDS // 2
    west = [-CENTRE_GAP_M / 2 - n * hall.island_pitch for n in range(half)]
    return sorted(west) + [-x for x in reversed(sorted(west))]


def shell(hall: Hall) -> None:
    L, D, H = hall.length, hall.depth, hall.height
    hall.box("floor", (0, D / 2, -0.05), (L / 2, D / 2, 0.05), "stone_floor")
    hall.box("ceiling", (0, D / 2, H + 0.1), (L / 2, D / 2, 0.1), "ceiling")
    for name, y in (("facade_landside", -0.1), ("facade_airside", D + 0.1)):
        hall.box(
            name, (0, y, H / 2), (L / 2, 0.1, H / 2), "glass", "0.55 0.70 0.80 0.35"
        )
    hall.box("wall_west", (-L / 2 - 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall")
    hall.box("wall_east", (L / 2 + 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall")
    for index, x in enumerate(range(int(-L / 2 + 12), int(L / 2), 24)):
        hall.box(f"entrance_{index}", (x, 0.15, 1.6), (2.0, 0.05, 1.6), "door")


def _boat_edge(t: float) -> tuple[float, float, float]:
    """Half width, y and bottom depth below the ceiling, at t in [0, 1]."""
    s = math.sin(math.pi * t)
    half = 1.5 + (BOAT_HALF_WIDTH_M - 1.5) * s**0.5
    y = BOAT_Y[0] + t * (BOAT_Y[1] - BOAT_Y[0])
    depth = BOAT_SHALLOWEST_M + (BOAT_DEEPEST_M - BOAT_SHALLOWEST_M) * s**0.8
    return half, y, depth


def _hull_z(hall: Hall, x: float, t: float) -> float:
    """Height of the hull's underside at |x| from the axis, at t along it."""
    half, _, depth = _boat_edge(t)
    f = min(1.0, max(0.0, (abs(x) - SPINE_HALF_M) / (half - SPINE_HALF_M)))
    return hall.height - SPINE_DROP_M - f * (depth - SPINE_DROP_M)


def boat(hall: Hall) -> None:
    """同舟竞渡: an upturned hull of wood-grain louvres (photos 273, 283, 475).

    A white spine runs down the axis under the keel skylight. Each louvre
    runs across the boat, from the spine down to the gunwale: the gunwales
    bow out to mid-length and sweep up toward the ends, so the louvres'
    lower ends trace the hull. White frames cross it at the oars, and 13
    strip skylights, the oars, reach out from each side.
    """
    H = hall.height
    length = BOAT_Y[1] - BOAT_Y[0]
    hall.box(
        "boat_spine",
        (0, sum(BOAT_Y) / 2, H - SPINE_DROP_M / 2),
        (SPINE_HALF_M, length / 2, SPINE_DROP_M / 2),
        "plaster",
        WHITE,
    )
    per_side = BOAT_LOUVRES // 2
    frames = {
        round((k + 1) * per_side / (OARS_PER_SIDE + 1)) for k in range(OARS_PER_SIDE)
    }
    for side in (-1, 1):
        for n in range(per_side):
            t = (n + 0.5) / per_side
            half, y, depth = _boat_edge(t)
            run, drop = half - SPINE_HALF_M, depth - SPINE_DROP_M
            tilt = math.degrees(math.atan2(drop, run))
            centre = (side * (SPINE_HALF_M + run / 2), y, H - SPINE_DROP_M - drop / 2)
            span = math.hypot(run, drop) / 2
            rotation = (0.0, round(tilt, 3), 0.0 if side > 0 else 180.0)
            hall.box(
                f"boat_louvre_{SIDE[side]}_{n}",
                centre,
                (span, LOUVRE_HALF[0], LOUVRE_HALF[1]),
                "wood_slat",
                euler_deg=rotation,
            )
            if n in frames:
                hall.box(
                    f"boat_frame_{SIDE[side]}_{n}",
                    (centre[0], y, centre[2] + 0.2),
                    (span, 0.08, 0.15),
                    "plaster",
                    WHITE,
                    euler_deg=rotation,
                )
    n = 0
    hall.box(
        f"skylight_{n}",
        (0, sum(BOAT_Y) / 2, H - 0.05),
        (BOAT_HALF_WIDTH_M, (BOAT_Y[1] - BOAT_Y[0]) / 2 - 4, 0.02),
        "skylight",
    )
    for side in (-1, 1):
        for k in range(OARS_PER_SIDE):
            t = (k + 1) / (OARS_PER_SIDE + 1)
            half, y, _ = _boat_edge(t)
            n += 1
            hall.box(
                f"skylight_{n}",
                (side * (half + OAR_LENGTH_M / 2), y, H - 0.05),
                (OAR_LENGTH_M / 2, 0.6, 0.02),
                "skylight",
            )


def ceiling_strips(hall: Hall, island_xs: list[float]) -> None:
    """Louvred strip skylights in pairs over each island aisle (photos 36, 285)."""
    n = 1 + 2 * OARS_PER_SIDE  # after the boat's keel and oars
    for a, b in itertools.pairwise(island_xs):
        mid = (a + b) / 2
        if abs(mid) < BOAT_HALF_WIDTH_M:
            continue
        for dx in (-STRIP_OFFSET_M, STRIP_OFFSET_M):
            hall.box(
                f"skylight_{n}",
                (mid + dx, ISLAND_Y0 + ISLAND_LENGTH_M / 2, hall.height - 0.05),
                (STRIP_WIDTH_M / 2, ISLAND_LENGTH_M / 2 + 4, 0.02),
                "skylight",
            )
            n += 1


def island(hall: Hall, k: int, cx: float) -> None:
    """Counters either side of a white spine, the pod, kiosks and the ring."""
    y0, span = ISLAND_Y0, ISLAND_LENGTH_M
    cy = y0 + span / 2
    hall.box(f"island_{k}_belt", (cx, cy, 0.35), (0.6, span / 2, 0.35), "rubber")
    hall.box(
        f"island_{k}_backboard", (cx, cy, 1.9), (0.15, span / 2, 1.9), "panel", WHITE
    )
    for side in (-1, 1):
        face = cx + side * COUNTER_FACE_M
        hall.box(
            f"island_{k}_bulkhead_{SIDE[side]}",
            (face - side * 0.5, cy, 3.05),
            (0.5, span / 2, 0.35),
            "panel",
            WHITE,
        )
        ys = terminal.counter_ys(hall, y0)
        if side > 0:
            ys = ys[: COUNTERS - len(ys)]
        for n, y in enumerate(ys):
            _counter(hall, k, side, n, face, y)
        _queue(hall, k, side, face)
    hall.cylinder(f"island_{k}_pod", cx, y0 - 0.5, POD_RADIUS_M, 1.1, "laminate", WHITE)
    hall.cylinder(
        f"island_{k}_pod_wall", cx, y0 - 0.5, POD_WALL_RADIUS_M, 2.6, "plaster", WHITE
    )
    n = 0
    for side in (-1, 1):
        for i in range(KIOSKS_PER_SIDE):
            x = cx + side * (POD_RADIUS_M + 1.2 + i * KIOSK_PITCH_M)
            _kiosk(hall, k, n, x, y0 - 1.0)
            n += 1
    hall.box(
        f"island_{k}_totem",
        (cx - POD_RADIUS_M - 1.2 - KIOSKS_PER_SIDE * KIOSK_PITCH_M, y0 - 1.0, 1.25),
        (0.3, 0.08, 1.25),
        "sign",
        SIGN_BLACK,
    )
    ring(hall, k, cx)


def _counter(hall: Hall, k: int, side: int, n: int, face: float, y: float) -> None:
    s = SIDE[side]
    hall.box(
        f"island_{k}_desk_{s}_{n}",
        (face - side * 0.9, y, 0.53),
        (0.9, 0.55, 0.53),
        "laminate",
        WHITE,
    )
    hall.box(
        f"island_{k}_scale_{s}_{n}",
        (face - side * 0.45, y + 0.97, 0.18),
        (0.45, 0.4, 0.18),
        "rubber",
    )
    hall.box(
        f"island_{k}_screen_{s}_{n}",
        (face - side * 1.5, y, 1.25),
        (0.03, 0.25, 0.18),
        "screen",
    )
    hall.box(
        f"island_{k}_display_{s}_{n}",
        (face - side * 0.05, y, 2.45),
        (0.04, 0.45, 0.25),
        "display",
    )
    # Light-oak posts between counter positions, desk line to bulkhead.
    hall.box(
        f"island_{k}_oak_{s}_{n}",
        (face - side * 1.75, y + COUNTER_PITCH_M / 2, 1.35),
        (0.15, 0.15, 1.35),
        "oak",
    )


def _queue(hall: Hall, k: int, side: int, face: float) -> None:
    s = SIDE[side]
    y0, span = ISLAND_Y0, ISLAND_LENGTH_M
    posts = list(terminal._frange(y0 + 1, y0 + span - 0.9, 2.0))
    for r, offset in enumerate(terminal.maze_rows(hall)):
        qx = face + side * offset
        for n, y in enumerate(posts):
            hall.cylinder(f"island_{k}_post_{s}_{r}_{n}", qx, y, 0.035, 1.0, "steel")
        y_a, y_b = posts[0], posts[-1]
        if r % 2 == 0:
            y_a += 2.0
        else:
            y_b -= 2.0
        hall.box(
            f"island_{k}_tape_{s}_{r}",
            (qx, (y_a + y_b) / 2, 0.95),
            (0.01, (y_b - y_a) / 2, 0.03),
            "fabric",
            QUEUE_BELT_BLUE,
        )


def _kiosk(hall: Hall, k: int, n: int, x: float, y: float) -> None:
    """A slim white kiosk, its screen tilted back toward the passenger."""
    hall.box(
        f"island_{k}_kiosk_{n}", (x, y, 0.75), (0.25, 0.2, 0.75), "laminate", WHITE
    )
    hall.box(
        f"island_{k}_kiosk_screen_{n}",
        (x, y - 0.22, 1.3),
        (0.2, 0.015, 0.15),
        "led_screen",
        "0.55 0.75 0.95 1",
        euler_deg=(-25.0, 0.0, 0.0),
    )


def ring(hall: Hall, k: int, cx: float) -> None:
    """The 360-degree LED ring: a stadium round the island and its pod.

    Segments run counter-clockwise seen from above, each yawed along its
    tangent, so a segment's -y face looks out and +x runs on round the ring:
    one picture wraps the whole ring, read left to right from outside. A
    dark back panel hides the inner face.
    """
    half_w = COUNTER_FACE_M + RING_MARGIN_M
    ya = ISLAND_Y0 - 0.5  # landside arc centre: the pod's
    yb = ISLAND_Y0 + ISLAND_LENGTH_M - half_w + 0.4
    z0, z1 = RING_Z
    side = (yb - ya) / 2
    chord = 2 * half_w * math.sin(math.pi / (2 * RING_END_SEGMENTS))
    segments = [((cx + half_w, (ya + yb) / 2), side, 90.0)]  # east, going north
    for yc, start in ((yb, 0.0), (ya, math.pi)):
        for i in range(RING_END_SEGMENTS):
            angle = start + math.pi * (i + 0.5) / RING_END_SEGMENTS
            point = (cx + half_w * math.cos(angle), yc + half_w * math.sin(angle))
            segments.append((point, chord / 2, math.degrees(angle) + 90))
        if yc == yb:
            segments.append(((cx - half_w, (ya + yb) / 2), side, -90.0))  # west
    perimeter = sum(2 * half_len for _, half_len, _ in segments)
    letter = ISLAND_LETTERS[k]
    s = 0.0
    for n, ((x, y), half_len, heading) in enumerate(segments):
        out = (math.sin(math.radians(heading)), -math.cos(math.radians(heading)))
        yaw = round(heading, 3)
        hall.box(
            f"island_{k}_ring_back_{n}",
            (x, y, (z0 + z1) / 2),
            (half_len, RING_BACK_M / 2, (z1 - z0) / 2),
            "sign",
            SIGN_BLACK,
            yaw_deg=yaw,
        )
        offset = (RING_BACK_M + RING_SCREEN_M) / 2
        hall.box(
            f"island_{k}_ring_{n}",
            (x + offset * out[0], y + offset * out[1], (z0 + z1) / 2),
            (half_len, RING_SCREEN_M / 2, (z1 - z0) / 2),
            "led_screen",
            RING_COLOURS[(n + k) % len(RING_COLOURS)],
            yaw_deg=yaw,
            screen={
                "content": "ring",
                "label": letter,
                "width_m": round(perimeter, 3),
                "height_m": z1 - z0,
                "u0": round(s / perimeter, 6),
                "u1": round((s + 2 * half_len) / perimeter, 6),
            },
        )
        s += 2 * half_len
        hall.box(
            f"island_{k}_ring_fascia_{n}",
            (x, y, z1 + RING_FASCIA_M / 2),
            (half_len, 0.06, RING_FASCIA_M / 2),
            "panel",
            WHITE,
            yaw_deg=yaw,
        )
    # The island's letter on a black cube above the landside arc.
    hall.box(
        f"island_{k}_letter",
        (cx, ya - half_w, 6.0),
        (0.6, 0.6, 0.6),
        "sign",
        SIGN_BLACK,
    )
    hall.box(
        f"island_{k}_letter_face",
        (cx, ya - half_w - 0.62, 6.0),
        (0.5, 0.02, 0.5),
        "display",
        SIGN_GREEN,
        screen={"content": "letter", "label": letter, "width_m": 1.0, "height_m": 1.0},
    )


def columns(hall: Hall, island_xs: list[float]) -> None:
    """White cylinders on the island lines; tree columns under the boat."""
    for i, x in enumerate(island_xs):
        for j, y in enumerate(terminal._frange(18.0, hall.depth, 18.0)):
            hall.cylinder(f"column_{i}_{j}", x, y, 0.5, hall.height, "plaster", WHITE)
    for j, y in enumerate(TREE_COLUMN_YS):
        for i, x in (
            (len(island_xs), -TREE_COLUMN_X),
            (len(island_xs) + 1, TREE_COLUMN_X),
        ):
            t = (y - BOAT_Y[0]) / (BOAT_Y[1] - BOAT_Y[0])
            terminal.flower_column(
                hall, f"column_{i}_{j}", x, y, TREE_SPLIT, _hull_z(hall, x, t)
            )


def security(hall: Hall) -> None:
    """Domestic security at the boat's far end: e-gates under a welcome banner."""
    x0 = -(E_GATES - 1) * E_GATE_PITCH_M / 2
    for n in range(E_GATES):
        x = x0 + n * E_GATE_PITCH_M
        for s, dx in (("l", -0.45), ("r", 0.45)):
            hall.box(
                f"gate_{n}_{s}",
                (x + dx, SECURITY_Y, 0.5),
                (0.12, 0.7, 0.5),
                "laminate",
                WHITE,
            )
        hall.box(
            f"gate_{n}_top",
            (x - 0.45, SECURITY_Y - 0.55, 1.35),
            (0.04, 0.04, 0.35),
            "steel",
        )
    width = E_GATES * E_GATE_PITCH_M / 2 + 2
    hall.box(
        "security_banner",
        (0, SECURITY_Y + 0.5, 5.2),
        (width, 0.08, 1.2),
        "led_screen",
        "0.80 0.88 0.97 1",
        screen={"content": "banner", "width_m": 2 * width, "height_m": 2.4},
    )
    for n, x in enumerate((-6.0, -2.0, 2.0, 6.0)):
        hall.box(f"xray_{n}", (x, SECURITY_Y + 4.0, 0.65), (0.55, 2.2, 0.65), "machine")
    hall.box(
        "security_screen",
        (0, SECURITY_Y + 7.0, 2.0),
        (width, 0.2, 2.0),
        "wall",
        "0.92 0.92 0.92 1",
    )
    # The dock wall: carved granite blocks, planted on top, flanking security.
    for side, s in ((-1, "w"), (1, "e")):
        hall.box(
            f"wall_dock_{s}",
            (side * (width + 7), SECURITY_Y + 1.5, 1.75),
            (6.0, 1.0, 1.75),
            "granite_wall",
        )


def signs_and_planters(hall: Hall, island_xs: list[float]) -> None:
    """Black overhead signs with green pictograms; palms in white beds."""
    n = 0
    for x in terminal._frange(-hall.length / 2 + 15, hall.length / 2 - 10, 22):
        hall.box(
            f"wayfinding_{n}", (x, 10.0, 4.6), (2.5, 0.08, 0.45), "sign", SIGN_BLACK
        )
        hall.box(
            f"wayfinding_icon_{n}",
            (x - 2.0, 9.9, 4.6),
            (0.3, 0.02, 0.3),
            "display",
            SIGN_GREEN,
        )
        n += 1
    for n, (x, y) in enumerate(((-6.0, 20.0), (6.0, 20.0), (-6.0, 32.0), (6.0, 32.0))):
        hall.cylinder(f"planter_{n}", x, y, 1.4, 0.6, "laminate", WHITE)
        palm(hall, n, x, y)
    for n in range(10):
        hall.cylinder(
            f"bin_{n}",
            -hall.length / 2 + 10 + n * 17,
            3.0,
            0.25,
            0.9,
            "steel",
            "0.35 0.35 0.37 1",
        )


def palm(hall: Hall, n: int, x: float, y: float) -> None:
    """Shrubs in a white bed under a palm: a trunk and a crown of fronds."""
    hall.cylinder(f"plant_{n}", x, y, 1.2, 0.5, "leaf", z0=0.6)
    hall.cylinder(f"plant_{n}_trunk", x, y, 0.15, PALM_HEIGHT_M, "bark", z0=0.6)
    top = 0.6 + PALM_HEIGHT_M
    droop, reach = 25.0, 1.3  # degrees below horizontal, half a frond's length
    for i in range(PALM_FRONDS):
        heading = 360.0 * i / PALM_FRONDS
        h, d = math.radians(heading), math.radians(droop)
        hall.box(
            f"plant_{n}_frond_{i}",
            (
                x + reach * math.cos(d) * math.cos(h),
                y + reach * math.cos(d) * math.sin(h),
                top - reach * math.sin(d),
            ),
            (reach, 0.22, 0.02),
            "leaf",
            euler_deg=(0.0, droop, heading),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1.2, help="patrol speed (m/s)")
    parser.add_argument(
        "--max-seconds", type=float, help="truncate the route to this duration"
    )
    parser.add_argument(
        "--events",
        default=",".join(terminal.EVENT_TYPES),
        help="comma-separated events to stage (fall, fight, weapon), or none",
    )
    args = parser.parse_args()
    events = () if args.events == "none" else tuple(args.events.split(","))
    report = terminal.generate(
        args.out, args.seed, SCENE, args.speed, args.max_seconds, events
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
