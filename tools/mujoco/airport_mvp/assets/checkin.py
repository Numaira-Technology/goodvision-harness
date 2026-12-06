"""The check-in island: counters either side of a spine, the queue mazes in
front of them, a head pod with its kiosks, and the LED ring above, as
Xiang'an T1's (photos 36, 37, 39, 47, 209, 442 of the survey; the ring by
structure from motion, references/xiangan_t1/landmarks.json).

One asset for every hall: CheckinIsland's dimensions and IslandLooks'
colours are its parameters. Xiang'an fixes them; a generated hall draws
them within the ranges real halls show.

Local frame (assets/kit.py): origin on the island's axis at its landside
end, the counters' first row; x across the island (east), y along it
(airside), z up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from hall import COUNTER_FACE_M, SIDE, Hall, counter_offsets, frange, maze_offsets

from assets.kit import Builder, Pose

WHITE = "0.93 0.93 0.92 1"
SIGN_BLACK = "0.10 0.11 0.12 1"


@dataclass(frozen=True)
class Ring:
    """The 360-degree LED ring: a stadium round the island and its pod."""

    head_width: float = 13.3  # measured on island F
    z: tuple[float, float] = (3.1, 4.0)  # the screen's bottom and top, measured
    end_segments: int = 18  # the ends read round (photos 36, 47)
    # Dark, its LEDs off, as one photo shows (team review 2026-12-06); lit,
    # it shows screen_content's ring picture.
    lit: bool = False
    fascia_m: float = 0.4  # metal band above the screen
    back_m: float = 0.08  # the dark structure behind the screen
    screen_m: float = 0.02
    # The white soffit band under the ring, its brim out past the screen and
    # its inner edge a little inside it (photos 36, 51, 209).
    soffit_m: float = 0.35
    brim_m: float = 0.7
    soffit_inner_m: float = 0.3
    downlight_pitch_m: float = 1.5  # along the brim (photo 209); assumed
    downlight_lm: float = 1500.0
    downlight_beam_deg: float = 30.0
    cables: int = 6  # hanging its landside end from the column (photos 36, 47)
    cable_z: float = 9.0  # where they leave the column; assumed
    # The island's letter on a black cube over the head, inside the ring:
    # its face this far landside of the pod's centre, by structure from
    # motion (view door4-0114); None for no cube.
    letter_face_from_pod_m: float | None = 4.6
    letter_half_m: float = 0.75
    letter_z_m: float = 5.65


@dataclass(frozen=True)
class Pod:
    """The head pod: a round counter round a white core rising to the ring."""

    y: float = -0.5  # its centre, from the island's landside end
    radius: float = 3.0  # about 6 m across (photos 36, 47)
    wall_radius: float = 2.65
    gap_m: float = 0.25  # a dark shadow gap at the core's top
    counter_m: float = 1.1
    plinth_m: float = 0.12  # the counter's oak plinth
    grille_m: float = 0.5  # grey louvred band low on the core
    panel_m: float = 1.25  # the core's white panels, seam to seam
    # Wall-washers in the ring's soffit light the core (photo 36); assumed.
    washer_inset_m: float = 0.1
    washer_pitch_m: float = 1.0
    washer_lm: float = 1200.0


@dataclass(frozen=True)
class CheckinIsland:
    """An island's dimensions. Defaults are Xiang'an T1's."""

    length: float = 29.0  # holds 12 counters at counter_pitch
    counter_pitch: float = 2.2
    counters: int = 23  # stated; 12 on the west row, numbered first
    counters_west: int = 12
    queue_depth: float = 5.5  # counter face to the front stanchion row
    ring: Ring | None = field(default_factory=Ring)
    pod: Pod | None = field(default_factory=Pod)
    kiosks_per_side: int = 4  # either side of the pod
    kiosk_pitch: float = 1.0  # measured in photo 39
    oak_posts: bool = True  # light-oak posts between counter positions
    head_sign: bool = False  # a sign board over the island's head

    def ring_ends(self) -> tuple[float, float, float]:
        """The ring's half width and the local y of its landside and far
        arcs' centres."""
        assert self.ring is not None
        half_w = self.ring.head_width / 2
        landside = self.pod.y if self.pod else half_w - 0.4
        return half_w, landside, self.length - half_w + 0.4

    def under_soffit(self, x: float, y: float) -> bool:
        """Whether local (x, y) is under the ring's soffit band."""
        if self.ring is None:
            return False
        half_w, ya, yb = self.ring_ends()
        inner, outer = half_w - self.ring.soffit_inner_m, half_w + self.ring.brim_m
        dy = max(ya - y, 0.0, y - yb)
        return inner < math.hypot(x, dy) < outer


@dataclass(frozen=True)
class IslandLooks:
    """The island's colours, linear "r g b a". Defaults are Xiang'an's."""

    panel: str = WHITE  # spine, bulkheads, desks, pod, kiosks
    sign: str = SIGN_BLACK  # ring back, letter cube, totem, seams
    letter: str = "0.10 0.65 0.30 1"  # the letter's green face
    queue_belt: str = "0.12 0.20 0.45 1"
    ring_fascia: str = "0.10 0.10 0.11 1"  # dark grey metal rim
    # Lit ring content as average colour: airline blues and scenic pictures.
    ring_colours: tuple[str, ...] = (
        "0.10 0.35 0.80 1",
        "0.85 0.90 0.97 1",
        "0.35 0.65 0.90 1",
        "0.55 0.45 0.75 1",
    )


def checkin_island(
    hall: Hall,
    k: int,
    at: Pose,
    spec: CheckinIsland,
    looks: IslandLooks,
    letter: str,
) -> None:
    """Island k, lettered letter, standing at pose at."""
    kit = Builder(hall, f"island_{k}", at)
    span = spec.length
    white = ("panel", looks.panel)
    kit.box("belt", (0, span / 2, 0.35), (0.6, span / 2, 0.35), ("rubber", None),
            cls="baggage_belt")  # fmt: skip
    kit.box("backboard", (0, span / 2, 1.9), (0.15, span / 2, 1.9), white,
            cls="partition")  # fmt: skip
    for side in (-1, 1):
        face = side * COUNTER_FACE_M
        kit.box(f"bulkhead_{SIDE[side]}", (face - side * 0.5, span / 2, 3.05),
                (0.5, span / 2, 0.35), white, cls="bulkhead")  # fmt: skip
        ys = counter_offsets(span, spec.counter_pitch)
        if side > 0:
            ys = ys[: spec.counters - len(ys)]
        for n, y in enumerate(ys):
            number = n + 1 + (spec.counters_west if side > 0 else 0)
            _counter(kit, spec, looks, side, n, face, y, f"{letter}{number}")
        _queue(kit, spec, looks, side, face)
    if spec.pod is not None:
        _pod(kit, spec, looks)
    _kiosks(kit, spec, looks)
    if spec.ring is not None:
        _ring(kit, spec, looks, k, letter)
    if spec.head_sign:
        half = COUNTER_FACE_M + 1.2
        kit.box("sign", (0, -0.2, 3.4), (half, 0.1, 0.6), ("sign", looks.letter),
                cls="sign")  # fmt: skip


def _counter(kit: Builder, spec, looks, side, n, face, y, label) -> None:
    s = SIDE[side]
    kit.box(f"desk_{s}_{n}", (face - side * 0.9, y, 0.53), (0.9, 0.55, 0.53),
            ("laminate", looks.panel), cls="checkin_counter")  # fmt: skip
    kit.box(f"scale_{s}_{n}", (face - side * 0.45, y + 0.97, 0.18),
            (0.45, 0.4, 0.18), ("rubber", None), cls="baggage_scale")  # fmt: skip
    kit.box(f"screen_{s}_{n}", (face - side * 1.5, y, 1.25), (0.03, 0.25, 0.18),
            ("screen", None), cls="monitor")  # fmt: skip
    kit.box(  # the counter's number over it, facing the passengers
        f"display_{s}_{n}",
        (face - side * 0.05, y, 2.45),
        (0.45, 0.04, 0.25),
        ("display", None),
        cls="display",
        yaw_deg=90.0 * side,
        screen={"content": "counter", "label": label, "width_m": 0.9, "height_m": 0.5},
    )
    if spec.oak_posts:  # desk line to bulkhead, between counter positions
        kit.box(f"oak_{s}_{n}", (face - side * 1.75, y + spec.counter_pitch / 2, 1.35),
                (0.15, 0.15, 1.35), ("oak", None), cls="partition")  # fmt: skip


def _queue(kit: Builder, spec, looks, side, face) -> None:
    """Stanchion rows parallel to the counters, belts open at alternate
    ends; the front row opens at the landside end, where people enter."""
    s = SIDE[side]
    posts = list(frange(1, spec.length - 0.9, 2.0))
    for r, offset in enumerate(maze_offsets(spec.queue_depth)):
        qx = face + side * offset
        for n, y in enumerate(posts):
            kit.cylinder(f"post_{s}_{r}_{n}", qx, y, 0.035, 1.0, ("steel", None),
                         cls="stanchion")  # fmt: skip
        y_a, y_b = posts[0], posts[-1]
        if r % 2 == 0:
            y_a += 2.0
        else:
            y_b -= 2.0
        kit.box(f"tape_{s}_{r}", (qx, (y_a + y_b) / 2, 0.95),
                (0.01, (y_b - y_a) / 2, 0.03), ("fabric", looks.queue_belt),
                cls="queue_belt")  # fmt: skip


def _pod(kit: Builder, spec: CheckinIsland, looks: IslandLooks) -> None:
    pod, ring = spec.pod, spec.ring
    py, white = pod.y, ("laminate", looks.panel)
    kit.cylinder("pod_plinth", 0, py, pod.radius - 0.04, pod.plinth_m, ("oak", None),
                 cls="information_desk")  # fmt: skip
    kit.cylinder("pod", 0, py, pod.radius, pod.counter_m - pod.plinth_m - 0.04, white,
                 cls="information_desk", z0=pod.plinth_m)  # fmt: skip
    kit.cylinder("pod_top", 0, py, pod.radius + 0.05, 0.04, white,  # a little proud
                 cls="information_desk", z0=pod.counter_m - 0.04)  # fmt: skip
    soffit_z = ring.z[0] - ring.soffit_m if ring else 3.0
    core_top = soffit_z - pod.gap_m
    kit.cylinder("pod_wall", 0, py, pod.wall_radius, core_top,
                 ("plaster", looks.panel), cls="partition")  # fmt: skip
    kit.cylinder("pod_grille", 0, py, pod.wall_radius + 0.02, pod.grille_m,
                 ("shutter", None), cls="partition", z0=pod.counter_m)  # fmt: skip
    seams = round(2 * math.pi * pod.wall_radius / pod.panel_m)
    for i in range(seams):  # a panel joint: a dark hairline from counter to gap
        angle = 2 * math.pi * i / seams
        r = pod.wall_radius + 0.002
        kit.box(
            f"pod_seam_{i}",
            (
                r * math.cos(angle),
                py + r * math.sin(angle),
                (pod.counter_m + core_top) / 2,
            ),
            (0.004, 0.003, (core_top - pod.counter_m) / 2),
            ("sign", looks.sign),
            cls="partition",
            yaw_deg=round(math.degrees(angle), 3),
        )
    kit.cylinder("pod_gap", 0, py, pod.wall_radius - 0.15, pod.gap_m,
                 ("sign", looks.sign), cls="partition", z0=core_top)  # fmt: skip
    if ring is not None:
        # Wall-washers in the soffit round the landside arc, the half of the
        # core passengers face; each leans in to the middle of the wall
        # between grille and gap.
        washer_r = spec.ring_ends()[0] - ring.soffit_inner_m + pod.washer_inset_m
        offset = washer_r - pod.wall_radius
        count = round(math.pi * washer_r / pod.washer_pitch_m)
        washer_z = soffit_z - 0.02
        drop = washer_z - (pod.counter_m + pod.grille_m + core_top) / 2
        for i in range(count):
            angle = math.pi + math.pi * (i + 0.5) / count
            c, s = math.cos(angle), math.sin(angle)
            kit.downlight(
                (washer_r * c, py + washer_r * s, washer_z),
                pod.washer_lm,
                ring.downlight_beam_deg,
                aim=(-offset * c, -offset * s, -drop),
            )
    kit.box(  # the flight-information screen on the core's landside face
        "pod_screen",
        (0, py - pod.wall_radius - 0.05, 2.45),
        (0.55, 0.03, 0.75),
        ("led_screen", "0.05 0.12 0.30 1"),
        cls="monitor",
        screen={"content": "fids", "width_m": 1.1, "height_m": 1.5},
    )


def _kiosks(kit: Builder, spec: CheckinIsland, looks: IslandLooks) -> None:
    """Kiosks either side of the head, a self check-in totem at the west end."""
    inner = (spec.pod.radius if spec.pod else 0.0) + 1.2
    n = 0
    for side in (-1, 1):
        for i in range(spec.kiosks_per_side):
            _kiosk(kit, looks, n, side * (inner + i * spec.kiosk_pitch), -1.0)
            n += 1
    x = -inner - spec.kiosks_per_side * spec.kiosk_pitch
    kit.box("totem", (x, -1.0, 1.25), (0.3, 0.08, 1.25), ("sign", looks.sign),
            cls="sign")  # fmt: skip
    kit.box(  # its lit face (photo 442: "自助值机 Self Check-in")
        "totem_face",
        (x, -1.09, 1.25),
        (0.28, 0.01, 1.2),
        ("display", looks.sign),
        cls="sign",
        screen={"content": "totem", "width_m": 0.56, "height_m": 2.4},
    )


def _kiosk(kit: Builder, looks: IslandLooks, n: int, x: float, y: float) -> None:
    """A slim kiosk (photos 39, 41, 442): a round foot, a narrow waist, a
    deeper head about 1.6 m tall whose screen leans back toward the
    passenger. Proportions measured against the 1 m spacing in 39."""
    white = ("laminate", looks.panel)
    kit.cylinder(f"kiosk_base_{n}", x, y, 0.24, 0.04, white, cls="kiosk")
    kit.box(f"kiosk_stem_{n}", (x, y + 0.03, 0.5), (0.15, 0.11, 0.46), white,
            cls="kiosk")  # fmt: skip
    kit.box(f"kiosk_{n}", (x, y, 1.27), (0.23, 0.17, 0.33), white, cls="kiosk")
    kit.box(
        f"kiosk_screen_{n}",
        (x, y - 0.19, 1.36),
        (0.19, 0.01, 0.17),
        ("led_screen", "0.20 0.45 0.85 1"),
        cls="kiosk",
        euler_deg=(-20.0, 0.0, 0.0),
        screen={"content": "kiosk", "width_m": 0.38, "height_m": 0.34},
    )


def _ring(kit: Builder, spec: CheckinIsland, looks: IslandLooks, k, letter) -> None:
    """Segments run counter-clockwise seen from above, each yawed along its
    tangent, so a segment's -y face looks out and +x runs on round the ring:
    one picture wraps the whole ring, read left to right from outside. A
    dark back panel hides the inner face."""
    ring = spec.ring
    half_w, ya, yb = spec.ring_ends()  # the landside arc centred on the pod
    z0, z1 = ring.z
    side = (yb - ya) / 2
    ends = ring.end_segments
    chord = 2 * half_w * math.sin(math.pi / (2 * ends))
    segments = [((half_w, (ya + yb) / 2), side, 90.0)]  # east, going north
    for yc, start in ((yb, 0.0), (ya, math.pi)):
        for i in range(ends):
            angle = start + math.pi * (i + 0.5) / ends
            point = (half_w * math.cos(angle), yc + half_w * math.sin(angle))
            segments.append((point, chord / 2, math.degrees(angle) + 90))
        if yc == yb:
            segments.append(((-half_w, (ya + yb) / 2), side, -90.0))  # west
    # The picture starts mid landside arc, where the ring greets arrivals.
    front = len(segments) - ends // 2
    segments = segments[front:] + segments[:front]
    perimeter = sum(2 * half_len for _, half_len, _ in segments)
    s = 0.0
    for n, ((x, y), half_len, heading) in enumerate(segments):
        out = (math.sin(math.radians(heading)), -math.cos(math.radians(heading)))
        yaw = round(heading, 3)
        kit.box(f"ring_back_{n}", (x, y, (z0 + z1) / 2),
                (half_len, ring.back_m / 2, (z1 - z0) / 2), ("sign", looks.sign),
                cls="led_screen", yaw_deg=yaw)  # fmt: skip
        offset = (ring.back_m + ring.screen_m) / 2
        lit = {
            "content": "ring",
            "label": letter,
            "width_m": round(perimeter, 3),
            "height_m": z1 - z0,
            "u0": round(s / perimeter, 6),
            "u1": round((s + 2 * half_len) / perimeter, 6),
        }
        colour = looks.ring_colours[(n + k) % len(looks.ring_colours)]
        kit.box(
            f"ring_{n}",
            (x + offset * out[0], y + offset * out[1], (z0 + z1) / 2),
            (half_len, ring.screen_m / 2, (z1 - z0) / 2),
            ("led_screen", colour) if ring.lit else ("screen", None),
            cls="led_screen",
            yaw_deg=yaw,
            screen=lit if ring.lit else None,
        )
        s += 2 * half_len
        kit.box(f"ring_fascia_{n}", (x, y, z1 + ring.fascia_m / 2),
                (half_len, 0.06, ring.fascia_m / 2), ("steel", looks.ring_fascia),
                cls="led_screen", yaw_deg=yaw)  # fmt: skip
    # The white soffit band under the ring, open in the middle. An arc's
    # segments overlap at the band's inner edge; every other one stands 2 mm
    # proud above and below, so overlapping coplanar faces never fight.
    soffit_z, depth = z0 - ring.soffit_m, ring.soffit_m
    inner, outer = half_w - ring.soffit_inner_m, half_w + ring.brim_m
    middle, width = (inner + outer) / 2, outer - inner
    for n, ((x, y), half_len, heading) in enumerate(segments):
        out = (math.sin(math.radians(heading)), -math.cos(math.radians(heading)))
        shift = middle - half_w
        half_len = half_len * outer / half_w if half_len < side else half_len
        proud = 0.002 * (n % 2)
        kit.box(f"soffit_{n}", (x + shift * out[0], y + shift * out[1],
                soffit_z + depth / 2), (half_len, width / 2, depth / 2 + proud),
                ("plaster", looks.panel), cls="bulkhead",
                yaw_deg=round(heading, 3))  # fmt: skip
    # Downlights along the middle of the brim, all the way round.
    r = half_w + ring.brim_m / 2 - 0.2
    z = soffit_z - 0.02
    lamp = (ring.downlight_lm, ring.downlight_beam_deg)
    for sx in (-1, 1):
        for y in frange(ya, yb, ring.downlight_pitch_m):
            kit.downlight((sx * r, y, z), *lamp)
    for yc, start in ((yb, 0.0), (ya, math.pi)):
        count = round(math.pi * r / ring.downlight_pitch_m)
        for i in range(1, count):
            angle = start + math.pi * i / count
            kit.downlight((r * math.cos(angle), yc + r * math.sin(angle), z), *lamp)
    for n in range(ring.cables):  # from the column through the pod
        angle = math.pi + math.pi * (n + 0.5) / ring.cables
        kit.strut(f"cable_{n}", (0, ya, ring.cable_z),
                  (half_w * math.cos(angle), ya + half_w * math.sin(angle), z1),
                  0.015, ("steel", None), cls="beam")  # fmt: skip
    if ring.letter_face_from_pod_m is not None:
        face_y, half, lz = (
            ya - ring.letter_face_from_pod_m,
            ring.letter_half_m,
            ring.letter_z_m,
        )
        kit.box("letter", (0, face_y + half, lz), (half, half, half),
                ("sign", looks.sign), cls="sign")  # fmt: skip
        kit.box(
            "letter_face",
            (0, face_y - 0.02, lz),
            (half - 0.1, 0.02, half - 0.1),
            ("display", looks.letter),
            cls="sign",
            screen={
                "content": "letter",
                "label": letter,
                "width_m": 2 * (half - 0.1),
                "height_m": 2 * (half - 0.1),
            },
        )
