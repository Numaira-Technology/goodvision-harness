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

from assets import fixtures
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
    rear_throw_m: float = 0.0  # aim the rear pair into the cross aisle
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
    service_fittings: bool = False
    head_sign: bool = False  # a sign board over the island's head

    def row(self, side: int) -> list[float]:
        """Desk centres for both geometry and the people standing at it."""
        count = self.counters_west if side < 0 else self.counters - self.counters_west
        available = counter_offsets(self.length, self.counter_pitch)
        if not 0 <= count <= len(available):
            raise ValueError(f"{count} counters do not fit on this row")
        return available[:count]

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
        outer = half_w + self.ring.brim_m
        dy = max(ya - y, 0.0, y - yb)
        return math.hypot(x, dy) < outer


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
        ys = spec.row(side)
        for n, y in enumerate(ys):
            number = n + 1 + (spec.counters_west if side > 0 else 0)
            _counter(kit, spec, looks, side, n, face, y, f"{letter}{number}")
        _queue(kit, spec, looks, side, face)
    if spec.pod is not None:
        _pod(kit, spec, looks)
        if spec.service_fittings:
            fixtures.pod(kit, spec)
    _kiosks(kit, spec, looks)
    if spec.ring is not None:
        _ring(kit, spec, looks, k, letter)
    if spec.head_sign:
        half = COUNTER_FACE_M + 1.2
        kit.box("sign", (0, -0.2, 3.4), (half, 0.1, 0.6), ("sign", looks.letter),
                cls="sign")  # fmt: skip


def _counter(kit: Builder, spec, looks, side, n, face, y, label) -> None:
    s = SIDE[side]
    key = f"{s}_{n}"
    cx = face - side * 0.9
    kit.box(
        f"desk_{key}",
        (cx, y, 0.53),
        (0.9, 0.55, 0.53),
        ("laminate", looks.panel),
        cls="checkin_counter",
    )
    kit.box(
        f"worktop_{key}",
        (cx, y, 1.09),
        (0.93, 0.58, 0.03),
        ("laminate", WHITE),
        cls="partition",
    )
    kit.box(
        f"plinth_{key}",
        (face, y, 0.16),
        (0.012, 0.54, 0.16),
        ("oak", None),
        cls="partition",
    )
    kit.box(
        f"toe_{key}",
        (face, y, 0.045),
        (0.016, 0.54, 0.045),
        ("steel", "0.52 0.30 0.13 1"),
        cls="partition",
    )
    # Size the baggage lane from the space between neighbouring worktops.
    by = y + spec.counter_pitch / 2
    half = min(0.4, (spec.counter_pitch - 1.18) / 2)
    kit.box(
        f"scale_{key}",
        (cx, by, 0.18),
        (0.94, half, 0.18),
        ("rubber", None),
        cls="baggage_scale",
    )
    for t in (-1, 1):
        kit.box(
            f"rail_{key}_{SIDE[t]}",
            (cx, by + t * (half - 0.02), 0.38),
            (0.96, 0.02, 0.105),
            ("steel", None),
            cls="baggage_belt",
        )
    for i in range(3):
        rx = face - side * (0.09 * i)
        kit.strut(
            f"roller_{key}_{i}",
            (rx, by - half + 0.04, 0.382),
            (rx, by + half - 0.04, 0.382),
            0.035,
            ("steel", None),
            cls="baggage_belt",
        )
    kit.box(
        f"status_{key}",
        (face + side * 0.045, by, 0.18),
        (0.01, 0.11, 0.01),
        ("display", "0.1 0.95 0.65 1"),
        cls="monitor",
    )
    if spec.service_fittings:
        fixtures.counter(kit, key, side, face, y, by, half, n)
    _monitor(kit, key, face - side * 0.5, y, 1.12, side * 90)
    if spec.oak_posts:
        kit.box(
            f"oak_{key}",
            (cx - 0.56 * side, y, 1.91),
            (0.135, 0.265, 0.79),
            ("oak", None),
            cls="partition",
        )
        kit.box(
            f"bracket_{key}",
            (cx, y, 2.32),
            (0.81, 0.07, 0.055),
            ("steel", None),
            cls="partition",
        )
    kit.box(
        f"housing_{key}",
        (face - side * 0.12, y, 2.32),
        (0.06, 0.535, 0.32),
        ("screen", None),
        cls="monitor",
    )
    kit.box(
        f"display_{key}",
        (face - side * 0.05, y, 2.32),
        (0.51, 0.01, 0.293),
        ("display", None),
        cls="display",
        yaw_deg=90.0 * side,
        screen={
            "content": "counter",
            "label": label,
            "width_m": 1.02,
            "height_m": 0.586,
        },
    )


def _monitor(kit, key, x, y, top, yaw):
    """A desk-mounted passenger screen. Local -Y faces the passenger."""
    a = math.radians(yaw)
    dark = ("screen", "0.012 0.018 0.025 1")
    kit.box(
        f"stand_{key}",
        (x, y, top + 0.012),
        (0.14, 0.09, 0.012),
        dark,
        cls="monitor",
        yaw_deg=yaw,
    )
    kit.cylinder(
        f"stem_{key}",
        x,
        y,
        0.032,
        0.135,
        ("steel", None),
        cls="monitor",
        z0=top + 0.024,
    )
    kit.box(
        f"screen_{key}",
        (x, y, top + 0.295),
        (0.26, 0.039, 0.16),
        dark,
        cls="monitor",
        yaw_deg=yaw,
    )
    kit.box(
        f"welcome_{key}",
        (x + 0.043 * math.sin(a), y - 0.043 * math.cos(a), top + 0.295),
        (0.24, 0.004, 0.14),
        ("display", None),
        cls="monitor",
        yaw_deg=yaw,
        screen={"content": "welcome", "width_m": 0.48, "height_m": 0.28},
    )


def _queue(kit: Builder, spec, looks, side, face) -> None:
    """Stanchion rows parallel to the counters, belts open at alternate
    ends; the front row opens at the landside end, where people enter."""
    s = SIDE[side]
    posts = list(frange(1, spec.length - 0.9, 2.0))
    for r, offset in enumerate(maze_offsets(spec.queue_depth)):
        qx = face + side * offset
        for n, y in enumerate(posts):
            kit.cylinder(
                f"foot_{s}_{r}_{n}",
                qx,
                y,
                0.16,
                0.046,
                ("steel", None),
                cls="stanchion",
            )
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
    # Tangent panels form one curved desk with a lowered centre. Same
    # primitives in collision, visibility and every visual representation.
    count = 64
    step = 1.24 * math.pi / count
    depth = min(0.62, pod.radius - pod.wall_radius - 0.06)
    for i in range(count):
        angle = (i + 0.5 - count / 2) * step
        yaw = math.degrees(angle)
        sn, cs = math.sin(angle), math.cos(angle)
        height = pod.counter_m - 0.32 * max(0, min(1, (0.29 - abs(angle)) / 0.09))
        for part, r, d, low, high, look in (
            (
                "plinth",
                pod.radius - 0.054,
                depth - 0.054,
                0,
                pod.plinth_m,
                ("steel", "0.57 0.35 0.15 1"),
            ),
            ("panel", pod.radius, depth, pod.plinth_m, height - 0.03, white),
            (
                "top",
                pod.radius + 0.012,
                depth + 0.032,
                height - 0.03,
                height,
                ("laminate", WHITE),
            ),
        ):
            mid = r - d / 2
            kit.box(
                f"pod_{part}_{i}",
                (mid * sn, py - mid * cs, (low + high) / 2),
                (r * math.tan(step / 2) + 0.001, d / 2, (high - low) / 2),
                look,
                cls="information_desk",
                yaw_deg=yaw,
            )
        if spec.service_fittings:
            kit.box(
                f"pod_inlay_{i}",
                (pod.radius * sn, py - pod.radius * cs, height - 0.047),
                (pod.radius * math.tan(step / 2) + 0.001, 0.004, 0.006),
                ("steel", "0.61 .45 .25 1"),
                cls="information_desk",
                yaw_deg=yaw,
            )
    kit.box(
        "pod_access",
        (0, py - pod.radius - 0.013, 0.45),
        (0.15, 0.012, 0.15),
        ("display", None),
        cls="sign",
        screen={"content": "access", "width_m": 0.3, "height_m": 0.3},
    )
    for side in (-1, 1):
        a = side * 0.39
        r = pod.radius - depth / 2
        _monitor(
            kit,
            "pod_" + SIDE[side],
            r * math.sin(a),
            py - r * math.cos(a),
            pod.counter_m,
            math.degrees(a),
        )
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
    # Continuous UV slices of a single curved departures board.
    slices = 24
    r = pod.wall_radius + 0.047
    h = core_top - 0.93
    for i in range(slices):
        a = ((i + 0.5) / slices - 0.5) * 1.66
        kit.box(
            f"pod_screen_{i}",
            (r * math.sin(a), py - r * math.cos(a), 0.91 + h / 2),
            ((r + 0.03) * math.tan(0.83 / slices) + 0.001, 0.027, h / 2),
            ("led_screen", "0.05 0.12 0.30 1"),
            cls="monitor",
            yaw_deg=math.degrees(a),
            screen={
                "content": "fids",
                "width_m": 1.66 * r,
                "height_m": h,
                "u0": i / slices,
                "u1": (i + 1) / slices,
            },
        )


def _kiosks(kit: Builder, spec: CheckinIsland, looks: IslandLooks) -> None:
    """Kiosks either side of the head, a self check-in totem at the west end."""
    inner = (spec.pod.radius if spec.pod else 0.0) + 1.2
    y = spec.pod.y + 0.9 if spec.pod else -1.0
    n = 0
    for side in (-1, 1):
        for i in range(spec.kiosks_per_side):
            x = side * (inner + i * spec.kiosk_pitch)
            _kiosk(kit, looks, n, x, y)
            if spec.service_fittings:
                kit.box(
                    f"kiosk_scanner_{n}",
                    (x, y - 0.342, 0.952),
                    (0.156, 0.082, 0.005),
                    ("screen", "0.014 .028 .05 1"),
                    cls="kiosk",
                )
                kit.box(
                    f"kiosk_ready_{n}",
                    (x, y - 0.28, 1.029),
                    (0.11, 0.004, 0.003),
                    ("display", "0.03 .67 .23 1"),
                    cls="monitor",
                )
                kit.box(
                    f"kiosk_trim_{n}",
                    (x, y + 0.03, 0.103),
                    (0.157, 0.115, 0.06),
                    ("steel", None),
                    cls="kiosk",
                )
                kit.cylinder(
                    f"kiosk_beacon_{n}",
                    x,
                    y + 0.08,
                    0.028,
                    0.042,
                    ("display", ".12 .7 .35 1"),
                    cls="monitor",
                    z0=1.627,
                )

            n += 1
    x = -inner - spec.kiosks_per_side * spec.kiosk_pitch
    kit.box("totem", (x, y, 1.25), (0.3, 0.08, 1.25), ("sign", looks.sign),
            cls="sign")  # fmt: skip
    kit.box(  # its lit face (photo 442: "自助值机 Self Check-in")
        "totem_face",
        (x, y - 0.09, 1.25),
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
    kit.box(
        f"kiosk_{n}",
        (x, y, 1.27),
        (0.296, 0.22, 0.36),
        white,
        cls="kiosk",
        euler_deg=(-10, 0, 0),
    )
    kit.box(
        f"kiosk_tray_{n}",
        (x, y - 0.15, 0.924),
        (0.30, 0.3, 0.024),
        ("steel", None),
        cls="kiosk",
    )
    kit.box(
        f"kiosk_slot_{n}",
        (x, y - 0.265, 1.025),
        (0.155, 0.013, 0.022),
        ("screen", None),
        cls="kiosk",
    )
    kit.box(
        f"kiosk_bezel_{n}",
        (x, y - 0.215, 1.347),
        (0.263, 0.021, 0.2),
        ("screen", None),
        cls="kiosk",
        euler_deg=(-10, 0, 0),
    )
    kit.box(
        f"kiosk_screen_{n}",
        (x, y - 0.239, 1.351),
        (0.244, 0.004, 0.18),
        ("led_screen", "0.20 0.45 0.85 1"),
        cls="kiosk",
        euler_deg=(-10.0, 0.0, 0.0),
        screen={"content": "kiosk", "width_m": 0.488, "height_m": 0.36},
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
            (
                half_len + (0.004 if half_len < side else 0),
                ring.screen_m / 2,
                (z1 - z0) / 2,
            ),
            ("led_screen", colour) if ring.lit else ("screen", None),
            cls="led_screen",
            yaw_deg=yaw,
            screen=lit if ring.lit else None,
        )
        s += 2 * half_len
        kit.box(f"ring_fascia_{n}", (x, y, z1 + ring.fascia_m / 2),
                (half_len, 0.06, ring.fascia_m / 2), ("steel", looks.ring_fascia),
                cls="led_screen", yaw_deg=yaw)  # fmt: skip
        if spec.service_fittings:
            # A narrow polished lip and a dark reveal below the LED panels.
            kit.box(
                f"reveal_{n}",
                (x, y, z0 - 0.023),
                (half_len, 0.047, 0.023),
                ("screen", "0.018 0.019 0.025 1"),
                cls="bulkhead",
                yaw_deg=yaw,
            )
            kit.box(
                f"rim_{n}",
                (x, y, z1 + 0.012),
                (half_len, 0.067, 0.012),
                ("steel", None),
                cls="bulkhead",
                yaw_deg=yaw,
            )
    # The white soffit band under the ring, around the canopy. An arc's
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
    # The opaque ceiling inside the LED band hides the upper support beams.
    kit.box(
        "canopy",
        (0, (ya + yb) / 2, soffit_z + 0.085),
        (inner + 0.02, side, 0.08),
        ("plaster", looks.panel),
        cls="bulkhead",
    )
    for i, y in enumerate((ya, yb)):
        kit.cylinder(
            f"canopy_end_{i}",
            0,
            y,
            inner + 0.02,
            0.14,
            ("plaster", looks.panel),
            cls="bulkhead",
            z0=soffit_z + 0.009,
        )
    # Downlights along the middle of the brim, all the way round.
    r = middle
    z = soffit_z - 0.02
    lamp = (ring.downlight_lm, ring.downlight_beam_deg)
    lamps = []
    for sx in (-1, 1):
        for y in frange(ya, yb, ring.downlight_pitch_m):
            lamps.append((sx * r, y))
    for yc, start in ((yb, 0.0), (ya, math.pi)):
        count = round(math.pi * r / ring.downlight_pitch_m)
        for i in range(1, count):
            angle = start + math.pi * i / count
            lamps.append((r * math.cos(angle), yc + r * math.sin(angle)))
    for i, (lx, ly) in enumerate(lamps):
        if ring.rear_throw_m and ly > yb and abs(lx) < ring.downlight_pitch_m:
            # The low canopy shadows the transition to the high ceiling.
            kit.downlight((lx, ly, z), *lamp, aim=(-lx, ring.rear_throw_m, -z))
        else:
            kit.downlight((lx, ly, z), *lamp)
        kit.cylinder(
            f"trim_{i}",
            lx,
            ly,
            0.097,
            0.031,
            ("screen", None),
            cls="luminaire",
            z0=z - 0.01,
        )
        kit.cylinder(
            f"lamp_{i}",
            lx,
            ly,
            0.07,
            0.012,
            ("linear_led", "1 .91 .8 1"),
            cls="luminaire",
            z0=z - 0.021,
        )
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
        kit.cylinder(
            "letter_mount",
            0,
            face_y + half,
            0.13,
            lz - half - z0,
            ("steel", None),
            cls="beam",
            z0=z0,
        )
        kit.box("letter", (0, face_y + half, lz), (half, half, half),
                ("sign", looks.sign), cls="sign")  # fmt: skip
        for s in (-1, 1):
            kit.box(
                "letter_side_" + SIDE[s],
                (s * (half + 0.018), face_y + half, lz),
                (half - 0.1, 0.018, half - 0.1),
                ("display", looks.letter),
                cls="sign",
                yaw_deg=90 * s,
                screen={
                    "content": "letter",
                    "label": letter,
                    "width_m": 2 * (half - 0.1),
                    "height_m": 2 * (half - 0.1),
                },
            )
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
