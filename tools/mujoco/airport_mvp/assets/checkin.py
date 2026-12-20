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
TAIL_GLASS = ("glass", "0.03 0.04 0.04 0.12")  # as xiangan_t1.CLEAR_GLASS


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
    tilt_deg: float = 0.0  # positive: top fixed, lower edge recedes
    well_width_m: float = 0.0  # clear width of the roof daylight well; 0 closed
    # Metres the rear arc moves airside; the front, length and pitches stay.
    # Rear arc offset independent of the desk pattern. Xiang'an T1 3.2 m, an estimate.
    tail_extension_m: float = 0.0
    # The letter blade (service_fittings) turned about its pole, CCW from above.
    # letter_face_from_pod_m is the station of the unrotated leading plane.
    letter_yaw_deg: float = 0.0
    letter_half_depth_m: float = 0.082

    @property
    def canopy_z(self) -> float:
        """Underside of the inner liner, just above the perimeter soffit."""
        return self.z[0] - self.soffit_m + 0.005

    @property
    def end_liner_z(self) -> float:
        # Overlapping rectangular and round undersides must not be coplanar.
        return self.canopy_z + 0.004

    @property
    def inset(self) -> float:
        return (self.z[1] - self.z[0]) * math.tan(math.radians(self.tilt_deg))


DESK_SECTORS = 64
DESK_STEP = 1.24 * math.pi / DESK_SECTORS
BAY_OVERHANG_M = 0.03
WING_START = 0.60  # rad, generic flare only
# With shoulder_control the flare starts at this sector from the centre
# (generic flare: first sector centred past WING_START, 10 on the default arc).
# Sectors before it, sector 4's outer corner included, keep their tangent panels.
SHOULDER_FIRST = 5
CORE_MIN_CLEAR_M = 1.2  # modelling allowance for the chair behind the counter


@dataclass(frozen=True)
class Pod:
    """The head pod: a round counter round a white core rising to the ring."""

    y: float = -0.5  # fixed reference, from the island's landside end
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
    return_rise_m: float = 0.0
    return_inset_m: float = 0.0
    bay_half_segments: int = 4
    # Independent advances from the column toward the entrance (-Y).
    # Neither changes the support stations or baggage belt.
    head_forward_m: float = 0.0
    core_forward_m: float = 0.0
    # Optional flared shoulders on the desk arc, independent of the above:
    # extra lateral reach (0..1.0 m) and each side's sweep.
    wing_m: float = 0.0
    half_sweep_deg: float = 111.6  # the default 64-sector arc
    # Metres the service desk's own centre (desk_y) moves airside of head_y,
    # toward the core's front. The ring, carpet and capsule nose stay on
    # head_y; the flared tips stay put (_wing_points eases the shoulders back
    # out), so only the middle of the arc closes on the core. Needs flared.
    desk_setback_m: float = 0.0
    # Depth of the lowered bay's worktop face behind the counter's front edge.
    bay_recess_m: float = 0.15
    # None keeps the generic smoothstep flare. A value in 0.5..0.90 instead
    # joins the unchanged sector SHOULDER_FIRST - 1 to the tip with one cubic,
    # both control handles at this fraction of the way to the corner where the
    # tangent there meets the sweep's tangent. Needs flared, and at least one
    # unchanged sector after the bay slope (bay_half_segments <= 3).
    shoulder_control: float | None = None

    @property
    def flared(self) -> bool:
        return self.wing_m != 0.0 or self.half_sweep_deg != 111.6

    def __post_init__(self):
        if not 0 <= self.wing_m <= 1.0:
            raise ValueError("wing_m must be between 0 and 1.0 m")
        if not 90 <= self.half_sweep_deg <= 111.6:
            raise ValueError("half_sweep_deg must be between 90 and 111.6")
        if not 0 <= self.head_forward_m <= self.core_forward_m:
            raise ValueError("Head must lie between the column and core centres")
        if not (math.isfinite(self.desk_setback_m) and self.desk_setback_m >= 0):
            raise ValueError("desk_setback_m must be finite and not negative")
        if self.desk_setback_m and not self.flared:
            raise ValueError("desk_setback_m needs flared shoulders to hold the tips")
        if not (math.isfinite(self.bay_recess_m) and self.bay_recess_m > 0):
            raise ValueError("bay_recess_m must be finite and positive")
        control = self.shoulder_control
        if control is not None:
            if not (math.isfinite(control) and 0.5 <= control <= 0.90):
                raise ValueError("shoulder_control must be between 0.5 and 0.90")
            if not self.flared:
                raise ValueError("shoulder_control needs flared shoulders")
            if self.bay_half_segments > SHOULDER_FIRST - 2:
                raise ValueError(
                    "shoulder_control needs an unchanged sector after the bay slope"
                )
        if self.core_forward_m or self.desk_setback_m:
            relative = self.core_forward_m - self.head_forward_m
            gap = self.radius - 0.62 - self.wall_radius - relative - self.desk_setback_m
            if not math.isfinite(self.core_forward_m) or gap < CORE_MIN_CLEAR_M:
                raise ValueError("Not enough space between core and counter")

    @property
    def head_y(self) -> float:
        """Centre of the carpet return and capsule nose."""
        return self.y - self.head_forward_m

    @property
    def desk_y(self) -> float:
        """Centre of the service desk arc, set back from head_y."""
        return self.head_y + self.desk_setback_m

    @property
    def core_y(self) -> float:
        return self.y - self.core_forward_m

    def base_section(self, angle: float) -> tuple[float, float]:
        """Height and radial recess of the toe at a desk station, in metres."""
        # F02 and F09: level across the lowered bay, then a slow sweep
        # into both tips. No raised return on the generic service pod.
        t = max(0.0, min(1.0, (abs(angle) - 0.56) / 1.39))
        return (
            self.plinth_m + self.return_rise_m * t**2,
            0.054 + self.return_inset_m * t**2,
        )


@dataclass(frozen=True)
class CheckinIsland:
    """An island's dimensions. Defaults are Xiang'an T1's."""

    length: float = 29.0  # holds 12 counters at counter_pitch
    counter_pitch: float = 2.2
    counters: int = 23
    counters_west: int = 12
    queue_depth: float = 5.5  # counter face to the front stanchion row
    ring: Ring | None = field(default_factory=Ring)
    pod: Pod | None = field(default_factory=Pod)
    kiosks_per_side: int = 4  # either side of the pod
    kiosk_pitch: float = 1.0  # measured in photo 39
    oak_posts: bool = True  # light-oak posts between counter positions
    service_fittings: bool = False
    carpet_half_width: float | None = None  # metres from the island axis
    head_sign: bool = False  # a sign board over the island's head

    east_first: bool = False
    backboard_height_m: float = 3.8  # top of the centre backboard, from the floor
    # Metres between successive staggered upper supports, alternating east and
    # west. Applies with oak_posts, a ring and a pod; None keeps a post per counter.
    pier_pitch_m: float | None = None
    # Island centre line to the passenger side of the desks, shared by both banks.
    counter_face_m: float = COUNTER_FACE_M
    # C05: a loading lip barely above the floor, feeding an inclined transfer.
    low_intake: bool = False
    # Desks mirror in pairs, their two baggage lanes side by side between them.
    paired_intakes: bool = False
    # Scale every desk and baggage station along the row by counter_pitch / 2.2.
    # Trial dimensions, assumed and not surveyed.
    compact_bays: bool = False
    # Solid white shelf filling the spine between the pier caps (spine_deck_*).
    # Needs compact_bays and staggered piers. Off for generic halls. Assumed.
    spine_deck: bool = False
    # Printed-glass screen round the rear arc (tail_glass_0..11), and the belt,
    # backboard and bulkheads trimmed short of it. Needs a ring. Xiang'an T1 only.
    glazed_tail: bool = False

    def __post_init__(self) -> None:
        if self.service_fittings and self.pod:
            # Same depth as _pod builds. _lowered_desk's toe sits 0.045 m behind
            # the face, so the face must be deeper than the recess plus that.
            pod = self.pod
            depth = min(0.62, pod.radius - pod.wall_radius - 0.06)
            thickness = depth * math.cos(pod.bay_half_segments * DESK_STEP)
            if thickness - pod.bay_recess_m - 0.045 <= 0:
                raise ValueError("bay_recess_m leaves no backing above the toe")
        if self.service_fittings and self.pod and self.pod.desk_setback_m:
            # The chord cuts inside the arc. Include the rear slab overhang
            # in the clearance, even when the tangent panels would fit.
            pod = self.pod
            back = (pod.radius - 0.62) * math.cos(pod.bay_half_segments * DESK_STEP)
            gap = pod.core_y - pod.wall_radius - (pod.desk_y - back + BAY_OVERHANG_M)
            if gap < CORE_MIN_CLEAR_M:
                raise ValueError("Lowered bay too close to the core")
        if self.glazed_tail and self.ring is None:
            raise ValueError("glazed_tail needs a ring")
        if self.ring is not None and not (
            math.isfinite(self.ring.tail_extension_m)
            and self.ring.tail_extension_m >= 0
        ):
            raise ValueError("tail_extension_m must be finite and not negative")
        if self.compact_bays:
            if not (math.isfinite(self.counter_pitch) and self.counter_pitch > 0):
                raise ValueError("compact_bays needs a finite, positive counter_pitch")
        elif self.paired_intakes and not (
            math.isfinite(self.counter_pitch) and self.counter_pitch >= 2.2
        ):
            raise ValueError("paired_intakes needs a finite counter_pitch >= 2.2 m")
        pitch = self.pier_pitch_m
        # Caps on opposite sides meet at x = 0, so their 0.42 m widths must not overlap.
        if pitch is not None and not (math.isfinite(pitch) and pitch >= 0.42):
            raise ValueError("pier_pitch_m must be finite and at least 0.42 m")

    @property
    def bay_scale(self) -> float:
        """Longitudinal size of a bay relative to the 2.2 m design."""
        return self.counter_pitch / 2.2 if self.compact_bays else 1.0

    @property
    def staggered_piers(self) -> bool:
        return (
            self.pier_pitch_m is not None
            and self.oak_posts
            and self.ring is not None
            and self.pod is not None
        )

    def first_number(self, side: int) -> int:
        if self.east_first:
            return 1 if side > 0 else 1 + self.counters - self.counters_west
        return 1 if side < 0 else self.counters_west + 1

    def row(self, side: int) -> list[float]:
        """Desk centres for both geometry and the people standing at it."""
        count = self.counters_west if side < 0 else self.counters - self.counters_west
        f = self.bay_scale
        if self.compact_bays:
            available = [0.49 + n * self.counter_pitch for n in range(max(count, 0))]
        else:
            available = counter_offsets(self.length, self.counter_pitch)
        if not 0 <= count <= len(available):
            raise ValueError(f"{count} counters do not fit on this row")
        ys = available[:count]
        if not (self.paired_intakes or self.compact_bays):
            return ys
        if self.paired_intakes:
            stagger = self.counter_pitch - 1.18 * f
            ys = [y + stagger * (n % 2) for n, y in enumerate(ys)]
        for n, y in enumerate(ys):
            lane = self.lane_y(n, y)
            low = min(y - 0.58 * f, lane - 0.51 * f)
            high = max(y + 0.58 * f, lane + 0.51 * f)
            if low < 0 or high > self.length:
                raise ValueError(f"{count} counters do not fit on this row")
        return ys

    def lane_y(self, n: int, y: float) -> float:
        """Baggage lane centre for desk n, whose physical centre is y."""
        direction = -1 if self.paired_intakes and n % 2 else 1
        return y + direction * self.counter_pitch / 2

    def ring_ends(self) -> tuple[float, float, float]:
        """The ring's half width and the local y of its landside and far
        arcs' centres."""
        assert self.ring is not None
        half_w = self.ring.head_width / 2
        landside = self.pod.head_y if self.pod else half_w - 0.4
        extension = self.ring.tail_extension_m
        return half_w, landside, self.length - half_w + 0.4 + extension

    @property
    def tail_ledge(self) -> bool:
        """Whether the rear arc is extended and the side returns are built."""
        return (
            self.glazed_tail
            and self.ring is not None
            and self.ring.tail_extension_m > 0
            and self.compact_bays
            and self.paired_intakes
        )

    def tail_return_end(self) -> float:
        """Local y of the side returns' worktop end: the last worktop edge
        across both banks, plus 0.38 m (as _tail_limit's ramp offset)."""
        f = self.bay_scale
        return max(y + 0.58 * f for s in (-1, 1) for y in self.row(s)) + 0.38

    def under_soffit(self, x: float, y: float) -> bool:
        """Whether local (x, y) is under the ring's soffit band."""
        if self.ring is None:
            return False
        half_w, ya, yb = self.ring_ends()
        outer = half_w + self.ring.brim_m
        dy = max(ya - y, 0.0, y - yb)
        return math.hypot(x, dy) < outer


class _StationBuilder:
    """Builds one desk and its baggage lane at the 2.2 m design size, scaling
    local Y about the desk's physical centre. X and Z pass through.

    Callers give unscaled offsets from the desk centre. Lights and ring
    projections take physical positions and do not go through this.
    """

    def __init__(self, kit: Builder, y: float, scale: float) -> None:
        self.kit, self.y, self.scale = kit, y, scale

    def _point(self, p) -> tuple[float, float, float]:
        return (p[0], self.y + (p[1] - self.y) * self.scale, p[2])

    def box(self, part, centre, half, look, **kwargs) -> None:
        euler = kwargs.get("euler_deg")
        yaw = math.radians(euler[2] if euler else kwargs.get("yaw_deg", 0.0))
        c, s = math.cos(yaw), math.sin(yaw)
        # Stretch of each horizontal box axis under the Y scale.
        sx, sy = math.hypot(c, self.scale * s), math.hypot(s, self.scale * c)
        screen = kwargs.get("screen")
        if screen:
            kwargs["screen"] = {**screen, "width_m": screen["width_m"] * sx}
        half = (half[0] * sx, half[1] * sy, half[2])
        self.kit.box(part, self._point(centre), half, look, **kwargs)

    def cylinder(self, part, x, y, radius, height, look, **kwargs) -> None:
        # Upright parts stay round: move the axis, keep the X size.
        y = self._point((x, y, 0))[1]
        self.kit.cylinder(part, x, y, radius, height, look, **kwargs)

    def strut(self, part, start, end, radius, look, **kwargs) -> None:
        self.kit.strut(
            part, self._point(start), self._point(end), radius, look, **kwargs
        )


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
    if spec.carpet_half_width is not None:
        _carpet(kit, spec)
    white = ("panel", looks.panel)

    def end_y(reach: float) -> float:
        # Far end of a long part whose outer edge is reach from the axis.
        return min(span, _tail_limit(spec, letter, reach)) if spec.glazed_tail else span

    end = end_y(0.6)
    kit.box("belt", (0, end / 2, 0.35), (0.6, end / 2, 0.35), ("rubber", None),
            cls="baggage_belt")  # fmt: skip
    half_height = spec.backboard_height_m / 2
    end = end_y(0.15)
    kit.box("backboard", (0, end / 2, half_height), (0.15, end / 2, half_height),
            white, cls="partition")  # fmt: skip
    lintel = 2.70
    for side in (-1, 1):
        face = side * spec.counter_face_m
        end = end_y(spec.counter_face_m)  # |x| of the centre, 0.5 m out, plus 0.5
        kit.box(f"bulkhead_{SIDE[side]}", (face - side * 0.5, end / 2, lintel + 0.35),
                (0.5, end / 2, 0.35), white, cls="bulkhead")  # fmt: skip
        ys = spec.row(side)
        for n, y in enumerate(ys):
            number = spec.first_number(side) + n
            _counter(kit, spec, looks, side, n, face, y, f"{letter}{number}")
            if spec.service_fittings and spec.ring:
                half_w, _, yb = spec.ring_ends()
                radius = half_w - spec.ring.soffit_inner_m - spec.ring.inset + 0.02
                wide = spec.counter_face_m > COUNTER_FACE_M
                fixtures.counter_light(
                    kit,
                    f"{SIDE[side]}_{n}",
                    side,
                    face,
                    y,
                    spec.lane_y(n, y),
                    spec.ring.end_liner_z if y > yb else spec.ring.canopy_z,
                    lintel,
                    tail_disc=(radius, yb) if wide else None,
                    paired=spec.paired_intakes,
                    scale=spec.bay_scale,
                )
        _queue(kit, spec, looks, side, face)
    if spec.staggered_piers:
        _pier_supports(kit, spec)
    if spec.pod is not None:
        _pod(kit, spec, looks, letter)
        if spec.service_fittings:
            fixtures.pod(kit, spec, letter)
    _kiosks(kit, spec, looks)
    if spec.ring is not None:
        _ring(kit, spec, looks, k, letter)
    if spec.glazed_tail:
        _tail_glass(kit, spec)
    if spec.tail_ledge:
        _tail_returns(kit, spec, white)
    if spec.head_sign:
        half = spec.counter_face_m + 1.2
        kit.box("sign", (0, -0.2, 3.4), (half, 0.1, 0.6), ("sign", looks.letter),
                cls="sign")  # fmt: skip


def _glass_radius(spec: CheckinIsland) -> float:
    """The tail screen's radius about the far arc's centre: the canopy disc's,
    less 0.157 m (the Blender study's value; an estimate)."""
    ring = spec.ring
    half_w = spec.ring_ends()[0]
    return half_w - ring.soffit_inner_m - ring.inset + 0.02 - 0.157


def _tail_limit(spec: CheckinIsland, letter: str, reach: float) -> float:
    """Local y where the belt, backboard or a bulkhead must end (front at 0).

    reach: the part's outer edge from the axis. It stays inside the screen's
    circle less 0.224 m, so it does not pierce the glass, and short of the
    rear: F's lining at the far arc's centre + 0.414, else the last worktop's
    end (y + 0.58 m, scaled by bay_scale) + 0.38 - 0.254 + 0.284, the Blender
    study's ramp, post and screen offsets. All estimates.
    """
    yb = spec.ring_ends()[2]
    circle = yb + math.sqrt(max(_glass_radius(spec) ** 2 - reach**2, 0.0)) - 0.224
    if letter == "F":
        rear = yb + 0.414
    else:
        f = spec.bay_scale
        worktop = max(
            (y + 0.58 * f for side in (-1, 1) for y in spec.row(side)), default=yb
        )
        rear = worktop + 0.38 - 0.254 + 0.284
    limit = min(circle, rear)
    if limit <= 0:
        raise ValueError("glazed_tail leaves no length for the belt and backboard")
    return limit


def _tail_glass(kit: Builder, spec: CheckinIsland) -> None:
    """Twelve straight chords of printed glass round the far arc, j = -6..5
    in steps of 0.188 rad about the axis (tail_glass_{j + 6}). Chord j = -1
    is the opening: only a transom above the door head. Panels stand on the
    floor (the base shoe's foot included) up to the end liner. Collision as
    the glass lifts: a partition. Thickness and heights are estimates."""
    ring, yb = spec.ring, spec.ring_ends()[2]
    radius, step = _glass_radius(spec), 0.188
    for j in range(-6, 6):
        ax, ay = radius * math.sin(j * step), yb + radius * math.cos(j * step)
        bx = radius * math.sin((j + 1) * step)
        by = yb + radius * math.cos((j + 1) * step)
        if j == -1:
            z0, z1, half_t = 2.514, ring.end_liner_z - 0.036, 0.008
        else:
            z0, z1, half_t = 0.009, ring.end_liner_z - 0.049, 0.007
        kit.box(
            f"tail_glass_{j + 6}",
            ((ax + bx) / 2, (ay + by) / 2, (z0 + z1) / 2),
            ((math.hypot(bx - ax, by - ay) + 0.002) / 2, half_t, (z1 - z0) / 2),
            TAIL_GLASS,
            cls="partition",
            yaw_deg=math.degrees(math.atan2(by - ay, bx - ax)),
        )


def _tail_returns(kit: Builder, spec: CheckinIsland, white) -> None:
    """A raised return beside each end of the glass (G04, G05, L07): a long
    level shoulder, then a shorter ramp down to the glass.

    Per side, from a, the outer end of the curved glass (chord j = -6 or 5's
    outer end, at 6 steps of 0.188 rad), to d, the last worktop's edge across
    both banks + 0.38 m, running -y. It is 2.85 m wide, towards the outside.
    The first 2.55 m from a is the slope, its top rising from z = 0.235 to
    1.071; the rest is level at 1.071. All sizes, as the 2.55 m, are estimates.

    Collision must block at the ground over the full footprint, so each is a
    solid: tail_flat (base 0.009), tail_toe (0.009..0.19) and six tail_fill
    boxes up to the slope's underside at each one's low end (never above the
    cover, so conservative), under tail_slope, a thin tilted box. Blender
    replaces the fill with the exact profile. A glass pane, tail_side, stands
    at a's x from d to a. All class partition or checkin_counter, panel.
    """
    radius, yb = _glass_radius(spec), spec.ring_ends()[2]
    angle = 6 * 0.188
    ay, d = yb + radius * math.cos(angle), spec.tail_return_end()
    run, ramp, width = ay - d, 2.55, 2.85
    top_lo, top_hi, thick, base = 0.235, 1.071, 0.04, 0.009
    if not (math.isfinite(run) and run > ramp):
        raise ValueError("tail_extension_m leaves no level run for the side return")
    rise = top_hi - top_lo
    theta = math.atan2(rise, ramp)
    under = thick / math.cos(theta)  # the cover's underside, below its top, in z
    y_slope = ay - ramp  # where the slope meets the level run
    toe_top, fill_n = 0.19, 6
    for side in (-1, 1):
        key = SIDE[side]
        ax = side * radius * math.sin(angle)
        cx = ax + side * width / 2
        hx = width / 2
        # The shoulder.
        kit.box(f"tail_flat_{key}", (cx, (d + y_slope) / 2, (top_hi + base) / 2),
                (hx, (y_slope - d) / 2, (top_hi - base) / 2), white,
                cls="partition")  # fmt: skip
        kit.box(f"tail_toe_{key}", (cx, (y_slope + ay) / 2, (toe_top + base) / 2),
                (hx, ramp / 2, (toe_top - base) / 2), ("steel", "0.52 0.30 0.13 1"),
                cls="partition")  # fmt: skip
        # Slope's top plane rises towards -y: long axis (0, cos, -sin) is
        # rotateX(-theta). Its centre lies half the thickness below the plane.
        zc = (top_lo + top_hi) / 2 - under / 2
        kit.box(f"tail_slope_{key}", (cx, ay - ramp / 2, zc),
                (hx, math.hypot(ramp, rise) / 2, thick / 2), white,
                cls="partition", euler_deg=(-math.degrees(theta), 0, 0))  # fmt: skip
        for i in range(fill_n):
            y0, y1 = y_slope + ramp * i / fill_n, y_slope + ramp * (i + 1) / fill_n
            # The low end of the cover over this piece is its landside y1.
            z1 = top_lo + rise * (ay - y1) / ramp - under
            if z1 > toe_top + 1e-3:
                kit.box(f"tail_fill_{key}_{i}", (cx, (y0 + y1) / 2, (toe_top + z1) / 2),
                        (hx, (y1 - y0) / 2, (z1 - toe_top) / 2), white,
                        cls="partition")  # fmt: skip
        z0, z1 = 0.119, spec.ring.end_liner_z - 0.047
        kit.box(
            f"tail_side_{key}",
            (ax, (d + ay) / 2, (z0 + z1) / 2),
            (0.0085, run / 2, (z1 - z0) / 2),
            TAIL_GLASS,
            cls="partition",
        )


def _pier_supports(kit: Builder, spec: CheckinIsland) -> None:
    """Staggered oak piers from the canopy down to steel caps on the backboard.

    Stations n = 0..counters_west-1 alternate east (even) and west (odd).
    All dimensions are in metres, box sizes as half extents. The first station,
    offset from the pod and section sizes follow the F prototype; they are
    assumed, not surveyed. The x offset follows the daylight well's width.
    """
    ring, pod, pitch = spec.ring, spec.pod, spec.pier_pitch_m
    oak_hx, oak_hy = 0.246, 0.2075
    cap_hy, cap_height = 0.21, 0.08
    seat_hx = 0.15  # the backboard's half thickness
    board = spec.backboard_height_m
    base, top = board + 0.19, ring.canopy_z
    cap_bottom = base - cap_height
    stations = [pod.y + 3.395 + n * pitch for n in range(spec.counters_west)]
    if not (
        all(math.isfinite(v) for v in (board, base, top, ring.well_width_m, *stations))
        and 0 < board
        and base < top
        and ring.well_width_m >= 0
    ):
        raise ValueError("Staggered piers need finite height between cap and canopy")
    if stations and (stations[0] <= -cap_hy or stations[-1] + cap_hy > spec.length):
        raise ValueError("Every staggered pier seat must bear on the backboard")
    for n, y in enumerate(stations):
        side = 1 if n % 2 == 0 else -1
        key = f"{SIDE[side]}_{n}"
        x = ring.well_width_m / 2 + 0.338
        outer = x + oak_hx
        kit.box(
            f"oak_{key}",
            (side * x, y, (base + top) / 2),
            (oak_hx, oak_hy, (top - base) / 2),
            ("oak", None),
            cls="partition",
        )
        kit.box(
            f"pier_cap_{key}",
            (side * outer / 2, y, base - cap_height / 2),
            (outer / 2, cap_hy, cap_height / 2),
            ("steel", None),
            cls="partition",
        )
        # The backboard starts at y = 0; do not let the first seat overhang it.
        y0, y1 = max(0.0, y - cap_hy), y + cap_hy
        kit.box(
            f"pier_seat_{key}",
            (0, (y0 + y1) / 2, (board + cap_bottom) / 2),
            (seat_hx, (y1 - y0) / 2, (cap_bottom - board) / 2),
            ("steel", None),
            cls="partition",
        )
    if spec.spine_deck and spec.compact_bays:
        _spine_deck(kit, spec, stations, outer_x=ring.well_width_m / 2 + 0.338 + oak_hx,
                    z=(cap_bottom, base), cap_hy=cap_hy)  # fmt: skip


def _spine_deck(
    kit: Builder, spec: CheckinIsland, stations, outer_x, z, cap_hy
) -> None:
    """Laminate shelf level with the caps, filling the gaps.

    Each cap fills x 0..side*outer_x over its y span; the deck takes the other
    half there and the full width in the gaps, so no two boxes overlap. It runs
    from y = 0 to the last worktop's end (both rows), and stays at |x| <= outer_x,
    well inside the desks, housings and conveyor (belt top 0.7 m, deck at z >= 1.55).
    """
    f = spec.bay_scale
    end = max(y + 0.58 * f for side in (-1, 1) for y in spec.row(side)[-1:])
    end = min(end, spec.length)
    zc, hz = (z[0] + z[1]) / 2, (z[1] - z[0]) / 2
    cursor, n = 0.0, 0

    def piece(y0, y1, cx, hx):
        nonlocal n
        if y1 - y0 > 1e-6:
            kit.box(f"spine_deck_{n}", (cx, (y0 + y1) / 2, zc), (hx, (y1 - y0) / 2, hz),
                    ("laminate", WHITE), cls="partition")  # fmt: skip
            n += 1

    for i, y in enumerate(stations):
        side = 1 if i % 2 == 0 else -1  # as _pier_supports: even east, odd west
        y0, y1 = max(0.0, y - cap_hy), min(end, y + cap_hy)
        piece(cursor, min(y0, end), 0.0, outer_x)  # gap before this cap
        piece(max(y0, cursor), y1, -side * outer_x / 2, outer_x / 2)  # missing half
        cursor = max(cursor, y1)
    piece(cursor, end, 0.0, outer_x)  # last cap to the last worktop end


def _carpet(kit: Builder, spec: CheckinIsland) -> None:
    """Flat floor finish following the island racetrack, never a route obstacle."""
    r = spec.carpet_half_width
    if (
        spec.ring is None
        or r is None
        or not spec.counter_face_m < r < spec.counter_face_m + spec.queue_depth
    ):
        raise ValueError("Carpet requires a ring and must end inside the queue")
    _, a, b = spec.ring_ends()
    # Offset the straight run by a millimetre to avoid coplanar top faces.
    surface = ("island_carpet", None)
    kit.box(
        "carpet", (0, (a + b) / 2, 0.003), (r, (b - a) / 2, 0.003), surface, cls="floor"
    )
    for end, y in (("head", a), ("tail", b)):
        kit.cylinder("carpet_" + end, 0, y, r, 0.005, surface, cls="floor")


def _counter(kit: Builder, spec, looks, side, n, face, y, label) -> None:
    f = spec.bay_scale
    # The lane in the station's unscaled coordinates.
    by = y + (spec.lane_y(n, y) - y) / f
    if f != 1:
        kit = _StationBuilder(kit, y, f)
    s = SIDE[side]
    key = f"{s}_{n}"
    cx = face - side * 0.9
    # C04 shows an operator sitting between the passenger ledge and
    # the transfer belt. Keep the measured aisle face and scale extents.
    half_depth = 0.245 if spec.service_fittings else 0.9
    top_depth = 0.32 if spec.service_fittings else 0.93
    kit.box(
        f"desk_{key}",
        (face - side * half_depth, y, 0.53),
        (half_depth, 0.55, 0.53),
        ("laminate", looks.panel),
        cls="checkin_counter",
    )
    kit.box(
        f"worktop_{key}",
        (face - side * (top_depth - 0.03), y, 1.09),
        (top_depth, 0.58, 0.03),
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
    half = min(0.4, (spec.counter_pitch / f - 1.18) / 2)
    kit.box(
        f"scale_{key}",
        (cx, by, 0.053 if spec.low_intake else 0.18),
        (0.94, half, 0.053 if spec.low_intake else 0.18),
        ("rubber", None),
        cls="baggage_scale",
    )
    for t in (-1, 1):
        kit.box(
            f"rail_{key}_{SIDE[t]}",
            (cx, by + t * (half - 0.02), 0.145 if spec.low_intake else 0.38),
            (0.96, 0.02, 0.105),
            ("steel", None),
            cls="baggage_belt",
        )
    for i in range(3):
        rx = face - side * (0.09 * i)
        kit.strut(
            f"roller_{key}_{i}",
            (rx, by - half + 0.04, 0.084 if spec.low_intake else 0.382),
            (rx, by + half - 0.04, 0.084 if spec.low_intake else 0.382),
            0.035,
            ("steel", None),
            cls="baggage_belt",
        )
    kit.box(
        f"status_{key}",
        (face + side * 0.045, by, 0.095 if spec.low_intake else 0.18),
        (0.01, 0.11, 0.01),
        ("display", "0.1 0.95 0.65 1"),
        cls="monitor",
    )
    if spec.service_fittings:
        shared = 0
        if spec.paired_intakes and (n ^ 1) < len(spec.row(side)):
            shared = -1 if n % 2 else 1
        # Portal silhouettes: only Xiang'an T1's compact staggered paired lows.
        portal = (
            spec.compact_bays
            and spec.paired_intakes
            and spec.low_intake
            and spec.staggered_piers
        )
        fixtures.counter(
            kit, key, side, face, y, by, half, n, spec.low_intake, shared, portal=portal
        )
        fixtures.workstation(kit, key, side, face, y)
    # Small differences in the position of the swivelling passenger monitors.
    shift = (0.10, -0.115, 0.0)[n % 3] if spec.service_fittings else 0
    _monitor(
        kit,
        key,
        face - side * 0.46,
        y + side * (-0.29 + shift * 0.15) if spec.service_fittings else y,
        1.12,
        side * 90 - 58 * shift,
    )
    if spec.staggered_piers:
        # A pendant from the lintel (z = 2.70 m) down the housing's rear face,
        # 0.095 m deep inboard. The oak piers are built by _pier_supports.
        back = face - side * (0.12 + 0.06)
        kit.box(
            f"bracket_{key}",
            (back - side * 0.095 / 2, y, (2.70 + 2.265) / 2),
            (0.095 / 2, 0.07, (2.70 - 2.265) / 2),
            ("steel", None),
            cls="partition",
        )
    elif spec.oak_posts:
        # Carry the overhead bracket on the rear housing, clear of the chair.
        post_x = face - side * 1.86 if spec.service_fittings else cx - 0.56 * side
        base = 0.0 if spec.service_fittings else 1.12
        kit.box(
            f"oak_{key}",
            (post_x, y, (2.70 + base) / 2),
            (0.135, 0.265, (2.70 - base) / 2),
            ("oak", None),
            cls="partition",
        )
        # End the support on the rear of the monitor housing. Extending
        # both ends about the old midpoint can puncture the display.
        back = face - side * (0.12 + 0.06)
        kit.box(
            f"bracket_{key}",
            ((back + post_x) / 2, y, 2.32),
            (abs(back - post_x) / 2, 0.07, 0.055),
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
    if spec.tail_ledge:
        # Stop 0.25 m short of the side returns' worktop end, d, so no post,
        # foot or tape meets their ledge. Belts shorten with the posts.
        posts = [y for y in posts if y <= spec.tail_return_end() - 0.25 + 1e-9]
        if len(posts) < 3:
            raise ValueError("tail_extension_m leaves no room for the queue posts")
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
            if spec.service_fittings:
                # S08: narrow black belt cassette and a rolled stainless foot.
                # Keep the travel envelope within the existing base radius.
                for tag, radius, bottom, height, look in (
                    ("shoe", 0.156, 0.046, 0.018, ("steel", None)),
                    ("collar", 0.063, 0.064, 0.027, ("shutter", None)),
                    ("cassette", 0.047, 0.904, 0.091, ("rubber", ".024 .029 .039 1")),
                    ("cap", 0.048, 0.995, 0.014, ("steel", None)),
                ):
                    kit.cylinder(
                        f"{tag}_{s}_{r}_{n}",
                        qx,
                        y,
                        radius,
                        height,
                        look,
                        cls="stanchion",
                        z0=bottom,
                    )
        y_a, y_b = posts[0], posts[-1]
        if r % 2 == 0:
            y_a += 2.0
        else:
            y_b -= 2.0
        kit.box(
            f"tape_{s}_{r}",
            (qx, (y_a + y_b) / 2, 0.95),
            (0.002 if spec.service_fittings else 0.01, (y_b - y_a) / 2, 0.03),
            ("fabric", looks.queue_belt),
            cls="queue_belt",
        )


BAY_DROP = 0.32  # F01/F02: the lowered worktop sits this far under the counter
BAY_SLAB = 0.08  # its visible slab, flat and sloped alike


def _lowered_desk(kit: Builder, pod: Pod, half_angle: float, depth: float) -> float:
    """F01/C09: a recessed flat bay with a continuous worktop.

    The first desk sector either side slopes up to the counter (see _pod).

    The arc ends define the chord. The drop and pod.bay_recess_m are visual
    estimates.
    Return the panel's distance from the axis so its sign stays flush.
    """
    chord = pod.radius * math.cos(half_angle)
    half = pod.radius * math.sin(half_angle)
    front = chord - pod.bay_recess_m
    rear = (pod.radius - depth) * math.cos(half_angle)
    top = pod.counter_m - BAY_DROP
    white = ("solid_surface", None)

    def slab(name, outer, inner, low, high, finish):
        kit.box(
            "pod_bay_" + name,
            (0, pod.desk_y - (outer + inner) / 2, (low + high) / 2),
            (half, (outer - inner) / 2, (high - low) / 2),
            finish,
            cls="information_desk",
        )

    slab("toe", front - 0.045, rear, 0, pod.plinth_m, ("champagne", None))
    slab("face", front, rear, pod.plinth_m, top - BAY_SLAB, white)
    slab("top", chord + 0.018, rear - BAY_OVERHANG_M, top - BAY_SLAB, top, white)
    # The sloping returns (pod_bay_cheek_*) rise from this top; _pod builds
    # them with the two adjacent desk sectors.
    for side in (-1, 1):
        kit.box(
            "pod_bay_return_" + SIDE[side],
            (
                side * (half - 0.028),
                pod.desk_y - (chord + front) / 2,
                (pod.plinth_m + top - BAY_SLAB) / 2,
            ),
            (0.032, (chord - front) / 2, (top - BAY_SLAB - pod.plinth_m) / 2),
            white,
            cls="information_desk",
        )
        kit.box(
            "pod_bay_trim_" + SIDE[side],
            (
                side * (half - 0.024),
                pod.desk_y - (chord + front) / 2 + 0.048,
                pod.plinth_m / 2,
            ),
            (0.034, (chord - front) / 2 + 0.005, pod.plinth_m / 2),
            ("champagne", None),
            cls="information_desk",
        )
    # Small blue tabletop placard visible at the lowered position (F01).
    # The text cannot be resolved, so leave the face unlettered.
    x, y = half * 0.53, pod.desk_y - chord + 0.16
    kit.box(
        "pod_card_base",
        (x, y, top + 0.005),
        (0.12, 0.058, 0.005),
        ("shutter", None),
        cls="sign",
    )
    kit.box(
        "pod_card_frame",
        (x, y, top + 0.091),
        (0.113, 0.006, 0.087),
        white,
        cls="sign",
        euler_deg=(-14, 0, 0),
    )
    kit.box(
        "pod_card_face",
        (x, y - 0.007, top + 0.093),
        (0.106, 0.002, 0.078),
        ("laminate", "0.028 0.14 0.31 1"),
        cls="sign",
        euler_deg=(-14, 0, 0),
    )
    return front


def _bay_slope(kit, pod, depth, index, angle, step, white):
    """F01/F02. Join the flat bay to the next full-height tangent panel."""
    side = 1 if angle > 0 else -1
    # Orient the slope like its high neighbour. Otherwise the two tops
    # intersect at the front edge but leave a step at the rear.
    bearing = angle + side * step
    sn, cs = math.sin(bearing), math.cos(bearing)
    run = 2 * pod.radius * math.tan(step / 2)
    slope = math.atan2(BAY_DROP, run)
    rise, horizontal = math.sin(slope), math.cos(slope)
    # Measure back from the high edge in the neighbour's local frame.
    edge = (pod.radius + 0.012) * math.tan(step / 2)
    slab = BAY_SLAB * horizontal
    for name, sink, thickness, radius, width in (
        (f"pod_top_{index}", 0, slab, pod.radius + 0.010, depth + 0.044),
        (
            "pod_bay_cheek_" + SIDE[side],
            slab - 0.01,
            (BAY_DROP + 0.01) * horizontal,
            pod.radius - 0.014,
            depth - 0.016,
        ),
    ):
        # Bury the low end in the horizontal slab, including its underside.
        length = math.hypot(run, BAY_DROP) + BAY_SLAB * rise
        offset = sink + thickness / 2
        along = side * (offset * rise - edge - length / 2 * horizontal)
        radial = radius - width / 2
        kit.box(
            name,
            (
                radial * sn + along * cs,
                pod.desk_y - radial * cs + along * sn,
                pod.counter_m - length / 2 * rise - offset * horizontal,
            ),
            (length / 2, width / 2, thickness / 2),
            white,
            cls="information_desk",
            euler_deg=(0, -side * math.degrees(slope), math.degrees(bearing)),
        )


def _smooth(lo: float, hi: float, v: float) -> float:
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    return t * t * (3 - 2 * t)


def _shoulder_points(pod: Pod, a: float, start: tuple, chords: int) -> list:
    """Sample the shoulder cubic at chords + 1 points, from start to the tip.

    Both inner control points lie shoulder_control of the way from their end
    to the corner where the tangent at start (panel angle a) meets the tangent
    at the tip (the sweep). The tip is exact: sweep >= 90 deg, so wing_m and
    desk_setback_m are both fully eased in there.
    """
    x, y = start
    sweep = math.radians(pod.half_sweep_deg)
    u = (pod.radius + pod.wing_m) * math.sin(sweep)
    v = -pod.radius * math.cos(sweep) - pod.desk_setback_m
    kl = (math.sin(sweep) * (u - x) - math.cos(sweep) * (v - y)) / math.sin(sweep - a)
    px, py = x + math.cos(a) * kl, y + math.sin(a) * kl
    c = pod.shoulder_control
    points = []
    for k in range(chords + 1):
        t = k / chords
        s = 1 - t
        ka, kb = 3 * t * s * s * c, 3 * s * t * t * c
        left, right = 1 - t * t * (3 - 2 * t) - ka, t * t * (3 - 2 * t) - kb
        kc = ka + kb
        points.append((left * x + right * u + kc * px, left * y + right * v + kc * py))
    return points


def _wing_points(pod: Pod, step: float, count: int) -> tuple[int, list]:
    """Flared boundary points on the +x side, from the last unchanged panel.

    Sectors before the returned first sector keep their tangent panels: those
    centred inside WING_START, or before SHOULDER_FIRST with shoulder_control.
    The first point is the last such panel's exact outer corner. Without
    shoulder_control the others sit at the regular edge angles eased onto
    half_sweep_deg, widened laterally by wing_m. With it, they sample one
    cubic from the corner to the tip (see _shoulder_points).
    Local y is relative to desk_y. Both forms keep the tip fixed when
    the front is set back. Adjacent chords share their boundary points.
    """
    r, half = pod.radius, count // 2
    if pod.shoulder_control is None:
        first = math.ceil(WING_START / step - 0.5)  # first wing sector, from centre
    else:
        first = SHOULDER_FIRST
    a = (first - 0.5) * step
    w = r * math.tan(step / 2) + 0.001  # the tangent panel's half length
    corner = (r * math.sin(a) + w * math.cos(a), -r * math.cos(a) + w * math.sin(a))
    if pod.shoulder_control is not None:
        return first, _shoulder_points(pod, a, corner, half - first)
    points = [corner]
    full = half * step  # the default sweep
    sweep = math.radians(pod.half_sweep_deg)
    for k in range(first + 1, half + 1):
        u = k * step
        a = u + (sweep - full) * _smooth(WING_START, full, u)
        out = r + pod.wing_m * _smooth(WING_START, math.pi / 2, a)
        drop = pod.desk_setback_m * _smooth(WING_START, sweep, a)
        points.append((out * math.sin(a), -r * math.cos(a) - drop))
    return first, points


def _wing_chord(wing, i: int, count: int, angle: float) -> dict | None:
    """Chord of wing sector i (x, y about the pod centre), or None if central."""
    first, points = wing
    j = abs(2 * i + 1 - count) // 2 - first  # wing sector, outward from centre
    if j < 0:
        return None
    (ax, ay), (bx, by) = points[j], points[j + 1]
    if angle < 0:  # mirror, keeping the chord running toward +x
        (ax, ay), (bx, by) = (-bx, by), (-ax, ay)
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    return {
        "mx": (ax + bx) / 2,
        "my": (ay + by) / 2,
        "nx": -uy,
        "ny": ux,
        "half": length / 2 + 0.001,
        "yaw": math.degrees(math.atan2(uy, ux)),
    }


def _pod(kit: Builder, spec: CheckinIsland, looks: IslandLooks, letter: str) -> None:
    pod, ring = spec.pod, spec.ring
    py, white = pod.desk_y, ("laminate", looks.panel)
    # Tangent panels form one curved desk with a lowered centre. Same
    # primitives in collision, visibility and every visual representation.
    count, step = DESK_SECTORS, DESK_STEP
    depth = min(0.62, pod.radius - pod.wall_radius - 0.06)
    face = pod.radius
    half_bay = pod.bay_half_segments if spec.service_fittings else 0
    if spec.service_fittings and not 1 <= half_bay < count // 2:
        raise ValueError("The lowered bay must leave a curved desk on each side")
    if half_bay:
        white = ("solid_surface", None)
        face = _lowered_desk(kit, pod, half_bay * step, depth)
    wing = _wing_points(pod, step, count) if pod.flared else None
    for i in range(count):
        if count // 2 - half_bay <= i < count // 2 + half_bay:
            continue
        angle = (i + 0.5 - count / 2) * step
        yaw = math.degrees(angle)
        sn, cs = math.sin(angle), math.cos(angle)
        height = pod.counter_m
        if not half_bay:
            height -= 0.32 * max(0, min(1, (0.29 - abs(angle)) / 0.09))
        # The first sector beside the bay slopes from the bay's level up to
        # the counter: a low panel here, and an inclined top and filler below.
        sloped = half_bay and i in (count // 2 - half_bay - 1, count // 2 + half_bay)
        lip = BAY_SLAB if sloped else 0.03
        if sloped:
            height -= BAY_DROP
        chord = _wing_chord(wing, i, count, angle) if wing else None
        plinth, inset = pod.base_section(angle)
        if not (0 < plinth < height - lip and 0 <= inset < depth):
            raise ValueError("Service desk base exceeds the counter section")
        for part, r, d, low, high, look in (
            (
                "plinth",
                pod.radius - inset,
                depth - inset,
                0,
                plinth,
                ("champagne", None) if half_bay else ("steel", "0.59 0.48 0.33 1"),
            ),
            ("panel", pod.radius, depth, plinth, height - lip, white),
            (
                "top",
                pod.radius + 0.012,
                depth + 0.032,
                height - 0.03,
                height,
                white if half_bay else ("laminate", WHITE),
            ),
        ):
            if sloped and part == "top":
                continue
            mid = r - d / 2
            x, y, half_len, part_yaw = (
                mid * sn,
                py - mid * cs,
                r * math.tan(step / 2) + 0.001,
                yaw,
            )
            if chord:
                # Local X along the chord, local Y inward; set back from it.
                back = pod.radius - r + d / 2
                x = chord["mx"] + chord["nx"] * back
                y = py + chord["my"] + chord["ny"] * back
                half_len, part_yaw = chord["half"], chord["yaw"]
            kit.box(
                f"pod_{part}_{i}",
                (x, y, (low + high) / 2),
                (half_len, d / 2, (high - low) / 2),
                look,
                cls="information_desk",
                yaw_deg=part_yaw,
            )
        if sloped:
            _bay_slope(kit, pod, depth, i, angle, step, white)
    kit.box(
        "pod_access",
        (0, py - face - 0.013, 0.45),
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
    py = pod.core_y  # from here on: the core only; the desk keeps pod.desk_y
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
                (washer_r * c, pod.head_y + washer_r * s, washer_z),
                pod.washer_lm,
                ring.downlight_beam_deg,
                # Aim at the core wall, whose centre may sit off the ring's.
                aim=(-offset * c, py - pod.head_y - offset * s, -drop),
            )
    # Continuous UV slices of a single curved departures board.
    slices = 24
    r = pod.wall_radius + 0.047
    # Photo 330 shows a compact screen above the worktop, with an exposed
    # white return either side. Keep the full-width board on other halls.
    # The board at F spans about a third of the core diameter (F01,
    # F02), with a full panel of exposed return on the label side.
    narrow = letter == "F" and spec.service_fittings
    arc = 0.69 if narrow else 0.94 if spec.service_fittings else 1.66
    bottom = pod.counter_m + 0.068 if spec.service_fittings else 0.91
    margin = 0.18 if narrow else 0.11 if spec.service_fittings else 0.02
    h = core_top - bottom - margin
    for i in range(slices):
        a = ((i + 0.5) / slices - 0.5) * arc
        if spec.service_fittings:
            kit.box(
                f"pod_bezel_{i}",
                (r * math.sin(a), py - r * math.cos(a), bottom + h / 2),
                (
                    r * math.tan(arc / (2 * slices))
                    + (0.028 if i in (0, slices - 1) else 0.002),
                    0.021,
                    h / 2 + 0.025,
                ),
                fixtures.DARK,
                cls="monitor",
                yaw_deg=math.degrees(a),
            )
        kit.box(
            f"pod_screen_{i}",
            (r * math.sin(a), py - r * math.cos(a), bottom + h / 2),
            ((r + 0.03) * math.tan(arc / (2 * slices)) + 0.001, 0.027, h / 2),
            ("led_screen", "0.05 0.12 0.30 1"),
            cls="monitor",
            yaw_deg=math.degrees(a),
            screen={
                "content": "pod_fids"
                if letter == "F" and spec.service_fittings
                else "fids",
                "width_m": arc * r,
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
            _kiosk(kit, looks, n, x, y, spec.service_fittings)
            if spec.service_fittings:
                fixtures.kiosk_details(kit, n, x, y)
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


def _kiosk(
    kit: Builder, looks: IslandLooks, n: int, x: float, y: float, detailed: bool
) -> None:
    """A slim kiosk (photos 39, 41, 442): a round foot, a narrow waist, a
    deeper head about 1.6 m tall whose screen leans back toward the
    passenger. Proportions measured against the 1 m spacing in 39."""
    white = ("laminate", looks.panel)
    kit.cylinder(f"kiosk_base_{n}", x, y, 0.24, 0.04, white, cls="kiosk")
    kit.box(f"kiosk_stem_{n}", (x, y + 0.03, 0.5), (0.15, 0.11, 0.46), white,
            cls="kiosk")  # fmt: skip
    centre, depth, tilt = (x, y, 1.27), 0.22, -10
    kit.box(
        f"kiosk_{n}",
        centre,
        (0.296, depth, 0.36),
        white,
        cls="kiosk",
        euler_deg=(tilt, 0, 0),
    )
    if detailed:
        fixtures.kiosk_back(kit, n, centre, depth, tilt, white)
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


def _canopy(
    kit: Builder,
    ring: Ring,
    looks: IslandLooks,
    yc: float,
    half_x: float,
    half_y: float,
) -> None:
    """The straight liner between the end discs, closed or round a daylight well."""
    look = ("plaster", looks.panel)
    z, half_z = ring.canopy_z + 0.08, 0.08
    if ring.well_width_m == 0:
        kit.box("canopy", (0, yc, z), (half_x, half_y, half_z), look, cls="bulkhead")
        return
    t = 0.046
    well_x = ring.well_width_m / 2
    well_y = half_y - half_x - 0.415
    bottom, top = z + half_z, ring.z[1] + ring.fascia_m
    if not (
        0 < well_x <= half_x - t
        and 0 < well_y <= half_y - t
        and math.isfinite(top)
        and bottom < top
    ):
        raise ValueError("The daylight well and its reveals must fit the canopy")
    side_x, end_y = (half_x + well_x) / 2, (half_y + well_y) / 2
    for name, x, y, hx, hy in (
        ("w", -side_x, 0, (half_x - well_x) / 2, half_y),
        ("e", side_x, 0, (half_x - well_x) / 2, half_y),
        ("front", 0, -end_y, well_x, (half_y - well_y) / 2),
        ("rear", 0, end_y, well_x, (half_y - well_y) / 2),
    ):
        kit.box(f"canopy_{name}", (x, yc + y, z), (hx, hy, half_z), look,
                cls="bulkhead")  # fmt: skip
    # The side reveals own the corners; front and rear fit between them.
    for name, x, y, hx, hy in (
        ("w", -well_x - t / 2, 0, t / 2, well_y + t),
        ("e", well_x + t / 2, 0, t / 2, well_y + t),
        ("front", 0, -well_y - t / 2, well_x, t / 2),
        ("rear", 0, well_y + t / 2, well_x, t / 2),
    ):
        kit.box(f"canopy_jamb_{name}", (x, yc + y, (bottom + top) / 2),
                (hx, hy, (top - bottom) / 2), look, cls="bulkhead")  # fmt: skip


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
    # UV distance from the front midline to each counter on either side.
    # The last desks extend into the far bend. Project those centres onto
    # the arc instead of repeating a graphic at an unrelated pitch.
    counter_u = []
    if spec.service_fittings:
        for sign in (-1, 1):
            first = spec.first_number(sign)
            for number, cy in enumerate(spec.row(sign), first):
                run = min(cy, yb) - ya
                bend = math.asin(min(1.0, max(0.0, cy - yb) / half_w))
                travel = ends * chord * (0.5 + bend / math.pi) + run
                counter_u.append((number, round((sign * travel / perimeter) % 1, 6)))
        counter_u.sort()
    angle = math.radians(ring.tilt_deg)
    rise = z1 - z0
    slant = rise / math.cos(angle)
    s = 0.0
    for n, ((x, y), half_len, heading) in enumerate(segments):
        out = (math.sin(math.radians(heading)), -math.cos(math.radians(heading)))
        yaw = round(heading, 3)
        rotation = (ring.tilt_deg, 0, yaw) if ring.tilt_deg else None
        setback = ring.inset / 2
        kit.box(
            f"ring_back_{n}",
            (x - setback * out[0], y - setback * out[1], (z0 + z1) / 2),
            (half_len, ring.back_m / 2, slant / 2),
            ("sign", looks.sign),
            cls="led_screen",
            yaw_deg=yaw,
            euler_deg=rotation,
        )
        # Translate along the panel normal. Hold the emitting face at the
        # recorded bottom/top elevations instead of shrinking its height.
        offset = (ring.back_m / 2 + ring.screen_m) / math.cos(angle) - setback
        offset -= ring.screen_m / 2 * math.cos(angle)
        lit = {
            "content": "ring",
            "label": letter,
            "width_m": round(perimeter, 3),
            "height_m": round(slant, 5),
            "u0": round(s / perimeter, 6),
            "u1": round((s + 2 * half_len) / perimeter, 6),
        }
        if counter_u:
            lit["counter_u"] = counter_u
        colour = looks.ring_colours[(n + k) % len(looks.ring_colours)]
        kit.box(
            f"ring_{n}",
            (
                x + offset * out[0],
                y + offset * out[1],
                (z0 + z1 + ring.screen_m * math.sin(angle)) / 2,
            ),
            (
                half_len + (0.004 if half_len < side else 0),
                ring.screen_m / 2,
                slant / 2,
            ),
            ("led_screen", colour) if ring.lit else ("screen", None),
            cls="led_screen",
            yaw_deg=yaw,
            euler_deg=rotation,
            screen=lit if ring.lit else None,
        )
        s += 2 * half_len
        kit.box(f"ring_fascia_{n}", (x, y, z1 + ring.fascia_m / 2),
                (half_len, 0.06, ring.fascia_m / 2), ("steel", looks.ring_fascia),
                cls="led_screen", yaw_deg=yaw)  # fmt: skip
        if spec.service_fittings:
            fixtures.ring_edges(kit, ring, n, (x, y), yaw, half_len, half_len < side)
    # The white soffit band under the ring, around the canopy. An arc's
    # segments overlap at the band's inner edge; every other one stands 2 mm
    # proud above and below, so overlapping coplanar faces never fight.
    soffit_z, depth = z0 - ring.soffit_m, ring.soffit_m
    inner = half_w - ring.soffit_inner_m - ring.inset
    outer = half_w + ring.brim_m - ring.inset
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
    _canopy(kit, ring, looks, (ya + yb) / 2, inner + 0.02, side)
    for i, y in enumerate((ya, yb)):
        kit.cylinder(
            f"canopy_end_{i}",
            0,
            y,
            inner + 0.02,
            0.14,
            ("plaster", looks.panel),
            cls="bulkhead",
            z0=ring.end_liner_z,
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
        if spec.service_fittings and spec.pod and ly < ya:
            # Aim the head arc's existing lamps at the exposed face of the desk.
            # Leave side queues and cross-aisle optics unchanged.
            inset = 1 - spec.pod.radius / r
            target_z = spec.pod.counter_m * 0.60
            kit.downlight(
                (lx, ly, z), *lamp, aim=(-lx * inset, (ya - ly) * inset, target_z - z)
            )
        elif ring.rear_throw_m and ly > yb and abs(lx) < ring.downlight_pitch_m:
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
        if spec.service_fittings:
            # F01/F02 show a thin illuminated blade. Keep the registered
            # leading plane, put the support directly below the actual blade.
            depth = ring.letter_half_depth_m
            yaw = math.radians(ring.letter_yaw_deg)
            cy = face_y + depth
            kit.cylinder(
                "letter_mount",
                0,
                cy,
                0.068,
                lz - half - z0,
                ("steel", None),
                cls="beam",
                z0=z0,
            )
            kit.box(
                "letter",
                (0, cy, lz),
                (half, depth, half),
                fixtures.DARK,
                cls="sign",
                yaw_deg=ring.letter_yaw_deg,
            )
            for side, name in ((-1, "letter_face"), (1, "letter_back")):
                # Each display sits flush on the carrier, along its rotated normal.
                reach = side * (depth + 0.008)
                kit.box(
                    name,
                    (-reach * math.sin(yaw), cy + reach * math.cos(yaw), lz),
                    (half - 0.061, 0.008, half - 0.055),
                    ("display", looks.letter),
                    cls="sign",
                    yaw_deg=ring.letter_yaw_deg + (0 if side < 0 else 180),
                    screen=dict(
                        content="letter",
                        label=letter,
                        width_m=2 * (half - 0.061),
                        height_m=2 * (half - 0.055),
                    ),
                )
            return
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
