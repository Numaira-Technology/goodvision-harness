"""T1 light court, from H04/H05, G07/G08, T05 and CNS 124-128 s.

Observed: glass lifts, descending flights, glass guards and through-columns.
Inferred: mirrored repetition, offsets to the boat axis and F, all dimensions.
Completion: a bounded lower hall for depth, shadows and landing contacts.
No claim about the onward route, operation of lifts or moving stairs.
"""

from dataclasses import dataclass
from itertools import pairwise
from math import atan2, ceil, cos, degrees, hypot, sin

# H03/H04 and G03. Estimate the section from handrail height as well
# as the projection of the opening. Keep the through-column clear of
# both the descending flight and the landing. Dimensions are provisional.
BRIDGE_HALF = 2.40
# H05 shows a projecting bridge entrance on solid floor with a short
# transverse return. H04 constrains its reach relative to the void.
LANDING_RUN = 1.40
# V13 (oblique) shows the same bronze rail overlapping solid floor at the
# front end too. Estimate from the two front corners in V13 at 40.5 and 41.5 s.
FRONT_LANDING_RUN = 1.70
# Approximate the T05 bridge profile with a parabola, z = RISE * 4t(1-t) along
# the span, on a slab BRIDGE_THICKNESS thick. G03 shows slim supports under it.
BRIDGE_RISE = 0.42
BRIDGE_THICKNESS = 0.50
BRIDGE_BAYS = 15
# A few millimetres of overlap cover rounding at the slab joints.
BRIDGE_OVERLAP = 0.004
BRIDGE_NODE_Z = -2.1  # lower node of the supports, well above the lower floor
BRONZE_OFFSET = 0.172  # bronze rail line inboard of the glass line, unsigned
# H03/H04 put the clear span at about 6.4 to 6.8 upper rail heights.
# V13 shows the bronze tubes below a separate glass guard.
BRONZE_TOP = 0.690
BRONZE_LOW = 0.210
# H03/H04: each transverse bronze return spans ~46% of the clear half-width
# between the bronze lines. Round to an even mm so the half-extent stays whole mm.
TURN_WIDTH = round(0.46 * (BRIDGE_HALF - BRONZE_OFFSET) * 500) / 500
SHAFT_HALF_WIDTH = 1.22
SHAFT_HEAD = 4.48
# G03: the white face alone is a little under half the adjacent lift
# width. The reveal below it is a separate, recessed strip.
FASCIA_TOP = 0.017
FASCIA_DROP = 1.265
DROP = 6.21
RUN = 10.768
FLIGHT_HALF = 1.655
NOTCH_DEPTH = 2 * FLIGHT_HALF
PANES = ("glass", ".055 .19 .17 .26")
INOX = ("steel", ".53 .53 .50 1")
DARK = ("steel", ".108 .122 .129 1")
BRONZE = ("steel", ".374 .219 .117 1")


@dataclass(frozen=True)
class Bay:
    left: float
    right: float
    lift: float
    stairs: float
    half_width: float = SHAFT_HALF_WIDTH
    head: float = SHAFT_HEAD
    # Flights descend outward along X from the upper edge at `stairs`,
    # in a notch of the front deck. Otherwise `stairs` is their centre line.
    outward: bool = False

    @property
    def notch(self):
        if self.stairs < 0:
            return self.left, self.stairs
        return self.stairs, self.right

    def guards(self, front, rear):
        """Keep each flight and lift mouth open. Guard the full rear edge,
        even where a screen overlaps it in the finish model."""
        a, b = self.left, self.right
        u, v = self.lift - self.half_width, self.lift + self.half_width
        if self.outward:
            lip = round(front - NOTCH_DEPTH, 3)
            s = self.stairs
            if s < 0:
                ordered = a < s < u < v < b
                edges = [(a, s, lip), (s, u, front), (v, b, front)]
                outboard = a
            else:
                ordered = a < u < v < s < b
                edges = [(a, u, front), (v, s, front), (s, b, lip)]
                outboard = b
            if not ordered:
                raise ValueError(f"Landing outside the opening: {self}")
        else:
            (u, v), (w, z) = sorted(
                [(u, v), (self.stairs - FLIGHT_HALF, self.stairs + FLIGHT_HALF)]
            )
            if not a < u < v < w < z < b:
                raise ValueError(f"Landing outside the opening: {self}")
            edges = [(a, u, front), (v, w, front), (z, b, front)]
        yield a, front, a, rear
        yield b, front, b, rear
        yield a, rear, b, rear
        for lo, hi, y in edges:
            yield lo, y, hi, y
        if self.outward:
            yield outboard, lip, outboard, front


@dataclass(frozen=True)
class Court:
    front: float
    rear: float
    bays: tuple[Bay, ...]

    def slabs(self, half, start, end):
        if not start < self.front < self.rear < end:
            raise ValueError("Court outside the departure floor")
        notches = sorted(b.notch for b in self.bays if b.outward)
        lip = round(self.front - NOTCH_DEPTH, 3) if notches else self.front
        if not start < lip:
            raise ValueError("Court notch outside the departure floor")
        yield "floor", -half, half, start, lip
        if notches:
            left = -half
            for i, (right, after) in enumerate([*notches, (half, half)]):
                if left >= right:
                    raise ValueError("Overlapping court notches")
                yield f"floor_apron_lip_{i}", left, right, lip, self.front
                left = after
        yield "floor_apron_rear", -half, half, self.rear, end
        left = -half
        for i, right in enumerate([b.left for b in self.bays] + [half]):
            if left >= right:
                raise ValueError("Overlapping court openings")
            yield f"floor_apron_link_{i}", left, right, self.front, self.rear
            if i < len(self.bays):
                left = self.bays[i].right


def plan(axis, fx):
    # Even mm endpoints keep the shared half-size boxes watertight after
    # Hall rounds both position and half-extents to the nearest millimetre.
    # H03 places the inner shafts in front of the tree trunks. In H04
    # they are inboard of the trunks. G03 and G07 place the descending
    # flights outboard of the inner lifts, leaving an uninterrupted rail
    # from the bridge to each lift. Allow clearance past the through-column.
    # The exact offsets and the outer bays remain inferences.
    # Inference (candidate C): BV1bBsw6HE96 at 85 s needs each whole flight
    # visible, and T05, from an estimated standing station at x = 44.807
    # looking -X, shows open void up to the central bridge. Place the outboard
    # edge of the inner opening at |x| = 44.45 (at fx = -90). Not a survey.
    inner_edge = fx + 45.55
    # Inference (plan hypothesis): place the near edge of the outer opening
    # at |x| = 58, so the side deck from 44.45 to 58 supports the second tree
    # at |x| = 54 (at fx = -90).
    edge = fx + 32
    # The inner flights descend outward, parallel to the central tree row
    # (BV1bBsw6HE96 85 s looking along -X; G03, T05).
    # H03/H04 constrain opposite faces of the inner lifts. T05 separates
    # the lift from the trunk in profile. Preserve the 0.17 m landing
    # between the side of the shaft and the top of the flight.
    west = (
        Bay(
            round(edge - 17.02, 3),
            round(edge, 3),
            round(edge - 11.03, 3),
            round(edge - 14.97, 3),
        ),
        Bay(inner_edge, -BRIDGE_HALF, -20.56, -22.07, 1.34, 5.91, outward=True),
    )
    east = tuple(
        Bay(-b.right, -b.left, -b.lift, -b.stairs, b.half_width, b.head, b.outward)
        for b in reversed(west)
    )
    return Court(axis - 7.368, axis + 11.40, west + east)


def recorded(parts):
    """Read the realised edges and axes for Cycles, including edited USDs."""
    link = parts.get("floor_apron_link_0")
    if link is None:
        raise ValueError("Missing court bridges")
    # "floor" stops short of the opening where the front deck is notched.
    front = link["pos"][1] - link["size"][1]
    rear = parts["floor_apron_rear"]["pos"][1] - parts["floor_apron_rear"]["size"][1]
    links = sorted(
        (p["pos"][0] - p["size"][0], p["pos"][0] + p["size"][0])
        for name, p in parts.items()
        if name.startswith("floor_apron_link_")
    )
    bays = []
    for i, ((_, a), (b, _)) in enumerate(pairwise(links)):
        stem = f"court_{i}_"
        shaft = parts[stem + "shaft"]
        lift, _, centre = shaft["pos"]
        p, q = (parts[stem + f"flight_{j}"]["pos"] for j in range(2))
        stairs = (p[0] + q[0]) / 2
        # Legacy flights are paired across X. Outward flights are paired
        # across Y, with their box centres half a run beyond the upper edge.
        outward = abs(p[1] - q[1]) > abs(p[0] - q[0])
        if outward:
            stairs = round(stairs - (RUN / 2 if stairs > 0 else -RUN / 2), 3)
        bays.append(
            Bay(
                a,
                b,
                lift,
                stairs,
                shaft["size"][0],
                centre + shaft["size"][2],
                outward,
            )
        )
    if not bays:
        raise ValueError("Missing court bridges")
    return Court(front, rear, tuple(bays))


def _rail(hall, name, x, y, xx, yy, *, centre, first=True, last=True):
    """`first`/`last`: place the end posts. Drop one where another rail
    already stands a post at that joint."""
    along = x == xx
    bronze = along and x in centre
    length = hypot(xx - x, yy - y)

    def box(key, z, width, height, look, inset=0, span=length):
        hall.box(
            name + key,
            ((x + xx) / 2 + inset, (y + yy) / 2, z),
            (width / 2, span / 2, height / 2)
            if along
            else (span / 2, width / 2, height / 2),
            *look,
            cls="railing",
        )

    box("_pane", 0.683 if bronze else 0.587, 0.03, 1.308 if bronze else 1.046, PANES)
    box("_foot", 0.06, 0.092, 0.12, INOX)
    offset = (BRONZE_OFFSET if x < 0 else -BRONZE_OFFSET) if bronze else 0
    metal = BRONZE if bronze else INOX
    for j, h in enumerate((BRONZE_LOW, BRONZE_TOP) if bronze else (0.356, 1.132)):
        box(f"_bar_{j}", h, 0.052, 0.054, metal, offset)
    count = max(1, round(length / 1.45))
    for j in range(0 if first else 1, count + 1 if last else count):
        hall.cylinder(
            name + f"_post_{j}",
            x + (xx - x) * j / count + offset,
            y + (yy - y) * j / count,
            0.024,
            BRONZE_TOP if bronze else 1.14,
            *metal,
            cls="railing",
        )


def _lift(hall, stem, bay, y):
    """One closed tinted volume for collisions, with a legible frame."""

    def box(key, pos, half, look):
        hall.box(stem + key, pos, half, *look, cls="elevator")

    x, w, head = bay.lift, bay.half_width, bay.head
    mid, half = (head - DROP) / 2, (head + DROP) / 2
    box("shaft", (x, y, mid), (w, 1.56, half), PANES)
    box("cap", (x, y, head + 0.066), (w + 0.019, 1.573, 0.071), DARK)
    for i, sign in enumerate((-1, 1)):
        for j, other in enumerate((-1, 1)):
            box(
                f"post_{i}_{j}",
                (x + sign * (w - 0.05), y + other * 1.51, mid),
                (0.066, 0.066, half),
                INOX,
            )
            box(
                f"jamb_{i}_{j}",
                (x + sign * 0.89, y + other * 1.57, 1.34),
                (0.059, 0.082, 1.34),
                INOX,
            )
        box(f"display_{i}", (x, y + sign * 1.59, 2.626), (0.914, 0.062, 0.12), DARK)
        for j, z in enumerate(crossbar_heights(head)):
            box(f"cross_{i}_{j}", (x, y + sign * 1.505, z), (w, 0.071, 0.059), INOX)
            box(
                f"side_{i}_{j}",
                (x + sign * (w - 0.055), y, z),
                (0.071, 1.55, 0.059),
                INOX,
            )
    box("cab", (x, y, 2.404), (w - 0.25, 1.233, 0.076), INOX)


def crossbar_heights(head):
    return (-DROP + 0.08, -3.644, -1.659, 0.12, 2.767, (2.767 + head) / 2, head - 0.059)


def _descent(hall, stem, bay, front):
    x, y, side = bay.stairs, front, 0
    if bay.outward:
        y, side = front - FLIGHT_HALF, 1 if x > 0 else -1
    angle = degrees(atan2(DROP, RUN))
    tilt = (0, side * angle, 0) if side else (-angle, 0, 0)

    def place(across, along, z):
        # Outward flights run along X, with their lanes ordered by increasing Y.
        if side:
            return x + side * along, y + across, z
        return x + across, y + along, z

    def extents(across, along, z):
        return (along, across, z) if side else (across, along, z)

    for j, cx in enumerate((-0.821, 0.821)):

        def inclined(key, a, z, w, h, look, kind):
            hall.box(
                stem + key,
                place(a, RUN / 2, z - DROP / 2),
                extents(w / 2, hypot(DROP, RUN) / 2, h / 2),
                *look,
                euler_deg=tilt,
                cls=kind,
            )

        inclined(f"flight_{j}", cx, -0.279, 1.53, 0.52, DARK, "bulkhead")
        for n in range(34):
            t = (n + 0.5) / 34
            hall.box(
                stem + f"step_{j}_{n}",
                place(cx, RUN * t, -DROP * t - 0.081),
                extents(0.602, RUN / 68 + (0.001 if n else 0), 0.095),
                "steel",
                ".18 .185 .18 1",
                cls="floor",
            )
        for k, edge in enumerate((-0.651, 0.651)):
            inclined(f"shield_{j}_{k}", cx + edge, 0.417, 0.06, 1.012, PANES, "railing")
            inclined(f"rubber_{j}_{k}", cx + edge, 0.963, 0.091, 0.061, DARK, "railing")


def _landing(hall, stem, x, rim, end, *, front=False):
    """H04, H05. End the handrails outside the walking line, then return
    to the transverse glass guard. Use the same boxes for physics and USD.

    `end` lies beyond `rim` along +y (rear) or -y (front=True, named
    `front_landing_`), so lengths use abs() to keep half-sizes positive.
    """
    side = 1 if x > 0 else -1
    inside = x - side * BRONZE_OFFSET
    outside = inside + side * TURN_WIDTH
    name = stem + ("front_landing_" if front else "landing_")
    reach = abs(end - rim) / 2
    for k, z in enumerate((BRONZE_LOW, BRONZE_TOP)):
        hall.box(
            name + f"turn_{k}",
            ((inside + outside) / 2, end, z),
            (TURN_WIDTH / 2, 0.026, 0.027),
            *BRONZE,
            cls="railing",
        )
        hall.box(
            name + f"back_{k}",
            (outside, (end + rim) / 2, z),
            (0.026, reach, 0.027),
            *BRONZE,
            cls="railing",
        )
    hall.box(
        name + "pane",
        (outside, (end + rim) / 2, 0.575),
        (0.015, reach, 0.55),
        *PANES,
        cls="railing",
    )
    hall.box(
        name + "nose",
        ((x + outside) / 2, end, 0.575),
        (abs(outside - x) / 2, 0.015, 0.55),
        *PANES,
        cls="railing",
    )
    for k in range(4):
        hall.cylinder(
            name + f"post_{k}",
            outside,
            rim + (end - rim) * k / 3,
            0.024,
            BRONZE_TOP,
            *BRONZE,
            cls="railing",
        )


def _member(hall, name, p, q, half, look):
    """A slim square-section bar from p to q, in an x-z or a y-z plane."""
    dx, dy, dz = (b - a for a, b in zip(p, q, strict=True))
    length = hypot(dx, dy, dz)
    if dx:
        euler, size = (0, -degrees(atan2(dz, dx)), 0), (length / 2, half, half)
    else:
        euler, size = (degrees(atan2(dz, dy)), 0, 0), (half, length / 2, half)
    centre = tuple((a + b) / 2 for a, b in zip(p, q, strict=True))
    hall.box(name, centre, size, *look, euler_deg=euler, cls="bulkhead")


def _bridge_nodes(near, far):
    for i in range(BRIDGE_BAYS + 1):
        t = i / BRIDGE_BAYS
        yield near + (far - near) * t, 4 * BRIDGE_RISE * t * (1 - t)


def _bridge_chords(near, far):
    for i, ((y0, z0), (y1, z1)) in enumerate(pairwise(_bridge_nodes(near, far))):
        dy, dz = y1 - y0, z1 - z0
        yield (
            i,
            (y0 + y1) / 2,
            (z0 + z1) / 2,
            hypot(dy, dz) / 2 + BRIDGE_OVERLAP,
            atan2(dz, dy),
        )


def bridge_deck(hall, left, right, near, far):
    """Shift the slabs along their normals so the walking surface follows
    the T05 profile. The middle slab carries the span identifier."""
    mid, half = (left + right) / 2, (right - left) / 2
    thick = BRIDGE_THICKNESS / 2
    for i, y, z, chord, a in _bridge_chords(near, far):
        tilt = (degrees(a), 0, 0)
        name = (
            "floor_apron_link_2"
            if i == BRIDGE_BAYS // 2
            else f"floor_apron_bridge_{i:02d}"
        )
        hall.box(
            name,
            (mid, y + thick * sin(a), z - thick * cos(a)),
            (half, chord, thick),
            "stone_floor",
            euler_deg=tilt,
            cls="floor",
        )


def _bridge_fittings(hall, left, right, near, far):
    """G03 and T05. The rail follows the deck, with two V braces below."""
    mid = (left + right) / 2
    for i, y, z, chord, a in _bridge_chords(near, far):
        tilt = (degrees(a), 0, 0)
        for side, x in (("l", left), ("r", right)):
            inward = BRONZE_OFFSET if x < mid else -BRONZE_OFFSET
            stem = f"bridge_rail_{side}_{i:02d}"
            for key, dx, h, w, height, look in [
                ("_pane", 0, 0.683, 0.015, 0.654, PANES),
                ("_foot", 0, 0.06, 0.046, 0.06, INOX),
                ("_bar_0", inward, BRONZE_LOW, 0.026, 0.027, BRONZE),
                ("_bar_1", inward, BRONZE_TOP, 0.026, 0.027, BRONZE),
            ]:
                hall.box(
                    stem + key,
                    (x + dx, y, z + h),
                    (w, chord, height),
                    *look,
                    euler_deg=tilt,
                    cls="railing",
                )
    for side, x in (("l", left), ("r", right)):
        for j, (y, z) in enumerate(_bridge_nodes(near, far)):
            hall.cylinder(
                f"bridge_rail_{side}_post_{j:02d}",
                x + (BRONZE_OFFSET if x < mid else -BRONZE_OFFSET),
                y,
                0.024,
                BRONZE_TOP,
                *BRONZE,
                z0=z,
                cls="railing",
            )

    def anchor(t, x=mid):
        """A point just inside the slab above the underside at station t."""
        slope = 4 * BRIDGE_RISE * (1 - 2 * t) / (far - near)
        z = 4 * BRIDGE_RISE * t * (1 - t) - BRIDGE_THICKNESS * hypot(1, slope)
        return x, near + (far - near) * t, z + 0.05

    nodes = [(mid, near + (far - near) * t, BRIDGE_NODE_Z) for t in (0.30, 0.70)]
    for k, t in enumerate((0.30, 0.70)):
        for side, x in (("l", left + 0.4), ("r", right - 0.4)):
            _member(
                hall,
                f"bridge_strut_{k}_{side}",
                anchor(t, x),
                nodes[k],
                0.07,
                ("plaster",),
            )
    for k, (t, node) in enumerate(zip((0.06, 0.94), nodes, strict=True)):
        _member(hall, f"bridge_tie_{k}", anchor(t), node, 0.03, INOX)
    _member(hall, "bridge_tie_link", *nodes, 0.03, INOX)


RETURN_INSET = 2.0
RETURN_HALF_THICKNESS = 0.146


def lower_half_span(court):
    # Keep the end walls at least 3 m beyond the outermost well, flights
    # included, so the lower floor still supports moved openings.
    reach = max(
        max(abs(b.left), abs(b.right), abs(b.stairs) + (RUN if b.outward else 0))
        for b in court.bays
    )
    return max(95, ceil(reach + 3 + RETURN_INSET + RETURN_HALF_THICKNESS))


def fit(hall, court, axis):
    half = lower_half_span(court)
    hall.box(
        "court_lower",
        (0, axis, -DROP - 0.107),
        (half, 22.5, 0.107),
        "panel",
        ".43 .417 .38 1",
        cls="floor",
    )
    for j, sign in enumerate((-1, 1)):
        hall.box(
            f"court_end_{j}",
            ((half - RETURN_INSET) * sign, axis, -3.427),
            (RETURN_HALF_THICKNESS, 21, 2.797),
            "plaster",
            cls="wall",
        )
        hall.box(
            f"court_wall_{j}",
            (0, axis + (21.2 if j else -20), -3.5),
            (half, 0.136, 2.755),
            "plaster",
            cls="wall",
        )
    for i, bay in enumerate(court.bays):
        stem = f"court_{i}_"
        for j, line in enumerate(bay.guards(court.front, court.rear)):
            centre = (court.bays[1].right, court.bays[2].left)
            x, y, xx, yy = line
            if x == xx and x in centre:
                # The bronze rails run on past both rims over the flat floor.
                # bridge_deck rails the arch between them and stands the
                # joint posts, so these two start or end without one.
                end, start = yy + LANDING_RUN, y - FRONT_LANDING_RUN
                _landing(hall, stem, x, court.rear, end)
                _landing(hall, stem, x, court.front, start, front=True)
                _rail(
                    hall,
                    stem + f"guard_{j}",
                    x,
                    yy,
                    xx,
                    end,
                    centre=centre,
                    first=False,
                )
                _rail(
                    hall,
                    stem + "front_guard",
                    x,
                    start,
                    xx,
                    y,
                    centre=centre,
                    last=False,
                )
                continue
            _rail(hall, stem + f"guard_{j}", x, y, xx, yy, centre=centre)
        _lift(hall, stem, bay, court.front + 1.505)
        _descent(hall, stem, bay, court.front)
        span = bay.left, bay.right
        fascias = [("edge_0", court.front, span), ("edge_1", court.rear, span)]
        if bay.outward:
            inboard = (
                (bay.stairs, bay.right) if bay.stairs < 0 else (bay.left, bay.stairs)
            )
            fascias[0] = "edge_0", court.front, inboard
            fascias.append(
                ("notch_face", round(court.front - NOTCH_DEPTH, 3), bay.notch)
            )
        for key, y, (lo, hi) in fascias:
            hall.box(
                stem + key,
                ((lo + hi) / 2, y, (FASCIA_TOP - FASCIA_DROP) / 2),
                ((hi - lo) / 2, 0.063, (FASCIA_TOP + FASCIA_DROP) / 2),
                "plaster",
                cls="bulkhead",
            )

    _bridge_fittings(
        hall, court.bays[1].right, court.bays[2].left, court.front, court.rear
    )


def soffit(samples=64):
    """T05. Relative station and underside of the shallow bridge haunch."""
    return [
        (t, -0.853 - 1.362 * abs(2 * t - 1) ** 2.55)
        for t in (i / samples for i in range(samples + 1))
    ]


# V13 at 40.5 and 42.5 s, checked against H02. Approximate scale relative
# to the four columns. Old recordings retain the prototype dimensions.
CENTRE_CABINET_HEIGHT = 3.60
CENTRE_CABINET_LEGACY_HEIGHT = 4.14
CENTRE_CABINET_WIDTH = 8.0
CENTRE_CABINET_LEGACY_WIDTH = 5.84
CENTRE_PIER_OVERLAP = 0.03


def centre_enclosure(
    hall, x, y, top, *, height=CENTRE_CABINET_HEIGHT, width=CENTRE_CABINET_WIDTH
):
    """V10/V13. The function is unknown. The inferred shell blocks the aisle.
    Keep the vent grille in the finish pass and use its bounding depth for
    the shared cabinet, including the protruding door handles.

    `height` is the cap top. Vertical detail scales uniformly from z=0; the
    pier top stays at `top` and its foot keeps overlapping the cap. `width`
    scales X detail about the centre; depth and the pier stay absolute.
    """
    if not CENTRE_PIER_OVERLAP < height < top:  # also rejects NaN
        raise ValueError(
            f"cabinet height must be finite, in ({CENTRE_PIER_OVERLAP}, {top}): "
            f"{height!r}"
        )
    if not 0 < width < float("inf"):  # also rejects NaN
        raise ValueError(f"cabinet width must be positive and finite: {width!r}")
    k = height / CENTRE_CABINET_LEGACY_HEIGHT
    kx = width / CENTRE_CABINET_LEGACY_WIDTH
    hall.box(
        "centre_cabinet",
        (x, y, 1.956 * k),
        (2.92 * kx, 0.64, 1.89 * k),
        "panel",
        ".75 .75 .72 1",
        cls="partition",
    )
    foot = height - CENTRE_PIER_OVERLAP
    hall.cylinder(
        "centre_pier", x, y, 0.486, top - foot, "plaster", z0=foot, cls="column"
    )
    for tag, z, w, d, h, look in [
        ("base", 0.135, 2.831, 0.642, 0.106, INOX),
        ("slot", 3.935, 2.842, 0.603, 0.089, DARK),
        ("cap", 4.082, 2.92, 0.651, 0.058, ("panel", ".75 .75 .72 1")),
    ]:
        hall.box(
            "centre_cabinet_" + tag,
            (x, y, z * k),
            (w * kx, d, h * k),
            *look,
            cls="partition",
        )
    for side, dy in enumerate((-0.643, 0.643)):
        for i in range(6):
            hall.box(
                f"centre_cabinet_grille_{side}_{i}",
                (x + (i - 2.5) * 0.943 * kx, y + dy, 1.426 * k),
                (0.461 * kx, 0.003, 0.858 * k),
                *DARK,
                cls="partition",
            )


@dataclass(frozen=True)
class TerraceFlight:
    """Static return along the dock wall. Pairing and pitch are inferred.

    S03 shows a glass rail above a deep metal stringer behind a stepped
    stone cheek. S09 locates it on the arcade side. Mirror the silhouette
    in H03. This is separate from the flights to the lower court.
    """

    # S03 & H03: the flight begins behind the face of the stone wall.
    # The upper landing and handrails need a slot in the deck here.
    setback: float = 2.10
    inset: float = 1.68
    lane: float = 1.60
    landing: float = 0.52

    @property
    def opening(self):
        return self.inset, self.inset + 2 * self.lane

    def build(self, hall, side, start, dock, height):
        stem = "terrace_" + ("l" if side < 0 else "r") + "_"
        run = height * RUN / DROP
        slope = hypot(run, height)
        tilt = (0, side * degrees(atan2(height, run)), 0)
        x = start + self.landing
        steps = round(height / (DROP / 34))
        rise = height / steps
        tread = run / steps

        def box(key, u, v, z, w, d, h, look, kind, inclined=False):
            hall.box(
                stem + key,
                (side * u, dock + v, z),
                (w / 2, d / 2, h / 2),
                *look,
                euler_deg=tilt if inclined else None,
                cls=kind,
            )

        for j in range(2):
            y = self.inset + (j + 0.5) * self.lane
            # Cap the top against the deck and close the low end at floor
            # level. The steel shell, not individual treads, stops the robot.
            box(
                f"head_{j}",
                start + self.landing / 2,
                y,
                height - 0.34,
                self.landing,
                self.lane - 0.02,
                0.68,
                INOX,
                "bulkhead",
            )
            box(
                f"toe_{j}",
                x + run + 0.51,
                y,
                0.012,
                1.02,
                self.lane - 0.02,
                0.024,
                INOX,
                "floor",
            )
            box(
                f"case_{j}",
                x + run / 2,
                y,
                height / 2 - 0.47,
                slope,
                self.lane - 0.02,
                0.74,
                INOX,
                "bulkhead",
                True,
            )
            for n in range(steps):
                box(
                    f"tread_{j}_{n}",
                    x + (n + 0.5) * tread,
                    y,
                    height - (n + 0.57) * rise,
                    tread + 0.002,
                    self.lane - 0.27,
                    rise * 1.14,
                    DARK,
                    "floor",
                )
            for k, sign in enumerate((-1, 1)):
                edge = y + sign * (self.lane / 2 - 0.079)
                tag = f"{j}_{k}"
                for key, z, width, depth, look in (
                    ("skirt", -0.11, 0.166, 0.43, INOX),
                    ("glass", 0.52, 0.042, 0.77, PANES),
                    ("rail", 0.99, 0.104, 0.074, DARK),
                ):
                    box(
                        f"{key}_{tag}",
                        x + run / 2,
                        edge,
                        height / 2 + z,
                        slope,
                        width,
                        depth,
                        look,
                        "railing",
                        True,
                    )
                for key, u, z, length in (
                    ("upper", start + self.landing / 2, height, self.landing),
                    ("lower", x + run + 0.38, 0.0, 0.76),
                ):
                    box(
                        f"{key}_pane_{tag}",
                        u,
                        edge,
                        z + 0.48,
                        length,
                        0.042,
                        0.96,
                        PANES,
                        "railing",
                    )
                    box(
                        f"{key}_rail_{tag}",
                        u,
                        edge,
                        z + 0.99,
                        length,
                        0.104,
                        0.074,
                        DARK,
                        "railing",
                    )
