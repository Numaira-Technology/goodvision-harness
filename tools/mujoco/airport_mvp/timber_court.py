"""T1 boat interior in the common hall frame. All dimensions are inferred.

H04, T05 and T13 show one row of four-way forks under the ridge. T04 and
L01 put the free, lit ends of the baffles toward the middle. The pitch
and dip are based on the existing dragon-boat section, not a site survey.
"""

from bisect import bisect_left
from math import atan2, cos, degrees, dist, radians, sin, sqrt

from court_portal import GALLERY_SEAM_Z, gallery_joint

# H04 constrains the visible crotch relative to the transverse column
# pitch. H03 constrains the low ends of the two banks.
# H03/H04 show a deep white face above the underside and daylight
# between that underside and the free timber tips. Keep the bearing
# datum separate from the depth of the box above it. T04 constrains
# the width from below. All three dimensions are estimates.
RIDGE = 18.04
CHORD_HALF_HEIGHT = 0.30
WEB_HEIGHT = 3.30
BAND_HALF_WIDTH = 0.465
BAND_DEPTH = 2.35
# T13/T01: first deep bands straddle the axis at four purlin bays.
CENTRE_BAND_DEPTH = 1.7
# The H03/H04 axial carrier is narrower than either flanking band.
CARRIER_HALF_WIDTH = 0.235
CARRIER_DEPTH = 0.48
PAIR_HALF_WIDTH = 0.535
BAND_STATIONS = (0, 4, 13, 21, 28, 35, 42, 49, 56, 63)
GIRDER = 19.12
SPRING = 6.07
RADIUS = 0.86
ARM_X = 11.15
ARM_Y = 9.55
# T05/T13 show the fore and aft limbs meeting the sill beams. Only
# the central two bearings have the full span and lower skylight sill.
COURT_REACH = 12.10
COURT_GIRDER = 17.26
DECK = 25.80
PURLIN_PITCH = 1.8225
WHITE = "0.93 0.93 0.92 1"


def fore_aft(x):
    """Estimated projection from the trunk and bearing height in metres."""
    if abs(x) == CENTRE_AXIS:
        return COURT_REACH, COURT_GIRDER
    return ARM_Y, GIRDER


def fork(hall, name, x, y, *, foot=0.0):
    """Use the trunk footprint directly for contact and visual geometry."""
    hall.cylinder(
        name,
        x,
        y,
        RADIUS,
        SPRING + 0.57 - foot,
        "plaster",
        WHITE,
        z0=foot,
        cls="column",
    )
    reach, level = fore_aft(x)
    for i, end in enumerate(
        [(x + s * ARM_X, y, RIDGE) for s in (-1, 1)]
        + [(x, y + s * reach, level) for s in (-1, 1)]
    ):
        hall.strut(
            f"{name}_branch_{i}",
            (x, y, SPRING),
            end,
            0.51,
            "plaster",
            WHITE,
            cls="column",
        )


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


# H03/H04: the first trough is farther out than the island centre.
# Keep the six bearings distinct from the regular check-in and oar grid.
# On both sides of the court the trough lies between the central
# shaft and the fork (H03, H04, G03). It is not a column bearing.
CENTRE_TROUGH = 23.35
CENTRE_AXIS = 25.8
FORK_AXES = (-90.0, -54.0, -CENTRE_AXIS, CENTRE_AXIS, 54.0, 90.0)


def wave_station(x):
    """Fit the central troughs independently of the structural bearings."""
    x0 = 22.6  # station that reads the trough at CENTRE_TROUGH
    dip_start, dip_end = 13, 33
    # Local warp of the central dip: the effective radius moves at 0.57
    # around x0 (flatter, rounder bottom) and returns to |x| outside
    # dip_start..dip_end, C1 throughout.
    radius = abs(x)
    w = smooth((radius - dip_start) / (x0 - dip_start)) * (
        1 - smooth((radius - x0) / (dip_end - x0))
    )
    radius += w * ((CENTRE_TROUGH - x0) - 0.43 * (radius - x0))
    if radius <= CENTRE_TROUGH:
        return 18 * radius / CENTRE_TROUGH
    if radius < 54:
        return 18 + 36 * (radius - CENTRE_TROUGH) / (54 - CENTRE_TROUGH)
    return radius


def shoulder(x):
    return 2.514 * smooth(min((abs(x) - 27) / 37, (120 - abs(x)) / 31))


def centre_weight(x):
    # The centre pair and the next pair see different ceiling conditions.
    return 1.0 - smooth((abs(x) - CENTRE_AXIS) / (50 - CENTRE_AXIS))


GLAZING_HALF_WIDTH = 14.635
WING_END = 34.8


def glazing_span(x, length=125.0):
    # The glazing grid keeps the original full reach.
    return GLAZING_HALF_WIDTH * sqrt(max(0, 1 - (x / length) ** 2))


def rim(x, rear, axis, length=125.0):
    """Blend the central fan into the fixed bearing profile (metres)."""
    bearing = _bearing_profile(x, rear, axis, length)
    ax = abs(x)
    fade = smooth((ax - 11) / (CENTRE_AXIS - 11)) if rear else smooth((ax - 6) / 14)
    if rear and CENTRE_AXIS < ax < WING_END:
        # T05: the blades steepen beyond the column, then flatten
        # towards the crest. Only the rear sill rises, not the bearing.
        peak = 28.75
        rise = smooth((ax - CENTRE_AXIS) / (peak - CENTRE_AXIS))
        fall = smooth((WING_END - ax) / (WING_END - peak))
        return x, bearing[1], bearing[2] + 1.85 * rise * fall
    if fade >= 1.0:
        return bearing
    ramp = smooth(ax / 6)
    if rear:
        # H03 and G08 both see a near-level sill behind the opening.
        _, cy, cz = _bearing_profile(0, rear, axis, length)
        ty = cy + 0.68 - 0.31 * ramp
        tz = cz - 0.62 + 0.13 * ramp
    else:
        # H14 favours a broader fan, but extending to the glass would
        # overfill T13 and T01. Ease out only the central run (estimates).
        ty = axis - 10.55 + 0.22 * ramp
        tz = 16.45 + 0.27 * ramp
    y = ty + (bearing[1] - ty) * fade
    z = tz + (bearing[2] - tz) * fade
    if not rear:
        # Fade before the bearing to retain the T01 taper.
        y -= 1.5 * smooth((ax - 7) / 7) * smooth((20 - ax) / 6)
    return x, y, z


def _bearing_profile(x, rear, axis, length=125.0):
    scale = sqrt(max(0, 1 - (x / length) ** 2))
    # T01/T13: narrow the lower timber edge near the central shoulders so
    # the gallery roof clears the rear glazing at the crown. The 3.70 m inset
    # eases back to zero over 6..40 m, past the trees, so the projected
    # contour keeps tapering instead of kinking at the shoulder.
    reach = GLAZING_HALF_WIDTH - 3.70 * (1 - smooth((abs(x) - 6) / (40 - 6)))
    # T01/T13/H03/G08: the rear bank reaches 0.27 m further and sits 0.45 m
    # lower over the centre; full within 1 m, C1 fade to zero at 12 m.
    near = 1 - smooth((abs(x) - 1) / 11)
    if rear:
        reach += 0.27 * near
    step = min(2.06, max(0.0, abs(x) - CENTRE_AXIS) * 0.039)
    lift = (4.48 if rear else 1.677 + step + shoulder(x)) * min(1, scale / 0.68)
    if rear:
        lift -= 0.45 * near
    # H03/H04: the inner tips cross the apron silhouette. Drop the
    # central sill below the apparent crest, retaining the wing pitches.
    lift -= (6.59 if rear else 3.71) * centre_weight(x)
    z = 15.586 + (1.82 if rear else 2.55) * scale + lift
    if not rear:
        # The straight joint in H01 and H11 runs into the higher F04
        # ceiling. Spread the change over two bays to avoid a second dip.
        ax = abs(x)
        target = 16.68 + 5.42 * smooth((ax - CENTRE_AXIS) / (72 - CENTRE_AXIS))
        z = target + (z - target) * smooth((ax - 96) / 18)
    return x, axis + (1 if rear else -1) * reach * scale, z


def depth_growth(x):
    # T04/T13 photo hypothesis: deepen the ribs seen edge-on in the wings,
    # keeping the frontal view light and the fork heads unchanged.
    radius = abs(x)
    gain = 0.12 * smooth((radius - 4) / 10) + 0.30 * smooth((radius - 20) / 12)
    gain *= 1 - smooth((radius - 78) / 9)
    clear = min(abs(x - v) for v in FORK_AXES)
    return 1 + gain * smooth((clear - 1.6) / 4.4)


def section(x, rear, axis, inner, lower, length=125.0):
    """Continuous wave. The root meets the ceiling, the tip faces the spine."""
    root = rim(x, rear, axis, length)
    # A separate inner sweep joins the unchanged perimeter at the shoulder.
    weight = centre_weight(x)
    z = lower + 2.23 + (lower - 10.0) * 0.19 * weight
    z += shoulder(x) * 1.378
    # Reduce wave amplitude across the centre, keeping the six dips.
    z += (11.3 - z) * 0.19 * weight
    t = smooth(min((abs(x) - 19) / 31, (116 - abs(x)) / 23))
    if rear:
        z -= 0.652 * t
        t *= 0.893
    else:
        z -= 0.633 * t
    blend = 1 - smooth((abs(x) - CENTRE_AXIS) / (45 - CENTRE_AXIS))
    # T04/T13: the gap opens gradually as the ribs sweep down toward
    # the fork. A constant slot followed by a short flare pinches the
    # daylight opening when viewed along the spine.
    trough, power = (7.32, 1.26) if rear else (8.10, 1.14)
    crest = 13.74
    dip = min(1.0, max(0.0, (10.0 - lower) / 4.5))
    radius = abs(x)
    sweep = smooth((radius - 2.0) / (CENTRE_TROUGH - 2.0))
    centre = 2.88 + 3.92 * sweep
    # T01: a deeper blade on the falling part gives a continuous wing
    # in grazing views while keeping the view through the crown open.
    cheek = smooth((radius - 2.0) / 12.0) * (1 - smooth((radius - CENTRE_AXIS) / 12))
    wing = min(inner, 2.55 + 1.45 * dip**2)
    depth = centre * blend + wing * (1 - blend)

    def inward_sweep(r):
        # T04 and T13 show a narrower throat before the tree forks.
        # Keep the crown and both bearing clearances unchanged.
        peak = 18.9
        rise = smooth((r - 12.0) / (peak - 12.0))
        fall = smooth((CENTRE_AXIS - r) / (CENTRE_AXIS - peak))
        return 0.68 * rise * fall

    depth -= inward_sweep(radius)
    # T05/T13: the second trough hangs behind the first fork.
    # Zero at the crests (38, 72), full at the bearing (54), C1 throughout.
    hang = smooth((radius - 38) / 16) * (1 - smooth((radius - 54) / 18))
    # Tighten the slot at the 38 m crest and open it at the bearing.
    pinch = smooth((radius - CENTRE_AXIS) / (38 - CENTRE_AXIS))
    pinch *= 1 - smooth((radius - 38) / 16)
    depth += (2.45 - depth) * pinch + (4.95 - depth) * hang
    # T05 and H14: release the pinch beyond the fork, letting the
    # inner ends follow the wider opening until the next crest.
    depth *= 1 - 0.28 * smooth((radius - 11) / 21) * (
        1 - smooth((radius - CENTRE_AXIS) / (34 - CENTRE_AXIS))
    )
    # T04 and T13: the pairs open gradually towards the first fork.
    # Keep both banks symmetric in plan, joining the existing return at 18 m.
    reach = min(1.0, max(0.0, radius / 18))
    depth = 2.43 + (depth - 2.43) * smooth(reach**1.65)
    # Keep the flank opening at the V hangers (T04/T13/T01).
    depth += 0.14 * smooth(radius / 8) * (1 - smooth((radius - 8) / 4))
    # H03 and H04 see opposite sides of each tip. The central opening
    # stays narrow in the T04 up-view before flaring into the shoulders.
    if radius < 13.1:
        # T04: flare gently until the first pair of frames, then open faster.
        crown_depth = 2.635 + 0.00095 * radius**2 + 0.014 * max(0.0, radius - 4.4) ** 2
        depth = crown_depth + (depth - crown_depth) * smooth((radius - 8) / 5.1)
    y = axis + (depth if rear else -depth)
    inner_z = crest + (trough - crest) * dip**power
    z = z * (1 - blend) + inner_z * blend
    z += (6.95 - z) * hang
    # F02/F04: the outer crest clears the F canopy on both banks.
    # Keep the second trough at the fork and ease out before the end.
    z += 2.10 * smooth((radius - 54) / 18) * (1 - smooth((radius - 90) / 20))
    if 54 < radius < 79:
        # F02/F04/F08: the free tips slump into the fork too early, so hold a
        # broad 17.30 m crown on both banks, then rejoin the profile by 79 m.
        crown = (
            6.95 + 10.35 * smooth((radius - 54) / 11) - 0.45 * smooth((radius - 65) / 9)
        )
        z += (crown - z) * (1 - smooth((radius - 74) / 5))
    z = min(z, root[2] - 0.43, RIDGE - 0.68)
    # Delayed return on both banks: the tips descend to the trough later.
    z += (
        (1.45 if rear else 0.64)
        * smooth((radius - 7) / 10)
        * (1 - smooth((radius - 17) / 5))
    )
    # Increase the fall gradually through the shoulders of the fan.
    # Both banks share the arc until they meet the outer wing profile.
    if radius < 18:
        curvature = 0.0097 + 0.0041 * smooth((radius - 8) / 6)
        crown = 14.08 - curvature * radius**2
        crown += 0.045 if rear else -0.045
        z = crown + (z - crown) * smooth((radius - 8) / 10)
    # T01/T04/T13, H03/G08: wider and taller blades over the centre on both
    # banks, full within 10 m and back to 1 by 22 m.
    centre_gain = 1 - smooth((radius - 10) / 12)
    height = (1 + 0.514 * t) * (1 + 0.69 * cheek) * depth_growth(x)
    height *= 1 + 0.45 * centre_gain
    # T05: the rear wing stays deep as it turns past the tree, then
    # narrows to the same exposed 18 cm section visible in H14.
    taper_end = WING_END if rear else 30
    wing = smooth((radius - 22) / (taper_end - 22)) * (1 - smooth((radius - 37) / 13))
    height += (0.80 - height) * wing
    return root, (x, y, z), (1 + 0.25 * t) * (1 + 0.25 * centre_gain), height


SECTION_DEPTH_FACTOR = 1.745
RAIL_CLEARANCE = 0.0464
# Normal clearance from a transverse band to the battens below it.
# Includes 5 mm for coordinate rounding on top of the required 80 mm.
BAND_RIB_GAP = 0.085
# Keep V braces this far along X from either end of a transverse fork arm.
ARM_END_CLEAR = 1.40


def half_depth(spec, height):
    return spec.batten_half[1] * SECTION_DEPTH_FACTOR * height


def near_rib_radius(radius):
    """Keep all stations, with closer spacing on the first upsweep (T05/H14)."""
    # Ease into and out of the close spacing over two metres, then
    # give the length back before the next bearing. No change at the tree.
    if radius <= 26.8 or radius >= 50:
        return radius
    t = radius - 26.8
    if t < 2:
        run = t * t / 4
    elif t < 10:
        run = t - 1
    elif t < 12:
        run = 10 - (12 - t) ** 2 / 4
    else:
        run = 10 * (1 - smooth((radius - 38.8) / 11.2))
    return radius - 0.29 * run


def station(x, axes):
    # Make space for the transverse arms. Redistribute the neighbouring
    # stations without deleting slats or stacking two at the same position.
    # Keep about 32 intervals between crest and trough. Return to the
    # nominal grid by the outer pair so the end conditions do not move.
    radius = abs(x)
    if radius < 90:
        middle = 26.5
        shift = (middle - CENTRE_TROUGH) * min(
            radius / middle, (90 - radius) / (90 - middle)
        )
        x = (1 if x >= 0 else -1) * near_rib_radius(radius - shift)
    centre = min(axes, key=lambda v: abs(x - v))
    d = x - centre
    # At the central bearings both banks now terminate well below
    # the fore/aft arms. Only their hangers need a gap around the fork.
    if abs(centre) == CENTRE_AXIS or abs(d) >= 3.5:
        return x
    return centre + (1 if d >= 0 else -1) * (0.754 + abs(d) * (1 - 0.754 / 3.5))


def frame_stations(axis, spec, axes):
    """Batten indices carrying a V brace, shared by both banks."""
    count = spec.battens_per_side
    step = 2 * spec.half_length / count
    xs = [station(-spec.half_length + (i + 0.5) * step, axes) for i in range(count)]
    clear = [min(abs(x - v) for v in axes) for x in xs]

    def seated(i):
        x = xs[i]
        _, b, _, _ = section(
            x,
            False,
            axis,
            spec.half(x) * spec.batten_inner,
            spec.gunwale_z(wave_station(x)),
            spec.half_length,
        )
        return clear[i] > 0.74 and abs(b[1] - axis) >= 1.36

    ends = [v + side * ARM_X for v in axes for side in (-1, 1)]

    def safe(i):
        return all(abs(xs[i] - end) > ARM_END_CLEAR for end in ends)

    def hanger_phase(i):
        # T04/T13: about six ribs between V braces, about 4.3 m. In the centre
        # span count from the middle rib, so the bays mirror about x = 0.
        if abs(xs[i]) < CENTRE_TROUGH:
            return (i - count // 2) % 6 == 0
        return i % 5 == 2

    planned = [
        i for i in range(count) if seated(i) and (hanger_phase(i) or clear[i] <= 1.19)
    ]
    frames = {i for i in planned if safe(i)}
    # Slide each unsafe brace to the nearest unused safe seat on its rail.
    for i in planned:
        if i in frames:
            continue
        free = [
            j
            for j in range(count)
            if j not in frames and j not in planned and seated(j) and safe(j)
        ]
        frames.add(min(free, key=lambda j: (abs(xs[j] - xs[i]), j)))
    return frames


def boat(hall, axis, spec, axes):
    """Emit both banks and their bearings once, including secondary framing."""
    hall.box(
        "boat_spine",
        (0, axis, RIDGE),
        (hall.length / 2, spec.spine_half, CHORD_HALF_HEIGHT),
        "plaster",
        WHITE,
        cls="beam",
    )
    # The crown stops inside the elliptical glazing. The lower chord
    # continues to the hall ends, retaining the arm and fitting anchors.
    hall.box(
        "boat_web",
        (0, axis, RIDGE + CHORD_HALF_HEIGHT + WEB_HEIGHT / 2),
        (
            sqrt(
                spec.half_length**2
                - (spec.spine_half * spec.half_length / GLAZING_HALF_WIDTH) ** 2
            ),
            spec.spine_half,
            WEB_HEIGHT / 2,
        ),
        "plaster",
        WHITE,
        cls="beam",
    )
    for i, x in enumerate(axes):
        span = axis - _bearing_profile(x, False, axis, spec.half_length)[1]
        _, level = fore_aft(x)
        hall.box(
            f"boat_crosshead_{i}",
            (x, axis, level + 0.413),
            (0.4425, span, 0.533),
            "plaster",
            WHITE,
            cls="beam",
        )
    step = 2 * spec.half_length / spec.battens_per_side
    frames = frame_stations(axis, spec, axes)
    # Batten X, half width and YZ corners (as distance from the axis, height).
    ribs = []
    for rear, bank in [(False, "l"), (True, "a")]:
        last = None
        for i in range(spec.battens_per_side):
            x = station(-spec.half_length + (i + 0.5) * step, axes)
            a, b, width, height = section(
                x,
                rear,
                axis,
                spec.half(x) * spec.batten_inner,
                spec.gunwale_z(wave_station(x)),
                spec.half_length,
            )
            sign = -1 if rear else 1
            tilt = degrees(atan2(sign * (b[2] - a[2]), sign * (b[1] - a[1])))
            half = dist(a, b) / 2
            cs, sn = cos(radians(tilt)), sin(radians(tilt))
            corners = [
                (
                    abs((a[1] + b[1]) / 2 + u * cs - w * sn - axis),
                    (a[2] + b[2]) / 2 + u * sn + w * cs,
                )
                for u in (-half, half)
                for w in (-half_depth(spec, height), half_depth(spec, height))
            ]
            ribs.append((x, spec.batten_half[0] * width, corners))
            hall.box(
                f"boat_batten_{bank}_{i}_0",
                tuple((u + v) / 2 for u, v in zip(a, b, strict=True)),
                (
                    spec.batten_half[0] * width,
                    half,
                    half_depth(spec, height),
                ),
                "wood_slat",
                euler_deg=(round(tilt, 4), 0, 0),
                cls="ceiling_slat",
            )
            k = min(0.12, 0.674 / (2 * half))
            # Offset along the rib's local +Z normal, not world up.
            lift = RAIL_CLEARANCE + half_depth(spec, height)
            seat = (
                x,
                b[1] + k * (a[1] - b[1]) - lift * sn,
                b[2] + k * (a[2] - b[2]) + lift * cs,
            )
            if last and not any(
                last[0] < v < x and abs(v) != CENTRE_AXIS for v in axes
            ):
                hall.strut(
                    f"boat_rail_{bank}_{i}", last, seat, 0.057, "wood_slat", cls="beam"
                )
            last = seat
            if i in frames:
                hall.strut(
                    f"boat_frame_{bank}_{i}",
                    (x, axis - sign * 0.085, RIDGE - 0.34),
                    seat,
                    0.11,
                    "wood_slat",
                    cls="beam",
                )
    for j in range(-14, 15):
        span = spec.half_length * sqrt(1 - (j / GLAZING_HALF_WIDTH) ** 2)
        hall.box(
            f"boat_mullion_{j + 14}",
            (0, axis + j, DECK - 0.108),
            (span, 0.0415, 0.0625),
            "plaster",
            WHITE,
            cls="beam",
        )
    for i in range(-68, 69):
        x = i * PURLIN_PITCH
        span = glazing_span(x, spec.half_length)
        hall.box(
            f"boat_purlin_{i + 68}",
            (x, axis, DECK - 0.253),
            (0.0495, span, 0.084),
            "plaster",
            WHITE,
            cls="beam",
        )

    # T04, T11, T13: opaque transverse bands below the finer glazing grid.
    # H03/H04 both show a carrier on the court axis. Count outwards
    # in whole glazing bays. Use the same section on both sides of
    # the ridge so the mitred faces meet even at the raised sills.
    for station_id in sorted({s * m for s in BAND_STATIONS for m in (-1, 1)}):
        x = station_id * PURLIN_PITCH
        bay = abs(station_id)
        half_width = (
            CARRIER_HALF_WIDTH
            if bay == 0
            else PAIR_HALF_WIDTH
            if bay == 4
            else BAND_HALF_WIDTH
        )
        span = axis - _bearing_profile(x, False, axis, spec.half_length)[1]
        sill = max(
            _bearing_profile(x, rear, axis, spec.half_length)[2]
            for rear in (False, True)
        )
        crown = DECK - 1.78
        # Carry the central bays down towards the rim, clearing the
        # fork heads and the higher ceiling towards the wings.
        for bearing in axes:
            if abs(x - bearing) < half_width + 0.443:
                sill = max(sill, fore_aft(bearing)[1] + 0.946)
        slope = 0.092 + 0.218 * centre_weight(x)
        fall = min(slope * span, max(0.0, crown - sill - 0.48))
        depth = min(BAND_DEPTH, max(0.90, crown + 0.45 - fall - sill - 0.12))
        # Where a batten intrudes, raise only the underside. Measure along
        # the tilted band's normal and hold its original top plane. Taking
        # both banks together keeps the two halves identical.
        length = dist((0, 0), (span, fall))
        cs, sn = span / length, fall / length
        top_plane = (crown + 0.45 - depth / 2) * cs + depth / 2
        highest = max(
            (
                s * sn + z * cs
                for rib_x, rib_half, corners in ribs
                if abs(rib_x - x) < half_width + rib_half + BAND_RIB_GAP
                for s, z in corners
            ),
            default=float("-inf"),
        )
        depth = min(depth, top_plane - highest - BAND_RIB_GAP)
        # Raise the underside of the carrier and the +/-4 bay pairs,
        # preserving the top plane, angle, width and plan position.
        if bay == 0:
            depth = min(depth, CARRIER_DEPTH)
        elif bay == 4:
            depth = min(depth, CENTRE_BAND_DEPTH)
        if depth < 0.20:
            raise ValueError(f"no room for boat band at x={x:.3f}: depth={depth:.3f}")
        centre_z = (top_plane - depth / 2) / cs
        for sign, bank in ((-1, "l"), (1, "a")):
            y = axis + sign * span
            hall.box(
                f"boat_band_{bank}_{station_id + 68}",
                (x, (y + axis) / 2, centre_z - fall / 2),
                (half_width, dist((0, 0), (span, fall)) / 2, depth / 2),
                "plaster",
                WHITE,
                cls="beam",
                euler_deg=(-sign * degrees(atan2(fall, span)), 0, 0),
            )
            # At the narrow end bays move the second hanger inboard.
            for offset in (2, 5 if span < 6.25 else 6, 10):
                if offset > span - 0.25:
                    break
                bottom = crown - fall * offset / span + 0.40
                top = DECK - 0.253
                hall.box(
                    f"boat_hanger_{bank}_{station_id + 68}_{offset}",
                    (x, axis + sign * offset, (top + bottom) / 2),
                    (0.048, 0.059, (top - bottom) / 2),
                    "plaster",
                    WHITE,
                    cls="beam",
                )


def band_joints(parts):
    """Local Y of the two inner edges cut at the recorded ridge plane.

    The two tilted box ends cross below their common axis and open
    above it. Intersect both long edges with world Y = ridge Y.
    """
    if "boat_spine" not in parts:
        return {}
    axis = parts["boat_spine"]["pos"][1]
    joints = {}
    for key, part in parts.items():
        if not key.startswith("boat_band_"):
            continue
        w, x, y, z = part["quat"]
        yy, yz = 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)
        delta = axis - part["pos"][1]
        h = part["size"][2]
        joints[key] = (
            1 if delta > 0 else -1,
            (delta + yz * h) / yy,
            (delta - yz * h) / yy,
        )
    return joints


def mount(x, y, axis, spec):
    """Nominal luminaire grid on the underside of the fitted section."""
    # Hall serializes coordinates to millimetres. Recover a grid station
    # from its rounded X before evaluating the ellipse at the steep tips.
    # Leave off-grid mounts and redistributed ribs in their own positions.
    pitch = 2 * spec.half_length / spec.battens_per_side
    i = round((x + spec.half_length) / pitch - 0.5)
    centre = (i + 0.5) * pitch - spec.half_length
    if 0 <= i < spec.battens_per_side and x == round(centre, 3):
        x = centre
    a, b, _, height = section(
        x,
        y > axis,
        axis,
        spec.batten_inner * spec.half(x),
        spec.gunwale_z(wave_station(x)),
        spec.half_length,
    )
    if abs(y - axis) < abs(b[1] - axis):
        # At the open throat the mounting line follows the V braces.
        t = abs(y - axis) / abs(b[1] - axis)
        return (1 - t) * (RIDGE - 0.3) + t * (b[2] - half_depth(spec, height))
    t = min(1.0, max(0.0, (y - b[1]) / (a[1] - b[1])))
    return b[2] + t * (a[2] - b[2]) - half_depth(spec, height)


def recorded_fork(parts, index=11):
    """Read one four-way casting from the recorded bearing axes.

    The two horizontal crown arms finish at the recorded spine height.
    Use their midpoint to recover the spring even in archived halls.
    """
    if "boat_crosshead_0" not in parts:
        return SPRING, ARM_X, ARM_Y, GIRDER
    stem = f"column_{index}_0"
    x, y, _ = parts[stem]["pos"]
    a = parts[stem + "_branch_1"]["pos"]
    b = parts[stem + "_branch_3"]["pos"]
    spring = 2 * a[2] - parts["boat_spine"]["pos"][2]
    return spring, 2 * abs(a[0] - x), 2 * abs(b[1] - y), 2 * b[2] - spring


def _axis_yz(part):
    """Project local Y onto the hall section in layout and USD coordinates."""
    if "quat" in part:
        w, i, j, k = part["quat"]
        return 1 - 2 * (i * i + k * k), 2 * (j * k + w * i)
    tilt = radians(part["euler_deg"][0])
    return cos(tilt), sin(tilt)


def recorded_rim(parts, rear):
    """Interpolate the actual outer batten ends, including older USDs."""
    axis = parts["boat_spine"]["pos"][1]
    prefix = "boat_batten_a_" if rear else "boat_batten_l_"
    ends = {}
    if "boat_crosshead_0" in parts:
        for name, bar in parts.items():
            if not name.startswith(prefix):
                continue
            x, y, z = bar["pos"]
            dy, dz = _axis_yz(bar)
            half = bar["size"][1] * (1 if rear else -1)
            ends[x] = (y + half * dy, z + half * dz)
    xs = sorted(ends)

    def sample(x):
        if not xs or x < xs[0] or x > xs[-1]:
            return rim(x, rear, axis)
        index = bisect_left(xs, x)
        if xs[index] == x:
            return (x, *ends[x])
        a, b = xs[index - 1], xs[index]
        t = (x - a) / (b - a)
        return (x, *(u + (v - u) * t for u, v in zip(ends[a], ends[b], strict=True)))

    return sample


def returns(parts, *, legacy=False):
    """Fold the ceiling into the boat rim. One cross section per station.

    Data per section is x, outer height, rim Y, rim height and curb top.
    The WebGL opening mask uses these same edges for indirect daylight.
    """
    import roof_liner

    if not legacy and "boat_crosshead_0" not in parts:
        return None
    axis = parts["boat_spine"]["pos"][1]
    entries = [o["pos"][0] for n, o in parts.items() if n.startswith("boat_batten_l_")]
    stations = sorted(
        {-149.95, 149.95, -91.3, 91.3, *entries, *(i * 0.5 for i in range(-252, 253))}
    )
    panels = []
    section = roof_liner.datum(parts)
    ridges, _, _ = roof_liner.recorded_planes(parts)
    for rear in (False, True):
        outer = axis - 23.952
        if rear:
            outer = gallery_joint(axis) if not legacy else axis + 15.52
        rows = []
        sample = recorded_rim(parts, rear)
        for x in stations:
            _, edge, level = sample(x)
            h = (
                GALLERY_SEAM_Z
                if rear
                else roof_liner.HEIGHT
                + roof_liner.rise(x, outer, ridges=ridges)
                + roof_liner.offset(x, section)
            )
            lip = DECK - 0.17 if abs(x) <= 125 else level + 0.23
            rows.append((x, h, edge, level, lip))
        panels.append(dict(outer=outer, rows=rows))
    if "skylight_glazing" in parts and "boat_crosshead_0" in parts:
        import clerestory

        deck = parts["skylight_glazing"]["pos"][2]
        heads = [
            (obj["pos"][0], obj["size"][0])
            for name, obj in parts.items()
            if name.startswith("boat_crosshead_")
        ]
        # The two banks share the same crossmembers. Cut panes around
        # both the branches' crossheads and the deeper transverse bands.
        # Earlier records had no web, and retain their low reveal.
        seats = [
            (p["pos"][0], p["size"][0])
            for name, p in parts.items()
            if name.startswith("boat_band_a_")
        ]
        chord = parts["boat_spine"]
        datum = None
        front_rise = 0.0
        if seats and "boat_web" in parts:
            datum = chord["pos"][2] - chord["size"][2]
            if any(name.startswith("boat_batten_a_") for name in parts):
                # As the recorded sill moves inwards, lower the upstand so
                # the H03 daylight slot stays visible.
                _, rear_y, rear_z = recorded_rim(parts, True)(0)
                datum -= 0.12 * max(0.0, GLAZING_HALF_WIDTH - (rear_y - axis))
                if entries:
                    # H03 and H04 show similar reveals above different rim
                    # levels. A shared elevation nearly erases the H04 curb.
                    front_rise = recorded_rim(parts, False)(0)[2] - rear_z

        def finish(panel, bank):
            band = parts.get(f"boat_band_{bank}_68") if datum is not None else None
            return clerestory.fit(
                panel,
                axis,
                deck,
                heads + seats,
                datum=datum + front_rise
                if bank == "l" and datum is not None
                else datum,
                band=(band, _axis_yz(band)) if band else None,
            )

        return [finish(panel, bank) for panel, bank in zip(panels, "la", strict=True)]
    return panels
