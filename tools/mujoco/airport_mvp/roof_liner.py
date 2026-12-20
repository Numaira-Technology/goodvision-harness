"""Inferred T1 suspended roof. All coordinates and full dimensions in metres.

Exterior oars are the recorded roof, the visible interior liner is a visual
hypothesis constrained by the same axes and columns. Keep it out of collision
geometry. H01/H02, L04 and T10 constrain the view from below.
"""

import itertools
from bisect import bisect_right
from math import cos, hypot, pi, sin

HEIGHT = 13.54
FRONT = 43.22
PITCH = 0.138
BAY_LINE = 50.42
CLEAR = 0.647
CORNER = 0.685
DEPTH = 80.0
CENTRE_FRACTION = 0.36
# H01 and T10 show the upper grid near the observer, but V02 shows
# the baffles screening it further down the well. Dimensions estimated in m.
BAFFLE_PITCH = 0.425
BAFFLE_WIDTH = 0.077
BAFFLE_DEPTH = 0.212
BAFFLE_TILT = 0.037
RAIL_AIR = 0.008
ALUMINIUM = (0.405, 0.412, 0.425)


# H01, H02 and H04. Estimated drop of the suspended centre relative to the
# outside check-in rows. Leave the outer envelope and F/E bays untouched.
CENTRAL_DROP = 3.02

# C05 (B) and C08 (E). The B/E wells (|x| = 54) open about 1.25 m beyond
# their column_*_2 bearing. Estimated from the evidence, not surveyed.
BE_WELL_AXIS = 54
BE_WELL_SETBACK = 1.25

# 02:27 glass-rail look-back. Estimated, not surveyed. Continuous
# lateral daylight strip at the entrance, y range and half length in x.
ENTRANCE_START = 14.8
ENTRANCE_END = 19.8
ENTRANCE_HALF_SPAN = 108


def datum(parts):
    """Return flat half-width, shoulder limit and drop for the recorded roof."""
    tail = parts.get("column_2_3")
    outer = parts.get("column_1_3")
    if not tail or not outer:
        return None
    x, y, _ = tail["pos"]
    side, row, _ = outer["pos"]
    if abs(x) <= 18 or y <= row:
        return None
    # Keep both socket and flared throat on the horizontal portion.
    flat = abs(x) + 3
    limit = abs(side) - 3
    return (flat, limit, CENTRAL_DROP) if flat < limit else None


def offset(x, section, y=None, transition=None):
    if section is None:
        return 0.0
    flat, limit, drop = section
    fraction = (limit - abs(x)) / (limit - flat)
    if transition is not None:
        start, end = transition
        fraction = min(fraction, (y - start) / (end - start))
    return -drop * max(0.0, min(1.0, fraction))


def datum_cuts(section, transition=None):
    if not section:
        return []
    cuts = [(1, 0, side * x) for x in section[:2] for side in (-1, 1)]
    if transition is not None:
        # Split where the crossfall and the slope towards check-in meet.
        flat, limit, _ = section
        start, end = transition
        k = (limit - flat) / (end - start)
        cuts.extend([(0, 1, -start), (0, 1, -end)])
        cuts.extend((side, k, -limit - k * start) for side in (-1, 1))
    return cuts


def inward_planes(polygon):
    """Normalized (a, b, c) per edge of a CCW polygon; inside has a*x + b*y + c >= 0."""
    planes = []
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        length = hypot(x1 - x0, y1 - y0)
        a, b = (y0 - y1) / length, (x1 - x0) / length
        planes.append((a, b, -(a * x0 + b * y0)))
    return planes


def enquiry_support(parts):
    """Use the recorded collar axis. The upper column carries no robot contacts."""
    from enquiry_design import suspension

    collar = parts.get("enquiry_collar")
    if not collar:
        return None
    x, y, _ = collar["pos"]
    return suspension(x, y, HEIGHT + rise(x, y) + offset(x, datum(parts)) + 1.356)


def column_radii(parts):
    return {
        (p["pos"][0], p["pos"][1]): p["size"][0]
        for name, p in parts.items()
        if name.startswith("column_")
        and name.count("_") == 2
        and p["shape"] == "cylinder"
    }


def posts_inside(radii, x, start, end, support):
    posts = [y for y in radii if start < y < end]
    if abs(x) == 72 and start < BAY_LINE < end:
        posts.append(BAY_LINE)
    if support:
        (cx, cy, _), _, _ = support["mast"]
        if abs(cx - x) < 0.01 and start < cy < end:
            posts.append(cy)
    return sorted(set(posts))


def socket_rings(x, y, support, shaft_radius):
    """Six closed rings per socket in the flat roof frame, before folding."""
    radius = 0.566 if abs(x) == 72 else shaft_radius + 0.018
    if support:
        (cx, cy, _), _, mast_radius = support["mast"]
        if abs(x - cx) < 0.01 and abs(y - cy) < 0.01:
            radius = mast_radius + 0.019
    room = CLEAR - radius
    if room <= 0:
        raise ValueError(
            f"Socket radius {radius:.3f} at ({x}, {y}) does not fit; increase CLEAR"
        )
    # Shrink both flare steps together so radius + 0.069 stays inside CLEAR.
    k = min(1.0, room / 0.070)
    rings = [[] for _ in range(6)]
    for i in range(64):
        a = i * pi / 32
        dx, dy = cos(a), sin(a)
        outside = CLEAR / max(abs(dx), abs(dy))
        profile = (
            (radius, -0.035),
            (radius + 0.056 * k, -0.035),
            (radius + 0.069 * k, -0.008),
            (outside, 0.047),
            (outside, 1.427),
            (radius, 1.427),
        )
        for ring, (span, z) in zip(rings, profile, strict=True):
            ring.append((x + span * dx, y + span * dy, HEIGHT + z))
    return rings


def between_posts(start, end, posts):
    for post in posts:
        assert post - CLEAR > start
        yield start, post - CLEAR
        start = post + CLEAR
    assert end > start
    yield start, end


def entrance_axes(parts, section):
    """Curtain-wall mullion axes across the entrance, or None to keep the old roof."""
    if not section:
        return None
    span = ENTRANCE_HALF_SPAN
    axes = sorted(
        {
            p["pos"][0]
            for name, p in parts.items()
            if name.startswith("facade_mullion_")
            and p["size"][2] > p["size"][0]
            and abs(p["pos"][0]) <= span
        }
    )
    return axes if axes and axes[0] == -span and axes[-1] == span else None


# H02. Inferred pressed edge, metres out from the centre of the bead
# and above the soffit. The small step on each side catches grazing light.
TRACK_HALF = 0.178
# In H02 the neck on the timber side spans about 30% of the opening
# in projection. It is nearer the lens, unlike the seam towards the doors.
COURT_TRACK_HALF = 0.545
_INNER_LIP = (
    (-0.07, 0.006),
    (-0.07, -0.080),
    (-0.064, -0.094),
    (-0.050, -0.100),
    (-0.040, -0.100),
    (-0.040, -0.185),
    (-0.032, -0.200),
)
LIP = _INNER_LIP + tuple((-u, z) for u, z in reversed(_INNER_LIP))


def shoulder_start(x, opening, fx, second_y):
    # The track at F turns at the second column.
    return second_y if x == fx else opening - 3.823


def oar_returns(wells, fx, second_y):
    """Two pressed lips per well as meshes of rows of (x, y, z), before folding.

    Rows run outward in x. With rows ascending in y on the -x side and
    descending on the +x side, across x along is downward on both sides.
    """
    samples = 20
    meshes = []
    for w in wells:
        x, y, end, half = (w[k] for k in ("x", "y", "end", "half"))
        short = x == fx
        start = shoulder_start(x, y, fx, second_y)
        tail = min(end + (0.69 if short else 3.2), DEPTH)
        wide = half + 0.10
        if not (0 <= start < y < end < tail <= DEPTH and wide > COURT_TRACK_HALF):
            raise ValueError(f"Invalid oar return span at x={x}")
        rows = []
        for a, b, p, q in (
            (start, y, TRACK_HALF, wide),
            (end, tail, wide, COURT_TRACK_HALF),
        ):
            for k in range(samples + 1):
                t = k / samples
                rows.append((a + (b - a) * t, p + (q - p) * (1 - cos(pi * t)) / 2))
        if tail < DEPTH:
            rows.append((DEPTH, COURT_TRACK_HALF))
        for side in (-1, 1):
            ordered = rows if side < 0 else rows[::-1]
            meshes.append(
                [
                    [(x + side * (c + u), r, HEIGHT + z) for u, z in LIP]
                    for r, c in ordered
                ]
            )
    return meshes


def court_tracks(apron, panels):
    """Extend each pressed lip from apron depth to the front boat rim.

    Returns one strip of (x, y, z) rows per apron["returns"] mesh, in the same
    row order as that mesh, so the strip continues it with the same winding.
    """
    if not apron or not panels:
        return []
    depth = apron["depth"]
    outer, stations = panels[0]["outer"], panels[0]["rows"]
    xs = [row[0] for row in stations]
    if len(xs) < 2 or any(b <= a for a, b in itertools.pairwise(xs)):
        raise ValueError("Panel stations must be at least two, ascending in x")
    if outer < depth:
        raise ValueError(f"Panel outer {outer} lies before apron depth {depth}")

    def lerp(x):
        """Outer h, rim y and rim z between the surrounding stations."""
        if not xs[0] <= x <= xs[-1]:
            raise ValueError(f"x={x} is outside the panel stations")
        i = min(bisect_right(xs, x) - 1, len(xs) - 2)
        t = (x - xs[i]) / (xs[i + 1] - xs[i])
        a, b = stations[i], stations[i + 1]
        return [p + (q - p) * t for p, q in zip(a[1:4], b[1:4], strict=True)]

    section, transition = apron["datum"], apron["transition"]
    strips = []
    for mesh in apron["returns"]:
        # Side -1 ends at apron depth, side +1 starts there.
        at_end = mesh[-1][0][1] >= mesh[0][0][1]
        join = mesh[-1 if at_end else 0]
        if abs(join[0][1] - depth) > 1e-6:
            raise ValueError(f"Lip mesh does not reach apron depth {depth}")
        folded, wall, rim = [], [], []
        for x, _, z in join:
            h, edge, level = lerp(x)
            if edge <= outer:
                raise ValueError(f"Rim y={edge:.3f} at x={x:.3f} is before outer")
            dz = z - apron["height"]
            folded.append(
                (
                    x,
                    depth,
                    z
                    + rise(x, depth, ridges=apron["ridges"])
                    + offset(x, section, depth, transition),
                )
            )
            wall.append((x, outer, h + dz))
            rim.append((x, edge, level + dz))
        # Equal outer and depth would make a zero-area row.
        rows = [folded, wall, rim] if outer > depth else [folded, rim]
        strips.append(rows if at_end else rows[::-1])
    return strips


def aisle_post(fx, second_y):
    return fx - 18, second_y - 5.71


AISLE_RADIUS = 0.51


def recorded_aisle(parts, fx, second_y):
    """Aisle pier (x, y, radius): recorded f_aisle_pier, else the parametric layout."""
    pier = parts.get("f_aisle_pier")
    if pier:
        x, y, _ = pier["pos"]
        return x, y, pier["size"][0]
    x, y = aisle_post(fx, second_y)
    return x, y, AISLE_RADIUS


def _clear_of_pier(start, end, centre, half, aisle):
    # Leave the same shadow joint around the shaft on the bead and seam.
    px, py, radius = aisle
    gap = radius + 0.04
    if abs(centre - px) >= gap + half:
        return [(start, end)]
    pieces = [(start, min(end, py - gap)), (max(start, py + gap), end)]
    return [(a, b) for a, b in pieces if b - a > 1e-9]


def front_track(block, x, y, entrance, fx, second_y, aisle):
    low = HEIGHT
    if x == fx:
        return
    stop = shoulder_start(x, y, fx, second_y)
    spans = [(0.0, stop)]
    if entrance:
        spans = [(0.0, entrance[0]), (entrance[1], stop)]
    for start, end in spans:
        if end <= start:
            continue
        for side in (-1, 1):
            centre = x + side * TRACK_HALF
            for a, b in _clear_of_pier(start, end, centre, 0.027, aisle):
                block(
                    "Apron bead",
                    (centre, (a + b) / 2, low - 0.043),
                    (0.054, b - a, 0.05),
                    "Cove enamel",
                )
        for a, b in _clear_of_pier(start, end, x, 0.121, aisle):
            block(
                "Apron seam",
                (x, (a + b) / 2, low - 0.02),
                (0.242, b - a, 0.049),
                "Plaster return",
            )


def tail_pier(parts):
    """F's rear pier (x, y, radius): recorded, else the legacy estimate."""
    pier = parts.get("f_tail_pier")
    if pier:
        x, y, _ = pier["pos"]
        return x, y, pier["size"][0]
    x = parts["island_5_pod_wall"]["pos"][0] - 1.52
    return x, parts["island_5_carpet_tail"]["pos"][1] - 0.345, 0.538


def apron(parts):
    """Build only for the complete T1 check-in block. Older USDs keep their roof."""
    required = ["island_5_pod_wall", "column_0_3", "column_2_1", "island_5_carpet_tail"]
    if not all(key in parts for key in required):
        return None
    section = datum(parts)
    ridges, limits, cuts = recorded_planes(parts)
    axes = entrance_axes(parts, section)
    # The straight edge seen along the facade should stay level. Reach
    # the lower central soffit before the first flared well.
    transition = (ENTRANCE_END, 28.0) if axes else None
    hole = (-ENTRANCE_HALF_SPAN, ENTRANCE_HALF_SPAN, ENTRANCE_START, ENTRANCE_END)
    fx = parts["island_5_pod_wall"]["pos"][0]
    second_y = parts["column_0_3"]["pos"][1]
    _, pier_y, pier_r = tail_pier(parts)
    aisle = recorded_aisle(parts, fx, second_y)
    wells = []
    radii = column_radii(parts)
    support = enquiry_support(parts)
    sockets = []
    ribs = [
        p
        for p in parts.values()
        if p["name"].startswith("ceiling_oar_") and p["size"][1] > 4.0
    ]
    # The outside glass strips are the survey anchors. H01 and H04 show
    # an intermediate opening between the desk and each inner island.
    # Fit the visible reveals to the recorded columns. Older recordings
    # have C/D on the first strip and retain their original arrangement.
    inner = abs(parts["column_2_1"]["pos"][0])
    if inner > 18 and "column_2_3" not in parts:
        return None
    for i in range(-6, 7):
        axis = i * 18
        x = axis
        if inner > 18 and abs(i) in (1, 2):
            x = i * inner / 2
        rows = [p for p in ribs if 0.53 < p["pos"][0] - axis < 0.56]
        if not rows:
            return None
        rib = rows[0]
        width = 2.134 + 0.64 * max(0, 1 - (x / 58) ** 2)
        if inner > 18 and abs(i) <= 2:
            # H11 shows three staggered mouths in front of the enquiry mast.
            # H02 constrains the opposite ends at the rear column seats.
            y = BAY_LINE - 12.4 + 1.1 * abs(i)
            end = parts["column_2_3"]["pos"][1] - 2.5 + 0.3 * abs(i)
            # H01 shows a wider end at the flanking wells. In H11 their
            # near openings are about as wide in frame as the central one.
            width *= 0.97 if abs(i) == 1 and ridges == RIDGES else 0.86
        else:
            y = max(17, rib["pos"][1] - rib["size"][1] + 0.5)
            end = min(79.37, rib["pos"][1] + rib["size"][1] + 4.1)
            # Preserve all thirteen axes visible in the overhead photograph.
            if abs(x) == 90:
                y = second_y + 4.462
                end = 77.19
            # F04 shows a continuous soffit over the west aisle sign.
            # Limit the lower opening, keeping the full strip on the roof.
            if x == aisle_post(fx, second_y)[0]:
                y = max(y, end - 3.6)
            if x == fx:
                # F02/F08 show only a sliver next to the rear pier. Keep
                # the second column clear even with a shorter island.
                y = max(second_y + 3.15, pier_y - 5.0)
                end = pier_y - max(0.94, pier_r + 0.34)
            if abs(x) == 72:
                y = 47.49
            # The upper tracking shot still shows the ends beyond the
            # first bay. Extend the reveal on the same thirteen axes.
            if abs(x) <= 72:
                end = 72.47 + 4.11 * (x / 72.0) ** 2
            if abs(x) < 55:
                y += 6.17 * (1 - (x / 55) ** 2)
                # V12. The flared ends project well above the curtain wall.
                y += (4.15, 5.14, 6.42, 3.06)[abs(i)]
        if end - y < 3.0:
            continue

        # Leave the throat beyond the first column at the entrance.
        if abs(x) == inner:
            y = max(y, parts["column_2_1"]["pos"][1] + 0.937)
        if inner > 18 and abs(x) == BE_WELL_AXIS:
            # The head sits under the taper. Keep the next bearing within
            # the grille, using the recorded stations on each side.
            row = 1 if x < 0 else 4
            head = parts.get(f"column_{row}_2")
            tail = parts.get(f"column_{row}_3")
            if (
                not head
                or not tail
                or any(abs(p["pos"][0] - x) >= 0.01 for p in (head, tail))
            ):
                return None
            y = head["pos"][1] + BE_WELL_SETBACK
            if not y + CLEAR < tail["pos"][1] < end - CLEAR:
                return None
        shafts = {cy: r for (cx, cy), r in radii.items() if abs(cx - x) < 0.01}
        posts = posts_inside(shafts, x, y, end, support)
        sockets.extend(
            socket_rings(x, post, support, shafts.get(post, 0.5)) for post in posts
        )
        wells.append(dict(x=x, y=y, end=end, half=width, posts=posts))
    if len(wells) != 13:
        return None
    if axes:
        for w in wells:
            if (
                w["x"] - w["half"] < hole[1]
                and w["x"] + w["half"] > hole[0]
                and w["y"] < hole[3]
                and w["end"] > hole[2]
            ):
                raise ValueError(
                    f"Well at x={w['x']} overlaps the entrance strip "
                    f"y {ENTRANCE_START}..{ENTRANCE_END}"
                )
    boxes = []

    def block(label, pos, dims, finish, tilt=0.0):
        if min(dims) <= 0:
            raise ValueError(f"Invalid {label} at {pos}")
        boxes.append((label, pos, dims, finish, tilt))

    cursor = -149.95
    low = HEIGHT
    corner = CORNER

    def slab(left, right, bottom, top):
        if right - left > 1e-9 and top - bottom > 1e-9:
            block(
                "Apron liner",
                ((left + right) / 2, (bottom + top) / 2, low + 0.1),
                (right - left, top - bottom, 0.2),
                "ceiling",
            )

    def panel(left, right, bottom, top):
        hx0, hx1, hy0, hy1 = hole
        ix0, ix1 = max(left, hx0), min(right, hx1)
        iy0, iy1 = max(bottom, hy0), min(top, hy1)
        if not axes or ix0 >= ix1 or iy0 >= iy1:
            slab(left, right, bottom, top)
            return
        slab(left, ix0, bottom, top)
        slab(ix1, right, bottom, top)
        slab(ix0, ix1, bottom, iy0)
        slab(ix0, ix1, iy1, top)

    tilt = abs(BAFFLE_TILT)
    half_y = (BAFFLE_WIDTH * cos(tilt) + BAFFLE_DEPTH * sin(tilt)) / 2
    half_z = (BAFFLE_DEPTH * cos(tilt) + BAFFLE_WIDTH * sin(tilt)) / 2
    # Every third blade shares its span with a 79 mm wide rafter.
    half_y = max(half_y, 0.079 / 2)
    blade_top = 0.1255 + BAFFLE_DEPTH / 2 + half_z
    rail_z = blade_top + RAIL_AIR + 0.02
    if rail_z + 0.02 > 0.865 - 0.099:
        raise ValueError("Mullion rails reach the Well rafter")

    entrance = (ENTRANCE_START, ENTRANCE_END) if axes else None
    for well in wells:
        x, y, end, width, posts = (well[k] for k in ("x", "y", "end", "half", "posts"))
        front_track(block, x, y, entrance, fx, second_y, aisle)
        block(
            "Recess",
            (x, (end + DEPTH) / 2, low - 0.016),
            (0.253, DEPTH - end, 0.039),
            "Plaster return",
        )
        length = end - y
        mid = (y + end) / 2
        panel(cursor, x - width, 0, DEPTH)
        panel(x - width, x + width, 0, y)
        panel(x - width, x + width, end, DEPTH)
        cursor = x + width
        # C05 / H02. Round each end of the reveal into the linear recess.
        for side in (-1, 1):
            block(
                "Rim",
                (x + side * width, mid, low - 0.019),
                (0.058, length - 2 * corner, 0.054),
                "Pearl",
            )
            block(
                "Stop",
                (x, mid + side * length * 0.5, low - 0.019),
                ((width - corner) * 2, 0.064, 0.054),
                "Pearl",
            )
            block(
                "Reveal",
                (x + side * width, mid, low + 0.716),
                (0.051, length - 2 * corner, 1.432),
                "Well cheek",
            )
        # Recess the light source. A bank of fins shades the sky at
        # oblique angles. At the tips the baffles turn into the rounded rim.
        for side in (-1, 1):
            block(
                "Well end",
                (x, mid + side * (length / 2 - 0.024), low + 0.71),
                (width * 2, 0.048, 1.42),
                "Well cheek",
            )
            block(
                "Gasket above rim",
                (x + side * (width - 0.058), mid, low + 0.042),
                (0.036, length - 2 * corner, 0.051),
                "Shadow line",
            )
            block(
                "Folded edge",
                (x + side * (width - 0.115), mid, low + 0.093),
                (0.103, length - 2 * corner, 0.058),
                "Silver edge",
            )
            block(
                "Well upper beam",
                (x + side * (width - 0.006), mid, low + 1.11),
                (0.259, length, 0.159),
                "Shadow reveal",
            )
        intervals = round(length / BAFFLE_PITCH)
        for n in range(1, intervals):
            d = n * length / intervals
            # Measure from the blade edge nearest the end, not its centre.
            edge = min(d, length - d) - half_y
            if edge < 0.048:
                raise ValueError(f"Baffle at {d:.3f} enters the well end")
            r = max(0.0, corner - edge)
            span = width - corner + (corner**2 - r**2) ** 0.5
            across = any(abs(y + d - post) < CLEAR + half_y for post in posts)
            segments = ((-span, -CLEAR), (CLEAR, span)) if across else ((-span, span),)
            for left, right in segments:
                center = x + (left + right) * 0.5
                block(
                    "Daylight baffle",
                    (center, y + d, low + 0.1255 + BAFFLE_DEPTH / 2),
                    (right - left, BAFFLE_WIDTH, BAFFLE_DEPTH),
                    "Aluminium aerofoil",
                    BAFFLE_TILT,
                )
                if n % 3 == 0:
                    block(
                        "Well rafter",
                        (center, y + d, low + 0.865),
                        (right - left, 0.079, 0.198),
                        "Well cheek",
                    )
        # H08. Use the same clearances for the longitudinal rails and glass.
        runs = list(between_posts(y, end, posts))
        for j in range(-5, 6):
            dx = j * width * 0.17
            rail_width = 0.041 if j % 3 == 0 else 0.027
            for start, stop in runs if abs(dx) < CLEAR + rail_width / 2 else [(y, end)]:
                block(
                    "Mullion",
                    (x + dx, (start + stop) * 0.5, low + rail_z),
                    (rail_width, stop - start, 0.04),
                    "Silver edge",
                )
        for side in (-1, 1):
            key = "Sky return" if side < 0 else "Sun return"
            for start, stop in runs:
                block(
                    "Clerestory glass",
                    (x + side * width * 0.5, (start + stop) * 0.5, low + 1.394),
                    (width, stop - start, 0.025),
                    key,
                )
            for post in posts:
                block(
                    "Clerestory glass",
                    (x + side * (width + CLEAR) * 0.5, post, low + 1.394),
                    (width - CLEAR, 2 * CLEAR, 0.025),
                    key,
                )
        for start, stop in runs:
            block(
                "Crown bar",
                (x, (start + stop) * 0.5, low + 1.247),
                (0.084, stop - start, 0.225),
                "Silver edge",
            )

    panel(cursor, 149.95, 0, DEPTH)
    if axes:
        inner_start = ENTRANCE_START + 0.16
        inner_end = ENTRANCE_END - 0.16
        mid_y = (inner_start + inner_end) / 2
        length_y = inner_end - inner_start
        for side in (-1, 1):
            block(
                "Entrance curb",
                (
                    0,
                    ENTRANCE_START + 0.08 if side < 0 else ENTRANCE_END - 0.08,
                    low + 0.31,
                ),
                (2 * ENTRANCE_HALF_SPAN, 0.16, 0.62),
                "ceiling",
            )
        # Joist x intervals. An end axis on the opening edge keeps its inward half.
        spans = []
        for x in axes:
            left, right = x - 0.09, x + 0.09
            spans.append(
                (max(left, -ENTRANCE_HALF_SPAN), min(right, ENTRANCE_HALF_SPAN))
            )
        for (_, a_right), (b_left, _) in itertools.pairwise(spans):
            if b_left < a_right - 1e-9:
                raise ValueError("Entrance joists overlap; mullion axes too close")
        for left, right in spans:
            block(
                "Entrance joist",
                ((left + right) / 2, mid_y, low + 0.23),
                (right - left, length_y, 0.46),
                "ceiling",
            )
        for (_, left), (right, _) in itertools.pairwise(spans):
            if right - left > 1e-9:
                block(
                    "Entrance glazing",
                    ((left + right) / 2, mid_y, low + 0.46 - 0.012),
                    (right - left, length_y, 0.024),
                    "skylight_glass",
                )
    return dict(
        sockets=sockets,
        returns=oar_returns(wells, fx, second_y),
        height=HEIGHT,
        depth=DEPTH,
        wells=wells,
        boxes=boxes,
        aluminium=ALUMINIUM,
        suspension=support,
        centre=CENTRE_FRACTION,
        ridges=ridges,
        limits=limits,
        cuts=cuts + datum_cuts(section, transition),
        transition=transition,
        datum=section,
        entrance=entrance,
    )


def split_pane(x, width, wells, fraction):
    """Split a half-pane into clear and shaded ranges, even beside a socket."""
    well = min(wells, key=lambda w: abs(x - w["x"]))
    axis = well["x"]
    sign = 1 if x > axis else -1
    inner = abs(x - axis) - width / 2
    outer = inner + width
    if inner < -0.001 or abs(outer - well["half"]) > 0.001:
        raise ValueError(f"Pane at {x} does not fit well {axis}")
    cut = max(inner, fraction * well["half"])
    for a, b, shade in ((inner, cut, False), (cut, outer, True)):
        if b - a > 1e-5:
            yield axis + sign * (a + b) / 2, b - a, shade


def fold_planes(*, raised=True):
    front = FRONT
    pitch = PITCH
    # T13. Preserve a shallow central field. Outboard of the first
    # pair of wells a second plane rises to meet the end hips. Limit
    # the crossfall at the entrance so the horizontal apron stays level.
    middle = (0, pitch, -pitch * front)
    limit = (0, 0.206, -0.206 * front)
    shoulders = [(sign * 0.039, pitch, -pitch * front - 0.039 * 18) for sign in (-1, 1)]
    # F02/F04/F08 suggest a higher soffit near the first F column.
    # Pivot at the court junction so the timber rim stays seated.
    east_slope, west_slope = 0.194, 0.1825
    crossfall, hip_x, hip_y = 0.211, 90, 50

    def hip(sign, slope):
        c = crossfall * hip_x - east_slope * hip_y + (east_slope - slope) * DEPTH
        return (sign * crossfall, slope, c)

    hips = [hip(-1, east_slope), hip(1, west_slope)]
    # H04 and H11 show the tail row rising above the enquiry mast.
    # Pivot here to keep the front wells and the outer islands in place.
    extra = 0.043
    centre = (0, pitch + extra, -pitch * front - extra * BAY_LINE)
    candidates = [middle, *shoulders]
    if raised:
        candidates.append(centre)
    bounds_planes = [limit, *hips]
    cuts = candidates + bounds_planes
    if raised:
        for plane in (middle, *shoulders):
            cuts.append(tuple(a - b for a, b in zip(centre, plane, strict=True)))
    for plane in candidates:
        for other in bounds_planes:
            cuts.append(tuple(a - b for a, b in zip(plane, other, strict=True)))
    cuts.extend([(1, 0, -18), (1, 0, 18)])
    for hip in hips:
        cuts.append(tuple(a - b for a, b in zip(hip, limit, strict=True)))

    return candidates, bounds_planes, cuts


RIDGES, LIMITS, CUTS = fold_planes()


def recorded_planes(parts):
    # Earlier recordings have a shorter centre pier. Raising the soffit above
    # its recorded head would leave an air gap at the end of the island.
    pier = parts.get("centre_pier")
    if pier:
        x, y, z = pier["pos"]
        underside = HEIGHT + rise(x, y) + offset(x, datum(parts))
        if z + pier["size"][1] >= underside:
            return RIDGES, LIMITS, CUTS
    return fold_planes(raised=False)


def rise(x, y, *, ridges=RIDGES):
    def height(plane):
        a, b, c = plane
        return a * x + b * y + c

    return max(0, min(max(map(height, ridges)), *map(height, LIMITS)))
