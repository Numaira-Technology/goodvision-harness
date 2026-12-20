"""Inferred T1 portal. Boxes use metres, XYZ centres and FULL dimensions.

Only the short returns and low fittings on the public side of the USD
stop contribute contact proxies. Neither the distant glazing nor its
perspective depth is a claim about airside space.
"""

from itertools import pairwise

# H03, S02 and G08. Hold the seam over the boat and raise the far end
# to expose more of the gallery piers. Heights are model hypotheses.
GALLERY_SEAM_Z = 22.044
GALLERY_END_Z = 14.95
GALLERY_PIER_RADIUS = 0.61


def gallery_joint(axis):
    """Rear end of the skylight reveal, shared with the gallery roof.

    In H03 the sky is visible through the centre panes down to the
    crest. A vertical return at the rim blocks those rays. Run the
    reveal back to the first solid strip behind it (estimated metres).
    """
    return axis + 26.5


def _gallery_wells(edge, end):
    """H03/G08. The broad mouths begin behind the central supports.

    These are the visible reveals below the roof, not the outer glazing.
    The centre strip starts last. Keep the short approach at the flanks.
    """
    for i, offset in enumerate((30, 26, 22, 15, 6, -1, -4)):
        for sign in (1,) if i == 0 else (-1, 1):
            yield {
                "x": sign * i * 18.0,
                "first": edge + offset,
                "last": end - 2.44,
                "half": 3.40 - 1.58 * (i / 6) ** 2,
            }


def _upper_lifts(block, edge, floor):
    """H03 and G09. Only the portion visible above the mezzanine.

    These are beyond the recorded navigation stop. The inferred upper
    cabinets do not duplicate the lower lifts or create a through route.
    """
    half, height = 1.30, 3.52
    y = edge + 4.0
    # H03: the upper lifts sit about 1.68 central pier spacings off axis
    # in projection. Keep the inferred terrace depth shared with G09.
    for x in (-46.95, 46.95):

        def add(label, dx, dy, z, dims, finish="Silver edge", *, cx=x):
            block("Mezzanine lift " + label, (cx + dx, y + dy, floor + z), dims, finish)

        for a in (-half, half):
            for b in (-half, half):
                add("post", a, b, height / 2, (0.13, 0.13, height))
            add("side", a, 0, height / 2, (0.025, 2 * half, height), "Lift glazing")
            add("pane", 0, a, height / 2, (2 * half, 0.025, height), "Lift glazing")
            add("jamb", a / half * 0.69, -half, 1.10, (0.12, 0.15, 2.20))
            for z in (2.25, 3.03):
                add("rail", a, 0, z, (0.12, 2 * half, 0.12))
                add("rail", 0, a, z, (2 * half, 0.12, 0.12))
        # Paired car guide rails at the rear, tied by a crossbar. Each rail
        # butts the rear rail line and rises from the floor to the cap.
        rail_h = height - 0.065
        for a in (-0.45, 0.45):
            add("guide rail", a, half - 0.12, rail_h / 2, (0.08, 0.12, rail_h))
        add("guide crossbar", 0, half - 0.12, 2.64, (0.82, 0.12, 0.08))
        add("cap", 0, 0, height, (2.78, 2.78, 0.13))
        add("door", 0, -half, 1.08, (1.30, 0.08, 2.16), "Graphite metal")


def portal(parts, *, rear=None):
    """Keep the recorded airside stop for both robots and people.

    The central banner has a roughly 6:1 aspect in H03 and G08. G07 and
    H14 show two additional faces mounted forward of the rear glass guard.
    Their programme, fixing depth and the space past the stop are inferred.
    """
    if rear is None:
        if (
            not {
                "court_lower",
                "security_banner",
                "floor_apron_rear",
                "wall_airside",
                "wall_dock_0",
                "security_screen",
            }
            <= parts.keys()
        ):
            return None
        slab = parts["floor_apron_rear"]
        rear = slab["pos"][1] - slab["size"][1]
    banner = parts["security_banner"]
    x, y, _ = banner["pos"]
    # G08 and S02: the coping crosses near mid-height of the screen.
    # Keep the panel aspect and anchor it to the actual slab where present.
    slab = parts.get("mezzanine_slab")
    z = slab["pos"][2] + slab["size"][2] if slab else 5.0
    screen_h = 3.24
    # Keep the side panels and their mounting rails on the actual
    # rear edges. Allow a trim at the return and preserve older records.
    flanks = []
    for side, index in ((-1, 1), (1, 2)):
        rail = parts.get(f"court_{index}_guard_2_bar_1")
        px = x + side * 20.6875
        # Only the new staggered landing brings the panels forward.
        extended = f"court_{index}_landing_nose" in parts
        width, trim = (10.48, 0.96) if extended else (9.183, 0.38)
        shaft = parts.get(f"court_{index}_shaft")
        if rail:
            # Furthest centre that keeps the trim inside the rail span.
            reach = rail["size"][0] - trim - width / 2
            px = rail["pos"][0] + side * reach
            if extended and shaft:
                # Screen inner edge follows the near glass shaft's axis-side
                # face, not the far rail end; stay within the rail span.
                inner = shaft["pos"][0] - side * shaft["size"][0]
                px = inner + side * width / 2
                lo, hi = sorted((rail["pos"][0] - reach, rail["pos"][0] + reach))
                px = min(max(px, lo), hi)
        flanks.append(((px, rear - 0.332, 0.468), (width, 0.164, 3.345)))
    out = {
        "banner": (
            (x, y, z - 0.25),
            (6.24 * screen_h, 2 * banner["size"][1], screen_h),
        ),
        "flanks": flanks,
        "opening_half": 8.032,
        "recess_height": 4.6,
        "backdrop_y": y + 31.5,
    }

    out["boxes"] = boxes = []
    out["lights"] = lights = []
    out["contacts"] = contacts = []
    stop = parts["security_screen"]
    out["stop_y"] = stop_y = stop["pos"][1] - stop["size"][1]
    out["replace"] = ["security_banner", "security_screen", "wall_airside"]
    dock = parts["wall_dock_0"]["pos"][1]
    back = parts["wall_airside"]
    edge = back["pos"][1] - back["size"][1]
    section_end = out["backdrop_y"]
    height = out["recess_height"]
    clear = out["opening_half"]
    if banner["size"][0] <= clear or not dock < stop_y < edge < section_end:
        raise ValueError("Incompatible T1 portal anchors or clearance")

    # The modelled upper storey is longer than the public floor. The
    # enclosing slab and returns are shared, the detailed roof is per renderer.
    # Apparent upper volume only. In H03 the strips disappear behind
    # the shop roofs, leaving no exposed band of back wall above them.
    # The far endpoint and pitch are coupled estimates, not surveyed.
    end = edge + 80.6
    half = back["size"][0]
    # H03 and G08: one clear strip on each side of the centre line
    # before the next upper pier. The depth is inferred from their
    # apparent spacing relative to the screen at both ends of the bridge.
    # Retain the paired rows in the less well documented outer bays.
    pitch = 18.0
    central_row = edge + 22.0

    # Close the unobserved service volume above the shops. A fixed
    # ten-metre wall leaves a bright gap when the soffit pitch changes.
    def return_wall(label, xy, footprint, top, finish):
        bottom = 5.0
        head = top + 0.25
        return (
            label,
            (*xy, (head + bottom) / 2),
            (*footprint, head - bottom),
            finish,
        )

    start = (
        gallery_joint(parts["boat_spine"]["pos"][1])
        if "boat_crosshead_0" in parts
        else dock - 10.12
    )
    out["upper"] = {
        "end": end,
        "edge": edge,
        "width": 2 * half,
        "start": start,
        "lift": GALLERY_SEAM_Z - GALLERY_END_Z,
        "soffit": GALLERY_END_Z,
        "pier_radius": GALLERY_PIER_RADIUS,
        "wells": list(_gallery_wells(edge, end)),
        "boxes": [
            (
                "Upper promenade",
                (x, (end + edge) / 2, 4.77),
                (2 * half, end - edge, 0.46),
                "Porcelain",
            ),
            return_wall(
                "Upper return", (x, end), (2 * half, 0.212), GALLERY_END_Z, "Porcelain"
            ),
            *(
                return_wall(
                    "Upper jamb",
                    (x + side * (half - 0.04), (end + edge) / 2),
                    (0.217, end - edge),
                    GALLERY_SEAM_Z,
                    "Pearl",
                )
                for side in (-1, 1)
            ),
        ],
        "piers": [(x + i * pitch, central_row) for i in (-2, 0, 2)]
        + [
            # G09: an outboard support stands close to the lift terrace.
            # Keep the next support behind the same line of sight in H03.
            (x + side * i * pitch, edge + offset)
            for side in (-1, 1)
            for i, offset in ((3, 3.55), (4, 17.0))
        ]
        + [
            (x + i * pitch, edge + offset)
            for i in range(-8, 9)
            if abs(i) >= 5
            for offset in (10.54, 30.33)
        ],
    }

    def block(label, centre, dims, finish):
        cx, cy, cz = centre
        pos = (x + cx, cy, cz)
        boxes.append((label, pos, dims, finish))
        # The stop is the parent USD instance of the checkpoint enclosure.
        # One proxy per low solid. Ignore the finish tiles and decorative trims.
        if label not in {
            "Passage reveal",
            "Passage pilaster",
            "Passage pier",
            "Passage pane",
            "Gallery reveal post",
            "Passage bay",
        }:
            return
        w, d, h = dims
        front, end = cy - d / 2, min(stop_y, cy + d / 2)
        if front < end:
            contacts.append(((x + cx, (end + front) / 2, cz), (w, end - front, h)))

    deck = out["upper"]["boxes"][0]
    _upper_lifts(block, edge, deck[1][2] + deck[2][2] / 2)

    # Continue the existing ashlar courses into the central bay. The
    # relative widths are estimated from G08 and checked again in H03.
    from random import Random

    rng = Random(338)
    half = parts["security_banner"]["size"][0]
    face = parts["wall_dock_0"]["pos"][1] - 0.24

    for side in (-1, 1):
        # Bound the entire stone veneer with one solid, down to the floor.
        contacts.append(
            ((x + side * (half + clear) / 2, face + 0.166, 2), (half - clear, 0.444, 4))
        )
        block(
            "Quay return",
            (side * (half + clear) / 2, face + 0.307, 1.998),
            (half - clear, 0.16, 3.996),
            "Graphite metal",
        )
        for row in range(10):
            at = clear
            while at < half - 0.01:
                end = min(half, at + rng.uniform(0.859, 1.616))
                if half - end < 0.425:
                    end = half
                block(
                    "Stone return",
                    (
                        side * (at + end) / 2,
                        face + rng.uniform(0.078, 0.12),
                        0.196 + 0.392 * row,
                    ),
                    (end - at - 0.012, 0.265, 0.379),
                    "Quay " + str(rng.randrange(5)),
                )
                at = end
        block(
            "Quay head",
            (side * (half + clear) / 2, face + 0.148, 3.96),
            (half - clear, 0.33, 0.08),
            "Quay 1",
        )

    # S02 shows a shallow arch below the screen. A row of stone lintel
    # segments spans the gap to the existing 4 m header in both renderers.
    # The exposed edge rises toward the centre. All parts are overhead.
    count = 55
    span = 2 * clear / count
    # H03/G08/S02 show a stone strip between banner and lintel.
    crown = 2.78
    for i in range(count):
        dx = (i + 0.5) * span - clear
        low = crown - 0.15 * (dx / clear) ** 2
        block(
            "Quay arch",
            (dx, face + 0.35, (4.0 + low) / 2),
            (span, 0.72, 4.0 - low),
            "Quay 1",
        )

    # The C-shaped gallery at the back of the bridge is visual completion.
    width = parts["wall_airside"]["size"][0] - clear
    for side in (-1, 1):
        block(
            "Gallery backing",
            (side * (clear + width / 2), back["pos"][1], 2.49),
            (width, 0.4, 4.98),
            "wall",
        )
        block(
            "Passage reveal",
            (side * (clear + 0.107), ((dock + 0.09) + section_end) / 2, height / 2),
            (0.212, section_end - (dock + 0.09), height),
            "Graphite metal",
        )
        for j in range(7):
            y = dock + 2.96 + j * 4.068
            block(
                "Passage bay",
                (side * (clear - 0.041), y, 2.215),
                (0.082, 3.886, 3.034),
                "Frosted return",
            )
            for offset in (-1, 0, 1):
                block(
                    "Passage joint",
                    (side * (clear - 0.106), y + 1.26 * offset, 2.215),
                    (0.064, 0.057, 3.035),
                    "Silver edge",
                )
            block(
                "Passage pilaster",
                (side * (clear - 0.184), y - 1.993, height / 2),
                (0.385, 0.282, height),
                "Silver edge",
            )
            block(
                "Passage slot",
                (side * 4.93, y, height - 0.022),
                (0.164, 3.61, 0.041),
                "Passage diffuser",
            )
            lights.append((side, y))
    block(
        "Passage ceiling",
        (0, (edge + section_end) / 2, height + 0.179),
        (2 * clear, section_end - edge, 0.358),
        "Graphite metal",
    )
    block(
        "Passage floor",
        (0, (edge + section_end) / 2, -0.137),
        (2 * clear, section_end - edge, 0.274),
        "stone_floor",
    )
    block(
        "Passage end",
        (0, section_end, height / 2),
        (2 * clear, 0.158, height),
        "Distant pane",
    )
    for j in range(-5, 6):
        block(
            "Passage mullion",
            (1.493 * j, section_end - 0.138, height / 2),
            (0.102, 0.125, height),
            "Silver edge",
        )
    for z in (0.356, 2.473, 3.964):
        block(
            "Passage transom",
            (0, section_end - 0.146, z),
            (2 * clear, 0.155, 0.098),
            "Graphite metal",
        )
    for j in range(8):
        y = dock + 2.11 + j * 3.717
        block(
            "Gallery shadow gap",
            (0, y, height - 0.009),
            (9.53, 0.034, 0.015),
            "Silver edge",
        )

    # A post in the inferred recess must not sit on a lane axis. Where
    # gates were recorded inside the opening, snap it to an inter-lane gap.
    # Older studies put the machines in front of the dock.
    lanes = sorted(
        (obj["pos"][0] + parts[key[:-1] + "r"]["pos"][0]) / 2 - x
        for key, obj in parts.items()
        if key.startswith("gate_") and key.endswith("_l") and obj["pos"][1] > dock
    )
    gaps = [(a + b) / 2 for a, b in pairwise(lanes)]

    # EBC at 150 s and G08. Read the upper band through a dark reveal.
    # The layers provide parallax only. Their depth is not surveyed.
    for side in (-1, 1):
        post = min(gaps, key=lambda v: abs(v - side * 3.29), default=side * 3.29)
        for j in range(4):
            y = dock + 3.84 + 6.47 * j
            block(
                "Gallery shade",
                (side * 4.18, y, 3.624),
                (7.24, 0.32, 0.337),
                "Graphite metal",
            )
            block(
                "Gallery reveal post",
                (post, y, 1.7755),
                (0.121, 0.121, 3.401),
                "Silver edge",
            )
    for j in range(-5, 5):
        block(
            "Distant clerestory",
            ((j + 0.5) * 1.493, section_end - 0.095, 3.195),
            (1.37, 0.026, 0.853),
            "Court horizon",
        )
    for j in range(4):
        y = dock + 2.49 + 6.592 * j
        block(
            "Passage cross-member",
            (0, y, height - 0.198),
            (clear * 2 - 0.37, 0.353, 0.391),
            "Graphite metal",
        )
        for side in (-1, 1):
            block(
                "Passage pier",
                (side * 5.712, y, 2.101),
                (0.341, 0.383, 4.202),
                "Silver edge",
            )

    # Overhead wayfinding bulkhead (no text or lamps) on the last row of
    # passage piers and cross-member, well beyond the stop. Posts and hangers
    # rise to the cross-member soffit; glass stays visible around the headers.
    y0 = dock + 2.49 + 6.592 * 3
    top = height - 0.198 - 0.391 / 2
    block("Wayfinding header", (0, y0, 2.7075), (7.08, 0.34, 0.635), "Graphite metal")
    for side in (-1, 1):
        block(
            "Wayfinding post",
            (side * 3.66, y0, (2.39 + top) / 2),
            (0.24, 0.34, top - 2.39),
            "Silver edge",
        )
        # Set-back bay header, from the post to the pier inner face.
        block(
            "Wayfinding bay header",
            (side * 4.661, y0 + 0.095, 2.68),
            (1.76, 0.15, 0.46),
            "Graphite metal",
        )
    for hx in (-1.77, 0, 1.77):
        block(
            "Wayfinding hanger",
            (hx, y0, (3.025 + top) / 2),
            (0.08, 0.08, top - 3.025),
            "Silver edge",
        )
    for side in (-1, 1):
        for i in range(9):
            y = dock + 1.674 + i * 3.149
            block(
                "Passage cap",
                (side * 5.41, y, 1.162),
                (0.093, 3.12, 0.07),
                "Lift bronze",
            )
            block(
                "Passage pane",
                (side * 5.41, y, 0.614),
                (0.041, 3.11, 1.023),
                "Lift glazing",
            )
            block(
                "Passage stile",
                (side * 5.41, y - 1.55, 0.579),
                (0.052, 0.057, 1.158),
                "Silver edge",
            )
    return out
