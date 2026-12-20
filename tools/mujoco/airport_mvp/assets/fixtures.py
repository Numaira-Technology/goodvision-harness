"""Service fittings in metres, estimated from photos 37, 41 and 98."""

import math

from assets.kit import Builder

STEEL = ("steel", None)
DARK = ("screen", "0.017 0.021 0.026 1")
SILVER = ("shutter", "0.59 0.61 0.65 1")
IVORY = ("laminate", "0.81 0.79 0.72 1")
WARM = ("linear_led", "1 .835 .62 1")


def workstation(kit: Builder, key, side, face, y):
    """Staff side of C04, with inferred seat and work surface sizes in metres."""

    def part(tag, depth, dy, z, w, d, h, look=DARK):
        kit.box(
            f"operator_{tag}_{key}",
            (face - side * depth, y + side * dy, z),
            (w / 2, d / 2, h / 2),
            look,
            cls="partition",
        )

    part("shelf", 0.745, 0, 0.723, 0.51, 1.06, 0.038, IVORY)
    part("keys", 0.886, 0, 0.751, 0.14, 0.38, 0.018)
    part("stand", 0.586, 0, 0.754, 0.14, 0.23, 0.024, SILVER)
    part("neck", 0.57, 0, 0.847, 0.03, 0.054, 0.162, STEEL)
    part("monitor", 0.632, 0, 0.936, 0.048, 0.43, 0.262)
    part("panel", 0.659, 0, 0.936, 0.006, 0.408, 0.24, ("screen", "0.05 0.12 0.17 1"))
    part("seat", 1.316, 0, 0.445, 0.438, 0.476, 0.062)
    part("back", 1.558, 0, 0.71, 0.048, 0.44, 0.53)
    for name, radius, z, h in (
        ("base", 0.232, 0.006, 0.032),
        ("lift", 0.034, 0.038, 0.376),
    ):
        kit.cylinder(
            f"operator_{name}_{key}",
            face - side * 1.316,
            y,
            radius,
            h,
            STEEL,
            cls="partition",
            z0=z,
        )


def counter(
    kit: Builder,
    key,
    side,
    face,
    y,
    lane,
    half,
    n,
    low_intake=False,
    shared=0,
    portal=False,
):
    """Detail the work surface, belt surround and overhead task lights.

    shared is the y direction (-1 or 1) of a paired lane's neighbour, else 0.
    portal is set only for Xiang'an T1's compact staggered paired low intakes.
    """
    drop = 0.254 if low_intake else 0.0

    def part(tag, x, dy, z, w, d, h, look, cls="partition"):
        kit.box(
            f"{tag}_{key}",
            (face + side * x, y + dy, z),
            (w / 2, d / 2, h / 2),
            look,
            cls=cls,
        )

    part("shadow_gap", 0.004, 0, 1.042, 0.012, 1.09, 0.027, DARK)
    part("apron", 0.014, 0, 0.907, 0.017, 1.09, 0.227, IVORY)
    part("inlay", 0.023, 0, 0.789, 0.014, 1.09, 0.012, STEEL)
    part(
        "document_pad",
        -0.16,
        0.18 * side,
        1.126,
        0.272,
        0.47,
        0.012,
        ("rubber", "0.037 0.04 0.049 1"),
    )
    part("reader", -0.19, -0.32 * side, 1.158, 0.19, 0.22, 0.076, DARK, "monitor")
    part(
        "reader_glass",
        -0.19,
        -0.32 * side,
        1.198,
        0.154,
        0.158,
        0.005,
        ("screen", "0.037 0.063 0.087 1"),
        "monitor",
    )
    part(
        "reader_light",
        -0.115,
        -0.32 * side,
        1.202,
        0.005,
        0.11,
        0.004,
        ("display", ".045 .68 .41 1"),
        "monitor",
    )
    for sign in (-1, 1):
        part(
            f"bumper_{'l' if sign < 0 else 'r'}",
            -0.92,
            lane - y + sign * (half - 0.022),
            0.255 if low_intake else 0.49,
            1.92,
            0.049,
            0.018,
            DARK,
            "baggage_belt",
        )
    part(
        "scale_trim",
        0.048,
        lane - y,
        0.053 if low_intake else 0.20,
        0.014,
        2 * half,
        0.086 if low_intake else 0.286,
        STEEL,
        "baggage_scale",
    )
    lcd_z, lcd_h = (0.053, 0.060) if low_intake else (0.216, 0.083)
    part("scale_lcd", 0.058, lane - y, lcd_z, 0.012, 0.3, lcd_h, DARK, "baggage_scale")
    part(
        "scale_ready",
        0.066,
        lane - y,
        lcd_z,
        0.006,
        0.147,
        0.012,
        ("display", ".05 .9 .5 1"),
        "monitor",
    )
    # C04/C05: alternating pale equipment housings, dark belt mouths and
    # oak dividers. Keep the hand-off inside the existing desk footprint.
    dy = lane - y
    part("belt_header", -1.45, dy, 1.295, 0.46, 2 * half, 0.19, IVORY, "baggage_belt")
    part("belt_lip", -1.212, dy, 1.206, 0.025, 2 * half, 0.034, DARK, "baggage_belt")
    # C03/C04: recessed black curtain, panel splits and paired status windows.
    occupied = n in (0, 4, 7) and half >= 0.32
    curtain = ("rubber", ".018 .021 .025 1")
    # The portal lowers the curtain's foot from 0.4025 m to just above the belt.
    curtain_z, curtain_h = (0.669, 1.076) if portal else (0.805, 0.803)
    part(
        "curtain",
        -1.28,
        dy,
        curtain_z,
        0.024,
        2 * half - (0.10 if portal else 0.036),  # clear both raised belt rails
        curtain_h,
        curtain,
        "baggage_belt",
    )
    flap_z, flap_h = (0.666, 1.072) if portal else (0.806, 0.791)
    for i in range(1, 8):
        part(
            f"flap_{i}",
            -1.261,
            dy + half * (i / 4 - 1),
            flap_z,
            0.018,
            0.013,
            flap_h,
            DARK,
            "baggage_belt",
        )
    part("label_slot", -1.212, dy, 1.293, 0.02, 0.214, 0.037, DARK)
    for j, sign in enumerate((-1, 1)):
        edge = dy + sign * (half + 0.055)
        # Paired housings would otherwise meet face to face: leave a 4 mm reveal.
        trim = 0.002 if sign == shared else 0.0
        part(
            f"belt_jamb_{j}",
            -1.45,
            edge - sign * trim,
            0.89,
            0.46,
            0.11 - 2 * trim,
            1.0,
            IVORY,
        )
        part(f"window_{j}", -1.21, edge, 1.292, 0.032, 0.084, 0.138, DARK)
        part(
            f"signal_{j}",
            -1.191,
            edge,
            1.292 + (0.029 if occupied else -0.029),
            0.008,
            0.077,
            0.053,
            ("display", ".71 .018 .02 1" if occupied else ".02 .56 .175 1"),
            "monitor",
        )
        part(f"belt_cheek_{j}", -0.93, edge, 0.64, 0.58, 0.078, 0.48, ("oak", None))
        if portal:
            # Flush grounded plinths: the jamb's 0.39 m foot and the cheek's
            # 0.40 m foot, each the same footprint as the part above.
            part(f"intake_case_plinth_{j}", -1.45, edge - sign * trim, 0.195, 0.46,
                 0.11 - 2 * trim, 0.39, IVORY)  # fmt: skip
            part(
                f"intake_case_cheek_plinth_{j}",
                -0.93,
                edge,
                0.2,
                0.58,
                0.078,
                0.4,
                IVORY,
            )
        kit.box(
            f"sloped_edge_{j}_{key}",
            (face - side * 0.98, y + edge, 0.838),
            (0.317, 0.04, 0.125),
            ("oak", None),
            cls="partition",
            euler_deg=(0, side * 26, 0),
        )
    # From the flat scale behind the case to the central transfer belt.
    if low_intake:
        # Upper surface from the scale's back edge up to the flat return bed.
        foot, head = abs(face) - 1.84, 1.08
        low, high = 0.106, 0.70
        if not (math.isfinite(foot) and foot > head):
            raise ValueError("The low intake's scale must end outside the return bed")
        run, rise = foot - head, high - low
        length = math.hypot(run, rise)
        centre = (
            side * ((foot + head) / 2 - 0.026 * rise / length),
            lane,
            (low + high) / 2 - 0.026 * run / length,
        )
        half_length = length / 2
        angle = math.degrees(math.atan2(rise, run))
        outer = head
    else:
        centre = (face - side * 1.705, lane, 0.505)
        half_length, angle = 0.525, 19
        tilt = math.radians(angle)
        outer = abs(face) - 1.705 - 0.525 * math.cos(tilt) + 0.026 * math.sin(tilt)
    kit.box(
        f"transfer_{key}",
        centre,
        (half_length, half - 0.045, 0.026),
        ("rubber", None),
        cls="baggage_belt",
        euler_deg=(0, side * angle, 0),
    )
    span = outer - 0.6
    if span >= 0.01:
        kit.box(
            f"return_bed_{key}",
            (side * (0.6 + span / 2), lane, 0.7 - 0.026),
            (span / 2, half - 0.045, 0.026),
            ("rubber", None),
            cls="baggage_belt",
        )
    if portal:
        _portal_case(kit, key, side, face, y, dy, half, shared)
    beacon_y = dy - math.copysign(0.26, dy)  # on the desk's side of the lane
    part("beacon_foot", -1.35, beacon_y, 1.415, 0.09, 0.09, 0.05, DARK)
    part(
        "beacon",
        -1.35,
        beacon_y,
        1.475,
        0.067,
        0.067,
        0.07,
        ("display", ".92 .35 .026 1" if occupied else ".036 .56 .29 1"),
        "monitor",
    )
    part("beacon_cap", -1.35, beacon_y, 1.519, 0.07, 0.07, 0.018, DARK)
    # Countertop notices in C04. Illustrative grouping along the row.
    if n % 3 == 1:
        part("notice_foot", -0.375, side * 0.43, 1.129, 0.114, 0.196, 0.018, SILVER)
        part("notice_frame", -0.375, side * 0.43, 1.274, 0.014, 0.184, 0.272, IVORY)
        kit.box(
            f"notice_{key}",
            (face - side * 0.365, y + side * 0.43, 1.274),
            (0.087, 0.003, 0.13),
            ("display", None),
            cls="sign",
            yaw_deg=side * 90,
            screen={"content": "bagcard", "width_m": 0.174, "height_m": 0.26},
        )
    if occupied:
        suitcase(kit, key, face - side * 0.79, lane, n, side, drop)


def _portal_case(kit: Builder, key, side, face, y, dy, half, shared) -> None:
    """The broad housing over one portal lane: a slanted hood and a shoulder.

    Depths d run from the desk face toward the spine; y offsets dy are from
    the desk centre, in the station's local coordinates (the builder applies
    bay_scale). The lane and its two jambs fill dy +- (half + 0.11) m; the
    hood stays inside that, trimmed 2 mm on the shared side like the jambs, so
    paired hoods meet in one run. The shoulder is 0.21 m of white cabinet
    outside the opposite jamb, d 1.22..1.82 m, floor to the header's 1.39 m
    top. With shared == 0 (an odd final lane) both sides are open, and the
    shoulder goes on the side facing the desk.
    """
    reach = half + 0.11
    desk_side = -shared if shared else (-1 if dy > 0 else 1)
    lo, hi = dy - reach, dy + reach
    if shared:
        lo, hi = (lo + 0.002, hi) if shared < 0 else (lo, hi - 0.002)

    def put(tag, d0, d1, z0, z1, y0, y1, look):
        kit.box(
            f"intake_case_{tag}_{key}",
            (face - side * (d0 + d1) / 2, y + (y0 + y1) / 2, (z0 + z1) / 2),
            ((d1 - d0) / 2, (y1 - y0) / 2, (z1 - z0) / 2),
            look,
            cls="partition",
        )

    # Slanted hood: lower edge at the header top, back rising to
    # about 1.68 m at d 1.97 m, 0.1 m thick, its lower back corner at d 1.97.
    front, back, base, top, thick = 1.425, 1.97, 1.39, 1.68, 0.1
    tilt = math.atan2(top - base - thick, back - front)
    length = (back - front - thick * math.sin(tilt)) / math.cos(tilt)
    mid_d = front + length / 2 * math.cos(tilt) + thick / 2 * math.sin(tilt)
    mid_z = base + length / 2 * math.sin(tilt) + thick / 2 * math.cos(tilt)
    kit.box(
        f"intake_case_hood_{key}",
        (face - side * mid_d, y + (lo + hi) / 2, mid_z),
        (length / 2, (hi - lo) / 2, thick / 2),
        IVORY,
        cls="partition",
        euler_deg=(0, side * math.degrees(tilt), 0),
    )
    # Support the wedge under the slab behind the header (d 1.68..1.97 m).
    fill_back = back - thick * math.sin(tilt)
    fill_top = base + (1.68 - front - thick * math.sin(tilt)) * math.tan(tilt)
    put("hood_back", 1.68, fill_back, base, fill_top, lo, hi, IVORY)

    # Shoulder: 0.21 m beyond the jamb on the desk side, kept inside the island.
    inner = dy + desk_side * reach
    far = inner + desk_side * 0.21
    put("shoulder", 1.22, 1.82, 0.0, 1.39, *sorted((inner, far)), IVORY)


def counter_light(
    kit: Builder,
    key,
    side,
    face,
    y,
    lane,
    ceiling,
    lintel,
    tail_disc=None,
    paired=False,
    scale=1.0,
):
    """Task light and concealed return per desk. Estimated from F05 and C04.

    The passenger display shades the worktop directly behind it. Split
    the output along the diffuser, aiming the second lobe into the open
    space over the belt and the oak divider. y and lane are physical
    positions; scale applies to the fittings' Y offsets and lengths.
    """
    x = face + side * 1.35
    lamp_y = y + scale * (math.copysign(0.52, lane - y) if paired else 0.42)
    if tail_disc is not None:
        radius, yb = tail_disc
        reach = math.sqrt(max(0, radius**2 - max(0, lamp_y + 0.95 * scale - yb) ** 2))
        x = side * min(abs(x), reach - 0.063)
    kit.box(
        f"desk_lamp_{key}",
        (x, lamp_y, ceiling - 0.014),
        (0.062, 0.95 * scale, 0.014),
        SILVER,
        cls="luminaire",
    )
    kit.box(
        f"desk_diffuser_{key}",
        (x, lamp_y, ceiling - 0.034),
        (0.05, 0.93 * scale, 0.006),
        WARM,
        cls="luminaire",
    )
    for cy, target, flux in ((y, 1.12, 2100), (lane, 1.36, 2400)):
        z = ceiling - 0.05
        kit.downlight((x, cy, z), flux, 34, aim=(face - x, 0, target - z))

    # A concealed wash behind the display. The source is an estimate,
    # based on the light on the oak in F05. Keep clear of the bracket.
    rear = face - side * 0.48
    kit.box(
        f"desk_return_{key}",
        (rear, lane, lintel - 0.01),
        # Paired lanes are 1.02 m apart: keep their coplanar strips separate.
        (0.04, scale * (0.5 if paired else 0.7), 0.01),
        WARM,
        cls="luminaire",
    )
    kit.downlight((rear, lane, lintel - 0.045), 2050, 42, aim=(-side, 0, -0.68))


def suitcase(kit, key, x, y, n, side, drop=0.0):
    """A hard-shell case resting flat on its scale, including zipper and handles."""
    finish = (
        "machine",
        {0: ".066 .125 .205 1", 4: ".36 .072 .045 1", 7: ".64 .50 .33 1"}[n],
    )

    def box(tag, dx, dy, z, w, d, h, look):
        kit.box(
            f"case_{tag}_{key}",
            (x + side * dx, y + dy, z - drop),
            (w / 2, d / 2, h / 2),
            look,
            cls="luggage",
        )

    box("shell", 0, 0, 0.496, 0.695, 0.465, 0.27, finish)
    box("zip", 0, 0, 0.496, 0.702, 0.47, 0.018, DARK)
    for i in range(6):
        box(f"rib_{i}", 0, (i - 2.5) * 0.062, 0.634, 0.547, 0.023, 0.014, finish)
    for i, s in enumerate((-1, 1)):
        box(f"hinge_{i}", 0.362, s * 0.094, 0.52, 0.044, 0.031, 0.027, DARK)
        for j, z in enumerate((0.406, 0.57)):
            kit.strut(
                f"case_wheel_{key}_{i}_{j}",
                (x - side * 0.366, y + s * 0.16, z - drop),
                (x - side * 0.366, y + s * 0.196, z - drop),
                0.032,
                DARK,
                cls="luggage",
            )
    box("handle", 0.381, 0, 0.52, 0.021, 0.211, 0.025, DARK)
    box("tag", 0.388, 0.051, 0.466, 0.009, 0.045, 0.134, ("laminate", None))


def flowers(kit, x, y, z, tag):
    """Small anthurium arrangement on the service counter."""
    kit.cylinder(tag + "_pot", x, y, 0.113, 0.18, IVORY, z0=z, cls="planter")
    kit.cylinder(tag + "_rim", x, y, 0.119, 0.017, STEEL, z0=z + 0.163, cls="planter")
    kit.cylinder(
        tag + "_soil",
        x,
        y,
        0.104,
        0.01,
        ("rubber", ".05 .026 .015 1"),
        z0=z + 0.176,
        cls="planter",
    )
    for i in range(15):
        angle = 2.4 * i + (1.2 if x < 0 else 0)
        bloom = i % 3 == 0
        r = (
            0.068 + 0.063 * math.sin(i * 2.22) ** 2
            if bloom
            else 0.123 + 0.067 * math.cos(i) ** 2
        )
        h = (
            0.415 + 0.106 * math.sin(i * 1.71 + 0.46)
            if bloom
            else 0.27 + 0.064 * math.sin(i * 1.4)
        )
        end = (x + r * math.cos(angle), y + r * math.sin(angle), z + h)
        green = ("leaf", ".019 .123 .048 1" if i % 2 else ".063 .20 .056 1")
        kit.strut(f"{tag}_stem_{i}", (x, y, z + 0.177), end, 0.004, green, cls="plant")
        if bloom:
            kit.ellipsoid(
                f"{tag}_petal_{i}",
                end,
                (0.044, 0.033, 0.006),
                ("leaf", ".66 .023 .04 1"),
                yaw_deg=math.degrees(angle),
                pitch_deg=-36 + 19 * math.sin(angle),
                cls="plant",
            )
            kit.cylinder(
                f"{tag}_pollen_{i}",
                end[0],
                end[1],
                0.005,
                0.043,
                ("oak", "1 .56 .1 1"),
                z0=end[2],
                cls="plant",
            )
        else:
            kit.ellipsoid(
                f"{tag}_leaf_{i}",
                end,
                (0.095 + 0.017 * math.sin(angle), 0.041, 0.006),
                green,
                yaw_deg=math.degrees(angle),
                pitch_deg=6 + 26 * math.cos(1.21 * i),
                cls="plant",
            )


def service_station(kit, desk, side, letter):
    """Recessed workstation as in F01, F02 and C09, with illustrative hardware."""
    a = 0.39 * side
    s, c = math.sin(a), math.cos(a)
    prefix = "pod_west" if side < 0 else "pod_east"
    top = desk.counter_m

    def point(r, u, z):
        return r * s + u * c, desk.desk_y - r * c + u * s, z

    def box(tag, r, u, z, w, d, h, look, kind="partition", tilt=0, shift=0.0):
        px, py, pz = point(r, u, z)
        kit.box(
            prefix + "_" + tag,
            (px, py + shift, pz),
            (w * 0.5, d * 0.5, h * 0.5),
            look,
            cls=kind,
            euler_deg=(tilt, 0, math.degrees(a)) if tilt else None,
            yaw_deg=0 if tilt else math.degrees(a),
        )

    # Back counter, the terminal keyboard and its monitor, facing the clerk.
    r = desk.radius - 0.72
    box("shelf", r, 0, 0.776, 1.04, 0.40, 0.04, IVORY)
    box("keypad", r - 0.063, 0, 0.813, 0.352, 0.137, 0.028, DARK)
    box("screen_foot", r + 0.08, 0, 0.807, 0.25, 0.16, 0.022, STEEL)
    box("screen_arm", r + 0.09, 0, 1.007, 0.065, 0.036, 0.396, STEEL)
    box(
        "terminal",
        r + 0.065,
        0,
        1.162,
        0.487,
        0.054,
        0.306,
        ("shutter", None),
        "monitor",
        8,
    )
    box("terminal_base", r + 0.097, 0, 1.165, 0.093, 0.047, 0.073, STEEL, "monitor", 8)
    # The visitor sees the back of the monitor just above the worktop.
    for j in range(5):
        z = 1.243 + j * 0.009
        box(
            f"terminal_vent_{j}",
            r + 0.094 + 0.14 * (z - 1.162),
            0,
            z,
            0.291,
            0.003,
            0.004,
            DARK,
            "monitor",
            8,
        )
    box("printer", r, -0.357, 0.908, 0.275, 0.286, 0.222, ("machine", None))
    box("slot", r - 0.147, -0.357, 0.947, 0.203, 0.018, 0.042, DARK)
    box("reader", r - 0.021, 0.337, 0.855, 0.201, 0.164, 0.117, DARK)
    # Swivel stool set back from the desk, between the desk and curved core.
    # The stool stays beside the core, so it moves with it. point() is about
    # desk_y, so a desk setback does not drag the stool off the core.
    shift = desk.core_y - desk.desk_y
    rr = desk.wall_radius + 0.515
    x, y, _ = point(rr, 0, 0)
    y += shift
    kit.cylinder(prefix + "_post", x, y, 0.043, 0.441, STEEL, cls="partition", z0=0.065)
    for i in range(5):
        angle = math.tau * i / 5
        end = (x + 0.26 * math.sin(angle), y + 0.26 * math.cos(angle), 0.077)
        kit.strut(
            f"{prefix}_foot_{i}", (x, y, 0.118), end, 0.019, STEEL, cls="partition"
        )
        kit.ellipsoid(
            f"{prefix}_caster_{i}",
            (end[0], end[1], 0.048),
            (0.031, 0.038, 0.042),
            DARK,
            cls="partition",
        )
    kit.ellipsoid(
        prefix + "_seat",
        (x, y, 0.516),
        (0.232, 0.219, 0.061),
        ("fabric", ".049 .048 .054 1"),
        cls="partition",
    )
    box("back_stem", rr - 0.207, 0, 0.733, 0.063, 0.048, 0.497, DARK, shift=shift)
    box(
        "back",
        rr - 0.203,
        0,
        0.957,
        0.436,
        0.071,
        0.46,
        ("fabric", ".054 .060 .069 1"),
        tilt=-8,
        shift=shift,
    )
    # A small unlettered acrylic document holder on the visitor side.
    box(
        "stand",
        desk.radius - 0.26,
        side * 0.438,
        top + 0.007,
        0.23,
        0.125,
        0.014,
        STEEL,
    )
    box(
        "leaflet",
        desk.radius - 0.264,
        side * 0.438,
        top + 0.117,
        0.18,
        0.011,
        0.214,
        ("laminate", ".062 .21 .46 1" if letter == "F" else ".56 .64 .70 1"),
        tilt=-12,
    )
    box(
        "holder",
        desk.radius - 0.231,
        side * 0.438,
        top + 0.093,
        0.212,
        0.007,
        0.176,
        ("glass", ".1 .13 .15 .24"),
        tilt=-12,
    )


def pod_identifier(kit, desk, top):
    """Vertical F-zone bilingual lightboxes and joints on the service core."""
    r = desk.wall_radius
    cy = desk.core_y
    low = desk.counter_m + desk.grille_m + 0.024
    high = top - 0.044
    for side in (-1, 1):
        a = 0.598 * side
        x, y = math.sin(a), -math.cos(a)
        centre = (high + low) / 2
        width = 0.345
        h = high - low
        tag = "pod_id_w" if side < 0 else "pod_id_e"
        kit.box(
            tag + "_return",
            ((r + 0.027) * x, cy + (r + 0.027) * y, centre),
            (width / 2 + 0.008, 0.044, h / 2 + 0.012),
            SILVER,
            cls="partition",
            yaw_deg=math.degrees(a),
        )
        kit.box(
            tag,
            ((r + 0.076) * x, cy + (r + 0.076) * y, centre),
            (width / 2, 0.006, h / 2),
            ("display", None),
            cls="sign",
            yaw_deg=math.degrees(a),
            screen=dict(content="pod_id", width_m=width, height_m=h),
        )
    # Thin vertical reveal and flush door leaf in the white return.
    a = -0.882
    # F01 and F02 show matching black and yellow strips at the access
    # door. Keep the returns tangent to the drum, including the curved
    # lintel, instead of spanning the chord through the core.
    amber = ("laminate", ".93 .582 .07 1")
    sill = desk.counter_m + desk.grille_m
    for j, da in enumerate((-0.148, 0.148)):
        b = a + da
        kit.box(
            f"pod_portal_edge_{j}",
            ((r + 0.011) * math.sin(b), cy - (r + 0.011) * math.cos(b), top / 2),
            (0.022, 0.011, top / 2),
            DARK,
            cls="partition",
            yaw_deg=math.degrees(b),
        )
        for i in range(12):
            z = sill + (top - sill) * (i + 0.5) / 12
            kit.box(
                f"pod_portal_stripe_{j}_{i}",
                ((r + 0.024) * math.sin(b), cy - (r + 0.024) * math.cos(b), z),
                (0.019, 0.002, 0.031),
                amber,
                cls="partition",
                euler_deg=(0, 27, math.degrees(b)),
            )
    for i in range(16):
        b = a + 0.296 * ((i + 0.5) / 16 - 0.5)
        kit.box(
            f"pod_portal_lintel_{i}",
            ((r + 0.011) * math.sin(b), cy - (r + 0.011) * math.cos(b), top - 0.02),
            (r * 0.148 / 16 + 0.001, 0.012, 0.022),
            amber if i % 2 else DARK,
            cls="partition",
            yaw_deg=math.degrees(b),
        )
    kit.box(
        "pod_handle",
        ((r + 0.026) * math.sin(a), cy - (r + 0.026) * math.cos(a), 1.55),
        (0.083, 0.023, 0.116),
        SILVER,
        cls="partition",
        yaw_deg=math.degrees(a),
    )
    kit.box(
        "pod_pull",
        ((r + 0.064) * math.sin(a), cy - (r + 0.064) * math.cos(a), 1.55),
        (0.027, 0.021, 0.066),
        DARK,
        cls="partition",
        yaw_deg=math.degrees(a),
    )


def pod(kit, spec, letter):
    desk = spec.pod
    r = desk.radius - 0.3
    for side in (-1, 1):
        a = 0.83 * side
        if desk.radius - desk.wall_radius > 1.73:
            service_station(kit, desk, side, letter)
        # F01, F02 and C09 show a clear worktop with low screens and a
        # small acrylic sign. The floral treatment elsewhere is inferred.
        if letter == "F":
            continue
        flowers(
            kit,
            r * math.sin(a),
            desk.desk_y - r * math.cos(a),
            desk.counter_m,
            "flowers_" + ("w" if side < 0 else "e"),
        )
    for i in range(10):
        kit.cylinder(
            f"louvre_{i}",
            0,
            desk.core_y,
            desk.wall_radius + 0.028,
            0.012,
            STEEL,
            z0=desk.counter_m + desk.grille_m * (i + 0.5) / 10,
            cls="partition",
        )
    if not spec.ring:
        return
    # Backlit joints on the cylinder beside the departure board (330).
    # Their width and setback, and the flush metal base trim, are estimates.
    top = spec.ring.z[0] - spec.ring.soffit_m - desk.gap_m
    if letter == "F":
        pod_identifier(kit, desk, top)
    for side in (-1, 1):
        a = side * (0.684 if letter == "F" else 0.65)
        radius = desk.wall_radius + 0.012
        for tag, w, dr, finish in (
            ("recess", 0.036, 0, STEEL),
            ("diffuser", 0.017, 0.008, ("linear_led", "0.52 0.73 0.89 1")),
        ):
            foot = desk.counter_m + desk.grille_m + 0.015
            kit.box(
                f"pod_{tag}_{side + 1}",
                (
                    (radius + dr) * math.sin(a),
                    desk.core_y - (radius + dr) * math.cos(a),
                    (top + foot) / 2,
                ),
                (w, 0.004, (top - foot) / 2),
                finish,
                yaw_deg=math.degrees(a),
                cls="luminaire",
            )
    z = spec.ring.z[0] - spec.ring.soffit_m
    for i in range(9):
        a = (i - 4) * 0.34
        x, y = 3.59 * math.sin(a), desk.core_y - 3.59 * math.cos(a)
        kit.cylinder(
            f"task_trim_{i}", x, y, 0.077, 0.028, DARK, z0=z - 0.018, cls="luminaire"
        )
        kit.cylinder(
            f"task_lens_{i}", x, y, 0.062, 0.012, WARM, z0=z - 0.021, cls="luminaire"
        )
        kit.downlight((x, y, z - 0.07), 650, 38)


def ring_edges(kit, ring, n, center, heading, half_length, curved):
    """Stepped rim and horizontal return grille on the LED enclosure.

    Photos 207, 209 and 330 constrain the silhouette. The extrusions
    below are estimates. At the two bends each course has its own radius.
    """
    angle = math.radians(heading)
    x, y = center
    z0, z1 = ring.z
    outer = ring.back_m / 2 + ring.screen_m

    def rail(tag, offset, z, depth, height, finish):
        length = half_length
        if curved:
            length *= (1 + 2 * offset / ring.head_width) / math.cos(
                math.pi / (2 * ring.end_segments)
            )
        kit.box(
            f"edge_{tag}_{n}",
            (x + math.sin(angle) * offset, y - math.cos(angle) * offset, z),
            (length, depth / 2, height / 2),
            finish,
            cls="bulkhead",
            yaw_deg=heading,
        )

    top = z1 + ring.fascia_m
    dark = ("panel", "0.022 0.024 0.031 1")
    nickel = ("steel", "0.32 0.35 0.39 1")
    # F01: pale cap, a darker recessed grille with vertical breaks,
    # then a metal reveal above the luminous pixels.
    rail("cap", outer - 0.012, top - 0.052, 0.105, 0.114, nickel)
    rail("cap_edge", outer + 0.04, top - 0.106, 0.016, 0.012, SILVER)
    if curved:
        kit.box(
            f"edge_mullion_{n}",
            (
                x + math.sin(angle) * (outer + 0.025),
                y - math.cos(angle) * (outer + 0.025),
                z1 + 0.14,
            ),
            (0.009, 0.011, 0.122),
            nickel,
            cls="bulkhead",
            yaw_deg=heading,
        )
    # Wider outlets interrupt the fine grille around the bend (F01).
    outlet = curved and n % 8 in (1, 2)
    if outlet:
        rail("outlet", outer + 0.008, z1 + 0.14, 0.026, 0.206, DARK)
    for i in range(4):
        if outlet and i in (1, 2):
            continue
        rail(
            f"blade_{i}",
            outer + 0.012,
            z1 + (ring.fascia_m - 0.11) * (i + 1) / 5,
            0.042,
            0.025,
            dark,
        )
    rail("bead", outer + 0.012, z1 + 0.009, 0.054, 0.018, STEEL)
    base = z0 - ring.soffit_m
    rim = ring.brim_m - ring.inset
    rail("reveal", rim + 0.006, (base + z0) / 2, 0.018, ring.soffit_m, dark)
    rail("lip", rim + 0.013, base + 0.012, 0.028, 0.024, nickel)
    rail(
        "gasket",
        -ring.soffit_inner_m - ring.inset + 0.056,
        base - 0.004,
        0.048,
        0.012,
        dark,
    )


def kiosk_details(kit, n, x, y):
    """Reader, status light, maintenance panel and ventilation under the tray."""

    def face(part, dx, dy, z, w, d, h, finish):
        kit.box(
            f"kiosk_{part}_{n}",
            (x + dx, y + dy, z),
            (w / 2, d / 2, h / 2),
            finish,
            cls="kiosk",
        )

    face("hatch", 0, -0.082, 0.506, 0.263, 0.009, 0.63, ("machine", ".64 .65 .66 1"))
    face("inset", 0, -0.089, 0.506, 0.254, 0.006, 0.62, IVORY)
    face("lock", 0.088, -0.095, 0.753, 0.023, 0.009, 0.024, STEEL)
    for k in range(6):
        face(f"vent_{k}", 0, -0.094, 0.24 + k * 0.017, 0.186, 0.006, 0.006, DARK)
    face("guide", 0, -0.287, 1.004, 0.31, 0.086, 0.012, STEEL)
    face("card", 0.208, -0.324, 0.962, 0.114, 0.139, 0.027, DARK)
    face("sensor", 0.208, -0.334, 0.978, 0.085, 0.07, 0.007, ("screen", ".1 .15 .17 1"))
    face(
        "focus", 0.208, -0.334, 0.982, 0.052, 0.004, 0.002, ("display", ".1 .89 .54 1")
    )


def kiosk_back(kit, n, centre, depth, tilt, white):
    """Inferred rear service door in the sloped housing's local coordinates."""
    x, y, z = centre
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    gasket = ("machine", ".22 .24 .25 1")

    def fitting(key, u, v, offset, width, height, thickness, material):
        d = depth + offset
        kit.box(
            f"kiosk_back_{key}_{n}",
            (x + u, y + c * d - s * v, z + s * d + c * v),
            (width / 2, thickness / 2, height / 2),
            material,
            cls="kiosk",
            euler_deg=(tilt, 0, 0),
        )

    fitting("seal", 0, -0.008, 0.001, 0.507, 0.601, 0.004, gasket)
    fitting("door", 0, -0.008, 0.005, 0.498, 0.592, 0.007, white)
    for i in range(6):
        fitting(f"vent_{i}", 0, 0.155 + i * 0.014, 0.009, 0.293, 0.006, 0.003, gasket)
    for side in (-1, 1):
        for end in (-1, 1):
            fitting(
                f"pin_{side + 1}_{end + 1}",
                side * 0.221,
                end * 0.26,
                0.01,
                0.012,
                0.012,
                0.005,
                STEEL,
            )
    fitting("recess", 0.183, -0.056, 0.01, 0.047, 0.084, 0.005, gasket)
    fitting("latch", 0.183, -0.05, 0.014, 0.033, 0.067, 0.006, SILVER)
    fitting("plate", -0.123, -0.203, 0.01, 0.139, 0.057, 0.004, SILVER)
    fitting("label", -0.116, -0.19, 0.013, 0.098, 0.009, 0.003, gasket)
