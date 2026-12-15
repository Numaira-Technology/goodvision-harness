"""Service fittings in metres, estimated from photos 37, 41 and 98."""

import math

from assets.kit import Builder

STEEL = ("steel", None)
DARK = ("screen", "0.017 0.021 0.026 1")
SILVER = ("shutter", "0.59 0.61 0.65 1")
IVORY = ("laminate", "0.81 0.79 0.72 1")
WARM = ("linear_led", "1 .835 .62 1")


def counter(kit: Builder, key, side, face, y, lane, half, n):
    """Detail the work surface, belt surround and overhead task lights."""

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
    part("desk_lamp", 0.40, 0, 2.732, 0.092, 1.58, 0.031, SILVER, "luminaire")
    part("desk_diffuser", 0.40, 0, 2.711, 0.066, 1.53, 0.012, WARM, "luminaire")
    kit.downlight((face + side * 0.40, y, 2.66), 940, 45, aim=(-side * 0.6, 0, -1))
    for sign in (-1, 1):
        part(
            f"bumper_{'l' if sign < 0 else 'r'}",
            -0.92,
            lane - y + sign * (half - 0.022),
            0.49,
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
        0.20,
        0.014,
        2 * half,
        0.286,
        STEEL,
        "baggage_scale",
    )
    part("scale_lcd", 0.058, lane - y, 0.216, 0.012, 0.3, 0.083, DARK, "baggage_scale")
    part(
        "scale_ready",
        0.066,
        lane - y,
        0.216,
        0.006,
        0.147,
        0.012,
        ("display", ".05 .9 .5 1"),
        "monitor",
    )
    if n in (0, 4, 7) and half >= 0.32:
        suitcase(kit, key, face - side * 0.79, lane, n, side)


def suitcase(kit, key, x, y, n, side):
    """A hard-shell case resting flat on its scale, including zipper and handles."""
    finish = (
        "machine",
        {0: ".066 .125 .205 1", 4: ".36 .072 .045 1", 7: ".64 .50 .33 1"}[n],
    )

    def box(tag, dx, dy, z, w, d, h, look):
        kit.box(
            f"case_{tag}_{key}",
            (x + side * dx, y + dy, z),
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
                (x - side * 0.366, y + s * 0.16, z),
                (x - side * 0.366, y + s * 0.196, z),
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
        angle = 2.4 * i
        bloom = i % 3 == 0
        r = 0.09 if bloom else 0.158
        h = 0.46 + 0.04 * math.cos(i) if bloom else 0.27 + 0.064 * math.sin(i * 1.4)
        end = (x + r * math.cos(angle), y + r * math.sin(angle), z + h)
        green = ("leaf", ".019 .123 .048 1" if i % 2 else ".063 .20 .056 1")
        kit.strut(f"{tag}_stem_{i}", (x, y, z + 0.177), end, 0.004, green, cls="plant")
        if bloom:
            kit.ellipsoid(
                f"{tag}_petal_{i}",
                end,
                (0.052, 0.032, 0.024),
                ("leaf", ".66 .023 .04 1"),
                yaw_deg=math.degrees(angle),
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
                (0.106, 0.046, 0.016),
                green,
                yaw_deg=math.degrees(angle),
                cls="plant",
            )


def pod(kit, spec):
    desk = spec.pod
    r = desk.radius - 0.3
    for side in (-1, 1):
        a = 0.83 * side
        flowers(
            kit,
            r * math.sin(a),
            desk.y - r * math.cos(a),
            desk.counter_m,
            "flowers_" + ("w" if side < 0 else "e"),
        )
    for i in range(10):
        kit.cylinder(
            f"louvre_{i}",
            0,
            desk.y,
            desk.wall_radius + 0.028,
            0.012,
            STEEL,
            z0=desk.counter_m + desk.grille_m * (i + 0.5) / 10,
            cls="partition",
        )
    if not spec.ring:
        return
    z = spec.ring.z[0] - spec.ring.soffit_m
    for i in range(9):
        a = (i - 4) * 0.34
        x, y = 3.59 * math.sin(a), desk.y - 3.59 * math.cos(a)
        kit.cylinder(
            f"task_trim_{i}", x, y, 0.077, 0.028, DARK, z0=z - 0.018, cls="luminaire"
        )
        kit.cylinder(
            f"task_lens_{i}", x, y, 0.062, 0.012, WARM, z0=z - 0.021, cls="luminaire"
        )
        kit.downlight((x, y, z - 0.07), 650, 38)
