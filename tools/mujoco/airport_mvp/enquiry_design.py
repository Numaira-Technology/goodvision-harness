"""Open-backed information counter. Dimensions are modelling estimates in metres.
H07/H13 and V18/V19 constrain the silhouette and operating states only.
"""

from math import atan2, cos, degrees, hypot, pi, sin, tan

PROGRAMS = ("blue", "gradient", "off")
CORE = (7.08, 3.77, 4.035)
ARCS = ((-1.489, -0.21, 1.014), (-0.21, 0.21, 0.741), (0.21, 1.489, 1.014))
HALO = ((4.266, 4.563), (5.315, 4.563), (5.62, 5.23), (4.266, 5.23))
HALF_ANGLE = 1.11
R0, Z0, R1, Z1 = 5.344, 4.586, 5.622, 5.193
SLANT = hypot(R1 - R0, Z1 - Z0)
TILT = degrees(atan2(R1 - R0, Z1 - Z0))
PANEL_COUNT = 48
# Inferred from the Daxing example, CAAC AC-158-CA-2025-01 fig. A.15-1.
# Recess only the vertical apron under the accessible section.
RECESS = 0.54


def suspension(x, y, height):
    """H08 and H13. Inferred overhead carrier and the visible cable fan."""
    stays = []
    for i in range(16):
        t = (i + 0.5) * pi / 8
        end = (x + 4.969 * sin(t), y - 4.969 * cos(t), 5.195)
        root = (x + 0.674 * sin(t), y - 0.674 * cos(t), 7.007)
        stays.append((root, end, 0.016))
    return {"mast": ((x, y, 0), (x, y, height), 0.547), "stays": stays}


def sections(high, inset=0.0):
    return {
        "plinth": (4.458 - inset, 4.591 - inset, 0.009, 0.172),
        "shell": (4.526 - inset, 4.64 - inset, 0.145, high),
        "cap": (3.921, 4.65, high - 0.069, high),
    }


def build(hall, pose, recess=RECESS):
    if not 0 <= recess <= 0.58:
        raise ValueError("Recess must fit below the countertop")
    from assets.kit import Builder

    b = Builder(hall, "enquiry", pose)
    white = ("laminate", ".86 .86 .83 1")
    brass = ("steel", ".56 .41 .21 1")
    kind = "information_desk"
    b.box("core", (0, 0, CORE[2] / 2), tuple(k / 2 for k in CORE), white, cls=kind)
    b.cylinder("collar", 0, 0, 0.684, 7.26 - CORE[2], white, z0=CORE[2], cls="column")

    def arc(name, limits, a, z, n, look):
        ri, ro, low, high = limits
        d = (z - a) / n
        for i in range(n):
            t = a + (i + 0.5) * d
            r = (ri + ro) / 2
            b.box(
                f"{name}_{i}",
                (r * sin(t), -r * cos(t), (low + high) / 2),
                (ro * tan(d / 2), (ro - ri) / 2, (high - low) / 2),
                look,
                cls=kind,
                yaw_deg=degrees(t),
            )

    for k, (a, end, h) in enumerate(ARCS):
        for name, limits in sections(h, recess if k == 1 else 0.0).items():
            arc(
                f"{name}_{k}",
                limits,
                a,
                end,
                6 if k == 1 else 18,
                brass if name == "plinth" else white,
            )
    for i, t in enumerate((ARCS[1][0], ARCS[1][1])):
        b.box(
            f"cheek_{i}",
            (4.28 * sin(t), -4.28 * cos(t), 0.542),
            (0.027, 0.356, 0.40),
            white,
            cls=kind,
            yaw_deg=degrees(t),
        )
    # Leave the centre hollow. The upper lip projects beyond the lower rim.
    for k in range(3):
        r, z = HALO[1]
        dz = (HALO[2][1] - z) / 3
        arc(
            f"rim_{k}",
            (HALO[0][0], r + k * (HALO[2][0] - r) / 3, z + k * dz, z + (k + 1) * dz),
            0,
            2 * pi,
            72,
            white,
        )
    for i in range(PANEL_COUNT):
        d = 2 * HALF_ANGLE / PANEL_COUNT
        t = -HALF_ANGLE + (i + 0.5) * d
        r = (R0 + R1) / 2
        b.box(
            f"led_{i}",
            (r * sin(t), -r * cos(t), (Z0 + Z1) / 2),
            (r * tan(d / 2), 0.009, SLANT / 2),
            ("led_screen", None),
            cls="led_screen",
            yaw_deg=degrees(t),
            euler_deg=(TILT, 0, degrees(t)),
            screen=dict(
                content="enquiry",
                label="blue",
                width_m=r * 2 * HALF_ANGLE,
                height_m=SLANT,
                u0=i / PANEL_COUNT,
                u1=(i + 1) / PANEL_COUNT,
            ),
        )
    b.box(
        "emblem",
        (-0.392, -CORE[1] / 2 - 0.028, 2.83),
        (0.26, 0.027, 0.26),
        ("display", None),
        cls="sign",
        screen=dict(content="inquiry_mark", label="mark", width_m=0.52, height_m=0.52),
    )
    b.box(
        "access",
        (0, -4.646 + recess, 0.419),
        (0.155, 0.008, 0.155),
        ("display", None),
        cls="sign",
        screen=dict(content="access", label="access", width_m=0.31, height_m=0.31),
    )
