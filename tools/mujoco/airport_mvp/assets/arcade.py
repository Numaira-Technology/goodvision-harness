"""Mezzanine shopfront study from S03, S04 and S05. Local -Y faces the hall.

The photographs show the two-tier brick arches and a contrasting parapet.
Placement, bay count and dimensions are illustrative, not surveyed.
"""

import math

from hall import Hall

from assets.kit import Builder, Pose

STONE = ("plaster", ".84 .72 .61 1")
BRICK = ("plaster", ".42 .114 .073 1")
COPING = ("plaster", ".63 .54 .475 1")
BRONZE = ("steel", ".16 .087 .045 1")
GLOW = ("linear_led", ".92 .46 .20 1")


def arcade(
    hall: Hall,
    pose: Pose,
    bays: int,
    *,
    prefix: str = "mezz_arcade",
    tiers: int = 2,
    scale: float = 1.0,
    fittings: bool = True,
) -> None:
    """Repeat the masonry bay at a common scale, with optional lamps and beds."""
    if tiers not in (1, 2) or not math.isfinite(scale) or scale <= 0 or bays < 1:
        raise ValueError("Invalid arcade dimensions")
    kit = Builder(hall, prefix, pose)
    pitch, radius, segments = 3.75, 1.48, 18
    length = pitch * bays
    left = -length / 2

    def box(name, x, y, z, w, d, h, finish, cls="shopfront", angle=0.0):
        kit.box(
            name,
            (x * scale, y * scale, z * scale),
            (w * scale / 2, d * scale / 2, h * scale / 2),
            finish,
            cls=cls,
            euler_deg=(0, angle, 0) if angle else None,
        )

    storeys = ((0, 2.21, 4.04), (4.04, 5.82, 7.62))
    for level, (z0, spring, top) in enumerate(storeys[:tiers]):
        # Recess the upper arcade behind the projecting lower cornice.
        y = 0.3 * level
        mid = (z0 + top) / 2
        box(f"slab_{level}", 0, 1.83, top, length + 0.48, 4.2, 0.2, STONE, "beam")
        box(
            f"cornice_{level}",
            0,
            -0.31,
            top - 0.13,
            length + 0.55,
            0.18,
            0.12,
            COPING,
            "beam",
        )
        for i in range(bays + 1):
            tag = f"{level}_{i}"
            a = left + pitch * i
            box(f"pier_{tag}", a, y, mid, pitch - 2 * radius, 0.40, top - z0, BRICK)
            box(
                f"pilaster_{tag}",
                a,
                y - 0.24,
                mid,
                0.35,
                0.18,
                top - z0,
                STONE,
                "pillar",
            )
            box(
                f"base_{tag}",
                a,
                y - 0.24,
                z0 + 0.21,
                0.49,
                0.31,
                0.42,
                COPING,
                "pillar",
            )
            box(
                f"capital_{tag}", a, y - 0.13, spring, 0.86, 0.50, 0.15, STONE, "pillar"
            )
            if fittings and not level:
                box(f"sconce_{i}", a, y - 0.38, spring + 0.55, 0.14, 0.19, 0.4, BRONZE)
                box(
                    f"bulb_{i}",
                    a,
                    y - 0.49,
                    spring + 0.55,
                    0.10,
                    0.06,
                    0.24,
                    GLOW,
                    "luminaire",
                )
            if i == bays:
                continue
            x = a + pitch / 2
            # Segment the archivolt in angle. Infill ends behind the trim.
            cut = math.pi / segments
            for j in range(segments):
                t = cut * (j + 0.5)
                a0, a1 = (radius * math.cos(cut * k) for k in (j, j + 1))
                edge = spring + radius * math.sin(t)
                box(
                    f"brick_{tag}_{j}",
                    x + (a0 + a1) / 2,
                    y,
                    (edge + top) / 2,
                    a0 - a1,
                    0.34,
                    top - edge,
                    BRICK,
                )
                box(
                    f"arch_{tag}_{j}",
                    x + radius * math.cos(t),
                    y - 0.12,
                    edge,
                    2 * (radius + 0.095) * math.tan(cut / 2),
                    0.28,
                    0.19,
                    STONE,
                    angle=-90 - math.degrees(t),
                )
            if level:
                for z in (z0 + 0.22, z0 + 0.89, top + 0.15, top + 0.63):
                    box(
                        f"rail_{tag}_{int(z * 100)}",
                        x,
                        y - 0.19,
                        z,
                        pitch,
                        0.18,
                        0.11,
                        STONE,
                        "railing",
                    )
                for row, (lo, hi) in enumerate(
                    ((z0 + 0.22, z0 + 0.89), (top + 0.15, top + 0.63))
                ):
                    for j in range(9):
                        box(
                            f"post_{tag}_{row}_{j}",
                            x + (j - 4) * 0.34,
                            y - 0.19,
                            (lo + hi) / 2,
                            0.10,
                            0.11,
                            hi - lo,
                            COPING,
                            "railing",
                        )
            # Recessed interior, with a reveal and a narrow light under the soffit.
            box(
                f"back_{tag}",
                x,
                3.79,
                mid,
                pitch,
                0.14,
                top - z0,
                ("plaster", ".39 .31 .235 1"),
            )
            box(
                f"reveal_{tag}",
                x,
                2.94,
                mid,
                pitch - 0.18,
                0.06,
                top - z0 - 0.4,
                ("panel", ".145 .105 .08 1"),
            )
            box(
                f"transom_{tag}", x, 2.46, top - 0.57, pitch - 0.28, 0.12, 0.072, BRONZE
            )
            if fittings:
                box(
                    f"light_{tag}",
                    x,
                    1.66,
                    top - 0.13,
                    2.7,
                    0.034,
                    0.055,
                    GLOW,
                    "luminaire",
                )

    if not fittings:
        return

    # Planters behind the balustrade. Irregular silhouettes break up the long ledge.
    for i in range(bays):
        x = left + (i + 0.5) * pitch
        box(f"bed_{i}", x, -1.26, 0.43, pitch - 0.10, 0.73, 0.86, COPING, "planter")
        for j in range(7):
            phase = 7 * i + j
            kit.ellipsoid(
                f"shrub_{i}_{j}",
                (
                    (x + (j - 3) * 0.5) * scale,
                    (-1.23 + 0.08 * math.sin(phase)) * scale,
                    0.96 * scale,
                ),
                (
                    0.45 * scale,
                    0.36 * scale,
                    (0.39 + 0.18 * math.cos(phase * 1.7)) * scale,
                ),
                ("shrub", None if j % 3 else ".076 .18 .039 1"),
                cls="plant",
            )
