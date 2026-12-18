"""Removable pairs of landscape beds, in the departure floor coordinate frame.

H03 (= G02) and G03 show low white beds and layered evergreen crowns
between the inner lifts and bridge. G07 shows a bare approach. Placement,
size, rocks, species and colours are an inference. No surveyed dimensions.
"""

from math import cos, pi, sin
from random import Random

from gallery_court import recorded

# Colours shared by the USD proxies, the web sprays and the Cycles leaf meshes.
PINE = (".052 .138 .027 1", ".102 .226 .047 1", ".148 .277 .053 1")
BORDER = (".086 .215 .049 1", ".037 .142 .071 1", ".153 .256 .031 1")
FLOWER = (".54 .032 .027 1", ".48 .101 .17 1", ".68 .31 .021 1")


def fit(hall, seed):
    court = recorded({p["name"]: p for p in hall.objects})
    inner = [bay for bay in court.bays if bay.left * bay.right > 0]
    for label, sign in (("west", -1), ("east", 1)):
        bay = min((b for b in inner if b.left * sign > 0), key=lambda b: abs(b.lift))
        lo = min(abs(bay.left), abs(bay.right)) + 1.24
        # Keep the open stretch of railing visible between the beds and
        # the glass lifts. Never grow the bed to fill a relocated flight.
        hi = lo + 5.08
        if hi + 0.56 > min(abs(bay.stairs) - 1.655, abs(bay.lift) - bay.half_width):
            raise ValueError("Insufficient clear length between bridge and landing")
        bed(hall, label, sign, lo, hi, court.front - 0.89, seed)


def bed(hall, label, sign, lo, hi, y, seed):
    """The outer rim stays put when sampling a new planting pattern."""
    rng = Random(f"garden/{seed}/{label}")
    stem = f"garden_{label}_"
    centre = sign * (lo + hi) / 2
    radius = (hi - lo) / 2
    for tag, z, rx, ry, rz, material, colour in (
        ("foot", 0.047, radius - 0.07, 0.621, 0.047, "steel", ".18 .17 .15 1"),
        ("rim", 0.228, radius, 0.7, 0.151, "planter", ".83 .82 .767 1"),
        ("soil", 0.382, radius - 0.056, 0.644, 0.012, "planter", ".044 .024 .014 1"),
    ):
        hall.box(
            stem + tag, (centre, y, z), (rx, ry, rz), material, colour, cls="planter"
        )

    def tuft(tag, pos, size, colour):
        hall.ellipsoid(stem + tag, pos, size, "shrub", colour, cls="plant")

    def wood(tag, start, stop, thickness):
        hall.strut(
            stem + tag, start, stop, thickness, "oak", ".1 .054 .029 1", cls="plant"
        )

    # Upright leader toward the bridge and a lower spreading crown toward
    # the lift. Offsets, branching and clumps vary independently by side.
    for tree, (offset, size) in enumerate(((1.25, 0.58), (hi - lo - 1.24, 0.38))):
        start = (sign * (lo + offset), y + 0.059, 0.39)
        # Wide, low pads, with the leader off-centre. The taller study
        # obscured the flanking displays even from the central approach.
        lean = rng.choice((-1, 1))
        slope = (
            (0.8, 0.71, -0.91, -0.67, 0.94, -0.28)
            if sign < 0
            else (-0.6, 0.91, 0.49, -0.82, 0.59, 0.86)
        )
        height = size * (1 + sign * (0.071 if tree else -0.051))
        for tier in range(6):
            key = f"{tree}_{tier}"
            reach = (1.02 if tree else 0.88) * (1 - tier * 0.105)
            x, b, z = start
            top = (
                x + slope[tier] * lean * reach * rng.uniform(0.18, 0.31),
                b + rng.uniform(-0.062, 0.062),
                z + height * rng.uniform(0.257, 0.41),
            )
            wood("bole_" + key, start, top, 0.083 - 0.012 * tier)
            for i in range(3):
                # Each fork favours one direction. Leave sky between layers.
                theta = i * 0.89 - 0.91 + tier * pi + rng.uniform(-0.55, 0.55)
                dx = reach * cos(theta) * rng.uniform(0.61, 0.94)
                dy = reach * sin(theta) * 0.357
                tx = min(hi - 0.52, max(lo + 0.52, abs(top[0] + dx)))
                tip = (sign * tx, top[1] + dy, top[2] + rng.uniform(-0.07, 0.184))
                wood(f"arm_{key}_{i}", top, tip, 0.012 + 0.025 * reach)
                tuft(
                    f"pine_{key}_{i}",
                    tip,
                    (
                        0.25 + 0.255 * reach,
                        0.225 + 0.147 * reach,
                        rng.uniform(0.096, 0.204),
                    ),
                    rng.choice(PINE),
                )
            start = top
    for i in range(6):
        x = sign * (lo + 0.82 + (hi - lo - 1.64) * i / 5)
        hall.ellipsoid(
            stem + f"rock_{i}",
            (x, y + rng.uniform(-0.24, 0.24), 0.465),
            (0.457, 0.32, rng.uniform(0.25, 0.58)),
            "boulder",
            cls="rock",
            pitch_deg=rng.uniform(-30, 30),
        )
    for i in range(54):
        x = sign * (lo + 0.33 + (hi - lo - 0.66) * (i // 3) / 17)
        b = y + (i % 3 - 1) * 0.382 + rng.uniform(-0.076, 0.076)
        h = rng.uniform(0.139, 0.292)
        tuft(f"fern_{i}", (x, b, 0.39 + h * 0.65), (0.314, 0.25, h), rng.choice(BORDER))
        if i % 3 == 0 and i // 3 % 5 in (1, 2, 3):
            tuft(
                f"bloom_{i}",
                (x, b - 0.063, 0.39 + 1.47 * h),
                (0.203, 0.14, 0.086),
                FLOWER[(i // 15 + (sign == 1)) % 3],
            )
