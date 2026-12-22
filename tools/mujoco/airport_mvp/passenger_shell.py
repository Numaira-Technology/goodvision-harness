"""Moulded carry-on panels in the handle's local frame, in metres."""

from itertools import pairwise
from math import copysign, cos, dist, hypot, pi

SIZE = (0.33, 0.222, 0.49)
RADIUS = 0.043


def panels():
    inner = tuple(d / 2 - RADIUS for d in SIZE)
    count = 11
    pitch = 2 * inner[0] / count

    def samples(axis, interior):
        edge = [inner[axis] + RADIUS * i / 8 for i in range(9)]
        return sorted({s * t for s in (-1, 1) for t in [*interior, *edge]})

    axes = (
        samples(0, [pitch * i / 16 for i in range(8 * count)]),
        samples(1, [0, 0.035]),
        samples(
            2, [0, 0.055, 0.11, 0.15, *(inner[2] - 0.002 * i for i in range(1, 17))]
        ),
    )

    def project(point):
        # The fillet rolls around all three axes. End the grooves before
        # it starts, keeping the zipper and the wheel mounting faces flat.
        center = [min(h, max(-h, c)) for h, c in zip(inner, point, strict=True)]
        scale = RADIUS / dist(point, center)
        x, y, z = [a + (b - a) * scale for a, b in zip(center, point, strict=True)]
        if abs(x) < inner[0] and abs(z) < inner[2]:
            offset = x - pitch * round(x / pitch)
            distance = hypot(offset, max(0, abs(z) - inner[2] + 0.022))
            groove = (1 + cos(pi * min(1, distance / (pitch * 0.31)))) / 2
            crown = (
                0.003 * (1 - (x / inner[0]) ** 2) ** 2 * (1 - (z / inner[2]) ** 2) ** 2
            )
            y += copysign(1, y) * (crown - 0.0045 * groove)
        return x, y, z

    # Weld neighbouring patches by their pre-fillet coordinates. Using
    # rounded output coordinates can merge points at the ends of the grooves.
    indices = {}
    faces = []
    for axis in range(3):
        u, v, w = axes[axis:] + axes[:axis]
        for side in (-1, 1):
            grid = []
            for a in u:
                row = []
                for b in v:
                    point = (a, b, w[0] if side < 0 else w[-1])
                    key = point[-axis:] + point[:-axis]
                    row.append(indices.setdefault(key, len(indices)))
                grid.append(row)
            for left, right in pairwise(grid):
                for (a, b), (c, d) in pairwise(zip(left, right, strict=True)):
                    faces.append((a, b, d, c)[::side])
    return [project(key) for key in indices], faces
