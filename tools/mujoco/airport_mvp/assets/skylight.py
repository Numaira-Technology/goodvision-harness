"""Oar skylights, as Xiang'an's strip skylights (photos 36, 51, 58, 286, 331).

Each is an opening in the roof shaped as an oar: a thin shaft out from the
dragon boat, then a blade as wide all along with round ends. The opening is
a white well up to the glazing, with a grille of slats across it and a warm
LED line beside it; the daylight comes in through it.

Frame: the hall's. An Oar is given by its x and the ys of its root, where
the blade starts, and its tip; the ceiling round it is the layout's, which
leaves each oar's bounding box (Oar.opening) for oar_skylights to fill.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from hall import Hall, frange

from assets.kit import Builder

WHITE = "0.93 0.93 0.92 1"


@dataclass(frozen=True)
class OarSkylight:
    """An oar skylight's dimensions. Defaults are Xiang'an T1's."""

    blade_width: float = 3.3  # measured
    # From below the shaft is a thin slot (photo 286), on the roof a dark
    # line about 1 m wide: the glazing is narrower than its flashing.
    shaft_width: float = 0.2  # assumed from photo 286
    step: float = 0.5  # the outline's resolution
    grille_pitch: float = 0.5  # slats across the opening
    grille_depth: float = 0.4
    grille_pairs: int = 0  # extra lengthwise fins on either side of the spine
    flange: float = 0.35  # a flange under the steps where the outline curves
    well: float = 1.2  # the well's height, ceiling to glazing
    led_width: float = 0.08  # the warm LED line beside it


@dataclass(frozen=True)
class Oar:
    """One oar skylight: a shaft from root to blade, then a blade to tip,
    along y at x (hall metres; the blade's length is 0 for a bare shaft)."""

    x: float
    root: float
    blade: float
    tip: float
    spec: OarSkylight = field(default_factory=OarSkylight)

    @property
    def way(self) -> int:
        return 1 if self.tip > self.root else -1

    def half(self, y: float) -> float:
        """Half the opening's width at y: the shaft's along the shaft, then
        the blade's, as wide all along with round ends."""
        u, length = (y - self.blade) * self.way, abs(self.tip - self.blade)
        shaft = self.spec.shaft_width / 2
        if u <= 0:
            return shaft if (y - self.root) * self.way >= 0 else 0.0
        if u >= length:
            return 0.0
        r = min(self.spec.blade_width, length) / 2
        d = min(u, length - u)  # from the nearer end
        half = r if d >= r else math.sqrt(max(0.0, r * r - (r - d) ** 2))
        return max(half, shaft) if u < r else half  # the shaft joins the end

    def stations(self) -> list[float]:
        """Ys along the oar where its outline turns, root to tip."""
        ys = [self.root, self.blade]
        length = abs(self.tip - self.blade)
        steps = frange(self.spec.step, length, self.spec.step)
        ys += [self.blade + self.way * u for u in steps]
        ys.append(self.tip)
        return sorted(set(ys), key=lambda y: (y - self.root) * self.way)

    def widest(self) -> float:
        return max(self.half(y) for y in self.stations()[:-1])

    def opening(self) -> tuple[float, float, float, float]:
        """(x0, x1, y0, y1): the box round the oar the ceiling leaves open."""
        w = self.widest()
        return (self.x - w, self.x + w, *sorted((self.root, self.tip)))

    def contains(self, x: float, y: float) -> bool:
        lo, hi = sorted((self.root, self.tip))
        return lo < y < hi and abs(x - self.x) < self.half(y)


def oar_skylights(hall: Hall, oars: list[Oar], ceiling_z: float) -> None:
    """The oars' wells, grilles and LED lines, each filling its opening in
    a ceiling at ceiling_z; parts are named ceiling_oar_<n>, counted across
    all the oars."""
    kit = Builder(hall, "ceiling_oar")
    count = itertools.count()
    white = ("plaster", WHITE)
    plain = ("ceiling", None)

    def part(centre, half, look=plain, yaw=0.0, cls="ceiling"):
        kit.box(str(next(count)), centre, half, look, cls=cls, yaw_deg=yaw)

    H = ceiling_z
    for oar in oars:
        spec = oar.spec
        zc, hz = H + spec.well / 2, spec.well / 2
        x, ys, w = oar.x, oar.stations(), oar.widest()
        halves = [oar.half(y) for y in ys]
        halves[-1] = oar.half(ys[-1] - 1e-6 * oar.way)  # a bare shaft's end
        steps = list(itertools.pairwise(zip(ys, halves, strict=True)))
        # The ceiling round the outline, step by step, never into it.
        for (ya, ha), (yb, hb) in steps:
            inner = max(ha, hb)
            if w - inner > 0.005:
                for side in (-1, 1):
                    part(
                        (x + side * (w + inner) / 2, (ya + yb) / 2, H + 0.1),
                        ((w - inner) / 2, abs(yb - ya) / 2, 0.1),
                    )
        # The well's walls on the true outline, with a flange under the
        # steps where the outline curves.
        for side in (-1, 1):
            for (ya, ha), (yb, hb) in steps:
                (xa, xb), dy = (x + side * ha, x + side * hb), yb - ya
                length = math.hypot(xb - xa, dy)
                if length < 1e-6:
                    continue
                yaw = math.degrees(math.atan2(dy, xb - xa))
                mid = ((xa + xb) / 2, (ya + yb) / 2)
                part((*mid, zc), (length / 2, 0.05, hz), yaw=yaw)
                if abs(hb - ha) > 1e-3:
                    nx, ny = dy / length, -(xb - xa) / length  # a normal
                    if nx * side < 0:
                        nx, ny = -nx, -ny
                    f = spec.flange / 2
                    part(
                        (mid[0] + nx * f, mid[1] + ny * f, H - 0.01),
                        (length / 2, f, 0.01),
                        yaw=yaw,
                    )
        for y, h in ((ys[0], halves[0]), (ys[-1], halves[-1])):
            if h > 0.01:  # an end that is not a point
                part((x, y, zc), (h + 0.05, 0.05, hz))
        # A warm LED line beside the shaft and the blade's straight part.
        r = spec.blade_width / 2
        for y0, y1, h in (
            (oar.root, oar.blade, spec.shaft_width / 2),
            (oar.blade + oar.way * r, oar.tip - oar.way * r, r),
        ):
            if (y1 - y0) * oar.way > 1:
                part(
                    (x + h + 0.12, (y0 + y1) / 2, H - 0.01),
                    (spec.led_width / 2, abs(y1 - y0) / 2, 0.01),
                    ("linear_led", None),
                    cls="luminaire",
                )
        # Photo 51: a two-way grille within the rounded blade. Trim the
        # longitudinal fins to the circular returns. Never span a bare shaft.
        blade = abs(oar.tip - oar.blade)
        if blade > 2 * r:
            centre_y = (oar.tip + oar.blade) / 2
            for i in range(1, spec.grille_pairs + 1):
                offset = r * i / (spec.grille_pairs + 1)
                half_y = blade / 2 - r + math.sqrt(r * r - offset * offset)
                for side in (-1, 1):
                    part(
                        (x + side * offset, centre_y, H + 0.095),
                        (0.021, half_y, spec.grille_depth / 2),
                        ("panel", "0.52 0.55 0.58 1"),
                        cls="ceiling_slat",
                    )
        # Crossbars and central spine.
        span = abs(oar.tip - oar.root)
        for u in frange(spec.grille_pitch / 2, span, spec.grille_pitch):
            y = oar.root + oar.way * u
            h = oar.half(y)
            if h > 0.05:
                part(
                    (x, y, H + 0.1),
                    (h, 0.02, spec.grille_depth / 2),
                    white,
                    cls="ceiling_slat",
                )
        part(
            (x, (oar.root + oar.tip) / 2, H + 0.1),
            (0.03, span / 2, spec.grille_depth / 2),
            white,
            cls="ceiling_slat",
        )
