"""Daylight and the ceiling luminaires, as physical quantities.

Shared by every layout: the grid of downlights sized by the lumen method,
hung under the scene's ceiling, plus the fittings a scene adds itself
(Hall.downlight), and the daylight outside (Daylight). Needs only the
standard library.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hall import DOWN, Hall, Scene, frange
from materials import GLAZING_TRANSMITTANCE

if TYPE_CHECKING:
    from variation import Variation

# Lighting by GB 50034-2013, table 5.3.10: a departure hall needs 200 lx on
# the floor with uniformity U0 >= 0.40 (check-in 300 lx at 0.75 m, security
# 300 lx). Luminaires are sized by the lumen method, E = N * flux * UF * MF / A,
# for a maintained 200 lx: maintenance factor 0.8 and a utilisation factor of
# 0.75 for direct downlights in a hall this large. N * flux counts every
# luminaire, the scene's own fittings (an island's ring downlights) too: the
# grid gives only what they leave. Section 4.4.4 caps LED
# colour temperature at 4000 K where people stay; 3300-5300 K is the neutral
# range of table 4.4.1.
DEPARTURE_HALL_LUX = 200.0
MAINTENANCE_FACTOR = 0.8
UTILISATION_FACTOR = 0.75
LUMINAIRE_SPACING_M = 6.0
LUMINAIRE_BEAM_HALF_ANGLE_DEG = 30.0
LUMINAIRE_DROP_M = 0.3  # below the ceiling
LED_CCT_K = (3500, 4000)
# Daylight through the facades: a bright overcast to hazy sunny day.
SUN_LUX = 20000.0
SUN_DIRECTION = (0.3, 0.4, -1.0)
SKY_LUX = 15000.0
GROUND_ALBEDO = 0.2  # paving outside the glazing (assumed, typical)
# Parts whose glass shows the daylit outdoors, and which way one looks
# through them from the floor: skylights up at the sky, facades level, at
# the sky's horizon above and the ground below.
GLAZING_VIEWS = {"skylight": "up", "glass_facade": "level"}


@dataclass(frozen=True)
class Daylight:
    """The outdoors as the world records it (/World/Lights): the sun's
    illuminance on a surface facing it and the direction toward it, and the
    sky's on the horizontal. The sky is CIE overcast: its luminance at
    elevation e is Lz (1 + 2 sin e) / 3, Lz = 9 E / (7 pi), so its zenith
    is three times its horizon. Everything indoors comes through glazing of
    GLAZING_TRANSMITTANCE."""

    sun_lux: float
    to_sun: tuple[float, float, float]
    sky_lux: float

    @property
    def sun_indoors_lux(self) -> float:
        return self.sun_lux * GLAZING_TRANSMITTANCE

    def sky_nits(self, sin_elevation):
        """The sky's luminance; works on arrays too."""
        zenith = 9 * self.sky_lux / (7 * math.pi)
        return zenith * (1 + 2 * sin_elevation) / 3

    def ground_nits(self) -> float:
        """The paving outside, lit by the sun and the sky (Lambertian)."""
        sun = self.sun_lux * max(self.to_sun[2], 0.0)
        return GROUND_ALBEDO * (sun + self.sky_lux) / math.pi

    def glazing_nits(self, semantic_class: str | None) -> float | None:
        """How bright a part's glass looks from inside, the outdoors through
        it; None for a part that is not glazing (GLAZING_VIEWS)."""
        view = GLAZING_VIEWS.get(semantic_class or "")
        if view is None:
            return None
        if view == "up":
            seen = self.sky_nits(1.0)
        else:
            seen = (self.sky_nits(0.0) + self.ground_nits()) / 2
        return GLAZING_TRANSMITTANCE * seen


def luminaire_flux_lm(target_lux: float, spacing_m: float) -> float:
    """Lumens per luminaire on a square grid for a maintained illuminance."""
    return target_lux * spacing_m**2 / (UTILISATION_FACTOR * MAINTENANCE_FACTOR)


def grid_flux_lm(count: int, fittings_lm: float) -> float:
    """Lumens per grid luminaire when the scene's fittings already give
    fittings_lm: the lumen method's total for the grid's area, less theirs,
    shared by the count luminaires (none left: 0)."""
    if count == 0:
        return 0.0
    each = luminaire_flux_lm(DEPARTURE_HALL_LUX, LUMINAIRE_SPACING_M)
    return max(0.0, each - fittings_lm / count)


def beam_half_angle_deg(mount_z: float, reach_m: float = LUMINAIRE_SPACING_M) -> float:
    """The luminaire's beam for its mounting height: LUMINAIRE_BEAM_HALF_ANGLE_DEG
    high up, widened low down until the pool reaches the next luminaire, so
    the grid stays even (spacing-to-height ratio above 1 needs a wide beam)."""
    reach = math.degrees(math.atan2(reach_m, mount_z))
    return round(max(LUMINAIRE_BEAM_HALF_ANGLE_DEG, reach), 2)


def cct_rgb(kelvin: float) -> tuple[float, float, float]:
    """Linear sRGB of a Planckian (black-body) light at kelvin, brightest
    channel 1: the Planckian locus in CIE 1931 xy (Kim et al. 2002 cubic
    approximation, 1667-25000 K), then XYZ to linear sRGB (IEC 61966-2-1)."""
    t = min(max(kelvin, 1667.0), 25000.0)
    if t <= 4000:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    big_x, big_z = x / y, (1 - x - y) / y
    rgb = (
        3.2406 * big_x - 1.5372 - 0.4986 * big_z,
        -0.9689 * big_x + 1.8758 + 0.0415 * big_z,
        0.0557 * big_x - 0.2040 + 1.0570 * big_z,
    )
    top = max(rgb)
    return tuple(max(c, 0.0) / top for c in rgb)


def spot_candela(flux_lm: float, beam_half_angle_deg: float) -> float:
    """Intensity of a luminaire spreading its flux evenly over its beam cone."""
    solid_angle = 2 * math.pi * (1 - math.cos(math.radians(beam_half_angle_deg)))
    return flux_lm / solid_angle


def floor_illuminance(lights: dict, x: float, y: float) -> float:
    """Direct illuminance in lux on the floor at (x, y) from the luminaires."""
    total = 0.0
    for lum in lights["luminaires"]:
        dx, dy, dz = x - lum["pos"][0], y - lum["pos"][1], -lum["pos"][2]
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        ax, ay, az = lum["aim"]
        off_axis = (dx * ax + dy * ay + dz * az) / distance
        if off_axis < math.cos(math.radians(lum["beam_half_angle_deg"])):
            continue
        intensity = spot_candela(lum["flux_lm"], lum["beam_half_angle_deg"])
        total += intensity * (-dz / distance) / distance**2  # cosine law, floor
    return total


def light_hall(
    hall: Hall, rng: random.Random, scene: Scene, variation: Variation | None = None
) -> dict:
    """Daylight and a grid of ceiling luminaires, as physical quantities.

    The grid skips where the scene's roof is open, and hangs each luminaire
    under the ceiling above it; the scene's own fittings (Hall.downlight)
    follow, with the grid's colour temperature. The grid's flux is what the
    lumen method asks of the hall less the fittings' (grid_flux_lm).
    """
    if variation is None:
        from variation import DEMO

        variation = DEMO
    cct = variation.led_cct_k or round(rng.uniform(*LED_CCT_K), -1)
    scale = variation.luminaire_scale
    half = LUMINAIRE_SPACING_M / 2
    grid = itertools.product(
        frange(-hall.length / 2 + half, hall.length / 2, LUMINAIRE_SPACING_M),
        frange(half, hall.depth, LUMINAIRE_SPACING_M),
    )
    mounts = [(x, y, scene.ceiling_z(hall, x, y)) for x, y in grid]
    mounts = [m for m in mounts if m[2] is not None]
    fittings_lm = sum(lumens for _, lumens, _, _ in hall.fittings)
    flux = round(grid_flux_lm(len(mounts), fittings_lm) * scale)
    coverage = getattr(scene, "downlight_reach", None)
    luminaires = [
        {
            "name": f"downlight_{n}",
            "pos": [round(x, 3), round(y, 3), round(z - LUMINAIRE_DROP_M, 3)],
            "flux_lm": flux,
            "beam_half_angle_deg": beam_half_angle_deg(
                z - LUMINAIRE_DROP_M,
                coverage(x, y) if coverage else LUMINAIRE_SPACING_M,
            ),
            "aim": list(DOWN),
            "cct_k": cct,
        }
        for n, (x, y, z) in enumerate(mounts)
    ]
    for (x, y, z), lumens, beam, aim in hall.fittings:
        luminaires.append(
            {
                "name": f"downlight_{len(luminaires)}",
                "pos": [round(x, 3), round(y, 3), round(z, 3)],
                "flux_lm": round(lumens * scale),
                "beam_half_angle_deg": beam,
                "aim": [round(a, 4) for a in aim],
                "cct_k": cct,
            }
        )
    return {
        "daylight": {
            "sun_lux": SUN_LUX * variation.daylight_scale,
            "sun_direction": list(SUN_DIRECTION),
            "sky_lux": SKY_LUX * variation.daylight_scale,
        },
        "luminaires": luminaires,
    }
