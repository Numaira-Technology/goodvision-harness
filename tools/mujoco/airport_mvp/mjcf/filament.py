"""Filament as measured: its exposure, emission and image-light units and
its options. Each measured constant has a test in tests/test_mujoco_render.py.
"""

from __future__ import annotations

import math

import lighting

# Exposure. Filament's default camera (f/16, 1/125 s, ISO 100: EV100 15) is
# metered for sunlight: an incident-light meter (EV = log2(E S / C), C = 250)
# puts mid grey at 80,000 lx. A hall lit to its design illuminance needs
# log2(80,000 / E) more: +8.6 EV at GB 50034's 200 lx without daylight.
# By day the camera meters the floor's baked daylight too (exposure_ev); the
# camera model (sensor.py) varies it per clip from there.
FILAMENT_DEFAULT_LUX = 2 ** math.log2(16**2 * 125) * 250 / 100


def exposure_ev(indirect_lux: float = 0.0) -> float:
    lux = lighting.DEPARTURE_HALL_LUX + indirect_lux
    return math.log2(FILAMENT_DEFAULT_LUX / lux)


EXPOSURE_EV = exposure_ev()
# An image light of intensity 1 gives a surface 3.9 lx (read off a render
# against a directional light, 2026-12-06).
FILAMENT_IBL_LUX = 3.9
# Emission. Filament's emission of 1 is 21,500 cd/m2 at any exposure, read
# off a render (2026-12-06, MuJoCo 4.1): an emissive plane matched a
# Lambertian one of albedo 0.5 under 200 lx (31.8 cd/m2) at 0.00148.
# tests/test_mujoco_render.py holds it.
FILAMENT_EMISSION_NITS = 21_500.0
FILAMENT_OPTIONS = {
    "cg.exposure": EXPOSURE_EV,  # compile_mjcf meters each world's
    "ao.enabled": 1,
    "bloom.enabled": 1,
    "bloom.strength": 0.05,
    "vignette.enabled": 1,
    "vignette.midpoint": 0.8,
}
# Khronos PBR Neutral keeps a material's hue through the tone curve; ACES
# turned the hall's near-greys magenta (floor RGB 127/100/110 against
# 120/111/109) at an indoor exposure.
FILAMENT_TEXT_OPTIONS = {"cg.tone_mapping": "pbr_neutral", "ao.quality": "high"}
# The image light's environment: uniform white, so it lights every surface
# alike (its level is the baked floor light, looks.ambient_lux).
ENVIRONMENT_TEXTURE = (
    '<texture name="environment" type="cube" builtin="flat" '
    'rgb1="1 1 1" rgb2="1 1 1" width="16" height="16"/>'
)
