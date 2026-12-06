"""What changes from one clip to the next besides the layout's structure:
the colours, the light, how many people, the camera and its sensor.

A detector should learn the event, not the hall it happened in, so a
training clip draws these within plausible ranges (structured domain
randomisation: Prakash et al. 2019, arXiv:1810.10093; fixed lighting cost
6.1 AP in Tremblay et al. 2018, arXiv:1804.06516). A demo clip uses DEMO:
Xiang'an as it looks, an ideal camera. The ranges are assumptions until
they are calibrated against the robot's own videos.

The layout recipe (layouts/) owns the structure: where islands stand and
how big they are. This module owns everything a seed may vary in any
layout. Needs only the standard library.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from sensor import IDEAL, Sensor

# Xiamen Xiang'an T1 (2026 photos): white islands, dark wayfinding panels,
# the orange-red of its wood-grain ceiling slats.
XIANGAN_PALETTE = {
    "island": "0.92 0.92 0.91 1",
    "sign": "0.13 0.15 0.16 1",
    "accent": "0.78 0.36 0.22 1",
}
# Other Chinese halls' island, sign and accent colours (terminal survey).
PALETTES = [
    XIANGAN_PALETTE,
    {"island": "0.20 0.36 0.62 1", "sign": "0.95 0.75 0.10 1",
     "accent": "0.10 0.55 0.45 1"},
    {"island": "0.55 0.18 0.20 1", "sign": "0.95 0.95 0.95 1",
     "accent": "0.85 0.45 0.10 1"},
    {"island": "0.25 0.25 0.28 1", "sign": "0.20 0.70 0.95 1",
     "accent": "0.90 0.80 0.20 1"},
    {"island": "0.10 0.45 0.35 1", "sign": "0.95 0.60 0.15 1",
     "accent": "0.30 0.35 0.70 1"},
]  # fmt: skip

CAMERA_HEIGHT_M = 0.66  # the Go1's head camera, standing
CAMERA_PITCH_DEG = 15.0


@dataclass(frozen=True)
class Variation:
    palette: dict = field(default_factory=lambda: dict(XIANGAN_PALETTE))
    # The luminaires' colour temperature; None lets the lighting draw it.
    led_cct_k: float | None = None
    luminaire_scale: float = 1.0  # luminaires' flux, against the standard's
    daylight_scale: float = 1.0  # sun and sky, against a bright overcast day
    crowd_scale: float = 1.0  # walkers and queuers, against a usual day
    camera_height_m: float = CAMERA_HEIGHT_M
    camera_pitch_deg: float = CAMERA_PITCH_DEG
    sensor: Sensor = IDEAL

    def to_json(self) -> dict:
        doc = asdict(self)
        doc["sensor"] = self.sensor.to_json()
        return doc


DEMO = Variation()


def sample(seed: int) -> Variation:
    """A training clip's variation, drawn from its own stream of the seed."""
    rng = random.Random(f"{seed}-variation")
    return Variation(
        palette=dict(rng.choice(PALETTES)),
        led_cct_k=round(rng.uniform(3000, 5000), -1),
        luminaire_scale=round(rng.uniform(0.6, 1.4), 2),
        daylight_scale=round(rng.choice([0.05, rng.uniform(0.3, 1.5)]), 2),
        crowd_scale=round(rng.uniform(0.5, 2.0), 2),
        camera_height_m=round(rng.uniform(0.60, 0.72), 3),
        camera_pitch_deg=round(rng.uniform(8.0, 20.0), 1),
        sensor=Sensor(
            exposure_ev=round(rng.uniform(-0.7, 0.7), 2),
            white_balance=tuple(round(rng.uniform(0.9, 1.1), 3) for _ in range(3)),
            vignette=round(rng.uniform(0.0, 0.35), 2),
            blur_px=round(rng.choice([0.0, rng.uniform(0.3, 1.2)]), 2),
            motion_blur=round(rng.uniform(0.0, 0.4), 2),
            noise=round(rng.uniform(0.5, 4.0), 2),
            crf=rng.randint(20, 30),
        ),
    )
