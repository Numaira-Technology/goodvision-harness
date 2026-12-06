"""The robot camera's sensor: what a real head camera adds to an ideal render.

A renderer draws a perfect pinhole image. A Go1's head camera does not see
one: it exposes, white-balances, blurs while the body bobs, adds noise, and
its video is compressed. Those effects shift what a detector sees more
than the scene's realism does (Carlson et al. 2018, arXiv:1803.07721:
+4 to +7 AP from sensor effects alone), so every training clip passes
through a Sensor between rendering and encoding.

Only photometric effects and blur live here: they leave every pixel where
the renderer put it, so the labels (rays through the same pinhole) stay
exact. Lens distortion moves pixels and must be applied to the labels'
projection too; it waits for the calibration against the robot's own
videos (robot41), as do the ranges variation.py draws from, which are
assumptions until then.

Needs numpy and Pillow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter

GAMMA = 2.2
# sRGB to linear for every 8-bit level, and linear back to 8-bit on a fine grid:
# table lookups, a few ms a frame where powers took tens.
TO_LINEAR = ((np.arange(256) / 255.0) ** GAMMA).astype(np.float32)
ENCODE_STEPS = 4096
TO_SRGB = (
    (np.arange(ENCODE_STEPS) / (ENCODE_STEPS - 1)) ** (1 / GAMMA) * 255.0
).astype(np.float32)


@dataclass(frozen=True)
class Sensor:
    """One clip's camera. The defaults are an ideal camera: no effect."""

    exposure_ev: float = 0.0  # brightness offset, in stops
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0)  # gains, R G B
    vignette: float = 0.0  # light lost in the corners, as a fraction
    blur_px: float = 0.0  # defocus, a Gaussian's sigma in pixels
    # The share of the previous frame's light in this one: the shutter open
    # across the bob, a cheap stand-in for motion blur.
    motion_blur: float = 0.0
    noise: float = 0.0  # noise at mid grey, in 8-bit levels (shot and read)
    crf: int = 23  # H.264 constant rate factor; higher is blockier

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, doc: dict) -> Sensor:
        doc = dict(doc)
        doc["white_balance"] = tuple(doc["white_balance"])
        return cls(**doc)


IDEAL = Sensor()


class Camera:
    """Applies a Sensor to a clip's frames in order; it remembers the last
    frame for motion blur and draws noise from its own seeded stream."""

    def __init__(self, sensor: Sensor, seed: int = 0) -> None:
        self.sensor = sensor
        self.rng = np.random.default_rng(seed)
        self.previous: np.ndarray | None = None
        self._vignette: np.ndarray | None = None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """frame: H x W x 3 uint8 sRGB; returns the camera's frame."""
        s = self.sensor
        if s == IDEAL:
            return frame
        if s.blur_px > 0:
            # On the 8-bit frame (Pillow, in C): at these radii it differs
            # from a blur in linear light by a few levels at hard edges.
            blur = ImageFilter.GaussianBlur(s.blur_px)
            frame = np.asarray(Image.fromarray(frame).filter(blur))
        # Work in linear light, where exposure and white balance are physical.
        linear = TO_LINEAR[frame]
        if s.motion_blur > 0:
            if self.previous is not None:
                linear = (1 - s.motion_blur) * linear + s.motion_blur * self.previous
            self.previous = linear
        gain = 2.0**s.exposure_ev * np.asarray(s.white_balance, np.float32)
        linear = linear * gain
        if s.vignette > 0:
            linear = linear * self._falloff(linear.shape[:2])[..., None]
        steps = np.clip(linear, 0.0, 1.0) * (ENCODE_STEPS - 1)
        out = TO_SRGB[(steps + 0.5).astype(np.uint16)]
        if s.noise > 0:
            # Shot noise grows with the square root of the signal; at mid
            # grey (128) its sigma is s.noise levels.
            sigma = np.sqrt(np.maximum(out, 1.0) * (s.noise**2 / 128.0))
            out += self.rng.standard_normal(out.shape, np.float32) * sigma
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def _falloff(self, shape: tuple[int, int]) -> np.ndarray:
        if self._vignette is None or self._vignette.shape != shape:
            h, w = shape
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
            self._vignette = 1.0 - self.sensor.vignette * np.clip(r2 / 2, 0, 1)
        return self._vignette
