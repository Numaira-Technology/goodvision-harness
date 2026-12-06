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

Needs only numpy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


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
        # Work in linear light, where exposure and blur are physical.
        linear = (frame.astype(np.float32) / 255.0) ** 2.2
        if s.motion_blur > 0:
            if self.previous is not None:
                linear = (1 - s.motion_blur) * linear + s.motion_blur * self.previous
            self.previous = linear
        if s.blur_px > 0:
            linear = _gaussian_blur(linear, s.blur_px)
        gain = 2.0**s.exposure_ev * np.asarray(s.white_balance, np.float32)
        linear = linear * gain
        if s.vignette > 0:
            linear = linear * self._falloff(linear.shape[:2])[..., None]
        out = np.clip(linear, 0.0, 1.0) ** (1 / 2.2) * 255.0
        if s.noise > 0:
            # Shot noise grows with the square root of the signal; at mid
            # grey (128) its sigma is s.noise levels.
            sigma = s.noise * np.sqrt(np.maximum(out, 1.0) / 128.0)
            out = out + self.rng.normal(0.0, 1.0, out.shape) * sigma
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def _falloff(self, shape: tuple[int, int]) -> np.ndarray:
        if self._vignette is None or self._vignette.shape != shape:
            h, w = shape
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
            self._vignette = 1.0 - self.sensor.vignette * np.clip(r2 / 2, 0, 1)
        return self._vignette


def _gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """A separable Gaussian blur over the image's rows and columns."""
    radius = max(1, round(3 * sigma))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps /= taps.sum()
    out = image
    for axis in (0, 1):
        padded = np.pad(
            out, [(radius, radius) if a == axis else (0, 0) for a in range(3)], "edge"
        )
        n = out.shape[axis]
        out = sum(
            w * np.take(padded, np.arange(i, i + n), axis=axis)
            for i, w in enumerate(taps)
        )
    return out.astype(np.float32)
