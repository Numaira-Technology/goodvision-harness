"""Procedural woven check-in carpet. The ornament is an approximation.

F02/F05 show a cool grey field with curved lines. C09 shows pale bands,
ochre accents and finer fibres. No photograph is used as a texture.
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

REPEAT_M = 4.8


def weave(size: int) -> np.ndarray:
    """A periodic ripple field in sRGB, with sparse warm fan-shaped inlays."""
    v, u = np.mgrid[:size, :size].astype(np.float32) * (2 * np.pi / size)
    x = 3 * u + 0.55 * np.sin(3 * v + u) + 0.38 * np.cos(v - 2 * u)
    y = 3 * v + 0.48 * np.cos(2 * u - v) + 0.34 * np.sin(2 * v + u)
    field = (
        np.sin(x) + 0.72 * np.cos(y) + 0.36 * np.cos(x + y) + 0.21 * np.sin(5 * v - u)
    )
    # Phase modulation bends the parallel lines around each crest.
    theta = 35 * field + 3 * np.sin(x - y)
    line = (0.5 + 0.5 * np.cos(theta)) ** 4
    cloud = 0.57 * np.cos(2 * u + v) + 0.43 * np.sin(u - 3 * v)
    base = np.array([148, 156, 171], dtype=np.float32)
    rgb = base + (12 * cloud + 6 * field)[..., None]
    weight = line * (0.32 + 0.13 * np.cos(x + 2 * y))
    rgb += weight[..., None] * (np.array([218, 212, 203], dtype=np.float32) - rgb)
    # Offset the motifs so the tile does not read as rows of identical dots.
    for a, b, angle in (
        (0.6, 1.2, 0.7),
        (4.8, 4.2, -1.3),
        (1.6, 5.6, 2.4),
        (3.4, 0.4, 1.6),
    ):
        dx = (u - a + np.pi) % (2 * np.pi) - np.pi
        dy = (v - b + np.pi) % (2 * np.pi) - np.pi
        r = np.hypot(dx, dy)
        phi = np.arctan2(dy, dx) - angle
        fan = np.clip((0.22 + 0.03 * np.cos(11 * phi) - r) * 120, 0, 1)
        fan *= np.clip((np.cos(phi) - 0.3) * 18, 0, 1)
        fan *= 0.56 + 0.11 * np.cos(22 * phi)
        rgb += fan[..., None] * (np.array([217, 177, 117], dtype=np.float32) - rgb)
    rng = np.random.default_rng(330)
    nap = rng.normal(0, 6, (size, size)) + rng.normal(0, 1.4, (size, 1))
    return np.clip(rgb + nap[..., None], 0, 255).astype(np.uint8)


def image(directory: Path) -> Path:
    """Cache the generated textile beside the granite atlas, even in parallel builds."""
    path = directory / "island-carpet-v1.png"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            Image.fromarray(weave(1024)).save(tmp, format="PNG")
        Path(tmp.name).replace(path)
    return path
