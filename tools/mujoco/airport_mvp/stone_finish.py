"""Synthetic, seamless scalar roughness for polished stone. Distances in metres.

This is a variation model, not a measured material. Each renderer reads the
same linear map. No screen colour, lighting or camera is baked into it.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
from materials import FLOOR_ATLAS_TILES, FLOOR_TILE_M
from PIL import Image

PERIOD = FLOOR_TILE_M * FLOOR_ATLAS_TILES
PX = 256 * FLOOR_ATLAS_TILES


def field(polish: float, seed: int, size: int = PX) -> np.ndarray:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("stone_seed")
    if type(polish) not in (float, int) or not 0.65 <= polish <= 1.4:
        raise ValueError("polish")
    rng = np.random.default_rng(seed)
    t = (np.arange(size, dtype=np.float32) + 0.5) / size

    def noise(nx, ny):
        # Periodic, smoothly interpolated variation across and within slabs.
        def axis(n):
            u = t * n
            i = u.astype(np.int32)
            d = u - i
            return i, (i + 1) % n, (d * d * (3 - 2 * d)).astype(np.float32)

        x, xx, wx = axis(nx)
        y, yy, wy = axis(ny)
        a = rng.uniform(-1, 1, (ny, nx)).astype(np.float32)
        across = a[:, x] * (1 - wx) + a[:, xx] * wx
        return across[y] * (1 - wy[:, None]) + across[yy] * wy[:, None]

    u = t * FLOOR_ATLAS_TILES
    tile = u.astype(np.int32)
    slab = rng.uniform(-1, 1, (FLOOR_ATLAS_TILES,) * 2).astype(np.float32)[
        tile[:, None], tile
    ]
    # Local variation: broad patches, directional polishing streaks, mineral flecks.
    rough = (
        0.044
        + 0.014 * slab
        + 0.026 * noise(5, 6)
        + 0.009 * noise(24, 19)
        + 0.005 * noise(97, 8)
        + 0.005 * noise(197, 177)
    )
    d = np.abs((u + 0.5) % 1 - 0.5) * FLOOR_TILE_M
    edge = np.minimum(d[:, None], d)
    rough = np.clip(rough / polish, 0.014, 0.17)
    # Anti-aliased transition at the joint. Keep its response independent of polish.
    gap = np.clip(1 - edge / (PERIOD / size), 0, 1)
    rough = rough * (1 - gap) + 0.37 * gap
    # Positive world Y maps to increasing V (image origin at top left).
    return np.rint(rough[::-1] * 255).astype(np.uint8)


def texture(folder: Path, profile: dict) -> Path:
    pixels = field(profile["polish"], profile["stone_seed"])
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()[:20]
    path = folder / f"stone-{digest}.png"
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            with Image.open(path) as cached:
                if cached.mode == "L" and np.array_equal(np.asarray(cached), pixels):
                    return path
        except OSError:
            pass
    # Simultaneous USD and Blender jobs must never see a partial PNG.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        output = Path(tmp) / path.name
        Image.fromarray(pixels).save(output)
        output.replace(path)
    return path
