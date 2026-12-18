"""Low-frequency colour bleed from the continuous LED fascia (F04/F05).

This is a shared appearance approximation, not an illuminance calculation.
Use just the chromatic part of the fascia radiance. The renderers already
handle neutral illumination. No colour, island position or logo is baked in.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def _column_means(path):
    with Image.open(path) as picture:
        x = np.asarray(picture.convert("RGB"), np.float32) / 255
    linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return linear.mean(axis=0)


def departure_bounds(parts):
    """Bounds shared by light maps and navigation, including split apron slabs."""
    floor = [
        p
        for p in parts
        if p.get("name") == "floor" or p.get("name", "").startswith("floor_apron_")
    ]
    if not floor:
        raise ValueError("The departure floor is missing")
    xy = np.array([s["pos"][:2] for s in floor], dtype=float)
    half = np.array([s["size"][:2] for s in floor], dtype=float)
    low = (xy - half).min(axis=0)
    return [*low.tolist(), *((xy + half).max(axis=0) - low).tolist()]


def ceiling_spill(parts, materials, images):
    """Rasterise in floor coordinates, from -Y to +Y, shared by both shaders."""
    panels = [p for p in parts if p["class"] == "led_screen" and "u" in p]
    if not panels:
        return None
    bounds = departure_bounds(parts)
    origin = np.asarray(bounds[:2])
    half = np.asarray(bounds[2:]) / 2
    width, height = (max(1, min(512, math.ceil(2 * v))) for v in half)
    step = 2 * half / (width, height)
    field = np.zeros((height, width, 3), dtype=np.float32)
    columns = {}
    # Broad diffusion from the downward-facing screens and second bounce
    # off the polished floor. Radius and gain are visual estimates.
    sigma = 3.25
    for panel in panels:
        look = materials[panel["material"]]
        image = look["maps"]["emissiveColor"]
        if image not in columns:
            columns[image] = _column_means(images[image])
        line = columns[image]
        w, x, y, z = panel["quat"]
        axis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)])
        length, _, rise = np.multiply(panel["size"], 2)
        count = max(1, math.ceil(length))
        start, end = panel["u"]
        for i in range(count):
            u = start + (end - start) * i / count
            v = start + (end - start) * (i + 1) / count
            a, b = sorted(round(t * len(line)) for t in (u, v))
            a = min(len(line) - 1, max(0, a))
            rgb = line[a : max(b, a + 1)].mean(axis=0)
            colour = (rgb - rgb.min()) * (look["screen_nits"] / 500)
            p = panel["pos"][:2] + axis * length * ((i + 0.5) / count - 0.5)
            cx, cy = (p - origin) / step - 0.5
            rx, ry = np.ceil(3.5 * sigma / step).astype(int)
            yy, xx = np.ogrid[
                max(0, int(cy) - ry) : min(height, int(cy) + ry + 1),
                max(0, int(cx) - rx) : min(width, int(cx) + rx + 1),
            ]
            d2 = ((xx - cx) * step[0]) ** 2 + ((yy - cy) * step[1]) ** 2
            weight = np.exp(-d2 / (2 * sigma**2)) * length * rise / count
            field[yy, xx] += weight[..., None] * colour
    if not field.any():
        return None
    rgba = np.full((height, width, 4), 255, np.uint8)
    rgba[:, :, :3] = np.rint(255 * np.clip(field / 2.0, 0, 1))
    return dict(
        width=width,
        height=height,
        rgba=rgba.ravel().tolist(),
        origin=origin.tolist(),
        span=(2 * half).tolist(),
    )
