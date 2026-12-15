"""Download the floor's granite texture, pinned and checked, and tile it.

The source is ambientCG's Granite002A (CC0, https://ambientcg.com/a/Granite002A),
a light grey speckled granite like the floors photographed in Shenzhen, Chengdu
Tianfu and Guangzhou Baiyun (terminal-survey-20261204.md). The archive is
checked against its SHA-256 and stays out of the repository.

From its colour, roughness and normal maps this builds a 4 x 4 atlas of 1.2 m
polished tiles: each tile is a different crop, rotation and slight shade of the
stone, and the joints between tiles are darker, rougher and flat. Grains are
shrunk to a few millimetres, as in real granite, and the contrast lowered, as
polished light granite reads from a robot's height. The same archive always
gives the same atlas.

    python tools/mujoco/airport_mvp/fetch_textures.py \
        --out outputs/mujoco/assets/textures
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from materials import FLOOR_ATLAS_TILES
from PIL import Image

SOURCE = "Granite002A"
URL = f"https://ambientcg.com/get?file={SOURCE}_1K-PNG.zip"
SHA256 = "fa92393df0f250c6e54501b77ecd5a54f8ce2ac2b517130c3808e77829783a11"
FLOOR = "floor-granite002a"
TILE_PX = 1024  # 1.2 mm a pixel: the robot camera sees the floor from 0.5 m
GRAIN_REPEAT = 6  # source repeats per tile: grains of a few millimetres
# Polished granite is laid with joints of a millimetre or two, grouted
# near the stone's colour: photo 36's are faint lines. One pixel, 1.2 mm.
JOINT_PX = 1
JOINT_SHADE = 0.8
# Tiles differ a little in shade; Granite002A's grain runs one way, so a
# quarter-turned tile catches the light differently and from above the
# floor read as a checkerboard: tiles turn by half turns only.
TILE_SHADE = 0.03
# Polished: the stone's roughness is scaled to average 0.05, so reflections
# stay sharp near and soften with distance, as in Xiang'an's photos 172 and
# 284 (xiangan-t1-survey-20261205.md). Granite002A's own averages 0.023,
# which renders a perfect mirror.
ROUGHNESS_MEAN = 0.05
# Grain contrast: photo 172's floor varies about +-25% around its local
# mean, twice what 0.45 gave (+-11%).
CONTRAST = 0.9
# The floors of photos 51, 172 and 284 are near grey: their mean chroma
# (max - min of 8-bit RGB) is 5-10; Granite002A's pink and brown grains
# gave 10-17 in renders. Its chroma is halved about each pixel's grey.
CHROMA = 0.5
# Polished stone is optically flat: its grain shows in colour, not relief.
# Granite002A's normal map is of honed stone and made a robot's near floor
# read as gravel; its tilt is kept at a tenth.
NORMAL_STRENGTH = 0.1
LIGHTEN = 18
# Everything the atlas depends on besides the archive: an atlas built with
# other values is rebuilt.
BUILD = {
    "tiles": FLOOR_ATLAS_TILES,
    "tile_px": TILE_PX,
    "grain_repeat": GRAIN_REPEAT,
    "joint_px": JOINT_PX,
    "joint_shade": JOINT_SHADE,
    "tile_shade": TILE_SHADE,
    "turns": "half",
    "roughness_mean": ROUGHNESS_MEAN,
    "contrast": CONTRAST,
    "chroma": CHROMA,
    "normal_strength": NORMAL_STRENGTH,
    "lighten": LIGHTEN,
}


def floor_dir(out: Path) -> Path:
    return out / FLOOR


def is_complete(out: Path) -> bool:
    """Built, and with this module's BUILD parameters."""
    source = floor_dir(out) / "SOURCE.json"
    return (
        source.exists()
        and json.loads(source.read_text(encoding="utf-8")).get("build") == BUILD
    )


def _download(out: Path) -> bytes:
    """The archive, from out/download when it is there and checks out, else
    from ambientCG, kept there for the next build."""
    cached = out / "download" / f"{SOURCE}.zip"
    if cached.exists() and hashlib.sha256(cached.read_bytes()).hexdigest() == SHA256:
        return cached.read_bytes()
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read()
    actual = hashlib.sha256(body).hexdigest()
    if actual != SHA256:
        raise SystemExit(
            f"{URL} has SHA-256 {actual}, expected {SHA256}. ambientCG changed "
            "the archive; check it, then update SHA256 in fetch_textures.py."
        )
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(body)
    return body


def _maps(archive: bytes) -> dict[str, np.ndarray]:
    names = {"rgb": "Color", "roughness": "Roughness", "normal": "NormalGL"}
    modes = {"rgb": "RGB", "roughness": "L", "normal": "RGB"}
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        return {
            role: np.asarray(
                Image.open(io.BytesIO(z.read(f"{SOURCE}_1K-PNG_{suffix}.png"))).convert(
                    modes[role]
                ),
                dtype=np.float32,
            )
            for role, suffix in names.items()
        }


def _desaturate(rgb: np.ndarray, chroma: float) -> np.ndarray:
    grey = rgb.mean(axis=-1, keepdims=True)
    return grey + (rgb - grey) * chroma


def _flatten(normal: np.ndarray, strength: float) -> np.ndarray:
    """A tangent-space normal map with its tilt scaled by strength."""
    n = normal / 127.5 - 1.0
    n[..., :2] *= strength
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n + 1.0) * 127.5


def build_atlas(maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """4 x 4 tiles with joints; returns uint8 rgb, roughness and normal maps."""
    colour = maps["rgb"]
    mean = colour.reshape(-1, 3).mean(0)
    roughness = maps["roughness"].astype(np.float32)
    sources = {
        "rgb": _desaturate(mean + (colour - mean) * CONTRAST + LIGHTEN, CHROMA),
        "roughness": roughness * (ROUGHNESS_MEAN * 255 / max(roughness.mean(), 1.0)),
        "normal": _flatten(maps["normal"], NORMAL_STRENGTH),
    }
    grain = TILE_PX // GRAIN_REPEAT + 1
    for role, image in sources.items():
        small = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).resize(
            (grain, grain), Image.BILINEAR
        )
        reps = (GRAIN_REPEAT + 1, GRAIN_REPEAT + 1) + ((1,) * (image.ndim - 2))
        sources[role] = np.tile(np.asarray(small, dtype=np.float32), reps)

    n, t = FLOOR_ATLAS_TILES, TILE_PX
    atlas = {
        role: np.zeros((n * t, n * t, *image.shape[2:]), np.float32)
        for role, image in sources.items()
    }
    rng = random.Random(0)
    span = sources["rgb"].shape[0] - t
    for i in range(n):
        for j in range(n):
            y, x = rng.randrange(span), rng.randrange(span)
            k = 2 * rng.randrange(2)  # half turns only: the grain keeps its way
            shade = rng.uniform(1 - TILE_SHADE, 1 + TILE_SHADE)
            for role, image in sources.items():
                tile = np.rot90(image[y : y + t, x : x + t], k)
                if role == "rgb":
                    tile = tile * shade
                atlas[role][i * t : (i + 1) * t, j * t : (j + 1) * t] = tile
    joint = np.zeros((n * t, n * t), bool)
    for k in range(1, n + 1):  # each tile's far edge; the atlas wraps
        start = k * t - (JOINT_PX + 1) // 2
        joint[start : start + JOINT_PX, :] = True
        joint[:, start : start + JOINT_PX] = True
    atlas["rgb"][joint] *= JOINT_SHADE
    atlas["roughness"][joint] = 200
    atlas["normal"][joint] = (128, 128, 255)
    return {role: np.clip(a, 0, 255).astype(np.uint8) for role, a in atlas.items()}


def fetch(out: Path) -> Path:
    """Build the floor atlas under out unless already done; return its folder."""
    target = floor_dir(out)
    if is_complete(out):
        return target
    target.mkdir(parents=True, exist_ok=True)
    for role, image in build_atlas(_maps(_download(out))).items():
        Image.fromarray(image).save(target / f"floor_{role}.png")
    source = {
        "texture": f"ambientCG {SOURCE}, 1K PNG",
        "url": URL,
        "sha256": SHA256,
        "license": "CC0 1.0 (https://docs.ambientcg.com/license/)",
        "atlas": f"{FLOOR_ATLAS_TILES} x {FLOOR_ATLAS_TILES} tiles, fetch_textures.py",
        "build": BUILD,
    }
    (target / "SOURCE.json").write_text(
        json.dumps(source, indent=2) + "\n", encoding="utf-8"
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/mujoco/assets/textures")
    )
    print(fetch(parser.parse_args().out))


if __name__ == "__main__":
    main()
