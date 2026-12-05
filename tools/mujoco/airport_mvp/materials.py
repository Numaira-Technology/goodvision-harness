"""Surface materials of the terminal, for both MuJoCo renderers.

Every object in layout.json names one of these materials. The classic renderer
uses the colour and reflectance; Filament shades the same material with the
metallic-roughness PBR model. Roughness and metallic values are typical
physically based values for each surface (polished stone about 0.1, brushed
steel 0.3 and metallic, fabric close to 1).

The floor's polished granite is a CC0 texture (fetch_textures.py); without it
the floor falls back to a light two-tone checker.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Material:
    rgba: str
    roughness: float
    metallic: float = 0.0
    reflectance: float = 0.0  # planar mirror reflection, both renderers
    emission: float = 0.0


MATERIALS: dict[str, Material] = {
    "stone_floor": Material("1 1 1 1", 1.0, reflectance=0.25),
    "ceiling": Material("0.92 0.92 0.90 1", 0.8),
    "skylight": Material("1 1 0.97 1", 1.0, emission=1.0),
    "glass": Material("0.55 0.70 0.80 1", 0.05),
    "wall": Material("0.80 0.80 0.78 1", 0.6),
    "door": Material("0.20 0.22 0.25 1", 0.3, metallic=0.6),
    "plaster": Material("0.85 0.85 0.83 1", 0.45),
    "laminate": Material("0.88 0.86 0.80 1", 0.35),
    "panel": Material("0.5 0.5 0.5 1", 0.4),
    "sign": Material("0.9 0.9 0.9 1", 0.3),
    "screen": Material("0.05 0.05 0.08 1", 0.05),
    "display": Material("0.20 0.35 0.75 1", 0.1, emission=0.6),  # lit sign
    "steel": Material("0.6 0.6 0.62 1", 0.3, metallic=1.0),
    "rubber": Material("0.12 0.12 0.13 1", 0.9),
    "fabric": Material("0.5 0.5 0.5 1", 0.7),
    "machine": Material("0.75 0.76 0.78 1", 0.4),
    "planter": Material("0.45 0.35 0.25 1", 0.6),
    "leaf": Material("0.20 0.50 0.25 1", 0.7),
    "cloth": Material("0.5 0.5 0.5 1", 0.85),
    "skin": Material("0.8 0.65 0.55 1", 0.6),
    "blade": Material("0.75 0.75 0.78 1", 0.2, metallic=1.0),
}

# One tile of the floor texture atlas (4 x 4 tiles) in metres.
FLOOR_TILE_M = 1.2
FLOOR_ATLAS_TILES = 4


def mjcf_assets(floor_textures: Path | None) -> str:
    """<texture> and <material> elements for every material."""
    lines = []
    for name, m in MATERIALS.items():
        attrs = (
            f'name="{name}" rgba="{m.rgba}" roughness="{m.roughness:g}" '
            f'metallic="{m.metallic:g}"'
        )
        if m.reflectance:
            attrs += f' reflectance="{m.reflectance:g}"'
        if m.emission:
            attrs += f' emission="{m.emission:g}"'
        if name != "stone_floor":
            lines.append(f"<material {attrs}/>")
            continue
        if floor_textures is None:
            lines.append(
                '<texture name="floor_rgb" type="2d" builtin="checker" '
                'rgb1="0.82 0.81 0.79" rgb2="0.76 0.75 0.73" width="512" height="512"/>'
            )
            checker = 1 / (2 * FLOOR_TILE_M)  # one checker square per tile
            lines.append(
                f'<material {attrs} texture="floor_rgb" texuniform="true" '
                f'texrepeat="{checker:.5f} {checker:.5f}"/>'
            )
            continue
        repeat = 1 / (FLOOR_TILE_M * FLOOR_ATLAS_TILES)
        layers = []
        for role, colorspace in (
            ("rgb", "sRGB"),
            ("roughness", "linear"),
            ("normal", "linear"),
        ):
            path = floor_textures / f"floor_{role}.png"
            lines.append(
                f'<texture name="floor_{role}" type="2d" colorspace="{colorspace}" '
                f'file="{path.resolve()}"/>'
            )
            layers.append(f'<layer texture="floor_{role}" role="{role}"/>')
        lines.append(
            f'<material {attrs} texuniform="true" '
            f'texrepeat="{repeat:.5f} {repeat:.5f}">' + "".join(layers) + "</material>"
        )
    return "\n    ".join(lines)
