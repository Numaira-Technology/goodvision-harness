"""Surface materials of the terminal, in the metallic-roughness PBR model.

Every object in layout.json names one of these materials; record_world.py
writes them into the world as UsdPreviewSurface. Roughness and metallic values
are typical physically based values for each surface (polished stone about
0.1, brushed steel 0.3 and metallic, fabric close to 1). Reflectance is
MuJoCo's planar mirror reflection, kept as a goodvision:mujoco attribute.

The floor's polished granite is a CC0 texture (fetch_textures.py); without it
the floor is a plain light grey.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    rgba: str
    roughness: float
    metallic: float = 0.0
    reflectance: float = 0.0  # planar mirror reflection, both renderers
    # Self-luminous surfaces: emissiveColor = colour x emission, which Cycles
    # reads as radiance at 683 lm/W, so a white emission of 1 is 683 cd/m2.
    emission: float = 0.0


MATERIALS: dict[str, Material] = {
    "stone_floor": Material("1 1 1 1", 1.0, reflectance=0.25),
    "ceiling": Material("0.92 0.92 0.90 1", 0.8),
    "skylight": Material("1 1 0.97 1", 1.0, emission=1.0),
    # Facade glass lets daylight in: mostly transparent, faintly blue-green.
    "glass": Material("0.55 0.70 0.80 0.25", 0.05),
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
    # Wood-grain aluminium slats, the orange-red of Xiang'an's ceiling.
    "wood_slat": Material("0.78 0.36 0.22 1", 0.45),
    # A lit LED screen, its colour the picture's average, dimmed to about
    # 300 cd/m2 as indoor screens are (outdoor ones run at 5000 or more).
    "led_screen": Material("0.5 0.7 0.95 1", 0.2, emission=0.45),
    "blade": Material("0.75 0.75 0.78 1", 0.2, metallic=1.0),
}

# The floor without its texture: the mean of the granite's light greys.
FLOOR_UNTEXTURED_RGB = (0.79, 0.78, 0.76)
# One tile of the floor texture atlas (4 x 4 tiles) in metres.
FLOOR_TILE_M = 1.2
FLOOR_ATLAS_TILES = 4
