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
    reflectance: float = 0.0  # planar mirror reflection, MuJoCo renderers only
    # Self-luminous surfaces glow their colour times this: white at
    # glow_nits cd/m2, a darker colour less (a screen's picture likewise).
    glow_nits: float = 0.0
    # Surface relief, metres: rough natural surfaces (boulders) are not
    # smooth ovals. Kept as goodvision:relief_m on the material for
    # renderers that bump it; MuJoCo ignores it.
    relief_m: float = 0.0


# Fritted low-E glazing transmits 0.4-0.6 of visible light (assumed: half).
# Renderers that cast no shadow from glass dim the daylight by it instead.
GLAZING_TRANSMITTANCE = 0.5

# Colours are linear RGB, as UsdPreviewSurface's diffuseColor is.
MATERIALS: dict[str, Material] = {
    # MuJoCo's reflection is a perfect mirror of constant strength, without
    # Fresnel or blur: a tall column's image runs down the floor to the
    # camera's feet and reads as a see-through column (2026-12-06, robot
    # walk). 0.12 keeps the polish and softens that; Blender is unaffected.
    "stone_floor": Material("1 1 1 1", 1.0, reflectance=0.12),
    "ceiling": Material("0.92 0.92 0.90 1", 0.8),
    # Overcast sky (about 4000 cd/m2) through glazing and louvres (about
    # 0.5): 2000 cd/m2, so daylight, not downlights, lights the hall by day.
    "skylight": Material("1 1 0.97 1", 1.0, glow_nits=2000.0),
    # Facade glass lets daylight in: mostly transparent, faintly blue-green.
    # Glass is clear and smooth: what light it stops, it absorbs or reflects
    # specularly, so its opaque share is near black, not a pale diffuse
    # colour, which daylight would light into a white sheet. A facade box
    # has two faces: 0.65 each, about 0.42 through, as double glazing.
    "glass": Material("0.03 0.04 0.04 0.35", 0.05),
    # The same glass in the facade, seen from inside: the outdoors through
    # it. Looking out level, half the view is overcast sky near the horizon
    # (about 1500 cd/m2) and half paving lit by it (albedo 0.2 under 20,000
    # lx: about 1300 cd/m2), through GLAZING_TRANSMITTANCE: about 700 cd/m2,
    # far above the hall, so it reads white (photo 286). Filament draws no
    # outdoors behind it, only black. The glow multiplies the glass's own
    # dark colour (luminance 0.038): 18,400 x 0.038 = 700 cd/m2.
    "facade_glass": Material("0.03 0.04 0.04 0.35", 0.05, glow_nits=18_400.0),
    # Fritted low-E skylight glazing (GLAZING_TRANSMITTANCE). Seen from
    # below it is the sky through it, as bright as "skylight" (photos 58, 71).
    "skylight_glass": Material(
        f"0.92 0.92 0.92 {1 - GLAZING_TRANSMITTANCE}", 0.3, glow_nits=2000.0
    ),
    "wall": Material("0.80 0.80 0.78 1", 0.6),
    "door": Material("0.20 0.22 0.25 1", 0.3, metallic=0.6),
    "asphalt": Material("0.07 0.07 0.07 1", 0.9),  # road surface, albedo ~0.07
    # A diffused linear LED, warm white as in photo 31 (golden, not orange):
    # 3500 K's linear RGB, about 2000 cd/m2 (assumed, typical; the colour's
    # luminance is 0.62, so white would be 3200).
    "linear_led": Material("1 0.55 0.25 1", 0.5, glow_nits=3200.0),
    "plaster": Material("0.85 0.85 0.83 1", 0.45),
    "laminate": Material("0.88 0.86 0.80 1", 0.35),
    "panel": Material("0.5 0.5 0.5 1", 0.4),
    "sign": Material("0.9 0.9 0.9 1", 0.3),
    "screen": Material("0.05 0.05 0.08 1", 0.05),
    "display": Material("0.20 0.35 0.75 1", 0.1, glow_nits=410.0),  # lit sign
    "steel": Material("0.6 0.6 0.62 1", 0.3, metallic=1.0),
    # Aluminium shutter slats (photo 36's pod): matte, no mirror.
    "shutter": Material("0.62 0.63 0.65 1", 0.55, metallic=1.0),
    "rubber": Material("0.12 0.12 0.13 1", 0.9),
    "fabric": Material("0.5 0.5 0.5 1", 0.7),
    "machine": Material("0.75 0.76 0.78 1", 0.4),
    "planter": Material("0.45 0.35 0.25 1", 0.6),
    "leaf": Material("0.20 0.50 0.25 1", 0.7),
    "cloth": Material("0.5 0.5 0.5 1", 0.85),
    "skin": Material("0.8 0.65 0.55 1", 0.6),
    # Wood-grain aluminium louvres of Xiang'an's dragon boat: a pale wood.
    # In daylight (xiangan-t1-survey 51, 172) they read R:G:B 1 : 0.83-0.90 :
    # 0.63-0.77 in linear light; the orange of 45, 46 and 277 is their own
    # lighting at dusk. Brightness against the ceiling cannot be read (the
    # skylight lights them far more), so albedo 0.70 is assumed.
    "wood_slat": Material("0.70 0.58 0.44 1", 0.45),
    "oak": Material("0.62 0.47 0.32 1", 0.5),  # counter posts, light oak
    "granite_wall": Material("0.62 0.60 0.56 1", 0.85),  # carved dock wall
    # Weathered granite boulders (photo 31): rough, a darker grey-beige.
    "boulder": Material("0.36 0.33 0.28 1", 0.9, relief_m=0.04),
    # Clipped shrubs: dense leaves, bumpy.
    "shrub": Material("0.05 0.14 0.05 1", 0.8, relief_m=0.08),
    # Minnan roof tiles, dark grey-brown (photo 31); albedo assumed.
    "roof_tile": Material("0.10 0.085 0.08 1", 0.7),
    # A lit LED screen, its colour the picture's average; white at about
    # 500 cd/m2, as indoor LED displays are dimmed to (400-600 of their
    # 800-1500; assumed).
    "led_screen": Material("0.5 0.7 0.95 1", 0.2, glow_nits=500.0),
    "blade": Material("0.75 0.75 0.78 1", 0.2, metallic=1.0),
}

# The floor without its texture: the mean of the granite's light greys.
FLOOR_UNTEXTURED_RGB = (0.79, 0.78, 0.76)
# One tile of the floor texture atlas (4 x 4 tiles) in metres.
FLOOR_TILE_M = 1.2
FLOOR_ATLAS_TILES = 4
