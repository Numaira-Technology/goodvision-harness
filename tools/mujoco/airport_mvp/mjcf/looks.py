"""UsdPreviewSurface looks as MuJoCo materials, with the light Filament
cannot draw added: the indirect light as the image light's level, and the
daylit outdoors through glazing as glow.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import lighting
import world
from pxr import Usd, UsdShade

from .filament import FILAMENT_EMISSION_NITS
from .geometry import fmt

# Indirect light. Filament draws no light between surfaces; its image light,
# the same on every surface, stands in for it: a share of the design
# illuminance (assumed).
INDIRECT_LUX = 0.3 * lighting.DEPARTURE_HALL_LUX
# Batched looks round their colours to this (linear), so looks differing
# only by a hair share a mesh (geometry.batches).
BATCH_COLOUR_STEP = 1 / 64


@dataclass(frozen=True)
class MjMaterial:
    """A MuJoCo material, kept as values until the MJCF is written.

    glow is the emitted luminance per channel in cd/m2; maps are the texture
    layers as (MuJoCo role, file, colour space) and texrepeat their tiling."""

    name: str
    rgba: tuple[float, float, float, float]
    roughness: float
    metallic: float
    glow: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reflectance: float = 0.0
    maps: tuple[tuple[str, str, str], ...] = ()
    texrepeat: tuple[float, float] | None = None

    @classmethod
    def of(cls, look: world.Look) -> MjMaterial:
        if "diffuseColor" in look.textures:
            spaces = {"diffuseColor": "sRGB", "roughness": "linear", "normal": "linear"}
            roles = {
                "diffuseColor": "rgb",
                "roughness": "roughness",
                "normal": "normal",
            }
            return cls(
                look.name,
                (1.0, 1.0, 1.0, 1.0),
                look.roughness,
                look.metallic,
                look.glow,
                look.reflectance,
                tuple(
                    (roles[r], look.textures[r], spaces[r])
                    for r in ("diffuseColor", "roughness", "normal")
                    if r in look.textures
                ),
                look.tiling,
            )
        # A screen's picture over a black panel: MuJoCo maps textures on
        # boxes its own way, so it shows the picture's mean colour, glowing.
        rgb = (
            world.image_mean_linear(look.textures["emissiveColor"])
            if "emissiveColor" in look.textures
            else look.rgb
        )
        return cls(
            look.name,
            (*rgb, look.opacity),
            look.roughness,
            look.metallic,
            look.glow,
            look.reflectance,
        )

    @property
    def batchable(self) -> bool:
        """Textured looks need MuJoCo's box mapping and see-through ones are
        sorted per renderable: those stay on their own geoms."""
        return not self.maps and self.rgba[3] >= 1

    def batch_key(self) -> MjMaterial:
        """The look a batch draws with: colours rounded to BATCH_COLOUR_STEP,
        so looks differing by a hair share a mesh."""
        step = BATCH_COLOUR_STEP
        rgb = tuple(round(c / step) * step for c in self.rgba[:3])
        return replace(self, name="", rgba=(*rgb, 1.0))

    def xml(self) -> tuple[list[str], str]:
        """(its textures, its material) as MJCF."""
        textures, layers = [], []
        for role, file, space in self.maps:
            texture = f"{self.name}_{role}"
            textures.append(
                f'<texture name="{texture}" type="2d" colorspace="{space}" '
                f'file="{file}"/>'
            )
            layers.append(f'<layer texture="{texture}" role="{role}"/>')
        attrs = [f'name="{self.name}"', f'rgba="{fmt(self.rgba)}"']
        if self.maps:
            repeat = self.texrepeat or (1.0, 1.0)
            attrs.append(f'texuniform="true" texrepeat="{fmt(repeat)}"')
        attrs.append(f'roughness="{self.roughness:.6g}" metallic="{self.metallic:.6g}"')
        peak = max(self.glow)
        if peak > 0:
            # Filament draws emission white, whatever the colour, unless an
            # emissive texture gives it: the hue becomes a flat texture and
            # the level the scalar. It also scales a see-through surface's
            # emission by its opacity (measured: 0.35 drew 37 %), so that is
            # divided out.
            texture = f"{self.name}_glow"
            textures.append(
                f'<texture name="{texture}" type="2d" builtin="flat" '
                f'rgb1="{fmt([c / peak for c in self.glow])}" width="4" height="4"/>'
            )
            layers.append(f'<layer texture="{texture}" role="emissive"/>')
            level = peak / self.rgba[3] / FILAMENT_EMISSION_NITS
            attrs.append(f'emission="{level:.6g}"')
        if self.reflectance:
            attrs.append(f'reflectance="{self.reflectance:.6g}"')
        head = " ".join(attrs)
        body = f"<material {head}>{''.join(layers)}</material>"
        return textures, body if layers else f"<material {head}/>"


def ambient_lux(stage: Usd.Stage) -> float:
    """The indirect light on the hall's floor, which the image light carries
    and the camera meters (assumed: INDIRECT_LUX for every world)."""
    return INDIRECT_LUX


def looks(stage: Usd.Stage) -> dict[str, MjMaterial]:
    """Each /World/Looks material as MuJoCo draws it, by name."""
    return {
        p.GetName(): MjMaterial.of(world.read_look(UsdShade.Material(p)))
        for p in stage.GetPrimAtPath("/World/Looks").GetChildren()
    }


def layout_looks(stage: Usd.Stage) -> dict[str, MjMaterial]:
    """Each layout prim's look by prim name. Filament draws nothing outside
    the hall, so glazing glows as the daylit outdoors seen through it
    (lighting.Daylight.glazing_nits); a path tracer would not need it."""
    base = looks(stage)
    daylight = lighting.Daylight(*world.daylight(stage))
    out = {}
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        look = base[world.bound_look(prim).GetPrim().GetName()]
        glazing = daylight.glazing_nits(world.semantic_class(prim))
        if glazing is not None:
            nits = round(glazing)
            look = replace(look, name=f"{look.name}_daylit{nits}", glow=(nits,) * 3)
        out[prim.GetName()] = look
    return out
