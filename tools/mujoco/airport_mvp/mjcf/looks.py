"""UsdPreviewSurface looks as MuJoCo materials, with the light Filament
cannot draw added as glow: each part's baked indirect light beyond the
floor's (bake.py), and the daylit outdoors through glazing.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from xml.sax.saxutils import quoteattr

import lighting
import world
from pxr import Usd, UsdGeom, UsdShade

from .filament import FILAMENT_EMISSION_NITS
from .geometry import fmt

# Indirect light. Filament draws no light between surfaces and its image
# light is the same on every surface. The image light carries the hall
# floor's baked light; each part's beyond that becomes a glow of its own
# colour, in steps of 1/GLOW_STEPS_PER_STOP stop so that parts still batch.
GLOW_STEPS_PER_STOP = 8
# A world recorded without a bake: indirect light as a share of the design.
UNBAKED_INDIRECT_LUX = 0.3 * lighting.DEPARTURE_HALL_LUX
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

    def lit(self, lux: float) -> MjMaterial:
        """This look glowing as if lit by lux more: its colour times lux / pi,
        in steps of 1/GLOW_STEPS_PER_STOP stop so parts still batch. Textured,
        see-through and self-luminous looks stay as they are."""
        if lux < 1 or not self.batchable or max(self.glow) > 0:
            return self
        if max(self.rgba[:3]) <= 0:
            return self
        step = round(GLOW_STEPS_PER_STOP * math.log2(lux))
        nits = 2 ** (step / GLOW_STEPS_PER_STOP) / math.pi
        glow = tuple(c * nits for c in self.rgba[:3])
        return replace(self, name=f"{self.name}_lit{step}", glow=glow)

    def xml(self, relative_to: Path | None = None) -> tuple[list[str], str]:
        """(its textures, its material) as MJCF."""
        textures, layers = [], []
        for role, file, space in self.maps:
            # Keep a saved XML usable when the clip leaves its build directory.
            if relative_to and Path(file).drive == relative_to.drive:
                file = Path(os.path.relpath(file, relative_to)).as_posix()
            texture = f"{self.name}_{role}"
            textures.append(
                f'<texture name="{texture}" type="2d" colorspace="{space}" '
                f"file={quoteattr(file)}/>"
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


def _indirect_lux(prim: Usd.Prim) -> float | None:
    value = prim.GetAttribute("goodvision:light:indirect")
    return value.Get() if value and value.HasAuthoredValue() else None


def ambient_lux(stage: Usd.Stage) -> float:
    """The hall floor's baked indirect light: the largest floor's."""
    best, lux = 0.0, UNBAKED_INDIRECT_LUX
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        value = _indirect_lux(prim)
        if value is None or world.semantic_class(prim) != "floor":
            continue
        size = (
            UsdGeom.Imageable(prim)
            .ComputeWorldBound(Usd.TimeCode.Default(), UsdGeom.Tokens.default_)
            .ComputeAlignedRange()
            .GetSize()
        )
        if size[0] * size[1] > best:
            best, lux = size[0] * size[1], value
    return lux


def looks(stage: Usd.Stage) -> dict[str, MjMaterial]:
    """Each /World/Looks material as MuJoCo draws it, by name."""
    return {
        p.GetName(): MjMaterial.of(world.read_look(UsdShade.Material(p)))
        for p in stage.GetPrimAtPath("/World/Looks").GetChildren()
    }


def layout_looks(stage: Usd.Stage) -> dict[str, MjMaterial]:
    """Each layout prim's look by prim name. Its baked light beyond the
    floor's becomes a glow (MjMaterial.lit). Filament draws nothing outside
    the hall, so glazing glows as the daylit outdoors seen through it
    (lighting.Daylight.glazing_nits); a path tracer would not need it."""
    base = looks(stage)
    ambient = ambient_lux(stage)
    daylight = lighting.Daylight(*world.daylight(stage))
    out = {}
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        look = base[world.bound_look(prim).GetPrim().GetName()]
        glazing = daylight.glazing_nits(world.semantic_class(prim))
        indirect = _indirect_lux(prim)
        if glazing is not None:
            nits = round(glazing)
            look = replace(look, name=f"{look.name}_daylit{nits}", glow=(nits,) * 3)
        elif indirect is not None:
            look = look.lit(indirect - ambient)
        out[prim.GetName()] = look
    return out
