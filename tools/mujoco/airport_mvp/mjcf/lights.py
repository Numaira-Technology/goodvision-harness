"""UsdLux lights as MuJoCo lights: the sun through the glazing, the image
light, the luminaires as spots, white-balanced as a camera would.
"""

from __future__ import annotations

import math

import lighting
import world
from pxr import Gf, Usd, UsdGeom, UsdLux

from .filament import FILAMENT_IBL_LUX
from .geometry import fmt
from .looks import ambient_lux

# Filament switches to photometric lighting because lights have an intensity;
# the classic renderer uses the sun's diffuse colour and the headlight.
SUN_CLASSIC_DIFFUSE = 0.55
HEADLIGHT = 'ambient="0.42 0.42 0.42" diffuse="0.30 0.30 0.30" specular="0 0 0"'
# The classic renderer draws at most 8 lights; render_route.ClassicRenderer
# switches off all but the sun, and the headlight fills in.
# Glass casts no shadow here (render_route.FilamentRenderer), so the sun,
# which reaches the hall only through glass, is dimmed by the glazing's
# transmittance instead.
# A light reaches as far as it puts this much on a surface facing it;
# MuJoCo's default range, 10 m, leaves an 18 m ceiling's light off the floor.
LIGHT_REACH_LUX = 5.0
# White balance. A camera balances for the light it sees most, here the
# luminaires: light colours are divided by that white (the median of their
# colour temperatures), which in a linear renderer is the camera's white
# balance. Daylight then reads a little blue, as it does indoors.
SUN_CCT_K = 5700.0


def _white_point(stage: Usd.Stage) -> tuple[float, float, float]:
    kelvins = sorted(
        UsdLux.LightAPI(prim).GetColorTemperatureAttr().Get() or 6500.0
        for prim in stage.GetPrimAtPath("/World/Lights").GetChildren()
        if prim.IsA(UsdLux.SphereLight)
    )
    return lighting.cct_rgb(kelvins[len(kelvins) // 2] if kelvins else 6500.0)


def _balanced(kelvin: float, white, scale: float = 1.0) -> str:
    rgb = [c / w for c, w in zip(lighting.cct_rgb(kelvin), white, strict=True)]
    top = max(rgb)
    return fmt([scale * c / top for c in rgb])


def lights(stage: Usd.Stage, ambient: float | None = None) -> list[str]:
    """MJCF lights; the image light carries ambient lux (by default the
    stage's baked floor light, ambient_lux)."""
    ambient_lux_ = ambient_lux(stage) if ambient is None else ambient
    daylight = lighting.Daylight(*world.daylight(stage))
    out = []
    white = _white_point(stage)
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        intensity = prim.GetAttribute("goodvision:photometric:intensity").Get()
        if prim.IsA(UsdLux.DistantLight):
            direction = [-c for c in daylight.to_sun]
            out.append(
                f'<light directional="true" pos="0 0 40" dir="{fmt(direction)}" '
                f'diffuse="{_balanced(SUN_CCT_K, white, SUN_CLASSIC_DIFFUSE)}" '
                f'intensity="{daylight.sun_indoors_lux:g}" castshadow="true"/>'
            )
        elif prim.IsA(UsdLux.DomeLight):
            fill = ambient_lux_ / FILAMENT_IBL_LUX
            out.append(
                f'<light type="image" texture="environment" intensity="{fill:.4g}" '
                'castshadow="false"/>'
            )
        elif prim.IsA(UsdLux.SphereLight):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            position = matrix.ExtractTranslation()
            direction = matrix.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
            cone = UsdLux.ShapingAPI(prim).GetShapingConeAngleAttr().Get()
            light = UsdLux.LightAPI(prim)
            kelvin = light.GetColorTemperatureAttr().Get() or 6500.0
            colour = _balanced(kelvin, white)
            reach = math.sqrt(intensity / LIGHT_REACH_LUX)
            out.append(
                f'<light type="spot" pos="{fmt(position)}" dir="{fmt(direction)}" '
                f'cutoff="{cone:g}" exponent="1" intensity="{intensity:g}" '
                f'range="{reach:.1f}" diffuse="{colour}" specular="{colour}" '
                'castshadow="false"/>'
            )
        else:
            raise ValueError(
                f"{prim.GetPath()}: no MuJoCo light for {prim.GetTypeName()}"
            )
    return out
