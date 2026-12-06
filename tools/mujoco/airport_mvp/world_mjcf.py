"""MuJoCo as an observer of the world recording: W -> MJCF, and posing per frame.

compile_mjcf() writes one MuJoCo scene (MJCF) from a world stage: the static
layout as geoms, UsdPreviewSurface materials as MuJoCo PBR materials (the
classic renderer and Filament shade the same scene), UsdLux lights, each
person's skeleton as a body tree with a ball joint per skeleton joint and their
proxy shapes as geoms, and the robot camera on a mocap body. Player then poses
the people and the camera at any time from the recording.

Rendering choices that are not facts about the world live here: the classic
renderer's light colours and headlight, Filament's options and exposure, how
far a light reaches, clip planes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import lighting
import numpy as np
import world  # registers our USD schemas before any other pxr use
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel

# Filament switches to photometric lighting because lights have an intensity;
# the classic renderer uses the sun's diffuse colour and the headlight.
SUN_CLASSIC_DIFFUSE = 0.55
HEADLIGHT = 'ambient="0.42 0.42 0.42" diffuse="0.30 0.30 0.30" specular="0 0 0"'
# Exposure. Filament's default camera (f/16, 1/125 s, ISO 100: EV100 15) is
# metered for sunlight: an incident-light meter (EV = log2(E S / C), C = 250)
# puts mid grey at 80,000 lx. A hall lit to its design illuminance needs
# log2(80,000 / E) more: +8.6 EV at GB 50034's 200 lx without daylight.
# By day the camera meters the floor's baked daylight too (exposure_ev); the
# camera model (sensor.py) varies it per clip from there.
FILAMENT_DEFAULT_LUX = 2 ** math.log2(16**2 * 125) * 250 / 100


def exposure_ev(indirect_lux: float = 0.0) -> float:
    lux = lighting.DEPARTURE_HALL_LUX + indirect_lux
    return math.log2(FILAMENT_DEFAULT_LUX / lux)


EXPOSURE_EV = exposure_ev()
# Glass casts no shadow here (render_route.FilamentRenderer), so the sun,
# which reaches the hall only through glass, is dimmed by the glazing's
# transmittance instead.
# Indirect light. Filament draws no light between surfaces, and its image
# light is never shadowed, the same on every surface. bake.py gathers each
# part's skylight and interreflection by ray casting: the image light, a
# uniform white environment, carries the hall floor's, and each part's
# light beyond that becomes a glow of its own colour (_lit), in steps of
# 1/GLOW_STEPS_PER_STOP stop so that parts still batch. An image light of
# intensity 1 gives a surface 3.9 lx (read off a render against a
# directional light, 2026-12-06); tests/test_mujoco_render.py holds it.
FILAMENT_IBL_LUX = 3.9
GLOW_STEPS_PER_STOP = 8
# A world recorded without a bake: indirect light as a share of the design.
UNBAKED_INDIRECT_LUX = 0.3 * lighting.DEPARTURE_HALL_LUX
# A light reaches as far as it puts this much on a surface facing it;
# MuJoCo's default range, 10 m, leaves an 18 m ceiling's light off the floor.
LIGHT_REACH_LUX = 5.0
# Emission. Filament's emission of 1 is 21,500 cd/m2 at any exposure, read
# off a render (2026-12-06, MuJoCo 4.1): an emissive plane matched a
# Lambertian one of albedo 0.5 under 200 lx (31.8 cd/m2) at 0.00148.
# tests/test_mujoco_render.py holds it.
FILAMENT_EMISSION_NITS = 21_500.0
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
    return _fmt([scale * c / top for c in rgb])


FILAMENT_OPTIONS = {
    "cg.exposure": EXPOSURE_EV,  # compile_mjcf meters each world's
    "ao.enabled": 1,
    "bloom.enabled": 1,
    "bloom.strength": 0.05,
    "vignette.enabled": 1,
    "vignette.midpoint": 0.8,
}
# Khronos PBR Neutral keeps a material's hue through the tone curve; ACES
# turned the hall's near-greys magenta (floor RGB 127/100/110 against
# 120/111/109) at an indoor exposure.
FILAMENT_TEXT_OPTIONS = {"cg.tone_mapping": "pbr_neutral", "ao.quality": "high"}
# The classic renderer draws at most 8 lights; render_route.ClassicRenderer
# switches off all but the sun, and the headlight fills in.
ENVIRONMENT_TEXTURE = (
    '<texture name="environment" type="cube" builtin="flat" '
    'rgb1="1 1 1" rgb2="1 1 1" width="16" height="16"/>'
)
# Static batching: the layout's opaque, untextured geoms are merged into one
# mesh per look, with colours rounded to BATCH_COLOUR_STEP (linear) so that
# looks differing only by a hair share a mesh. Filament's cost is per
# renderable, not per pixel (2026-12-06, seed 7, 960x540: 12155 geoms drew in
# 51 ms, 51 ms at 320x180, 14 ms with 2691 geoms; batched, 22 ms). Cutting the
# meshes on a grid so the view culls them was slower (40 m: 28 ms, 20 m: 33).
BATCH_COLOUR_STEP = 1 / 64
BATCH_SLICES = 16  # around a cylinder or an ellipsoid, as MuJoCo draws them
BATCH_STACKS = 8
CAMERA_BODY = "robot_camera"
CAMERA_NAME = "front"


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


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
        attrs = [f'name="{self.name}"', f'rgba="{_fmt(self.rgba)}"']
        if self.maps:
            repeat = self.texrepeat or (1.0, 1.0)
            attrs.append(f'texuniform="true" texrepeat="{_fmt(repeat)}"')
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
                f'rgb1="{_fmt([c / peak for c in self.glow])}" width="4" height="4"/>'
            )
            layers.append(f'<layer texture="{texture}" role="emissive"/>')
            level = peak / self.rgba[3] / FILAMENT_EMISSION_NITS
            attrs.append(f'emission="{level:.6g}"')
        if self.reflectance:
            attrs.append(f'reflectance="{self.reflectance:.6g}"')
        head = " ".join(attrs)
        body = f"<material {head}>{''.join(layers)}</material>"
        return textures, body if layers else f"<material {head}/>"


def _pose(matrix: Gf.Matrix4d) -> tuple[Gf.Vec3d, Gf.Quatd, list[float]]:
    """Translation, rotation and axis scales of a row-vector world matrix."""
    rows = [Gf.Vec3d(matrix.GetRow3(i)) for i in range(3)]
    scales = [r.GetLength() for r in rows]
    rotation = Gf.Matrix3d(
        *(c for r, s in zip(rows, scales, strict=True) for c in r / s)
    )
    return matrix.ExtractTranslation(), rotation.ExtractRotation().GetQuat(), scales


def _quat_text(q) -> str:
    return _fmt([q.GetReal(), *q.GetImaginary()])


def _geom(
    prim: Usd.Prim, name: str, matrix: Gf.Matrix4d, material: str, scale: float = 1.0
) -> str:
    position, rotation, scales = _pose(matrix)
    position = Gf.Vec3d(position) * scale
    if prim.IsA(UsdGeom.Cube):
        half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        kind, size = "box", [half * s * scale for s in scales]
    elif prim.IsA(UsdGeom.Mesh):
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if len(points) != 8 or any(abs(abs(c) - 1) > 1e-6 for p in points for c in p):
            raise ValueError(
                f"{prim.GetPath()}: MuJoCo adapter reads only box meshes "
                "(WorldWriter.textured_box); add a mesh asset path for others"
            )
        kind, size = "box", [s * scale for s in scales]
    elif prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        kind = "cylinder"
        size = [
            cyl.GetRadiusAttr().Get() * scales[0] * scale,
            cyl.GetHeightAttr().Get() / 2 * scales[2] * scale,
        ]
    elif prim.IsA(UsdGeom.Capsule):
        cap = UsdGeom.Capsule(prim)
        kind = "capsule"
        size = [
            cap.GetRadiusAttr().Get() * scales[0] * scale,
            cap.GetHeightAttr().Get() / 2 * scales[2] * scale,
        ]
    elif prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get() * scale
        if max(scales) - min(scales) < 1e-6 * max(scales):
            kind, size = "sphere", [radius * scales[0]]
        else:  # scaled unevenly: an ellipsoid (WorldWriter.ellipsoid)
            kind, size = "ellipsoid", [radius * s for s in scales]
    else:
        raise ValueError(
            f"{prim.GetPath()}: MuJoCo adapter has no geom for {prim.GetTypeName()}"
        )
    return (
        f'<geom name="{name}" type="{kind}" pos="{_fmt(position)}" '
        f'quat="{_quat_text(rotation)}" size="{_fmt(size)}" material="{material}"/>'
    )


def _batches(
    stage: Usd.Stage, look_of
) -> tuple[list[str], list[MjMaterial], list[str], list[tuple[Usd.Prim, MjMaterial]]]:
    """The layout as merged meshes: (their mesh assets, their looks, their
    geoms, and the prims kept apart with their looks)."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    groups: dict[MjMaterial, list] = {}
    apart = []
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        look = look_of(prim)
        if not look.batchable:
            apart.append((prim, look))
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        groups.setdefault(look.batch_key(), []).append(
            world.world_surface(prim, matrix, BATCH_SLICES, BATCH_STACKS)
        )
    meshes, looks, geoms = [], [], []
    for k, (key, parts) in enumerate(groups.items()):
        offset, faces = 0, []
        for points, _, f in parts:
            faces.append(f + offset)
            offset += len(points)
        points = np.concatenate([p for p, _, _ in parts])
        normals = np.concatenate([n for _, n, _ in parts])
        meshes.append(
            f'<mesh name="batch_{k}" inertia="shell" '
            f'vertex="{" ".join(f"{v:.4f}" for v in points.ravel())}" '
            f'normal="{" ".join(f"{v:.3f}" for v in normals.ravel())}" '
            f'face="{" ".join(map(str, np.concatenate(faces).ravel()))}"/>'
        )
        looks.append(replace(key, name=f"batch_{k}_look"))
        geoms.append(
            f'<geom name="batch_{k}" type="mesh" mesh="batch_{k}" '
            f'material="batch_{k}_look"/>'
        )
    return meshes, looks, geoms, apart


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


def _lights(stage: Usd.Stage, ambient: float | None = None) -> list[str]:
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
                f'<light directional="true" pos="0 0 40" dir="{_fmt(direction)}" '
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
                f'<light type="spot" pos="{_fmt(position)}" dir="{_fmt(direction)}" '
                f'cutoff="{cone:g}" exponent="1" intensity="{intensity:g}" '
                f'range="{reach:.1f}" diffuse="{colour}" specular="{colour}" '
                'castshadow="false"/>'
            )
        else:
            raise ValueError(
                f"{prim.GetPath()}: no MuJoCo light for {prim.GetTypeName()}"
            )
    return out


def _person(root: Usd.Prim) -> str:
    """Body tree from the skeleton, proxies as geoms; scale baked into sizes."""
    name = root.GetName()
    scale = UsdGeom.Xformable(root).GetOrderedXformOps()[2].Get()[0]
    skel = UsdSkel.Skeleton(root.GetChild("Skeleton"))
    joints = list(skel.GetJointsAttr().Get())
    rest = skel.GetRestTransformsAttr().Get()
    bind = skel.GetBindTransformsAttr().Get()
    geoms: dict[int, list[str]] = {i: [] for i in range(len(joints))}
    for prim in root.GetChildren():
        binding = UsdSkel.BindingAPI(prim)
        if not prim.HasAPI(UsdSkel.BindingAPI) or prim.IsA(UsdSkel.Skeleton):
            continue
        index = binding.GetJointIndicesPrimvar().Get()[0]
        local = (
            UsdGeom.Xformable(prim).GetLocalTransformation() * bind[index].GetInverse()
        )
        geoms[index].append(
            _geom(
                prim,
                f"{name}_{prim.GetName()}",
                local,
                world.bound_look(prim).GetPrim().GetName(),
                scale,
            )
        )
    children: dict[int, list[int]] = {i: [] for i in range(len(joints))}
    for i, joint in enumerate(joints[1:], start=1):
        children[joints.index(joint.rsplit("/", 1)[0])].append(i)

    def body(i: int) -> str:
        joint = joints[i].rsplit("/", 1)[-1]
        offset = Gf.Vec3d(rest[i].ExtractTranslation()) * scale
        inner = "".join(geoms[i]) + "".join(body(c) for c in children[i])
        return (
            f'<body name="{name}_{joint}" pos="{_fmt(offset)}">'
            f'<joint name="{name}_{joint}" type="ball"/>{inner}</body>'
        )

    root_inner = "".join(geoms[0]) + "".join(body(c) for c in children[0])
    return f'<body name="{name}"><freejoint name="{name}_root"/>{root_inner}</body>'


def _camera(stage: Usd.Stage) -> tuple[str, float, float]:
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/Robot/front"))
    local = UsdGeom.Xformable(camera).GetLocalTransformation()
    fovy = 2 * math.degrees(
        math.atan(
            (camera.GetVerticalApertureAttr().Get() / 2)
            / camera.GetFocalLengthAttr().Get()
        )
    )
    near, far = camera.GetClippingRangeAttr().Get()
    xml = (
        f'<body name="{CAMERA_BODY}" mocap="true">'
        f'<camera name="{CAMERA_NAME}" fovy="{fovy:.6g}" '
        f'xyaxes="{_fmt(local.GetRow3(0))} {_fmt(local.GetRow3(1))}"/></body>'
    )
    return xml, near, far


def layout_bounds(stage: Usd.Stage) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    """Lower and upper corners of the static layout, in metres."""
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        .ComputeWorldBound(stage.GetPrimAtPath("/World/Layout"))
        .ComputeAlignedRange()
    )
    return bounds.GetMin(), bounds.GetMax()


def compile_mjcf(stage: Usd.Stage, batch: bool = False) -> str:
    """MJCF text of the world, for MuJoCo's classic renderer and Filament.

    batch merges the static layout into a mesh per look (_batches): the
    layout's geoms lose their names and their own shapes, so leave it off
    where they are needed (the plan view's cut, collisions).
    """
    base = looks(stage)
    per_prim = layout_looks(stage)
    used = dict(base)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    if batch:
        meshes, batch_looks, layout, apart = _batches(
            stage, lambda prim: per_prim[prim.GetName()]
        )
        used.update((look.name, look) for look in batch_looks)
    else:
        meshes = []
        layout = []
        apart = [
            (prim, per_prim[prim.GetName()])
            for prim in stage.GetPrimAtPath("/World/Layout").GetChildren()
        ]
    for prim, look in apart:
        used[look.name] = look
        layout.append(
            _geom(prim, prim.GetName(), cache.GetLocalToWorldTransform(prim), look.name)
        )
    textures, materials_xml = [], []
    for look in used.values():
        t, m = look.xml()
        textures += t
        materials_xml.append(m)
    ambient = ambient_lux(stage)
    bodies = [_person(p) for p in stage.GetPrimAtPath("/World/People").GetChildren()]
    camera, near, far = _camera(stage)
    lower, upper = layout_bounds(stage)
    # MuJoCo's clip planes are fractions of the model extent; fix the extent
    # and give the camera's near and far distances in metres.
    extent = (upper - lower).GetLength() / 2
    centre = (lower + upper) / 2
    metered = {**FILAMENT_OPTIONS, "cg.exposure": exposure_ev(ambient)}
    options = "\n    ".join(
        [f'<numeric name="filament.{k}" data="{v:g}"/>' for k, v in metered.items()]
        + [
            f'<text name="filament.{k}" data="{v}"/>'
            for k, v in FILAMENT_TEXT_OPTIONS.items()
        ]
    )
    name = world.metadata(stage).get("goodvision:name", "world")
    nl = "\n    "
    return f"""<mujoco model="{name}">
  <!-- People are posed kinematically; bodies without geoms still need mass. -->
  <compiler boundmass="0.01" boundinertia="0.0001"/>
  <statistic extent="{extent:.3f}" center="{_fmt(centre)}"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <headlight {HEADLIGHT}/>
    <map znear="{near / extent:.6g}" zfar="{far / extent:.6g}"/>
    <quality shadowsize="4096" numslices="16" numstacks="8"/>
  </visual>
  <custom>
    {options}
  </custom>
  <asset>
    {ENVIRONMENT_TEXTURE}
    {nl.join(textures)}
    {nl.join(materials_xml)}
    {nl.join(meshes)}
  </asset>
  <default><geom contype="0" conaffinity="0" group="1"/></default>
  <worldbody>
    {nl.join(_lights(stage, ambient))}
    {nl.join(layout)}
    {nl.join(bodies)}
    {camera}
  </worldbody>
</mujoco>
"""


def load(world_path: Path, mjcf_out: Path | None = None, batch: bool = False):
    """Open a world and compile it; returns (stage, MjModel)."""
    import mujoco

    stage = world.open_world(world_path)
    xml = compile_mjcf(stage, batch)
    if mjcf_out is not None:
        mjcf_out.parent.mkdir(parents=True, exist_ok=True)
        mjcf_out.write_text(xml)
    return stage, mujoco.MjModel.from_xml_string(xml)


class Player:
    """Poses the people and the robot camera of a compiled world at any time."""

    def __init__(self, model, stage: Usd.Stage) -> None:
        import mujoco

        self.camera_mount = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
        self.camera_body = model.body(CAMERA_BODY).mocapid[0]
        cache = UsdSkel.Cache()
        self.people = []
        for root in stage.GetPrimAtPath("/World/People").GetChildren():
            cache.Populate(UsdSkel.Root(root), Usd.PrimDefaultPredicate)
            skel = UsdSkel.Skeleton(root.GetChild("Skeleton"))
            anim = cache.GetSkelQuery(skel).GetAnimQuery()
            joints = list(skel.GetJointsAttr().Get())
            if list(anim.GetJointOrder()) != joints:
                raise ValueError(
                    f"{root.GetPath()}: the animation must animate every joint "
                    "in skeleton order"
                )
            name = root.GetName()
            ops = UsdGeom.Xformable(root).GetOrderedXformOps()
            ball = [
                model.joint(f"{name}_{j.rsplit('/', 1)[-1]}").qposadr[0]
                for j in joints[1:]
            ]
            root_adr = int(model.joint(f"{name}_root").qposadr[0])
            # qpos slots of the ball joints, four per joint, w x y z
            slots = (np.asarray(ball)[:, None] + np.arange(4)).ravel()
            self.people.append((anim, ops[0], ops[1], ops[2].Get()[0], root_adr, slots))
        del mujoco

    def pose(self, data, t_s: float) -> None:
        """Write the camera mocap pose and every person's joints at time t_s."""
        time = Usd.TimeCode(world.code(t_s))
        # Iterating a Gf vector (unpacking it, or numpy reading it) costs
        # about 36 us; indexing costs 0.1 us. Index every Gf value.
        ops = self.camera_mount.GetOrderedXformOps()
        data.mocap_pos[self.camera_body] = _xyz(ops[0].Get(time))
        data.mocap_quat[self.camera_body] = _wxyz(ops[1].Get(time))
        for anim, translate, orient, scale, root_adr, slots in self.people:
            translations, rotations, _ = anim.ComputeJointLocalTransformComponents(time)
            heading = orient.Get(time)
            lift = Gf.Rotation(Gf.Quatd(heading)).TransformDir(
                Gf.Vec3d(translations[0]) * scale
            )
            data.qpos[root_adr : root_adr + 7] = (
                *_xyz(translate.Get(time) + lift), *_wxyz(heading * rotations[0])
            )  # fmt: skip
            # Vt quaternion arrays are x y z w in memory
            data.qpos[slots] = np.asarray(rotations)[1:, [3, 0, 1, 2]].ravel()


def _xyz(v) -> tuple[float, float, float]:
    return (v[0], v[1], v[2])


def _wxyz(q) -> tuple[float, float, float, float]:
    v = q.GetImaginary()
    return (q.GetReal(), v[0], v[1], v[2])
