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
import re
from pathlib import Path

import lighting
import materials
import numpy as np
import screen_content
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
LUMINOUS_EFFICACY = 683.0  # lm/W: materials' emission 1 is 683 cd/m2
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


def _input(shader: UsdShade.Shader, name: str, default):
    value = shader.GetInput(name)
    if not value:
        return default
    sources = value.GetConnectedSources()[0]
    if sources:
        return sources[0]  # connected to a texture
    got = value.Get()
    return default if got is None else got


def _texture_file(look: UsdShade.Material, texture: UsdShade.Shader) -> str:
    path = texture.GetInput("file").Get().resolvedPath
    if not path:
        raise FileNotFoundError(
            f"{look.GetPath()}: texture {texture.GetInput('file').Get()} is "
            "missing; record again, or with --no-textures"
        )
    return path


def _glow(
    name: str, radiance, textures: list[str], layers: list[str], opacity: float = 1.0
) -> str:
    """A self-luminous surface's emission, radiance per channel in units of
    683 cd/m2 (materials.Material.emission). Filament draws emission white,
    whatever the colour, unless an emissive texture gives it: the colour
    becomes a flat texture and the level the scalar. It also scales a
    see-through surface's emission by its opacity (measured: 0.35 drew 37 %),
    so that is divided out: glass glows as bright as its material says."""
    rgb = _fmt([c / max(radiance) for c in radiance])
    peak = max(radiance) / opacity
    textures.append(
        f'<texture name="{name}_glow" type="2d" builtin="flat" rgb1="{rgb}" '
        'width="4" height="4"/>'
    )
    layers.append(f'<layer texture="{name}_glow" role="emissive"/>')
    return f'emission="{peak * LUMINOUS_EFFICACY / FILAMENT_EMISSION_NITS:.6g}"'


def _material(look: UsdShade.Material, textures: list[str]) -> str:
    name = look.GetPrim().GetName()
    shader = UsdShade.Shader(look.GetPrim().GetChild("Surface"))
    colour = _input(shader, "diffuseColor", Gf.Vec3f(0.5))
    attrs = [f'name="{name}"']
    layers = []
    opacity = 1.0
    emissive = _input(shader, "emissiveColor", None)
    if isinstance(emissive, UsdShade.ConnectionSourceInfo):
        # A screen's picture over a black panel: MuJoCo maps textures on
        # boxes its own way, so it shows the picture's mean colour, glowing.
        picture = UsdShade.Shader(emissive.source.GetPrim())
        colour = Gf.Vec3f(*screen_content.mean_linear(_texture_file(look, picture)))
    if isinstance(colour, UsdShade.ConnectionSourceInfo):
        tiling = UsdShade.Shader(look.GetPrim().GetChild("Tiling"))
        repeat = tiling.GetInput("scale").Get()
        attrs.append('rgba="1 1 1 1" texuniform="true"')
        attrs.append(f'texrepeat="{repeat[0]:.6g} {repeat[1]:.6g}"')
        for role, mj_role, space in (
            ("diffuseColor", "rgb", "sRGB"),
            ("roughness", "roughness", "linear"),
            ("normal", "normal", "linear"),
        ):
            source = _input(shader, role, None)
            if not isinstance(source, UsdShade.ConnectionSourceInfo):
                continue
            path = _texture_file(look, UsdShade.Shader(source.source.GetPrim()))
            tex_name = f"{name}_{mj_role}"
            textures.append(
                f'<texture name="{tex_name}" type="2d" colorspace="{space}" '
                f'file="{path}"/>'
            )
            layers.append(f'<layer texture="{tex_name}" role="{mj_role}"/>')
        colour = Gf.Vec3f(1)
    else:
        opacity = _input(shader, "opacity", 1.0)
        attrs.append(f'rgba="{_fmt(colour)} {opacity:.6g}"')
    roughness = _input(shader, "roughness", 0.5)
    if isinstance(roughness, UsdShade.ConnectionSourceInfo):
        roughness = 1.0  # the texture layer sets it
    attrs.append(
        f'roughness="{roughness:.6g}" metallic="{_input(shader, "metallic", 0.0):.6g}"'
    )
    if isinstance(emissive, UsdShade.ConnectionSourceInfo):
        scale = UsdShade.Shader(emissive.source.GetPrim()).GetInput("scale").Get()
        attrs.append(_glow(name, [c * scale[0] for c in colour], textures, layers))
    elif emissive is not None and max(emissive) > 0:
        attrs.append(_glow(name, list(emissive), textures, layers, opacity))
    reflectance = look.GetPrim().GetAttribute("goodvision:mujoco:reflectance")
    if reflectance and reflectance.Get():
        attrs.append(f'reflectance="{reflectance.Get():.6g}"')
    if layers:
        return f"<material {' '.join(attrs)}>{''.join(layers)}</material>"
    return f"<material {' '.join(attrs)}/>"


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


def _unit_shape(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A layout prim's surface in its own frame: points, normals, triangles."""
    if prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Mesh):
        half = (
            UsdGeom.Cube(prim).GetSizeAttr().Get() / 2 if prim.IsA(UsdGeom.Cube) else 1
        )
        points, normals, faces = [], [], []
        for axis in range(3):
            for sign in (-1.0, 1.0):
                n = np.zeros(3)
                n[axis] = sign
                u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
                if sign < 0:
                    u, v = v, u
                base = len(points)
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    points.append((n + a * u + b * v) * half)
                    normals.append(n)
                faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        return np.array(points), np.array(normals), np.array(faces)
    if prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        r, h = cyl.GetRadiusAttr().Get(), cyl.GetHeightAttr().Get() / 2
        k = BATCH_SLICES
        angles = 2 * math.pi * np.arange(k) / k
        ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(k)], 1)
        points = [*(ring * r + [0, 0, -h]), *(ring * r + [0, 0, h])]
        normals = [*ring, *ring]
        faces = []
        for i in range(k):
            j = (i + 1) % k
            faces += [(i, j, k + j), (i, k + j, k + i)]
        for z, sign in ((-h, -1.0), (h, 1.0)):
            base = len(points)
            points += [np.array([0, 0, z]), *(ring * r + [0, 0, z])]
            normals += [np.array([0, 0, sign])] * (k + 1)
            for i in range(k):
                a, b = base + 1 + i, base + 1 + (i + 1) % k
                faces.append((base, a, b) if sign > 0 else (base, b, a))
        points, normals = np.array(points), np.array(normals)
        axis = cyl.GetAxisAttr().Get()
        if axis != "Z":  # USD's cylinder axis: turn Z onto it
            order = {"X": [2, 0, 1], "Y": [1, 2, 0]}[axis]
            points, normals = points[:, order], normals[:, order]
        return points, normals, np.array(faces)
    if prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        theta = math.pi * np.arange(BATCH_STACKS + 1) / BATCH_STACKS
        phi = 2 * math.pi * np.arange(BATCH_SLICES + 1) / BATCH_SLICES
        t, f = np.meshgrid(theta, phi, indexing="ij")
        normals = np.stack(
            [np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)], -1
        ).reshape(-1, 3)
        cols = BATCH_SLICES + 1
        faces = []
        for i in range(BATCH_STACKS):
            for j in range(BATCH_SLICES):
                a, b = i * cols + j, (i + 1) * cols + j
                faces += [(a, b, b + 1), (a, b + 1, a + 1)]
        return normals * radius, normals, np.array(faces)
    raise ValueError(
        f"{prim.GetPath()}: no batched surface for {prim.GetTypeName()}; "
        "add it to _unit_shape"
    )


def world_surface(
    prim: Usd.Prim, matrix: Gf.Matrix4d
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A layout prim's surface in the world: points, normals, triangles."""
    points, normals, faces = _unit_shape(prim)
    m = np.array(matrix)  # row vectors: world = [p, 1] @ m
    world_points = points @ m[:3, :3] + m[3, :3]
    world_normals = normals @ np.linalg.inv(m[:3, :3]).T
    world_normals /= np.linalg.norm(world_normals, axis=1, keepdims=True)
    if np.linalg.det(m[:3, :3]) < 0:
        faces = faces[:, ::-1]
    return world_points, world_normals, faces


def _batch_key(look_xml: str) -> str | None:
    """Looks that batch together, or None for a look kept on its own geoms:
    textured looks (their maps need MuJoCo's box mapping) and see-through
    ones (sorted per renderable). A glow's flat texture maps the same on
    any surface, so it batches."""
    head, _, body = look_xml.partition(">")
    layers = re.findall(r"<layer [^>]*/>", body)
    if any("_glow" not in layer for layer in layers):
        return None
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', head))
    attrs.pop("name")
    rgba = [float(v) for v in attrs["rgba"].split()]
    if rgba[3] < 1:
        return None
    attrs["rgba"] = _fmt(
        [round(c / BATCH_COLOUR_STEP) * BATCH_COLOUR_STEP for c in rgba[:3]] + [1]
    )
    key = " ".join(f'{k}="{v}"' for k, v in sorted(attrs.items()))
    return f"{key}>{''.join(layers)}" if layers else key


def _batches(
    stage: Usd.Stage, looks: dict[str, str], look_of
) -> tuple[list[str], list[str], list[str]]:
    """The layout as merged meshes: (mesh and look assets, their geoms, the
    geoms of prims kept apart)."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    groups: dict[str, list] = {}
    apart = []
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        look = look_of(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        key = _batch_key(looks[look])
        if key is None:
            apart.append(_geom(prim, prim.GetName(), matrix, look))
            continue
        groups.setdefault(key, []).append(world_surface(prim, matrix))
    assets, geoms = [], []
    for k, (key, parts) in enumerate(groups.items()):
        offset, faces = 0, []
        for points, _, f in parts:
            faces.append(f + offset)
            offset += len(points)
        points = np.concatenate([p for p, _, _ in parts])
        normals = np.concatenate([n for _, n, _ in parts])
        assets.append(
            f'<mesh name="batch_{k}" inertia="shell" '
            f'vertex="{" ".join(f"{v:.4f}" for v in points.ravel())}" '
            f'normal="{" ".join(f"{v:.3f}" for v in normals.ravel())}" '
            f'face="{" ".join(map(str, np.concatenate(faces).ravel()))}"/>'
        )
        attrs, _, layers = key.partition(">")
        assets.append(
            f'<material name="batch_{k}_look" {attrs}>{layers}</material>'
            if layers
            else f'<material name="batch_{k}_look" {attrs}/>'
        )
        geoms.append(
            f'<geom name="batch_{k}" type="mesh" mesh="batch_{k}" '
            f'material="batch_{k}_look"/>'
        )
    return assets, geoms, apart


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


def _lit(name: str, looks: dict[str, str], lux: float, textures: list[str]) -> str:
    """The look name, or a variant of it glowing as lit by lux more: its own
    colour times lux / pi, in steps of 1/GLOW_STEPS_PER_STOP stop. Textured,
    see-through and self-luminous looks stay as they are."""
    xml = looks[name]
    if lux < 1 or "<layer" in xml or "emission=" in xml:
        return name
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', xml.partition(">")[0]))
    rgba = [float(v) for v in attrs["rgba"].split()]
    if rgba[3] < 1 or max(rgba[:3]) <= 0:
        return name
    step = round(GLOW_STEPS_PER_STOP * math.log2(lux))
    variant = f"{name}_lit{step}"
    if variant not in looks:
        level = 2 ** (step / GLOW_STEPS_PER_STOP) / math.pi / LUMINOUS_EFFICACY
        layers: list[str] = []
        glow = _glow(variant, [c * level for c in rgba[:3]], textures, layers)
        attrs["name"] = variant
        head = " ".join(f'{k}="{v}"' for k, v in attrs.items())
        looks[variant] = f"<material {head} {glow}>{''.join(layers)}</material>"
    return variant


def _bound_look(prim: Usd.Prim) -> str:
    look, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not look:
        raise ValueError(f"{prim.GetPath()} has no material; WorldWriter.bind one")
    return look.GetPrim().GetName()


def _lights(stage: Usd.Stage, ambient: float | None = None) -> list[str]:
    """MJCF lights; the image light carries ambient lux (by default the
    stage's baked floor light, ambient_lux)."""
    ambient_lux_ = ambient_lux(stage) if ambient is None else ambient
    out = []
    white = _white_point(stage)
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        intensity = prim.GetAttribute("goodvision:photometric:intensity").Get()
        if prim.IsA(UsdLux.DistantLight):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            direction = matrix.TransformDir(Gf.Vec3d(0, 0, -1))
            out.append(
                f'<light directional="true" pos="0 0 40" dir="{_fmt(direction)}" '
                f'diffuse="{_balanced(SUN_CCT_K, white, SUN_CLASSIC_DIFFUSE)}" '
                f'intensity="{intensity * materials.GLAZING_TRANSMITTANCE:g}" '
                'castshadow="true"/>'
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
            _geom(prim, f"{name}_{prim.GetName()}", local, _bound_look(prim), scale)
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
    textures: list[str] = []
    looks = {
        p.GetName(): _material(UsdShade.Material(p), textures)
        for p in stage.GetPrimAtPath("/World/Looks").GetChildren()
    }
    ambient = ambient_lux(stage)

    def look_of(prim: Usd.Prim) -> str:
        base = _bound_look(prim)
        indirect = _indirect_lux(prim)
        if indirect is None:
            return base
        return _lit(base, looks, indirect - ambient, textures)

    if batch:
        meshes, layout, apart = _batches(stage, looks, look_of)
        layout += apart
    else:
        meshes = []
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        layout = [
            _geom(
                prim,
                prim.GetName(),
                cache.GetLocalToWorldTransform(prim),
                look_of(prim),
            )
            for prim in stage.GetPrimAtPath("/World/Layout").GetChildren()
        ]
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
    {nl.join(looks.values())}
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
