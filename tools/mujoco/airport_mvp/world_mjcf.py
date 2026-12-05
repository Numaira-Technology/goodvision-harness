"""MuJoCo as an observer of the world recording: W -> MJCF, and posing per frame.

compile_mjcf() writes one MuJoCo scene (MJCF) from a world stage: the static
layout as geoms, UsdPreviewSurface materials as MuJoCo PBR materials (the
classic renderer and Filament shade the same scene), UsdLux lights, each
person's skeleton as a body tree with a ball joint per skeleton joint and their
proxy shapes as geoms, and the robot camera on a mocap body. Player then poses
the people and the camera at any time from the recording.

Rendering choices that are not facts about the world live here: the classic
renderer's light colours and headlight, Filament's options, clip planes.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import screen_content
import world  # registers our USD schemas before any other pxr use
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel

# Filament switches to photometric lighting because lights have an intensity;
# the classic renderer uses the sun's diffuse colour and the headlight.
SUN_CLASSIC_DIFFUSE = "0.55 0.55 0.52"
HEADLIGHT = 'ambient="0.42 0.42 0.42" diffuse="0.30 0.30 0.30" specular="0 0 0"'
FILAMENT_OPTIONS = {
    "ao.enabled": 1,
    "bloom.enabled": 1,
    "bloom.strength": 0.05,
    "vignette.enabled": 1,
    "vignette.midpoint": 0.8,
}
FILAMENT_TEXT_OPTIONS = {"cg.tone_mapping": "aces", "ao.quality": "high"}
# Photometric lights add nothing to the classic renderer, which the sun and
# the headlight light.
DARK_LIGHT = 'diffuse="0 0 0" specular="0 0 0" castshadow="false"'
ENVIRONMENT_TEXTURE = (
    '<texture name="environment" type="cube" builtin="gradient" '
    'rgb1="1 0.98 0.95" rgb2="0.35 0.34 0.32" width="256" height="256"/>'
)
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


def _material(look: UsdShade.Material, textures: list[str]) -> str:
    name = look.GetPrim().GetName()
    shader = UsdShade.Shader(look.GetPrim().GetChild("Surface"))
    colour = _input(shader, "diffuseColor", Gf.Vec3f(0.5))
    attrs = [f'name="{name}"']
    layers = []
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
        attrs.append(f'emission="{scale[0]:.6g}"')
    elif emissive is not None and max(emissive) > 0:
        attrs.append(f'emission="{max(emissive) / max(max(colour), 1e-6):.6g}"')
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


def _bound_look(prim: Usd.Prim) -> str:
    look, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not look:
        raise ValueError(f"{prim.GetPath()} has no material; WorldWriter.bind one")
    return look.GetPrim().GetName()


def _lights(stage: Usd.Stage) -> list[str]:
    out = []
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        intensity = prim.GetAttribute("goodvision:photometric:intensity").Get()
        if prim.IsA(UsdLux.DistantLight):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            direction = matrix.TransformDir(Gf.Vec3d(0, 0, -1))
            out.append(
                f'<light directional="true" pos="0 0 40" dir="{_fmt(direction)}" '
                f'diffuse="{SUN_CLASSIC_DIFFUSE}" intensity="{intensity:g}" '
                'castshadow="false"/>'
            )
        elif prim.IsA(UsdLux.DomeLight):
            out.append(
                f'<light type="image" texture="environment" '
                f'intensity="{intensity:g}" {DARK_LIGHT}/>'
            )
        elif prim.IsA(UsdLux.SphereLight):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            position = matrix.ExtractTranslation()
            direction = matrix.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
            cone = UsdLux.ShapingAPI(prim).GetShapingConeAngleAttr().Get()
            out.append(
                f'<light type="spot" pos="{_fmt(position)}" dir="{_fmt(direction)}" '
                f'cutoff="{cone:g}" exponent="1" intensity="{intensity:g}" '
                f"{DARK_LIGHT}/>"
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


def compile_mjcf(stage: Usd.Stage) -> str:
    """MJCF text of the world, for MuJoCo's classic renderer and Filament."""
    textures: list[str] = []
    looks = [
        _material(UsdShade.Material(p), textures)
        for p in stage.GetPrimAtPath("/World/Looks").GetChildren()
    ]
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    layout = []
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        layout.append(
            _geom(
                prim,
                prim.GetName(),
                cache.GetLocalToWorldTransform(prim),
                _bound_look(prim),
            )
        )
    bodies = [_person(p) for p in stage.GetPrimAtPath("/World/People").GetChildren()]
    camera, near, far = _camera(stage)
    lower, upper = layout_bounds(stage)
    # MuJoCo's clip planes are fractions of the model extent; fix the extent
    # and give the camera's near and far distances in metres.
    extent = (upper - lower).GetLength() / 2
    centre = (lower + upper) / 2
    options = "\n    ".join(
        [
            f'<numeric name="filament.{k}" data="{v:g}"/>'
            for k, v in FILAMENT_OPTIONS.items()
        ]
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
    {nl.join(looks)}
  </asset>
  <default><geom contype="0" conaffinity="0" group="1"/></default>
  <worldbody>
    {nl.join(_lights(stage))}
    {nl.join(layout)}
    {nl.join(bodies)}
    {camera}
  </worldbody>
</mujoco>
"""


def load(world_path: Path, mjcf_out: Path | None = None):
    """Open a world and compile it; returns (stage, MjModel)."""
    import mujoco

    stage = world.open_world(world_path)
    xml = compile_mjcf(stage)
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
