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
from pathlib import Path

import world
from pxr import Usd, UsdGeom

from . import filament
from .bodies import person_body
from .geometry import batches, fmt, geom, layout_bounds
from .lights import HEADLIGHT, lights
from .looks import ambient_lux, layout_looks, looks
from .skins import skins

CAMERA_BODY = "robot_camera"
CAMERA_NAME = "front"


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
        f'xyaxes="{fmt(local.GetRow3(0))} {fmt(local.GetRow3(1))}"/></body>'
    )
    return xml, near, far


def compile_mjcf(
    stage: Usd.Stage, batch: bool = False, *, relative_to: Path | None = None
) -> str:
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
        meshes, batch_looks, layout, apart = batches(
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
            geom(prim, prim.GetName(), cache.GetLocalToWorldTransform(prim), look.name)
        )
    textures, materials_xml = [], []
    for look in used.values():
        t, m = look.xml(relative_to)
        textures += t
        materials_xml.append(m)
    ambient = ambient_lux(stage)
    people = stage.GetPrimAtPath("/World/People").GetChildren()
    bodies = [person_body(p) for p in people]
    skin_xml = "".join(xml for p in people for xml in skins(p))
    deformable = f"<deformable>{skin_xml}</deformable>" if skin_xml else ""
    camera, near, far = _camera(stage)
    lower, upper = layout_bounds(stage)
    # MuJoCo's clip planes are fractions of the model extent; fix the extent
    # and give the camera's near and far distances in metres.
    extent = (upper - lower).GetLength() / 2
    centre = (lower + upper) / 2
    metered = {
        **filament.FILAMENT_OPTIONS,
        "cg.exposure": filament.exposure_ev(ambient),
    }
    options = "\n    ".join(
        [f'<numeric name="filament.{k}" data="{v:g}"/>' for k, v in metered.items()]
        + [
            f'<text name="filament.{k}" data="{v}"/>'
            for k, v in filament.FILAMENT_TEXT_OPTIONS.items()
        ]
    )
    name = world.metadata(stage).get("goodvision:name", "world")
    nl = "\n    "
    return f"""<mujoco model="{name}">
  <!-- People are posed kinematically; bodies without geoms still need mass. -->
  <compiler boundmass="0.01" boundinertia="0.0001"/>
  <statistic extent="{extent:.3f}" center="{fmt(centre)}"/>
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
    {filament.ENVIRONMENT_TEXTURE}
    {nl.join(textures)}
    {nl.join(materials_xml)}
    {nl.join(meshes)}
  </asset>
  <default><geom contype="0" conaffinity="0" group="1"/></default>
  <worldbody>
    {nl.join(lights(stage, ambient))}
    {nl.join(layout)}
    {nl.join(bodies)}
    {camera}
  </worldbody>
  {deformable}
</mujoco>
"""


def load(world_path: Path, mjcf_out: Path | None = None, batch: bool = False):
    """Open a world and compile it; returns (stage, MjModel)."""
    import mujoco

    stage = world.open_world(world_path)
    if mjcf_out is not None:
        xml = compile_mjcf(stage, batch, relative_to=mjcf_out.resolve().parent)
        mjcf_out.parent.mkdir(parents=True, exist_ok=True)
        mjcf_out.write_text(xml, encoding="utf-8")
        return stage, mujoco.MjModel.from_xml_path(str(mjcf_out))
    return stage, mujoco.MjModel.from_xml_string(compile_mjcf(stage, batch))
