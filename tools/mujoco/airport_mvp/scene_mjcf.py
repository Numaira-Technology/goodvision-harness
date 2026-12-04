"""Write a MuJoCo scene (MJCF) from layout.json and the people.

layout.json is the contract between whatever lays out a hall (today the seeded
generator; later a BIM or CAD import) and the renderers: named primitives with
a material each. This module is the only place that knows MJCF.

One scene serves both renderers. The classic renderer lights it with the
directional light and the headlight; Filament switches to photometric lighting
because some lights have an intensity, and adds the skylight-fed environment
light and the ceiling downlights, whose classic diffuse colour is zero.
"""

from __future__ import annotations

import math
from pathlib import Path

import materials
import people

LAYOUT_SCHEMA = "goodvision.sim.layout"
LAYOUT_VERSION = 1
# Nearest distance the cameras draw; the Go1 sees the floor from 0.4 m.
CAMERA_NEAR_M = 0.05
# Filament photometric lighting: candela for spots, lux for the others. The
# sun casts no shadow: the ceiling would shade the whole hall; contact shadows
# under people come from screen-space ambient occlusion.
SUN_LUX = 20000
ENVIRONMENT_LUX = 15000
DOWNLIGHT_CD = 60000
DOWNLIGHT_SPACING_M = 12.0
FILAMENT_OPTIONS = {
    "ao.enabled": 1,
    "bloom.enabled": 1,
    "bloom.strength": 0.05,
    "vignette.enabled": 1,
    "vignette.midpoint": 0.8,
}
FILAMENT_TEXT_OPTIONS = {"cg.tone_mapping": "aces", "ao.quality": "high"}


def _geom(obj: dict) -> str:
    x, y, z = obj["pos"]
    size = " ".join(f"{v:.3f}" for v in obj["size"])
    attrs = (
        f'name="{obj["name"]}" type="{obj["shape"]}" pos="{x:.3f} {y:.3f} {z:.3f}" '
        f'size="{size}" material="{obj["material"]}"'
    )
    if "rgba" in obj:
        attrs += f' rgba="{" ".join(f"{v:g}" for v in obj["rgba"])}"'
    if obj.get("yaw_deg"):
        attrs += f' euler="0 0 {obj["yaw_deg"]:g}"'
    return f"<geom {attrs}/>"


def _downlights(hall: dict) -> str:
    lights = []
    z = hall["height"] - 1.0
    x = -hall["length"] / 2 + DOWNLIGHT_SPACING_M / 2
    while x < hall["length"] / 2:
        y = DOWNLIGHT_SPACING_M / 2
        while y < hall["depth"]:
            lights.append(
                f'<light type="spot" pos="{x:.1f} {y:.1f} {z:.1f}" dir="0 0 -1" '
                f'cutoff="70" exponent="1" intensity="{DOWNLIGHT_CD}" '
                'diffuse="0 0 0" specular="0 0 0" castshadow="false"/>'
            )
            y += DOWNLIGHT_SPACING_M
        x += DOWNLIGHT_SPACING_M
    return "\n    ".join(lights)


def write_scene(
    layout: dict,
    actors: list[dict],
    out: Path,
    floor_textures: Path | None = None,
) -> Path:
    """Write out/scene.xml; floor_textures is fetch_textures.py's floor folder."""
    if (layout.get("schema"), layout.get("version")) != (LAYOUT_SCHEMA, LAYOUT_VERSION):
        raise ValueError(
            f"layout is {layout.get('schema')} v{layout.get('version')}; this "
            f"writer reads {LAYOUT_SCHEMA} v{LAYOUT_VERSION}"
        )
    hall = layout["hall"]
    length, depth, height = hall["length"], hall["depth"], hall["height"]
    geoms = "\n    ".join(_geom(o) for o in layout["objects"])
    bodies = "".join(
        people.humanoid_xml(
            a["name"], a["scale"], a["shirt"], a["trousers"], a["skin"],
            a.get("knife", False),
        )
        for a in actors
    )  # fmt: skip
    # MuJoCo's clip planes are fractions of the model extent, which the
    # compiler would otherwise take from the hall (about 200 m), clipping
    # everything nearer than 2 m. Fix the extent and set absolute distances.
    extent = math.hypot(length, depth, height) / 2
    near, far = CAMERA_NEAR_M / extent, (2 * extent + 10) / extent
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
    xml = f"""<mujoco model="{layout["name"]}">
  <statistic extent="{extent:.3f}" center="0 {depth / 2:.1f} {height / 2:.1f}"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.30 0.30 0.30" specular="0 0 0"/>
    <map znear="{near:.6g}" zfar="{far:.6g}"/>
    <quality shadowsize="4096" numslices="16" numstacks="8"/>
  </visual>
  <custom>
    {options}
  </custom>
  <asset>
    <texture name="environment" type="cube" builtin="gradient" rgb1="1 0.98 0.95" rgb2="0.35 0.34 0.32" width="256" height="256"/>
    {materials.mjcf_assets(floor_textures)}
  </asset>
  <default><geom contype="0" conaffinity="0" group="1"/></default>
  <worldbody>
    <light directional="true" pos="0 {depth / 2:.1f} 40" dir="0.3 0.4 -1" diffuse="0.55 0.55 0.52" intensity="{SUN_LUX}" castshadow="false"/>
    <light type="image" texture="environment" intensity="{ENVIRONMENT_LUX}" diffuse="0 0 0" specular="0 0 0" castshadow="false"/>
    {_downlights(hall)}
    {geoms}
    {bodies}
    <body name="robot_camera" mocap="true" pos="0 6 0.66">
      <camera name="front" fovy="90" xyaxes="0 -1 0 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scene.xml"
    path.write_text(xml)
    return path
