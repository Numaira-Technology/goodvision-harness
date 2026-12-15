"""One USD primitive description for WebGL instances and Go1 contacts."""

from __future__ import annotations

import math

import world
from mjcf.geometry import primitive
from pxr import Gf, UsdGeom, UsdLux

# The Go1 XML reserves bit 1 for foot/ground contacts and group 3 for body
# collision geometry. Only the robot's group 3 may touch an obstacle.
OBSTACLE_BIT = 2
GO1_HEIGHT_M = 1.0


def parts(stage):
    cache = UsdGeom.XformCache()
    seen = set()
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        instance = world.instance_id(prim)
        if instance <= 0 or instance in seen:
            raise ValueError(f"Missing or duplicate instance ID at {prim.GetPath()}")
        seen.add(instance)
        matrix = cache.GetLocalToWorldTransform(prim)
        kind, size, position, orientation = primitive(prim, matrix)
        semantic = world.semantic_class(prim)
        if kind == "box":
            # The basis rows of the USD matrix include local scale.
            extent = sum(
                abs(matrix[i][2]) * size[i] / matrix.GetRow3(i).GetLength()
                for i in range(3)
            )
        elif kind == "cylinder":
            vertical = abs(matrix[2][2]) / matrix.GetRow3(2).GetLength()
            extent = size[1] * vertical + size[0] * math.sqrt(max(0.0, 1 - vertical**2))
        elif kind in ("sphere", "ellipsoid"):
            extent = max(size)  # conservative broad phase
        else:
            raise ValueError(f"Unsupported static layout shape at {prim.GetPath()}")
        yield (
            prim,
            {
                "id": instance,
                "name": prim.GetName(),
                "class": semantic,
                "shape": kind,
                "size": size,
                "pos": list(position),
                "quat": [orientation.GetReal(), *orientation.GetImaginary()],
                "obstacle": semantic not in {"ground", "floor"}
                and position[2] - extent <= GO1_HEIGHT_M
                and position[2] + extent > 0,
            },
        )


def add_obstacles(spec, stage):
    import mujoco

    for geom in spec.geoms:
        if geom.group == 3:
            geom.conaffinity |= OBSTACLE_BIT
    names = {}
    for _, part in parts(stage):
        if not part["obstacle"]:
            continue
        name = "layout_" + part["name"]
        spec.worldbody.add_geom(
            name=name,
            type=getattr(mujoco.mjtGeom, "mjGEOM_" + part["shape"].upper()),
            pos=part["pos"],
            quat=part["quat"],
            size=part["size"],
            contype=OBSTACLE_BIT,
            conaffinity=0,
            condim=3,
            group=4,
            userdata=[float(part["id"])],
        )
        names[name] = part["id"]
    return names


def spots(stage):
    """USD spotlights with world-space directions and photometric units."""
    cache = UsdGeom.XformCache()
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        if not prim.IsA(UsdLux.SphereLight):
            continue
        transform = cache.GetLocalToWorldTransform(prim)
        aim = transform.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
        yield {
            "pos": list(transform.ExtractTranslation()),
            "aim": list(aim),
            "cd": prim.GetAttribute("goodvision:photometric:intensity").Get(),
            "half": UsdLux.ShapingAPI(prim).GetShapingConeAngleAttr().Get(),
            "temp": UsdLux.SphereLight(prim).GetColorTemperatureAttr().Get(),
        }


def web_layout(stage):
    """Serialise bound looks once. Keep the ID and geometry on every instance."""
    instances, materials, images = [], {}, {}
    for prim, part in parts(stage):
        material = world.bound_look(prim)
        key = material.GetPrim().GetName()
        if key not in materials:
            look = world.read_look(material)
            maps = {}
            for role, path in look.textures.items():
                maps[role] = images.setdefault(path, len(images))
            nits = 0
            if "emissiveColor" in look.textures:
                rgb = world.image_mean_linear(look.textures["emissiveColor"])
                nits = max(look.glow) / max(1e-6, max(rgb))
            materials[key] = {
                "screen_nits": nits,
                "rgb": look.rgb,
                "opacity": look.opacity,
                "metallic": look.metallic,
                "roughness": look.roughness,
                "glow": look.glow,
                "maps": maps,
                "tiling": look.tiling,
            }
        part["material"] = key
        if "emissiveColor" in materials[key]["maps"]:
            # WorldWriter.screen_box stores the front (-Y) quad third.
            uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").ComputeFlattened()
            part["u"] = [uv[8][0], uv[9][0]]
        baked = prim.GetAttribute("goodvision:light:indirect")
        if baked:
            part["indirect"] = baked.Get()
        instances.append(part)
    if not any(obj["name"] == "floor" for obj in instances):
        raise ValueError("The WebGL pilot needs a recorded hall with a floor")
    return {
        "parts": instances,
        "materials": materials,
        "daylight": world.daylight(stage),
        "spots": list(spots(stage)),
    }, list(images)
