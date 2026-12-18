"""One USD primitive description for WebGL instances and Go1 contacts.

What collides is recorded, not decided here: a Layout gprim with UsdPhysics
CollisionAPI, or a prim under /World/Colliders. This adapter only drops the
shapes a Go1 cannot reach.
"""

from __future__ import annotations

import math

import numpy as np
import screen_spill
import t1_derived
import world
from mjcf.geometry import primitive
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

# The Go1 XML reserves bit 1 for foot/ground contacts and group 3 for body
# collision geometry. Only the robot's group 3 may touch an obstacle.
OBSTACLE_BIT = 2
GO1_HEIGHT_M = 1.0
# One module per terminal: geometry it derives from part names (contacts for
# record_world, web for the viewer). Each gates itself on the names it needs,
# so neither caller asks which hall it was handed.
DERIVED = (t1_derived,)


def _shape(prim, matrix):
    """A gprim as a part: shape, half sizes, pose, and whether a Go1 reaches it."""
    kind, size, position, orientation = primitive(prim, matrix)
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
    return {
        "shape": kind,
        "size": size,
        "pos": list(position),
        "quat": [orientation.GetReal(), *orientation.GetImaginary()],
    }, position[2] - extent <= GO1_HEIGHT_M and position[2] + extent > 0


def parts(stage):
    """Every Layout gprim. "obstacle": it collides and a Go1 can reach it."""
    cache = UsdGeom.XformCache()
    seen = set()
    proxied = {
        world.collider_entity(prim)
        for prim in stage.GetPrimAtPath("/World/Colliders").GetChildren()
    }
    for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
        instance = world.instance_id(prim)
        if instance <= 0 or instance in seen:
            raise ValueError(f"Missing or duplicate instance ID at {prim.GetPath()}")
        seen.add(instance)
        shape, reachable = _shape(prim, cache.GetLocalToWorldTransform(prim))
        semantic = world.semantic_class(prim)
        solid = prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetPath() in proxied
        yield (
            prim,
            {
                "id": instance,
                "name": prim.GetName(),
                "class": semantic,
                **shape,
                "obstacle": solid and semantic not in {"ground", "floor"} and reachable,
            },
        )


def colliders(stage, entities):
    """Every /World/Colliders prim as a part of the entity it belongs to.

    entities: {Layout path: part}. A hull has "shape" mesh and its world
    "vertices" in place of a size.
    """
    cache = UsdGeom.XformCache()
    for prim in stage.GetPrimAtPath("/World/Colliders").GetChildren():
        entity = entities[world.collider_entity(prim)]
        matrix = cache.GetLocalToWorldTransform(prim)
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            centre = matrix.ExtractTranslation()
            # USD matrices act on row vectors: world = local @ basis + centre.
            basis = np.array([list(matrix.GetRow3(i)) for i in range(3)])
            # The same conservative sphere parts() gives the ellipsoid itself.
            extent = max(matrix.GetRow3(i).GetLength() for i in range(3))
            shape = {
                "shape": "mesh",
                "vertices": points @ basis + centre,
            }
            reachable = centre[2] - extent <= GO1_HEIGHT_M and centre[2] + extent > 0
        else:
            shape, reachable = _shape(prim, matrix)
        yield {
            "id": entity["id"],
            "name": prim.GetName(),
            "class": entity["class"],
            **shape,
            "obstacle": entity["class"] not in {"ground", "floor"} and reachable,
        }


def _support_surfaces(spec, instances):
    """Use finite USD slabs for a split deck, retaining the Go1 sole material.

    Group 5 supports feet (bit 1). Only group 4 counts towards obstacle
    contacts. Keep the reference plane for old unsplit and generated halls.
    """
    import mujoco

    if not any(p["name"] == "floor_apron_front" for _, p in instances):
        return
    surfaces = [p for _, p in instances if p["class"] in {"floor", "ground"}]
    if not any(p["name"] == "floor" for p in surfaces):
        raise ValueError("Incomplete recorded floor")
    plane = next(
        (
            g
            for g in spec.geoms
            if g.name == "floor" and g.type == mujoco.mjtGeom.mjGEOM_PLANE
        ),
        None,
    )
    contact = dict(
        contype=1, conaffinity=0, priority=1, condim=3, friction=[0.6, 0.005, 0.0001]
    )
    if plane is not None:
        contact.update(
            priority=plane.priority, condim=plane.condim, friction=plane.friction.copy()
        )
        spec.delete(plane)
    # The four foot sensors used to filter geom2="floor". Filter by the
    # static body's name instead so the sensors also see bridge crossings.
    deck = spec.worldbody.add_body(name="layout_support")
    for sensor in spec.sensors:
        if (
            sensor.type == mujoco.mjtSensor.mjSENS_CONTACT
            and sensor.reftype == mujoco.mjtObj.mjOBJ_GEOM
            and sensor.refname == "floor"
        ):
            sensor.reftype = mujoco.mjtObj.mjOBJ_BODY
            sensor.refname = deck.name
    for p in surfaces:
        deck.add_geom(
            name="support_" + p["name"],
            type=getattr(mujoco.mjtGeom, "mjGEOM_" + p["shape"].upper()),
            pos=p["pos"],
            quat=p["quat"],
            size=p["size"],
            group=5,
            userdata=[float(p["id"])],
            **contact,
        )


def add_obstacles(spec, stage):
    import mujoco

    for geom in spec.geoms:
        if geom.group == 3:
            geom.conaffinity |= OBSTACLE_BIT
    names = {}
    instances = list(parts(stage))
    _support_surfaces(spec, instances)
    own = [
        part
        for prim, part in instances
        if part["obstacle"] and prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    entities = {prim.GetPath(): part for prim, part in instances}
    for part in (*own, *colliders(stage, entities)):
        if not part["obstacle"]:
            continue
        name = "layout_" + part["name"]
        if part["shape"] == "mesh":
            # World coordinates, so the geom needs no pose. MuJoCo collides
            # with the convex hull of a mesh.
            spec.add_mesh(name=name, uservert=part["vertices"].ravel().tolist())
            shape = dict(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name)
        else:
            shape = dict(
                type=getattr(mujoco.mjtGeom, "mjGEOM_" + part["shape"].upper()),
                pos=part["pos"],
                quat=part["quat"],
                size=part["size"],
            )
        spec.worldbody.add_geom(
            name=name,
            contype=OBSTACLE_BIT,
            conaffinity=0,
            condim=3,
            group=4,
            userdata=[float(part["id"])],
            **shape,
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


def _join_desk_panels(by_name):
    """Meet adjacent risers halfway between recorded contact stations.

    Both renderers read the same local end heights. The physical envelope
    stays piecewise constant, including the flat accessible bay.
    """
    for name, foot in by_name.items():
        if "_pod_plinth_" not in name:
            continue
        prefix, station = name.rsplit("_", 1)
        panel = by_name.get(name.replace("_plinth_", "_panel_"))
        if panel is None or not station.isdecimal():
            continue

        def height(part):
            return part["pos"][2] + part["size"][2]

        dz = [
            round(
                (
                    height(by_name.get(f"{prefix}_{int(station) + step}", foot))
                    - height(foot)
                )
                / 2,
                6,
            )
            for step in (-1, 1)
        ]
        if any(dz):
            foot["join_z"] = [1, *dz]
            panel["join_z"] = [-1, *dz]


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
    meta = world.metadata(stage)
    by_name = {o["name"]: o for o in instances}
    _join_desk_panels(by_name)
    derived = {}
    for terminal in DERIVED:
        derived.update(terminal.web(by_name, meta))
    return {
        "parts": instances,
        **derived,
        "materials": materials,
        "daylight": world.daylight(stage),
        "spots": list(spots(stage)),
        "floor_bounds": screen_spill.departure_bounds(instances),
        "ceiling_spill": screen_spill.ceiling_spill(instances, materials, list(images)),
    }, list(images)
