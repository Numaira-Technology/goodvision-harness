"""USD gprims as MuJoCo geoms, and the static layout batched into meshes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import world
from pxr import Gf, Usd, UsdGeom

if TYPE_CHECKING:
    from .looks import MjMaterial

# Static batching: the layout's opaque, untextured geoms are merged into one
# mesh per look, with colours rounded to BATCH_COLOUR_STEP (linear) so that
# looks differing only by a hair share a mesh. Filament's cost is per
# renderable, not per pixel (2026-12-06, seed 7, 960x540: 12155 geoms drew in
# 51 ms, 51 ms at 320x180, 14 ms with 2691 geoms; batched, 22 ms). Cutting the
# meshes on a grid so the view culls them was slower (40 m: 28 ms, 20 m: 33).
BATCH_SLICES = 16  # around a cylinder or an ellipsoid, as MuJoCo draws them
BATCH_STACKS = 8


def fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _pose(matrix: Gf.Matrix4d) -> tuple[Gf.Vec3d, Gf.Quatd, list[float]]:
    """Translation, rotation and axis scales of a row-vector world matrix."""
    rows = [Gf.Vec3d(matrix.GetRow3(i)) for i in range(3)]
    scales = [r.GetLength() for r in rows]
    rotation = Gf.Matrix3d(
        *(c for r, s in zip(rows, scales, strict=True) for c in r / s)
    )
    return matrix.ExtractTranslation(), rotation.ExtractRotation().GetQuat(), scales


def _quat_text(q) -> str:
    return fmt([q.GetReal(), *q.GetImaginary()])


def geom(
    prim: Usd.Prim,
    name: str,
    matrix: Gf.Matrix4d,
    material: str,
    scale: float = 1.0,
    *,
    group: int | None = None,
) -> str:
    kind, size, position, rotation = primitive(prim, matrix, scale)
    group_attr = f' group="{group}"' if group is not None else ""
    return (
        f'<geom name="{name}" type="{kind}"{group_attr} pos="{fmt(position)}" '
        f'quat="{_quat_text(rotation)}" size="{fmt(size)}" material="{material}"/>'
    )


def primitive(prim: Usd.Prim, matrix: Gf.Matrix4d, scale: float = 1.0):
    """Shape, half sizes, position and orientation shared by all observers."""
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
    return kind, size, position, rotation


def batches(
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


def layout_bounds(stage: Usd.Stage) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    """Lower and upper corners of the static layout, in metres."""
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        .ComputeWorldBound(stage.GetPrimAtPath("/World/Layout"))
        .ComputeAlignedRange()
    )
    return bounds.GetMin(), bounds.GetMax()
