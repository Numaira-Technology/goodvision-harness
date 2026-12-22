"""Render-purpose UsdSkel meshes to native MuJoCo skins. Keep proxy geoms for rays."""

from __future__ import annotations

import numpy as np
import world
from pxr import UsdGeom, UsdSkel

from .geometry import fmt

# Native MuJoCo hides geom groups 3..5 by default, ray labels still see them.
PROXY_GROUP = 5


def skins(root):
    scope = root.GetChild("Appearance")
    if not scope:
        return
    skel = UsdSkel.Skeleton(root.GetChild("Skeleton"))
    joints = skel.GetJointsAttr().Get()
    bind = skel.GetBindTransformsAttr().Get()
    scale = UsdGeom.Xformable(root).GetOrderedXformOps()[2].Get()[0]
    actor = root.GetName()
    for prim in scope.GetChildren():
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get()) * scale
        faces = mesh.GetFaceVertexIndicesAttr().Get()
        uv = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()).copy()
        uv[:, 1] = 1 - uv[:, 1]
        binding = UsdSkel.BindingAPI(prim)
        ids = np.asarray(binding.GetJointIndicesPrimvar().Get()).reshape(len(pts), -1)
        weights = np.asarray(binding.GetJointWeightsPrimvar().Get()).reshape(ids.shape)
        bones = []
        for j in np.unique(ids):
            w = np.where(ids == j, weights, 0.0).sum(1)
            ids_used = np.flatnonzero(w > 0)
            if not len(ids_used):
                continue
            body = actor if j == 0 else actor + "_" + joints[int(j)].rsplit("/", 1)[-1]
            pos = bind[int(j)].ExtractTranslation() * scale
            bones.append(
                f'<bone body="{body}" bindpos="{fmt(pos)}" bindquat="1 0 0 0" '
                f'vertid="{" ".join(map(str, ids_used))}" '
                f'vertweight="{fmt(w[ids_used])}"/>'
            )
        material = world.bound_look(prim).GetPrim().GetName()
        yield (
            f'<skin name="{actor}_{prim.GetName()}" material="{material}" '
            f'vertex="{fmt(pts.ravel())}" texcoord="{fmt(uv.ravel())}" '
            f'face="{" ".join(map(str, faces))}">{"".join(bones)}</skin>'
        )
