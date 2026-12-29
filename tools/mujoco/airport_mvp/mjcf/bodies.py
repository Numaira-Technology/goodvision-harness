"""People as MuJoCo body trees: a ball joint per skeleton joint, the proxy
shapes as geoms."""

from __future__ import annotations

import world
from pxr import Gf, Usd, UsdGeom, UsdSkel

from .geometry import fmt, geom
from .skins import PROXY_GROUP


def person_body(root: Usd.Prim) -> str:
    """Body tree from the skeleton, proxies as geoms; scale baked into sizes."""
    name = root.GetName()
    scale = UsdGeom.Xformable(root).GetOrderedXformOps()[2].Get()[0]
    skel = UsdSkel.Skeleton(root.GetChild("Skeleton"))
    joints = list(skel.GetJointsAttr().Get())
    rest = skel.GetRestTransformsAttr().Get()
    bind = skel.GetBindTransformsAttr().Get()
    geoms: dict[int, list[str]] = {i: [] for i in range(len(joints))}
    group = PROXY_GROUP if root.GetChild("Appearance") else None
    for prim in root.GetChildren():
        binding = UsdSkel.BindingAPI(prim)
        if not prim.HasAPI(UsdSkel.BindingAPI) or prim.IsA(UsdSkel.Skeleton):
            continue
        index = binding.GetJointIndicesPrimvar().Get()[0]
        local = (
            UsdGeom.Xformable(prim).GetLocalTransformation() * bind[index].GetInverse()
        )
        geoms[index].append(
            geom(
                prim,
                f"{name}_{prim.GetName()}",
                local,
                world.bound_look(prim).GetPrim().GetName(),
                scale,
                group=group,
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
            f'<body name="{name}_{joint}" pos="{fmt(offset)}">'
            f'<joint name="{name}_{joint}" type="ball"/>{inner}</body>'
        )

    root_inner = "".join(geoms[0]) + "".join(body(c) for c in children[0])
    return f'<body name="{name}"><freejoint name="{name}_root"/>{root_inner}</body>'
