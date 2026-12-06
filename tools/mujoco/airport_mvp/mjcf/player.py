"""Poses a compiled world's people and robot camera at any time."""

from __future__ import annotations

import numpy as np
import world
from pxr import Gf, Usd, UsdGeom, UsdSkel

from .compile import CAMERA_BODY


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
