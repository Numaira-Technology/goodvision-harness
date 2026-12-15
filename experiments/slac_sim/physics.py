"""Multi-arm rigid-body contact simulation. No welds, no shell teleport after reset."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from cell import (
    DT,
    ENDS,
    KD,
    KP,
    NAMES,
    PAD_OFFSET,
    PAD_SIZE,
    TCP,
    TOTAL,
    fixture,
    interpolate,
    start,
    vec,
    within,
)
from rig import arm_for, parts
from scipy.spatial.transform import Rotation


def make_model(c):
    add = ET.SubElement
    root = ET.Element("mujoco", model=c.get("arm", "piper") + "_SLAC")
    add(
        root,
        "compiler",
        angle="radian",
        inertiafromgeom="false",
    )
    add(
        root,
        "option",
        timestep=str(DT),
        integrator="implicitfast",
        cone="elliptic",
        impratio="10",
        iterations="60",
        tolerance="1e-10",
    )
    assets = add(root, "asset")
    world = add(root, "worldbody")
    for name, pos, dim in fixture(c):
        add(
            world,
            "geom",
            name=name,
            type="box",
            size=vec(np.array(dim) / 2),
            pos=vec(pos),
            friction=".4 .002 .0001",
        )
    limbs = {
        "base_link": add(
            world, "body", name="base_link", pos=vec([0, 0, c["base_mm"] * 0.001])
        )
    }
    body_data, joints = parts(c)
    drives = add(root, "actuator")
    pairs = add(root, "contact")
    # Exclude paired castings around coincident joint axes.
    exclusions = [("base_link", "link1")]
    if c.get("arm", "piper") == "piper":
        exclusions.extend([("base_link", "link2"), ("link3", "link5")])
    for a, b in exclusions:
        add(pairs, "exclude", body1=a, body2=b)
    i = -1
    for parent, child, xyz, rpy, axis, lo, hi, cap in joints:
        body = limbs[child] = add(
            limbs[parent],
            "body",
            name=child,
            pos=vec(xyz),
            quat=vec(Rotation.from_euler("xyz", rpy).as_quat(scalar_first=True)),
            gravcomp="1",
        )
        if axis is None:
            continue
        i += 1
        name = NAMES[i]
        span = vec([lo, hi])
        add(
            body,
            "joint",
            name=name,
            axis=vec(axis),
            type="hinge" if i < 6 else "slide",
            range=span,
            armature=".01" if i < 3 else ".002",
        )
        add(
            drives,
            "position",
            name=name,
            joint=name,
            kp=str(KP[i] * (c.get("kp_scale", 1) if i < 6 else 1)),
            kv=str(KD[i] * (c.get("kd_scale", 1) if i < 6 else 1)),
            ctrlrange=span,
            forcerange=vec([-cap, cap]),
        )
    for link, body in limbs.items():
        (mass, pos, inertia), meshfile = body_data[link]
        add(body, "inertial", pos=pos, mass=mass, fullinertia=inertia)
        add(assets, "mesh", name=link, file=str(meshfile))
        finger = link in ("link7", "link8")
        add(
            body,
            "geom",
            name=link,
            type="mesh",
            mesh=link,
            **({"contype": "0", "conaffinity": "0"} if finger else {}),
        )
        if finger:
            add(
                body,
                "geom",
                name="pad" + link[-1],
                type="box",
                size=vec(np.array(PAD_SIZE) / 2),
                pos=vec(PAD_OFFSET),
                friction=f"{c['pad_mu']} .002 .0001",
                priority="2",
                condim="4",
                solref=".003 1",
                solimp=".95 .99 .001",
            )
            add(
                body,
                "geom",
                name="back" + link[-1],
                type="box",
                pos="0 -.043 .012",
                size=".014 .023 .006",
            )
    add(limbs["gripper_base"], "site", name="tcp", pos=vec([0, 0, TCP]), size=".001")
    if "job" in c:
        from stations import components, part_name, slots

        for i, offset in enumerate(slots(c)):
            name = part_name(i)
            origin = start(c)
            origin[0] += offset / 1000
            obj = add(world, "body", name=name, pos=vec(origin))
            add(obj, "freejoint")
            # Uniform density per composite box; geoms describe a single rigid load.
            pieces = components(c)
            v = np.array([np.prod(dims) for _, _, dims in pieces], float)
            masses = v / v.sum() * c["mass_g"] * 0.001
            centers = np.array([xyz for _, xyz, _ in pieces]) * 0.001
            com = np.average(centers, axis=0, weights=masses)
            diag = np.zeros(3)
            for j, (_, _xyz, dims) in enumerate(pieces):
                size = np.array(dims, float) / 1000
                r = centers[j] - com
                diag += masses[j] * ((sum(size**2) - size**2) / 12 + (r @ r) - r**2)
                add(
                    obj,
                    "geom",
                    type="box",
                    name=name + ("_grip" if j else ""),
                    size=vec(size / 2),
                    pos=vec(centers[j]),
                    friction=".4 .002 .0001",
                    solref=".004 1",
                )
            add(
                obj,
                "inertial",
                pos=vec(com),
                mass=str(sum(masses)),
                diaginertia=vec(diag),
            )
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    shell = add(world, "body", name="shell", pos=vec(start(c)))
    add(shell, "freejoint")
    size = np.array(c["shell_mm"]) * 0.001
    mass = c["mass_g"] * 0.001
    add(
        shell,
        "inertial",
        pos="0 0 0",
        mass=str(mass),
        diaginertia=vec(mass / 12 * (np.sum(size**2) - size**2)),
    )
    add(
        shell,
        "geom",
        type="box",
        name="shell",
        size=vec(size / 2),
        friction=".4 .002 .0001",
        solref=".004 1",
    )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def run(c, commands, trace=False, *, joints=False):
    m = make_model(c)
    d = mj.MjData(m)
    d.qpos[:8] = commands[0]
    d.ctrl[:] = commands[0]
    mj.mj_forward(m, d)
    names = [m.geom(i).name for i in range(m.ngeom)]
    robot = {
        n for n in names if n.startswith(("link", "pad", "back", "gripper", "base"))
    }
    ids = [
        m.body(k).id
        for k in [
            "base_link",
            "link1",
            "link2",
            "link3",
            "link4",
            "link5",
            "link6",
            "gripper_base",
            "link7",
            "link8",
            "shell",
        ]
    ]
    xy = np.array(c["drop_mm"])
    z0 = c["shell_mm"][2] / 2
    collisions = set()
    maximum = -1.0
    cross_min = np.inf
    grip_steps = 0
    peak_force = 0
    stable = True
    frames = []
    joint_margin = np.inf
    speed_peak = np.zeros(8)
    peak_tau = np.zeros(6)
    F = np.empty(6)
    # Measure in the moving gripper frame. X and Z are tangent to the pads.
    tool = d.body("gripper_base")
    slip_ref = None
    slip_peak = 0.0
    lost_grip = False
    missing = 0
    held_peak = 0.0
    ended_on_target = True
    for step in range(round(TOTAL / DT) + 1):
        t = round(step * DT, 6)
        d.ctrl[:] = interpolate(commands, t)
        # State d.xpos and the contacts refer to the beginning of this step.
        sample = trace and step % 20 == 0
        if sample and joints:
            angles = np.rad2deg(d.qpos[:6]).round(3).tolist()
        mj.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)) or abs(d.time - (t + DT)) > 1e-5:
            raise RuntimeError("仿真状态异常")
        grip = set()
        normal = 0
        on_goal = False
        for ci, con in enumerate(d.contact):
            aa, bb = map(names.__getitem__, con.geom)
            if "shell" in (aa, bb):
                other = aa if bb == "shell" else bb
                if other.startswith("pad"):
                    grip.add(other)
                    mj.mj_contactForce(m, d, ci, F)
                    normal += F[0]
                elif other == "target":
                    on_goal = True
                elif other != "tray":
                    collisions.add(other + " / shell")
            elif aa in robot or bb in robot:
                collisions.add(aa + " / " + bb)
        pos = d.xpos[ids[-1]] * 1000
        quat = d.xquat[ids[-1]]
        delta = pos[2] - z0
        maximum = max(delta, maximum)
        if ENDS[3] <= t <= ENDS[4]:
            cross_min = min(delta, cross_min)
            grip_steps += int(len(grip) == 2)
        slip_now = None
        if ENDS[2] <= t <= ENDS[5]:
            if len(grip) == 2:
                if not lost_grip:
                    relative = tool.xmat.reshape(3, 3).T @ (d.xpos[ids[-1]] - tool.xpos)
                    if slip_ref is None:
                        slip_ref = relative.copy()
                    displacement = (relative - slip_ref) * 1000
                    slip_now = round(
                        float(np.hypot(displacement[0], displacement[2])), 4
                    )
                    slip_peak = max(slip_peak, slip_now)
                    if t <= ENDS[4]:
                        held_peak = max(held_peak, delta)
                missing = 0
            elif slip_ref is not None:
                missing += 1
                if missing * DT >= 0.01:
                    lost_grip = True
        peak_force = max(peak_force, normal)
        joint_margin = min(
            joint_margin,
            np.min(m.jnt_range[:6, 1] - d.qpos[:6]),
            np.min(d.qpos[:6] - m.jnt_range[:6, 0]),
        )
        speed_peak = np.maximum(speed_peak, np.abs(d.qvel[:8]))
        peak_tau = np.maximum(peak_tau, np.abs(d.actuator_force[:6]))
        err = np.linalg.norm(pos[:2] - xy)
        angle = np.rad2deg(2 * np.arccos(min(abs(quat[0]), 1.0)))
        if t >= TOTAL - 0.25:
            ended_on_target &= bool(on_goal and not grip)
            stable &= bool(
                within(c, err, delta, angle)
                and not grip
                and on_goal
                and np.linalg.norm(d.qvel[8:11]) < 0.005
                and np.linalg.norm(d.qvel[11:]) < 0.1
            )
        if sample:
            frames.append(
                [
                    round(t, 3),
                    round(float(delta), 3),
                    round(float(normal), 3),
                    len(grip),
                    np.c_[d.xpos[ids], d.xquat[ids]].round(7).tolist(),
                    d.site("tcp").xpos.round(6).tolist(),
                ]
            )
            if joints:
                frames[-1].extend([angles, slip_now])
    hold = grip_steps / (round((ENDS[4] - ENDS[3]) / DT) + 1)
    reasons = []
    if collisions:
        reasons.append("发生干涉")
    if joint_margin < 0:
        reasons.append("关节超限")
    if np.any(speed_peak > np.array([*[j[-1] for j in arm_for(c)["joints"]], 1, 1])):
        reasons.append("速度超限")
    lifted = bool(held_peak >= c["lift_mm"] * 0.9)
    if slip_ref is None:
        slip_state = "未夹住"
    elif lost_grip:
        slip_state = "中途脱落" if lifted else "滑脱"
    elif slip_peak > 2:
        slip_state = "明显滑移"
    else:
        slip_state = "未明显滑移"
    if slip_state != "未明显滑移":
        reasons.append(slip_state)
    if not lifted:
        reasons.append("未充分提起")
    if cross_min < c["lift_mm"] * 0.8 or hold < 0.99:
        reasons.append("横移失稳")
    if not stable:
        reasons.append("落位未达标")
    measures = dict(
        passed=not reasons,
        reason="、".join(reasons) or "通过",
        lift_mm=maximum,
        lifted=lifted,
        held_peak_mm=held_peak,
        slipped=slip_state in ("滑脱", "中途脱落", "明显滑移"),
        slip_state=slip_state,
        slip_mm=slip_peak if slip_ref is not None else None,
        released_on_target=ended_on_target,
        placed=stable,
        placement_error_mm=err if ended_on_target else None,
        carry_min_mm=cross_min,
        contact_ratio=hold,
        xy_mm=err,
        angle_deg=angle,
        peak_pair_N=peak_force,
        joint_margin_deg=np.rad2deg(joint_margin),
        peak_drive_Nm=peak_tau.max(),
        collisions=sorted(collisions),
    )
    return {
        k: round(float(v), 4) if isinstance(v, (np.floating, float)) else v
        for k, v in measures.items()
    }, frames
