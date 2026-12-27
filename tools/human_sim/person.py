"""A physical person with the bones of the avatar: masses, joint ranges, strength.

Standing at zero with the arms hanging, facing -Y, left is +X, metres and
kilograms. Segment masses are de Leva's (1996) shares for men. Strength is what
a healthy adult reaches in a moment, so that no joint can throw the body around.
"""
# ruff: noqa: E501

import mujoco
import numpy as np

MASS = 75
#        name: axis, low, high (degrees), strength (N m), stiffness
FRONT, BACK = (-1, 0, 0), (1, 0, 0)  # Limb swings to the front or to the back.
SPINE = {
    "waist_bend": (BACK, -20, 60, 220, 700),
    "waist_side": ((0, 1, 0), -25, 25, 180, 700),
    "waist_turn": ((0, 0, 1), -30, 30, 120, 500),
    "chest_bend": (BACK, -20, 40, 200, 700),
    "chest_side": ((0, 1, 0), -20, 20, 160, 700),
    "chest_turn": ((0, 0, 1), -30, 30, 100, 500),
    "neck_bend": (BACK, -60, 50, 40, 90),
    "neck_side": ((0, 1, 0), -35, 35, 30, 90),
    "neck_turn": ((0, 0, 1), -70, 70, 20, 60),
}
LIMB = {
    "hip_bend": (FRONT, -20, 125, 220, 500),
    "hip_side": ((0, -1, 0), -25, 45, 150, 500),
    "hip_turn": ((0, 0, 1), -40, 45, 80, 300),
    "knee": (BACK, 0, 145, 230, 500),
    "ankle_bend": (FRONT, -50, 25, 150, 350),
    "ankle_side": ((0, 1, 0), -25, 25, 50, 200),
    "toe": (FRONT, -10, 60, 25, 30),
    "shoulder_bend": (FRONT, -50, 175, 90, 200),
    "shoulder_side": ((0, -1, 0), -30, 150, 80, 200),
    "shoulder_turn": ((0, 0, 1), -80, 80, 50, 120),
    "elbow": (FRONT, 0, 145, 75, 150),
    "forearm_turn": ((0, 0, 1), -85, 85, 15, 25),
    "wrist": (FRONT, -75, 75, 15, 25),
}
SOFT = 0.1  # Damping as a share of the stiffness, in seconds.


def build(rest, obstacle=None):
    """MjModel; rest: avatar joint -> xyz; obstacle: (centre, half size, kg)."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 5
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.quality.shadowsize = 4096
    spec.compiler.degree = False
    ground = spec.worldbody
    tile = spec.add_texture(
        name="tile", type=mujoco.mjtTexture.mjTEXTURE_2D, width=300, height=300,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.62, 0.62, 0.6], markrgb=[0.5, 0.5, 0.48],
    )  # fmt: skip
    mat = spec.add_material(name="tile", texrepeat=[1.25, 1.25], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tile.name
    ground.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1],
        material="tile", friction=[0.7, 0.01, 0.001],
    )  # fmt: skip
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=128, height=128,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.85, 0.88, 0.92], rgb2=[0.6, 0.64, 0.7],
    )  # fmt: skip
    ground.add_light(pos=[1.5, -1, 5], dir=[-0.3, 0.1, -1], castshadow=True)
    if obstacle:
        at, half, kg = obstacle
        box = ground.add_body(name="obstacle", pos=at)
        box.add_freejoint()
        box.add_geom(
            name="obstacle", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=kg,
            rgba=[0.75, 0.25, 0.2, 1], friction=[0.8, 0.01, 0.001],
        )  # fmt: skip

    skin = {
        "C": [0.85, 0.85, 0.88, 1],
        "L": [0.95, 0.6, 0.15, 1],
        "R": [0.2, 0.45, 0.85, 1],
    }

    def part(up, name, at, share, shapes, joints, side="C"):
        """One body; at is relative to its parent's place, all axes parallel."""
        b = up.add_body(name=name, pos=at)
        if joints is None:
            b.add_freejoint(name="root")
        for j in joints or ():
            axis, low, high, power, stiff = (SPINE | LIMB)[j]
            if side == "R" and not axis[0]:
                axis = tuple(-a for a in axis)  # Mirrored: + is outwards on both.
            label = j if side == "C" else f"{side}_{j}"
            b.add_joint(
                name=label, axis=axis, range=np.radians([low, high]), limited=True,
                damping=0.5, armature=0.01, solref_limit=[0.02, 1],
            )  # fmt: skip
            a = spec.add_actuator(
                name=label, target=label, trntype=mujoco.mjtTrn.mjTRN_JOINT
            )
            a.gainprm[0] = stiff
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            a.biasprm[1:3] = -stiff, -SOFT * stiff
            a.forcelimited, a.forcerange = True, [-power, power]
        weight = sum(s[0] for s in shapes)
        for k, (w, kind, size, geo) in enumerate(shapes):
            g = b.add_geom(name=f"{name}{k}", type=kind, rgba=skin[side])
            g.mass = MASS * share * w / weight
            g.friction = [0.7, 0.01, 0.001]
            g.solref = [0.012, 1]  # Flesh gives way a little.
            if kind == CAP:
                g.fromto, g.size = geo, [size, 0, 0]
            else:
                g.pos, g.size = geo, size
        return b

    CAP, BOX = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_BOX
    BALL = mujoco.mjtGeom.mjGEOM_SPHERE
    r = {k: np.array(v) for k, v in rest.items()}
    hub = r["Pelvis"]
    pelvis = part(ground, "pelvis", hub, 0.1117, [(1, CAP, 0.105, [-0.07, 0, 0.03, 0.07, 0, 0.03])], None)  # fmt: skip
    belly = part(pelvis, "belly", r["Spine"] - hub, 0.1633,
                 [(1, CAP, 0.11, [-0.05, -0.01, 0.06, 0.05, -0.01, 0.06])],
                 ["waist_bend", "waist_side", "waist_turn"])  # fmt: skip
    chest = part(belly, "chest", r["Spine1"] - r["Spine"], 0.1596,
                 [(2, CAP, 0.12, [-0.07, -0.01, 0.1, 0.07, -0.01, 0.1]),
                  (1, CAP, 0.07, [-0.13, 0, 0.24, 0.13, 0, 0.24])],
                 ["chest_bend", "chest_side", "chest_turn"])  # fmt: skip
    part(chest, "head", r["Neck"] - r["Spine1"], 0.0694,
         [(1, CAP, 0.05, [0, 0.0, 0.0, 0, -0.01, 0.06]), (6, BALL, [0.1, 0, 0], [0, -0.025, 0.15])],
         ["neck_bend", "neck_side", "neck_turn"])  # fmt: skip
    for s, sign in ("L", 1), ("R", -1):
        span = lambda a, b, s=s: float(np.linalg.norm(r[f"{s} {a}"] - r[f"{s} {b}"]))  # noqa: E731
        up, low = span("UpperArm", "Forearm"), span("Forearm", "Hand")
        arm = part(chest, f"{s}_arm", r[f"{s} UpperArm"] - r["Spine1"], 0.0271,
                   [(1, CAP, 0.045, [0, 0, -0.03, 0, 0, -up])],
                   ["shoulder_bend", "shoulder_side", "shoulder_turn"], s)  # fmt: skip
        fore = part(arm, f"{s}_forearm", [0, 0, -up], 0.0162,
                    [(1, CAP, 0.037, [0, 0, -0.02, 0, 0, -low])], ["elbow", "forearm_turn"], s)  # fmt: skip
        part(fore, f"{s}_hand", [0, 0, -low], 0.0061,
             [(1, BOX, [0.015, 0.042, 0.08], [0, 0, -0.09])], ["wrist"], s)  # fmt: skip
        thigh_, shin_ = span("Thigh", "Calf"), span("Calf", "Foot")
        thigh = part(pelvis, f"{s}_thigh", r[f"{s} Thigh"] - hub, 0.1416,
                     [(1, CAP, 0.072, [0, 0, -0.06, 0, 0, -thigh_ + 0.03])],
                     ["hip_bend", "hip_side", "hip_turn"], s)  # fmt: skip
        shin = part(thigh, f"{s}_shin", [0, 0, -thigh_], 0.0433,
                    [(1, CAP, 0.05, [0, 0, 0, 0, 0, -shin_ + 0.02])], ["knee"], s)  # fmt: skip
        sole = r[f"{s} Foot"][2]
        foot = part(shin, f"{s}_foot", [0, 0, -shin_], 0.0107,
                    [(1, BOX, [0.042, 0.1, 0.03], [0.01 * sign, -0.035, -sole + 0.03])],
                    ["ankle_bend", "ankle_side"], s)  # fmt: skip
        part(foot, f"{s}_toes", [0.01 * sign, -0.135, -sole + 0.015], 0.003,
             [(1, BOX, [0.042, 0.035, 0.015], [0, -0.035, 0])], ["toe"], s)  # fmt: skip
        for a, b in (("chest", f"{s}_arm"), ("chest", f"{s}_forearm"), ("belly", f"{s}_thigh"),
                     (f"{s}_shin", f"{s}_toes"), (f"{s}_arm", f"{s}_hand")):  # fmt: skip
            spec.add_exclude(bodyname1=a, bodyname2=b)
    spec.add_exclude(bodyname1="pelvis", bodyname2="chest")
    spec.add_exclude(bodyname1="belly", bodyname2="head")
    spec.add_exclude(bodyname1="L_thigh", bodyname2="R_thigh")
    return spec.compile()


# Avatar joint -> body whose origin it is, and how much it matters.
FOLLOW = {
    "Pelvis": ("pelvis", 1), "Spine1": ("chest", 1), "Neck": ("head", 1),
}  # fmt: skip
for _s in "LR":
    FOLLOW |= {
        f"{_s} UpperArm": (f"{_s}_arm", 1), f"{_s} Forearm": (f"{_s}_forearm", 1),
        f"{_s} Hand": (f"{_s}_hand", 1), f"{_s} Thigh": (f"{_s}_thigh", 1),
        f"{_s} Calf": (f"{_s}_shin", 1), f"{_s} Foot": (f"{_s}_foot", 3),
        f"{_s} Toe0": (f"{_s}_toes", 3),
    }  # fmt: skip


def fit(model, names, path):
    """Joint angles that put the bodies where the avatar's joints are: [frame, nq]."""
    data = mujoco.MjData(model)
    names = list(names)
    items = [(names.index(k), model.body(b).id, w) for k, (b, w) in FOLLOW.items()]
    lead = model.joint("root").qposadr[0]
    dof = model.joint("root").dofadr[0]
    n = dof + 6 + model.nu
    low, high = model.jnt_range[-model.nu :].T
    q = data.qpos.copy()
    out, off = [], []
    for k, frame in enumerate(path):
        for _ in range(400 if k == 0 else 8):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            rows, gaps = [], []
            for i, b, w in items:
                jac = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, jac, None, b)
                rows.append(w * jac[:, dof:n])
                gaps.append(w * (frame[i] - data.xpos[b]))
            rows, gaps = np.concatenate(rows), np.concatenate(gaps)
            keep = 0.03 * np.eye(n - dof)
            keep[:6, :6] = 0.001 * np.eye(6)
            pull = np.concatenate([np.zeros(6), -0.03 * q[lead + 7 :]]) * 0.3
            step = np.linalg.lstsq(
                np.vstack([rows, keep]), np.concatenate([gaps, pull]), rcond=None
            )[0]
            move = np.zeros(model.nv)
            move[dof:n] = np.clip(step, -0.05, 0.05) if k == 0 else step
            mujoco.mj_integratePos(model, q, move, 1)
            q[lead + 7 :] = np.clip(q[lead + 7 :], low, high)
        out.append(q.copy())
        off.append(np.abs(gaps).max())
    print("fit: largest gap, cm, median", round(100 * float(np.median(off)), 1))
    return np.array(out)
