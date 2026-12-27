"""Walk, trip over a real object and fall, all by forces.

Until the foot hits the object, a bounded push on the pelvis helps the walk to
keep its balance (walking unaided needs a learned controller). That help ends
at the hit; from then on only gravity, contacts and the person's own limited
strength act. The reactions are rules on what the body feels: where it leans,
how fast it goes and which foot is caught.
"""

from dataclasses import dataclass
from itertools import pairwise

import mujoco
import numpy as np
from person import SOFT, build, fit

RATE = 60  # Frames a second of the reference and of what is kept.
FADE = 0.03
GROUNDED = {"chest", "belly", "pelvis", "thigh", "shin"}


@dataclass
class Fall:
    name: str
    clip: str = "35_01"
    side: str = "L"  # The foot that is caught.
    swing: float = 0.5  # Where in its swing, 0 is toe-off and 1 is heel strike.
    height: float = 0.12  # Of the object, metres.
    kilos: float = 14.0
    delay: float = 0.12  # Seconds from the hit to the first reaction.
    step: float = 0.7  # How far the thigh comes forward to save him, radians.
    reach: float = 0.35  # How far in front of the shoulders the hands go, radians.
    twist: float = 0.0  # Turns to one side while falling, radians.
    tone: float = 1.0  # Strength of the reaction.
    after: float = 2.6  # Seconds to go on after the hit.


def swings(toe, side_speed=0.5):
    """(first, last) frame of every swing of one foot, from its toe's path."""
    speed = np.linalg.norm(np.gradient(toe[:, :2], axis=0), axis=1) * RATE
    fast = speed > side_speed
    edge = np.flatnonzero(np.diff(fast.astype(int)))
    runs = [(a, b) for a, b in pairwise(edge) if fast[a + 1]]
    return [(a, b) for a, b in runs if b - a > 0.2 * RATE]


def rotvec(quat):
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, quat, 1)
    return v


def simulate(walks, fall, trace=False):
    names = list(walks["names"])
    rest = dict(zip(names, walks["rest"], strict=True))
    path = walks[fall.clip]
    s, o = fall.side, "R" if fall.side == "L" else "L"
    toe = path[:, names.index(f"{s} Toe0")]
    chosen = [r for r in swings(toe) if r[0] > 0.55 * RATE]
    if not chosen:
        raise ValueError("the clip has no swing late enough")
    first, last = chosen[0]
    hit = round(first + fall.swing * (last - first))
    # The front of the shoe is 7 cm ahead of the toe joint; he walks to -Y.
    half = [0.11, 0.12, fall.height / 2]
    place = [toe[hit, 0], toe[hit, 1] - 0.075 - half[1], half[2]]
    model = build(rest, (place, half, fall.kilos))
    ref = fit(model, names, path)
    data = mujoco.MjData(model)
    lead = model.joint("root").qposadr[0]
    dof = model.joint("root").dofadr[0]
    ref[:, :7] = [*place, 1, 0, 0, 0]
    # The recording floats or sinks a little; the lowest shoe stands on the floor.
    speeds = np.zeros((len(ref), model.nv))
    for k in range(1, len(ref) - 1):
        mujoco.mj_differentiatePos(model, speeds[k], 2 / RATE, ref[k - 1], ref[k + 1])
    speeds[0], speeds[-1] = speeds[1], speeds[-2]
    speeds[:, :6] = 0

    dt = model.opt.timestep
    act = {model.actuator(i).name: i for i in range(model.nu)}
    kp0 = model.actuator_gainprm[:, 0].copy()
    force0 = model.actuator_forcerange.copy()
    # Actuators are listed limb by limb, joints body by body.
    joint = model.actuator_trnid[:, 0]
    at, move = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    low, high = model.jnt_range[joint].T
    pelvis, chest, head = (model.body(b).id for b in ("pelvis", "chest", "head"))
    obstacle, floor = model.geom("obstacle").id, model.geom("floor").id
    owner = [model.body(b).name for b in model.geom_bodyid]
    total = model.body_mass[2:].sum() * 9.81

    data.qpos[:], data.qvel[:] = ref[0], speeds[0]
    target = ref[0, at].copy()
    struck = None  # Time of the hit.
    lifted = set()
    landed = {}  # Body -> time it first touched the floor after the hit.
    help_used, kept, log = [], [], []
    stage = "walk"
    end = (len(ref) - 2) / RATE
    k_step = 0
    while True:
        t = data.time
        if t >= (struck + fall.after if struck is not None else end):
            break
        # What touches what.
        touching, caught = set(), False
        for c in data.contact[: data.ncon]:
            pair = {c.geom1, c.geom2}
            if floor in pair:
                touching.add(owner[(pair - {floor}).pop()])
            elif obstacle in pair:
                caught |= owner[(pair - {obstacle}).pop()].startswith(s)
        if struck is None and caught:
            struck = t
        if struck is not None:
            # A foot counts once it has left the ground and come back.
            for b in (f"{k}_{p}" for k in "LR" for p in ("foot", "toes")):
                if b not in touching:
                    lifted.add(b)
            for b in touching - {"obstacle"}:
                if b in lifted or not b.endswith(("foot", "toes")):
                    landed.setdefault(b, t - struck)

        f = min(t * RATE, len(ref) - 2)
        a, w = int(f), f - int(f)
        goal = ref[a, at] * (1 - w) + ref[a + 1, at] * w
        flow = speeds[a, move] * (1 - w) + speeds[a + 1, move] * w
        stiff = np.full(model.nu, 2.0 if struck is None else 1.0)

        # Help for the walk, gone at the hit.
        aid = 1 if struck is None else max(0, 1 - (t - struck) / FADE)
        data.xfrc_applied[:] = 0
        if aid:
            want = ref[a, lead : lead + 3] * (1 - w) + ref[a + 1, lead : lead + 3] * w
            v = speeds[a, dof : dof + 3]
            push = 8000 * (want - data.qpos[lead : lead + 3]) + 900 * (
                v - data.qvel[dof : dof + 3]
            )
            push = np.clip(push, -total, total)
            q0, inv, err = ref[a, lead + 3 : lead + 7], np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(inv, data.qpos[lead + 3 : lead + 7])
            mujoco.mju_mulQuat(err, q0, inv)
            if err[0] < 0:
                err = -err
            spin = data.xmat[pelvis].reshape(3, 3) @ data.qvel[dof + 3 : dof + 6]
            turn = np.clip(3000 * rotvec(err) - 250 * spin, -400, 400)
            data.xfrc_applied[pelvis, :3] = aid * push
            data.xfrc_applied[pelvis, 3:] = aid * turn
            if struck is None:
                help_used.append(np.linalg.norm(push))

        since = -1 if struck is None else t - struck
        if struck is not None:
            stage = "caught"
            flow = flow * 0
            hold = min(len(ref) - 2, int((struck + min(since, fall.delay)) * RATE))
            goal = ref[hold, at].copy()
        if since > fall.delay:
            goal, stiff, stage = react(
                model, data, fall, act, goal, since, landed, touching, s, o,
                pelvis, chest, head,
            )  # fmt: skip
            goal = np.clip(goal, low, high)
            # Muscles build up force, they do not switch.
            target += (goal - target) * dt / 0.045
        else:
            target = goal
        model.actuator_gainprm[:, 0] = kp0 * stiff
        model.actuator_biasprm[:, 1] = -kp0 * stiff
        model.actuator_biasprm[:, 2] = -kp0 * SOFT * np.sqrt(stiff)
        model.actuator_forcerange[:] = force0 * (fall.tone if since > 0 else 1)
        data.ctrl[:] = target + SOFT * flow
        if k_step % round(1 / RATE / dt) == 0:
            kept.append(data.qpos.copy())
            log.append((round(since, 2), stage, sorted(touching)))
        mujoco.mj_step(model, data)
        k_step += 1
    info = {
        "struck": struck,
        # 0 to 1 while the caught foot swings; outside it he stood on that foot.
        "phase": None if struck is None else (struck * RATE - first) / (last - first),
        "landed": landed,
        "help": float(np.mean(help_used)) / total if help_used else 0,
        "log": log if trace else None,
        "speed": float(
            np.linalg.norm(np.diff(path[:, 0, :2], axis=0), axis=1).mean() * RATE
        ),
    }
    return model, np.array(kept), info


def react(
    model, data, fall, act, goal, since, landed, touching, s, o, pelvis, chest, head
):  # fmt: skip
    """What he tries to do now: joint goals and how hard he holds them."""
    goal = goal.copy()
    stiff = np.ones(model.nu)

    def aim(name, value, hold=1.0):
        goal[act[name]] = value
        stiff[act[name]] = hold

    def lean(body):
        """Forward lean in radians, 0 upright and pi/2 face down; roll to +X."""
        up = data.xmat[body].reshape(3, 3)[:, 2]
        front = -data.xmat[body].reshape(3, 3)[:, 1]
        return np.arctan2(-front[2], up[2]), np.arcsin(np.clip(up[0], -1, 1))

    hips, _ = lean(pelvis)
    trunk, _ = lean(chest)
    hips, trunk = max(hips, -0.3), max(trunk, -0.3)
    hands = [landed.get(f"{k}_hand", landed.get(f"{k}_forearm")) for k in "LR"]
    high = data.xpos[chest][2]
    fall_speed = -data.cvel[chest][5]
    going = trunk > 0.45 or fall_speed > 0.9

    # The caught leg gets free and steps out; the other pushes.
    stepped = landed.get(f"{s}_foot", 0) > fall.delay + 0.2
    lift = since - fall.delay
    if not stepped and trunk < 1.0 and fall.step > 0:
        if lift < 0.12:  # The heel comes up first, or the shin stays behind it.
            aim(f"{s}_hip_bend", 0.35 + hips)
            aim(f"{s}_knee", 1.9, 1.5)
            aim(f"{s}_ankle_bend", 0.3)
        elif lift < 0.26:
            aim(f"{s}_hip_bend", fall.step + 0.5 + hips, 1.5)
            aim(f"{s}_knee", 1.5)
            aim(f"{s}_ankle_bend", 0.3)
        else:
            aim(f"{s}_hip_bend", fall.step + hips)
            aim(f"{s}_knee", 0.35)
            aim(f"{s}_ankle_bend", 0.15)
        aim(f"{o}_hip_bend", -0.25)
        aim(f"{o}_knee", 0.25)
        aim(f"{o}_ankle_bend", -0.45)
    else:
        # Too late to stand: knees give, thighs stay under the body.
        aim(f"{s}_hip_bend", 0.75 if trunk < 1.1 else 0.45, 0.6)
        aim(f"{s}_knee", 1.25 if trunk < 1.1 else 0.8, 0.5)
        aim(f"{s}_ankle_bend", -0.3, 0.5)
        aim(f"{o}_hip_bend", 0.25, 0.6)
        aim(f"{o}_knee", 0.95 if trunk < 1.1 else 0.45, 0.5)
        aim(f"{o}_ankle_bend", -0.5, 0.5)
    for k in "LR":
        aim(f"{k}_hip_side", 0.1)
        aim(f"{k}_hip_turn", 0.0)

    # Arms: up for balance first, then to where the ground comes.
    for k, down in zip("LR", hands, strict=True):
        if going:
            uneven = 0.12 if k == s else -0.12
            aim(f"{k}_shoulder_bend", trunk + fall.reach + uneven)
            aim(f"{k}_shoulder_side", 0.3)
            aim(f"{k}_shoulder_turn", 0.0)
            aim(f"{k}_elbow", 0.35)
            aim(f"{k}_forearm_turn", 0.9 if k == "L" else -0.9)
            aim(f"{k}_wrist", 0.9)
        else:
            aim(f"{k}_shoulder_bend", 0.55 + 0.5 * trunk)
            aim(f"{k}_shoulder_side", 0.65)
            aim(f"{k}_elbow", 0.9)
        if down is not None:
            # The arm brakes: it gives, but it does not fold.
            give = min((since - down) / 0.25, 1)
            aim(f"{k}_shoulder_bend", trunk + fall.reach - 0.1 * give, 1.0)
            aim(f"{k}_shoulder_side", 0.3 + 0.35 * give)
            aim(f"{k}_elbow", 0.35 + 1.1 * give, 0.9 - 0.4 * give)

    # The back stays firm and a little hollow, the head keeps off the floor.
    aim("waist_bend", -0.05 if going else 0.15)
    aim("chest_bend", -0.1 if going else 0.1)
    for j in ("waist_side", "chest_side", "neck_side"):
        aim(j, 0.0)
    aim("waist_turn", 0.4 * fall.twist)
    aim("chest_turn", 0.6 * fall.twist)
    aim("neck_bend", -min(0.75 * max(trunk, 0), 0.9))
    aim("neck_turn", 0.5 * fall.twist)

    # On the ground: he slackens over a second, then draws up one knee in pain.
    down = [landed[b] for b in landed if b.split("_")[-1] in GROUNDED]
    if down and high < 0.45:
        rest = np.clip((since - min(down)) / 0.8, 0, 1)
        stiff *= 1 - 0.75 * rest
        for k in "LR":
            # An arm on the floor still props him; one in the air comes down in
            # front of the chest.
            held = bool({f"{k}_hand", f"{k}_forearm"} & touching)
            loose = 1 - (0.7 if held else 0.8) * rest
            aim(f"{k}_shoulder_bend", 1.9 - (0.9 if held else 0.5) * rest, loose)
            out = 0.65 + (0.2 if held else -0.9) * rest
            aim(f"{k}_shoulder_side", out, loose)
            aim(f"{k}_elbow", 1.5, loose)
            aim(f"{k}_wrist", 0.9 - 0.8 * rest, loose)
        aim("neck_bend", -0.5 * (1 - rest) - 0.05, 0.8 - 0.4 * rest)
        aim("neck_turn", 0.9 * rest * (1 if s == "L" else -1), 0.6)
        curl = np.clip((since - min(down) - 0.9) / 0.9, 0, 1)
        curl *= curl * (3 - 2 * curl)
        if curl:
            aim(f"{s}_hip_bend", 0.45 + 0.65 * curl, 0.6)
            aim(f"{s}_hip_side", 0.1 + 0.4 * curl, 0.6)
            aim(f"{s}_knee", 0.8 + 0.7 * curl, 0.6)
    return goal, stiff, "falls" if going else "steps"
