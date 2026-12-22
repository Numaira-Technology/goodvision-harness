"""Contact-aware gait, a braced fall and non-event activities in metres."""

from __future__ import annotations

from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np
import people

# Keep the scenario's joint order. The five extra joints let shoes stay level
# while a knee bends, hands wave and the gaze turn independently.
RIG = (
    *people.SKELETON,
    ("root/pelvis/thigh_l/shin_l/ankle_l", (0.0, 0.0, -0.39)),
    ("root/pelvis/thigh_r/shin_r/ankle_r", (0.0, 0.0, -0.39)),
    ("root/pelvis/chest/upperarm_l/forearm_l/wrist_l", (0.0, 0.0, -0.24)),
    ("root/pelvis/chest/upperarm_r/forearm_r/wrist_r", (0.0, 0.0, -0.24)),
    ("root/pelvis/chest/head", (0.0, 0.0, 0.535)),
)
NAMES = tuple(j.rsplit("/", 1)[-1] for j, _ in RIG)
SIDES = (("l", 1), ("r", -1))


def _ease(t, start, end):
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


def _q(pitch=0.0, roll=0.0, yaw=0.0):
    return people._mul(
        (cos(yaw / 2), 0.0, 0.0, sin(yaw / 2)),
        people._mul(people._axis_quat("y", pitch), people._axis_quat("x", roll)),
    )


def _relative(parent, child):
    w, x, y, z = parent
    return people._mul((w, -x, -y, -z), child)


def _angles(x, h, a, b):
    """Two links in a sagittal plane. Bend the knee toward the camera axis."""
    knee = acos(max(-1.0, min(1.0, (x * x + h * h - a * a - b * b) / (2 * a * b))))
    return -atan2(x, h) - atan2(b * sin(knee), a + b * cos(knee)), knee


def _foot(q, s, x, h, pitch=0.0, lateral=0.0):
    # In a fall the ankle can rise above the hip. Keep the sign of
    # the vertical reach so the knee does not flip backwards.
    roll = atan2(lateral, h) if lateral else 0.0
    hip, knee = _angles(x, hypot(h, lateral) if lateral else h, 0.44, 0.39)
    q["thigh_" + s] = people._mul(_q(roll=roll), _q(hip))
    q["shin_" + s] = _q(knee)
    q["ankle_" + s] = _relative(people._mul(_q(roll=roll), _q(hip + knee)), _q(pitch))


def _idle(t, seed):
    sway = sin(0.7 * t + seed)
    q = {j: _q() for j in NAMES}
    q["chest"] = _q(0.015 + 0.011 * sway, 0.014 * sway)
    q["head"] = _q(0.045 * sin(t + seed), yaw=0.23 * sin(0.51 * t + seed))
    for s, sign in SIDES:
        q["upperarm_" + s] = _q(0.09 + 0.026 * sway * sign, 0.127 * sign)
        q["forearm_" + s] = _q(-0.27 + 0.04 * sign)
    return q


def _step(phase):
    # The stance foot travels backward in body coordinates exactly as fast as
    # the actor advances. The swing has matching position and speed at contact.
    fraction = 0.53
    reach = people.WALK_STRIDE_M * fraction / 2
    t = max(0.0, (phase - fraction) / (1 - fraction))
    x = (
        reach
        - phase * people.WALK_STRIDE_M
        + people.WALK_STRIDE_M * t * t * (3 - 2 * t)
    )
    return x, 0.096 * sin(pi * t) ** 1.5, 0.229 * sin(2 * pi * t) * sin(pi * t)


def _orient(d):
    # Shortest arc from rest (-Z), including when the arm points sideways.
    x, y, z = d
    c = hypot(x, y, z) - z
    k = hypot(c, x, y)
    return c / k, y / k, -x / k, 0.0


def _reach(q, s, goal, pole, hand, twist=0.0):
    """Two-link IK from a shoulder to a wrist. Pole selects the elbow side."""
    v = np.asarray(goal, dtype=float)
    d = np.linalg.norm(v)
    forward = v / d
    # Ease into full extension to avoid snapping the elbow straight.
    d = max(0.051, d - 0.012 * np.logaddexp(0.0, (d - 0.524) / 0.012))
    side = pole - forward * np.dot(pole, forward)
    run = (d * d + 0.29**2 - 0.24**2) / (2 * d)
    elbow = run * forward + sqrt(max(0.0, 0.29**2 - run**2)) * side / np.linalg.norm(
        side
    )
    arm = _orient(elbow)
    fore = _orient(d * forward - elbow)
    q["upperarm_" + s] = _relative(q["chest"], arm)
    q["forearm_" + s] = _relative(arm, fore)
    q["wrist_" + s] = _relative(fore, people._mul(_orient(hand), _q(yaw=twist)))


def _bend(q, hip):
    # Pitch the pelvis as well as the rib cage. Preserve world-space legs,
    # shoulders and wrists solved above, rather than stretching the lower back.
    q["pelvis"] = _q(hip)
    for child in ("chest", "thigh_l", "thigh_r"):
        q[child] = _relative(q["pelvis"], q[child])


def _approach(q, u, *, full_stride=False):
    """Approach the mark in four full steps or three short ones."""
    u = min(1.0, max(0.0, u))
    if full_stride:
        p = 4 * u
        distance = 1.74
        # Accelerate over the first step and decelerate on the last.
        x = 0.58 * (p - 0.5 + 0.5 * (max(0, 1 - p) ** 2 - max(0, p - 3) ** 2))
        left = 0.58 * _ease(p, 0, 1) + 1.16 * _ease(p, 2, 3)
        right = 1.16 * _ease(p, 1, 2) + 0.58 * _ease(p, 3, 4)
    else:
        p = 3 * u
        distance = 0.84
        x = distance * _ease(p, 0, 3)
        left = 0.39 * _ease(p, 0, 1) + 0.45 * _ease(p, 2, 3)
        right = distance * _ease(p, 1, 2)
    # Account for the longest supporting leg before solving the knees.
    spread = max(abs(left - x), abs(right - x))
    drop = 0.83 - sqrt(0.83**2 - spread**2) + 0.02 * sin(u * pi) ** 2
    phase = p % 1
    weight = sin(u * pi) ** 2
    sway = -0.023 * sin(pi * p)
    q["chest"] = people._mul(q["chest"], _q(0.056 * weight, sway))
    for i, (s, sign) in enumerate(SIDES):
        swing = sin(pi * phase) ** 2 if int(p) % 2 == i else 0.0
        _foot(
            q,
            s,
            (left if i == 0 else right) - x,
            0.83 - drop - 0.076 * swing,
            0.14 * swing * cos(pi * phase),
        )
        q["upperarm_" + s] = people._mul(
            q["upperarm_" + s], _q(-0.27 * sign * cos(pi * p) * weight)
        )
    return x - distance, -drop


def _fall(q, t, palm_z=0.0, sole_z=0.0):
    # Toes pivot, knees contact, then the hips rotate over planted knees.
    kneel = _ease(t, 0.08, 0.60)
    fold = _ease(t, 0.60, 0.94)
    tilt = 1.42 * _ease(t, 0.28, 0.60)
    pitch = 0.025 + 1.56 * _ease(t, 0.075, 0.935) - 0.052 * _ease(t, 0.87, 1.13)
    ankle = 0.09 * cos(tilt) + 0.207 * sin(tilt) + sole_z * fold
    knee_z = 0.082
    knee_x = 0.103 + sqrt(0.39**2 - (0.218 - knee_z) ** 2)
    turn = 1.45 * fold
    x = knee_x * _ease(t, 0.015, 0.60) + 0.44 * sin(turn)
    height = 0.92 - (0.92 - knee_z - 0.44) * kneel + 0.44 * (cos(turn) - 1)
    q["chest"] = _q(pitch, roll=-0.035 * fold)
    q["head"] = people._mul(
        _q(0.26 * fold), _q(-0.38 * _ease(t, 0.24, 0.68) + 0.41 * fold, yaw=1.24 * fold)
    )
    for s, sign in SIDES:
        _foot(q, s, 0.103 * _ease(t, 0.28, 0.60) - x, height - ankle, tilt)
        q["thigh_" + s] = people._mul(_q(yaw=-0.12 * sign * fold), q["thigh_" + s])
        # The right elbow bends further as the torso settles.
        brace = _ease(t, 0.09 + 0.03 * sign, 0.58)
        high = height + 0.47 * cos(pitch)
        span = 0.031 + 0.277 * brace + (0.09 if sign > 0 else -0.18) * fold
        # Soften the change from reaching out to absorbing contact.
        limit = 0.521 - 0.132 * brace
        ground = high - 0.04 - palm_z * fold
        down = limit - 0.075 * np.logaddexp(0.0, (limit - ground) / 0.075)
        _reach(
            q,
            s,
            [span, sign * (0.07 + 0.07 * brace), -down],
            [-1, sign * (0.38 + 1.8 * brace), 0.28 * brace],
            [0.1 + 0.9 * brace, sign * (0.02 - 0.27 * brace), -0.98 + 0.91 * brace],
            -sign * 1.48 * brace,
        )
    _bend(q, 0.38 * kneel + 1.04 * fold)
    return x, height - 0.92


def _side_fall(q, t):
    """Miss a step, sit hard, brace on the right and roll before sitting up."""
    step = _ease(t, 0, 0.38)
    dip = _ease(t, 0.07, 0.59)
    sit = _ease(t, 0.56, 1.07)
    catch = _ease(t, 0.85, 1.43)
    roll = _ease(t, 1.29, 1.97)
    lift = _ease(t, 2.15, 3.39) * (1 - _ease(t, 4.82, 5.49))
    prop = _ease(t, 5.7, 6.6)
    open_leg = _ease(t, 1.26, 2.03)
    settle = _ease(t, 2.05, 3.34)
    x = 0.29 * step - 0.17 * sit - 0.07 * roll
    h = 0.92 - 0.075 * step - 0.425 * dip - 0.27 * sit
    pitch = (
        0.65 * dip - 0.49 * sit - 0.92 * catch - 0.83 * roll + 0.56 * lift + 0.84 * prop
    )
    turn = 0.62 * sit - 0.52 * settle + 0.54 * prop
    q["chest"] = people._mul(_q(pitch), _q(yaw=-turn))
    q["head"] = _q(0.16 * dip + 0.10 * roll + 0.17 * lift, yaw=-0.24 * catch)
    for s, sign in SIDES:
        near = s == "r"
        # The tucked lower leg opens to the side, the other foot lifts late.
        spread = 1.14 * open_leg - 0.80 * settle if near else 0.18 * sit
        planted = (0.27 * dip + 0.11 * sit if near else 0.44 * step) - x
        extend = _ease(t, 0.94 if near else 1.13, 1.96)
        reach = (0.56 if near else 0.663) + (0.223 if near else 0.101) * settle
        reach += 0.049 * _ease(t, 4.6, 5.36) - 0.17 * prop
        ankle = 0.09 + (0.102 * dip * (1 - sit) if near else 0.25 * step * (1 - step))
        if not near:
            ankle += 0.19 * (open_leg - settle) + 0.09 * prop
        _foot(
            q,
            s,
            planted * (1 - extend) + reach * extend,
            h - ankle,
            (0.92 * dip * (1 - sit) if near else 0) - 1.25 * extend,
        )
        q["thigh_" + s] = people._mul(_q(yaw=sign * spread), q["thigh_" + s])

    # Follow a different path with each arm. The right elbow takes the weight.
    sweep = _ease(t, 0.04, 0.51) * (1 - _ease(t, 0.51, 1.05))
    shoulder = h + 0.47 * cos(pitch)
    for s, sign in SIDES:
        near = s == "r"
        down = shoulder + 0.2 * sin(turn) * sin(pitch) - 0.08
        brace = _ease(t, 0.75, 1.33)
        across = _ease(t, 1.26, 1.95)
        goal = np.array(
            [0.03 + 0.25 * dip + 0.1 * lift, sign * 0.08, -0.51 + 0.42 * dip]
        )
        if near:
            goal = (1 - brace) * goal + brace * np.array(
                [-0.30 + 0.72 * across - 0.14 * lift - 0.55 * prop, -0.23, -down]
            )
            goal += sweep * np.array([-0.12, -0.11, 0.54])
        else:
            goal += np.array([0.11 * dip, -0.21 * sit, 0.12 * sweep])
            goal = (1 - across) * goal + across * np.array(
                [0.39, -0.19, -0.05 - 0.14 * lift - 0.07 * prop]
            )
        _reach(
            q,
            s,
            goal,
            [-0.48, sign, -0.47 + 0.64 * across + 0.60 * sweep],
            [0.6 * dip, -sign * 0.2, -1 + 0.91 * dip],
        )
    _bend(q, 0.27 * dip - 0.66 * sit - 0.55 * roll + 0.17 * lift)
    return x, h - 0.92


def _stumble(q, t):
    # One long catch step. Each foot holds its position until it lifts.
    lead = _ease(t, 0.14, 0.63)
    follow = _ease(t, 0.88, 1.5)
    dip = _ease(t, 0.0, 0.68) * (1 - _ease(t, 0.76, 1.78))
    rise = _ease(t, 0.08, 0.51) * (1 - _ease(t, 0.74, 1.90))
    x = 0.44 * _ease(t, 0.0, 0.8) + 0.048 * _ease(t, 1.05, 1.53)
    height = 0.92 - 0.31 * dip - 0.006 * follow
    q["chest"] = _q(0.02 + 0.98 * dip, 0.105 * dip, -0.135 * rise)
    q["head"] = _q(-0.19 * dip, yaw=0.18 * rise)
    for s, sign in SIDES:
        step = lead if s == "l" else follow
        foot = (0.58 if s == "l" else 0.397) * step
        _foot(q, s, foot - x, height - 0.09 - 0.48 * step * (1 - step))
        q["upperarm_" + s] = _q(
            0.09 - (1.39 - 0.54 * sign) * rise, sign * (0.13 + 0.58 * rise)
        )
        q["forearm_" + s] = _q(-0.27 - 0.19 * rise)
        q["wrist_" + s] = _q(-0.18 * rise)
    _bend(q, 0.47 * dip)
    return x, height - 0.92


def _kneeling_laces(q, t):
    """Step forward, drop one knee, work both hands at the shoe and glance up."""
    step = _ease(t, 0.0, 0.45) * (1 - _ease(t, 5.97, 6.48))
    dip = _ease(t, 0.18, 0.98) * (1 - _ease(t, 5.52, 6.14))
    bend = _ease(t, 0.32, 1.14) * (1 - _ease(t, 5.52, 6.12))
    look = _ease(t, 3.89, 4.47) * (1 - _ease(t, 5.5, 6.12))
    tie = _ease(t, 1.05, 1.37) * (1 - _ease(t, 5.18, 5.47))
    x = 0.18 * step - 0.15 * dip
    h = 0.92 - 0.058 * step - 0.383 * dip
    _foot(q, "r", 0.40 * step - x, h - 0.09 - 0.24 * step * (1 - step))
    tilt = 1.31 * dip
    rear = 0.09 * cos(tilt) + 0.19 * sin(tilt) + 0.23 * dip * (1 - dip)
    _foot(q, "l", -0.36 * dip - x, h - rear, tilt, 0.108 * dip)
    pitch = 0.02 + 1.30 * bend - 0.24 * look
    q["chest"] = _q(pitch, 0.09 * bend)
    q["head"] = _q(0.19 * bend - 1.04 * look, yaw=-0.12 * look)
    for s, sign in SIDES:
        pull = (0.5 + 0.5 * sin(9 * t + 0.81 * sin(4 * t) + sign * 0.24)) * tie
        tip = [
            0.487 + 0.01 * sign,
            -0.09 + sign * (0.024 + 0.05 * pull),
            0.095 + 0.035 * pull,
        ]
        finger = np.array([0.21, -sign * 0.57, -0.79])
        shoulder = [
            x + (0.47 + sign * 0.018 * bend) * sin(pitch),
            sign * 0.2 - 0.04 * bend,
            h + (0.47 + sign * 0.018 * bend) * cos(pitch),
        ]
        rest = np.array([0.05, sign * 0.064, -0.51])
        _reach(
            q,
            s,
            rest + (tip - 0.157 * finger - shoulder - rest) * bend,
            [-1, sign, -0.2],
            [0.21, -sign * 0.57 * bend, -1 + 0.21 * bend],
        )
    _bend(q, 0.6 * bend)
    return x, h - 0.92


def _laces(q, t):
    step = _ease(t, 0, 0.48) * (1 - _ease(t, 3.34, 3.86))
    bend = _ease(t, 0.36, 1.48) * (1 - _ease(t, 2.42, 3.55))
    tie = _ease(t, 1.35, 1.6) * (1 - _ease(t, 2.24, 2.51))
    pitch = 0.02 + 1.36 * bend
    x = -0.177 * bend
    height = 0.92 - 0.406 * bend - 0.046 * step
    q["chest"] = _q(pitch)
    q["head"] = _q(0.28 * bend, yaw=0.05 * bend)
    for s, sign in SIDES:
        lift = 0.065 * 4 * step * (1 - step) if s == "l" else 0.0
        _foot(q, s, (0.251 if s == "l" else 0.0) * step - x, height - 0.09 - lift)
        pull = 0.5 + 0.5 * sin(15 * t)
        finger = np.array([0.30, -sign * 0.56, -0.773])
        tip = np.array(
            [
                0.334 + 0.009 * sign,
                0.105 + sign * (0.024 + 0.048 * tie * pull),
                0.087 + 0.023 * tie * pull,
            ]
        )
        shoulder = np.array(
            [x + 0.47 * sin(pitch), sign * 0.2, height + 0.47 * cos(pitch)]
        )
        rest = np.array([0.045, sign * 0.070, -0.515])
        _reach(
            q,
            s,
            rest + (tip - 0.157 * finger - shoulder - rest) * bend,
            [-1.0, sign * 0.95, -0.2],
            [0.12 + 0.18 * bend, -sign * 0.56 * bend, -1.0 + 0.227 * bend],
        )
    _bend(q, 0.57 * bend)
    return x, height - 0.92


def _directions(q, t):
    # A gate agent acknowledges the traveler, indicates the way and returns to idle.
    if t >= 5.0:
        return 0.0, 0.0
    ready = _ease(t, 0, 0.72) * (1 - _ease(t, 1.98, 2.96))
    extend = _ease(t, 1.81, 3.27) * (1 - _ease(t, 4.03, 4.92))
    lift = _ease(t, 1.68, 2.32) * (1 - _ease(t, 2.37, 3.18))
    glance = _ease(t, 2.12, 2.84) * (1 - _ease(t, 3.32, 4.0))
    nod = _ease(t, 1.22, 1.54) * (1 - _ease(t, 1.56, 1.91))
    # Offset the two resting wrists in depth and height to clear the opposite cuff.
    pose = q.copy()
    pose["chest"] = _q()
    _reach(
        pose,
        "l",
        [0.155, -0.123, -0.344],
        [-0.48, 0.19, -0.92],
        [0.065, -0.632, -0.781],
        -0.53,
    )
    _reach(
        pose,
        "r",
        [0.245, 0.119, -0.375],
        [-0.55, -0.175, -0.98],
        [0.095, 0.69, -0.74],
        0.43,
    )
    pose = _blend(q, pose, ready)
    cue = pose.copy()
    cue["chest"] = _q()
    _reach(
        cue,
        "r",
        [0.38 + 0.08 * extend, -0.08 - 0.14 * extend, -0.27 * (1 - extend)],
        [0, -0.44, -0.98],
        [0.97, -0.45, 0.2],
        -1.43,
    )
    cue["chest"] = _q(0.015, 0.027, -0.34)
    q.update(_blend(pose, cue, extend + 0.29 * lift * (1 - extend)))
    q["head"] = _q(0.02 + 0.17 * nod, yaw=-0.57 * glance + 0.25 * extend)
    return 0.0, 0.0


def _wave(q, t):
    raise_hand = _ease(t, 0.0, 0.66) * (1 - _ease(t, 2.18, 2.86))
    sweep = 0.39 * sin(8 * t) * _ease(t, 0.5, 0.78) * (1 - _ease(t, 2.0, 2.4))
    q["upperarm_r"] = _q(0.09 - 0.74 * raise_hand, -0.13 - 0.77 * raise_hand)
    q["forearm_r"] = _relative(
        q["upperarm_r"], _q(-0.22 - 2.57 * raise_hand, -0.13 + sweep)
    )
    q["wrist_r"] = _q(-0.23 * raise_hand, 0.4 * sweep)
    q["head"] = _q(0.18 * sin(t * 6) * raise_hand, yaw=-0.32 * raise_hand)
    return 0.0, 0.0


def _watch(q, t):
    lift = _ease(t, 0.0, 0.72) * (1 - _ease(t, 1.92, 2.74))
    glance = _ease(t, 0.11, 0.78) * (1 - _ease(t, 1.81, 2.53))
    q["chest"] = _q(0.025 + 0.11 * glance, yaw=0.052 * glance)
    q["head"] = _q(0.62 * glance, yaw=0.14 * glance)
    _reach(
        q,
        "l",
        [0.04 + 0.208 * lift, 0.07 - 0.24 * lift, -0.515 + 0.31 * lift],
        [-0.23, 0.58, -1],
        [0.18, -0.93 * lift, -1 + 1.1 * lift],
        -1.2 * lift,
    )
    tap = glance * _ease(t, 0.61, 0.99) * (1 - _ease(t, 1.48, 1.9))
    _reach(
        q,
        "r",
        [0.04 + 0.235 * tap, -0.07 + 0.243 * tap, -0.515 + 0.384 * tap],
        [-0.16, -0.64, -1],
        [-0.07, 0.92 * tap, -1.0 + 0.51 * tap],
        0.65 * tap,
    )
    return 0.0, 0.0


def _kneel(q, t, knee=0.354, toe=0.19, hand=0.036):
    # Step forward, fold the back leg and reach down past the planted knee.
    step = _ease(t, 0.0, 0.59) * (1 - _ease(t, 3.51, 4.15))
    dip = _ease(t, 0.59, 1.59) * (1 - _ease(t, 2.57, 3.51))
    reach = _ease(t, 1.31, 2.10) * (1 - _ease(t, 2.32, 2.99))
    shift = 0.163 * step - 0.145 * dip
    h = 0.92 - 0.048 * step - knee * dip
    lift = 0.26 * step * (1 - step)
    _foot(q, "l", 0.39 * step - shift, h - 0.09 - lift)
    tilt = 1.34 * dip
    back = 0.09 * cos(tilt) + toe * sin(tilt) + 0.26 * dip * (1 - dip)
    _foot(q, "r", -0.364 * dip - shift, h - back, tilt)
    pitch = 0.018 + 0.37 * dip + 0.96 * reach
    q["chest"] = _q(pitch, -0.092 * reach)
    q["head"] = _q(0.20 * dip, yaw=-0.14 * reach)
    _reach(
        q,
        "l",
        [0.045 + 0.1 * dip - 0.28 * reach, 0.065, -0.51 + 0.135 * dip + 0.27 * reach],
        [-1.0, 0.8, -0.2],
        [0.12 + 0.45 * dip, -0.06, -1 + 0.86 * dip],
    )
    _reach(
        q,
        "r",
        [0.05 + 0.12 * dip - 0.18 * reach, -0.07, -0.515 + hand * reach],
        [-1.0, -0.75, -0.2],
        [0.09 + 0.46 * reach, 0.1 * reach, -1.0 + 0.34 * reach],
    )
    _bend(q, 0.26 * dip + 0.36 * reach)
    return shift, h - 0.92


def _waist_bend(q, t):
    """Look down, hinge forward with both feet planted, then straighten."""
    lean = _ease(t, 0.08, 1.35) * (1 - _ease(t, 3.85, 5.35))
    look = _ease(t, 0, 0.55) * (1 - _ease(t, 3.63, 4.76))
    x, h = -0.18 * lean, 0.92 - 0.075 * lean
    pitch = 0.02 + 1.35 * lean
    q["chest"] = _q(pitch, yaw=0.10 * lean)
    q["head"] = _q(0.40 * look - 0.27 * lean)
    for s, sign in SIDES:
        _foot(q, s, -x, h - 0.09)
        q["upperarm_" + s] = _q(0.09 - pitch + sign * 0.12 * lean, sign * 0.12)
        q["forearm_" + s] = _q(-0.27 + 0.13 * lean)
    _bend(q, 0.55 * lean)
    return x, h - 0.92


def _squat(q, t):
    # Stop to rest, lowering the hips between the heels. Both soles stay flat.
    depth = _ease(t, 0.10, 1.21) * (1.0 - _ease(t, 2.12, 3.31))
    h = 0.92 - 0.458 * depth
    x = -0.188 * depth
    q["chest"] = _q(0.018 + 0.79 * depth)
    q["head"] = _q(0.31 * depth, yaw=0.30 * sin(2 * t) * depth)
    for s, sign in SIDES:
        _foot(q, s, -x, h - 0.09)
        q["upperarm_" + s] = _q(0.08 - 0.96 * depth, sign * (0.13 + 0.16 * depth))
        q["forearm_" + s] = _q(-0.27 - 0.72 * depth)
        q["wrist_" + s] = _q(0.32 * depth)
    _bend(q, 0.52 * depth)
    return x, h - 0.92


ACTIONS = {
    "kneel": (_kneel, 4.2),
    "bend": (_waist_bend, 5.5),
    "squat": (_squat, 3.4),
    "laces": (_laces, 3.9),
    "kneeling_laces": (_kneeling_laces, 6.5),
    "wave": (_wave, 2.9),
    "directions": (_directions, 5.0),
    "stumble": (_stumble, 2.0),
    "watch": (_watch, 2.8),
}


def _mirror(q):
    # Reflect local rotations across the sagittal plane and swap limb sides.
    out = {}
    for name in NAMES:
        other = (
            name[:-1] + {"l": "r", "r": "l"}[name[-1]]
            if name.endswith(("_l", "_r"))
            else name
        )
        w, x, y, z = q[other]
        out[name] = (w, -x, y, -z)
    return out


def _blend(start, end, alpha):
    # Quaternion nlerp over the short transition into or out of a gesture.
    a, b = np.array(list(start.values())), np.array(list(end.values()))
    b[(a * b).sum(1) < 0] *= -1
    q = a + (b - a) * alpha
    # Never interpolate planted joints independently of the root height.
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    blended = end.copy()
    for index, (path, _) in enumerate(RIG):
        if "chest" in path:
            blended[NAMES[index]] = q[index]
    return blended


class TravelerMotion(people.ScriptedMotion):
    skeleton = RIG
    clip_prefix = "travel_"
    turn_s = 0.58

    def walk_cycle(self, cycles):
        p = cycles % 1
        phase = 2 * pi * p
        q = _idle(0.0, 0.0)
        drop = 0.018 + 0.075 * cos(phase - 0.094) ** 2
        sway = 0.022 * sin(phase)
        q["chest"] = _q(0.055, 0.032 * sin(phase), -0.074 * cos(phase))
        q["head"] = _q(-0.025, yaw=0.06 * cos(phase))
        for s, sign in SIDES:
            x, lift, tilt = _step((p + (0.5 if s == "r" else 0.0)) % 1)
            _foot(q, s, x, 0.83 - drop - lift, tilt, -sway)
            q["upperarm_" + s] = _q(
                0.085 + sign * 0.32 * cos(phase - 0.18), sign * 0.13
            )
            q["forearm_" + s] = _q(-0.31 + sign * 0.13 * cos(phase - 0.18))
        return list(q.values()), (0.0, sway, -drop)

    def stand(self, t, seed):
        return list(_idle(t, seed).values())

    def state(self, script, t):
        act = script.get("event") or script.get("activity")
        if act is None:
            if script["kind"] == "loop":
                distance = script["offset_m"] + script["speed"] * t
                x, y, yaw = people._loop_point(script["path"], distance)
                cycles = distance / (people.WALK_STRIDE_M * script["scale"])
                q, offset = self.walk_cycle(cycles)
                return {
                    "x": x,
                    "y": y,
                    "yaw_deg": yaw,
                    "pitch_deg": 0.0,
                    "z": offset[2] * script["scale"],
                    "rotations": q,
                }
            # Keep the planted feet still. The idle clip moves head and chest.
            return {
                **script,
                "z": 0.0,
                "pitch_deg": 0.0,
                "rotations": self.stand(t, script.get("sway_seed", 0.0)),
            }
        elapsed = t - act["start_s"]
        rest = _idle(t, script.get("sway_seed", 0.0))
        q = rest.copy()
        dx = dy = dz = 0.0
        walk_in = script.get("walk_in_s", 0.0)
        if "keyframes" in act:
            from .keyframes import sample

            dx, dy, dz = sample(act["keyframes"], elapsed, q)
        elif elapsed < 0 and walk_in:
            dx, dz = _approach(
                q,
                1.0 + elapsed / walk_in,
                full_stride=act.get("fall_style") == "side"
                or act["type"] in {"kneeling_laces", "bend"},
            )
        elif elapsed > 0:
            u = elapsed / act["duration_s"]
            if "capture" in act:
                from .capture import sample

                dx, dy, dz = sample(act["capture"], elapsed, q)
            elif act.get("fall_style") == "side":
                dx, dz = _side_fall(q, elapsed)
            elif act["type"] == "fall":
                dx, dz = _fall(q, u)
            else:
                fn, length = ACTIONS[act["type"]]
                dx, dz = fn(q, u * length)
                if act.get("mirror"):
                    q = _mirror(q)
                if u > 0.92:
                    q = _blend(rest, q, 1 - _ease(u, 0.92, 1.0))
            if elapsed < 0.16 and "capture" not in act:
                q = _blend(rest, q, _ease(elapsed, 0, 0.16))
        angle = script["yaw_deg"] * pi / 180
        scale = script["scale"]
        return {
            "x": script["x"] + scale * (dx * cos(angle) - dy * sin(angle)),
            "y": script["y"] + scale * (dx * sin(angle) + dy * cos(angle)),
            "z": dz * scale,
            "yaw_deg": script["yaw_deg"],
            "pitch_deg": 0.0,
            "rotations": list(q.values()),
        }
