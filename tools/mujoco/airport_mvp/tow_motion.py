"""Solve a traveller who starts, walks, turns and stops with a towed carry-on.

Plain NumPy, metres and seconds, Z up. A person at heading 0 faces -Y with the
left side on +X, as in Microsoft Rocketbox. `solve` returns world rotations and
joint positions for every bone. passenger_tow.py puts them on a character.

Clips are played back on a character with other leg lengths, so their own
travel would make the feet slide. The planted foot drives the travel instead,
then two-bone IK holds each planted foot completely still.
"""

import math
from typing import NamedTuple

import numpy as np

RATE = 48  # Solver steps per second, three per film frame.
CLIP_FPS = 30
SEAM_S = 0.3
G = 9.81
# Rocketbox hangs both legs from the spine, so chains come from `parents`.
LEG = ("Thigh", "Calf", "Foot", "Toe0")
WHEEL_R = 0.032
# From the hand bones to the middle of the bar they close around.
PALM_M, KNUCKLE_M = 0.050, 0.012


class Body(NamedTuple):
    """A character's rest pose. Heads and marks are world positions."""

    names: list
    parents: list  # Index of each bone's parent, -1 for the root.
    turn: np.ndarray  # (B, 3, 3) rest rotations.
    head: np.ndarray  # (B, 3) rest joint positions.
    marks: dict  # {"L": {"heel": xyz, "tip": xyz}, "R": ...} on the soles.


class Case(NamedTuple):
    """The handle bar's centre in the case frame: origin on the axle, X ahead."""

    ahead: float
    along: float


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def about(axis, angle):
    """Rotation matrices about a world axis; angle may be an array."""
    angle = np.asarray(angle, float)
    c, s, one, nil = (
        np.cos(angle),
        np.sin(angle),
        np.ones_like(angle),
        np.zeros_like(angle),
    )
    rows = {
        "x": [one, nil, nil, nil, c, -s, nil, s, c],
        "y": [c, nil, s, nil, one, nil, -s, nil, c],
        "z": [c, -s, nil, s, c, nil, nil, nil, one],
    }[axis]
    return np.stack(rows, -1).reshape(*angle.shape, 3, 3)


def between(a, b):
    """Smallest rotation that takes direction a to direction b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        raise ValueError("Opposite directions have no unique smallest rotation")
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def quats(m):
    """Unit quaternions (w, x, y, z) of rotation matrices, any shape."""
    m = np.asarray(m, float)
    d = np.stack([m[..., i, i] for i in range(3)], -1)
    total = d.sum(-1)
    squares = np.stack([total, *(2 * d[..., i] - total for i in range(3))], -1) + 1
    q = np.sqrt(np.maximum(squares, 0)) / 2
    # Take signs from the largest component, which never divides by nearly zero.
    a = np.stack(
        [
            m[..., 2, 1] - m[..., 1, 2],
            m[..., 0, 2] - m[..., 2, 0],
            m[..., 1, 0] - m[..., 0, 1],
        ],
        -1,
    )
    s = np.stack(
        [
            m[..., 0, 1] + m[..., 1, 0],
            m[..., 0, 2] + m[..., 2, 0],
            m[..., 1, 2] + m[..., 2, 1],
        ],
        -1,
    )
    xy, xz, yz = s[..., 0], s[..., 1], s[..., 2]
    w2, x2, y2, z2 = (4 * q[..., i] ** 2 for i in range(4))
    table = np.stack(
        [
            np.stack([w2, a[..., 0], a[..., 1], a[..., 2]], -1),
            np.stack([a[..., 0], x2, xy, xz], -1),
            np.stack([a[..., 1], xy, y2, yz], -1),
            np.stack([a[..., 2], xz, yz, z2], -1),
        ],
        -2,
    )
    best = q.argmax(-1)
    return unit(np.take_along_axis(table, best[..., None, None], -2)[..., 0, :])


def matrices(q):
    w, x, y, z = np.moveaxis(unit(q), -1, 0)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ]
    return np.stack(rows, -1).reshape(*w.shape, 3, 3)


def blend(a, b, t):
    """Between two sets of rotations; t = 0 gives a. Good for small steps."""
    qa, qb = quats(a), quats(b)
    qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)
    t = np.asarray(t, float)
    t = t.reshape(t.shape + (1,) * (qa.ndim - t.ndim))
    return matrices(qa * (1 - t) + qb * t)


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def smooth(x, sigma):
    """Gaussian filter along time, holding the first and last value."""
    x = np.asarray(x, float)
    r = max(1, math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    flat = x.reshape(len(x), -1)
    flat = np.pad(flat, [(r, r), (0, 0)], mode="edge")
    out = np.stack([np.convolve(c, k, mode="valid") for c in flat.T], 1)
    return out.reshape(x.shape)


def join(start, walk, stop, *, loops, idle_s=0.25, hold_s=0.75):
    """One take from three clips, sampled at RATE.

    A clip is (T, B, 3, 3): world rotations of the body's bones, 30 per second.

    Rocketbox cuts its start and stop clips to meet the walk at one phase: the
    first frame for women, half a stride later for men. The small difference
    left at each seam fades out instead of popping.
    """
    loop = walk[:-1]
    meet = int(((loop - start[-1]) ** 2).sum((1, 2, 3)).argmin())
    walk = np.concatenate([loop[meet:], loop[: meet + 1]])
    parts = [start[:-1], *[walk[:-1]] * loops, stop]
    arrive = [None, start[-1], *[None] * (loops - 1), walk[-1]]
    fade = np.maximum(0, 1 - np.arange(1000) / (SEAM_S * CLIP_FPS))
    fade = fade * fade * (3 - 2 * fade)
    out = []
    for part, before in zip(parts, arrive, strict=True):
        if before is not None:
            gap = before @ np.swapaxes(part[0], -1, -2)
            still = np.broadcast_to(np.eye(3), (len(part), *gap.shape))
            wide = np.broadcast_to(gap, (len(part), *gap.shape))
            part = blend(still, wide, fade[: len(part)]) @ part
        out.append(part)
    take = np.concatenate(out)
    idle, hold = round(idle_s * CLIP_FPS), round(hold_s * CLIP_FPS)
    take = np.concatenate([take[:1]] * idle + [take] + [take[-1:]] * hold)
    count = int((len(take) - 1) / CLIP_FPS * RATE) + 1
    at = np.arange(count) * CLIP_FPS / RATE
    low = np.minimum(at.astype(int), len(take) - 2)
    return blend(take[low], take[low + 1], at - low)


def looped(walk, seconds, phase=0.0):
    """An endless stride, for clips that must start and end in mid-walk."""
    turn = walk[:-1]
    at = phase * len(turn) + np.arange(round(seconds * RATE) + 1) * CLIP_FPS / RATE
    low = at.astype(int)
    return blend(turn[low % len(turn)], turn[(low + 1) % len(turn)], at - low)


def headings(count, turns):
    """Heading per step from (start s, end s, degrees) turns, eased in and out."""
    t = np.arange(count) / RATE
    total = np.zeros(count)
    for a, b, degrees in turns:
        total += math.radians(degrees) * ease((t - a) / (b - a))
    return total


def runs(flags):
    """(first, last + 1) of each run of true values."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2], strict=True)]


def tidy(flags, gap, short):
    """Close gaps up to `gap` steps, then drop runs shorter than `short`."""
    flags = np.array(flags, bool)
    for a, b in runs(~flags):
        if b - a <= gap and a > 0 and b < len(flags):
            flags[a:b] = True
    for a, b in runs(flags):
        if b - a < short:
            flags[a:b] = False
    return flags


def forward(body, turn, hips):
    """Joint positions from world rotations and the root's position."""
    head = np.zeros((len(turn), len(body.names), 3))
    for i, parent in enumerate(body.parents):
        if parent < 0:
            head[:, i] = hips
        else:
            local = body.turn[parent].T @ (body.head[i] - body.head[parent])
            head[:, i] = head[:, parent] + turn[:, parent] @ local
    return head


def limb(a, b, c, hint):
    """Middle joint between a and c for bone lengths b = (upper, lower)."""
    axis = c - a
    reach = float(np.linalg.norm(axis))
    upper, lower = b
    if not abs(upper - lower) < reach < upper + lower:
        raise ValueError(f"Target at {reach:.3f} m, limb is {upper + lower:.3f} m")
    axis = axis / reach
    along = (upper**2 - lower**2 + reach**2) / (2 * reach)
    side = hint - a
    side = unit(side - axis * (side @ axis))
    return a + along * axis + math.sqrt(upper**2 - along**2) * side


def foot_angles(relative):
    """Yaw, toe-up pitch and roll of a foot's rotation away from flat rest."""
    a = -relative[..., :, 1]
    yaw = np.arctan2(a[..., 0], -a[..., 1])
    pitch = np.arcsin(np.clip(a[..., 2], -1, 1))
    q = np.swapaxes(about("z", yaw) @ about("x", -pitch), -1, -2) @ relative
    return np.unwrap(yaw), pitch, np.arctan2(q[..., 0, 2], q[..., 0, 0])


def foot_turn(yaw, pitch, roll):
    return about("z", yaw) @ about("x", -np.asarray(pitch)) @ about("y", roll)


def travel(points, floor):
    """Root path that keeps the lowest sole point still.

    points (T, P, 3) are sole points relative to the root, already turned to the
    heading. floor (P,) is each one's height when it touches the ground.
    """
    height = points[..., 2] - floor
    height = height - height.min(1, keepdims=True)
    path = np.zeros((len(points), 2))
    now = int(height[0].argmin())
    for i in range(1, len(points)):
        # Stay on the same point until another is clearly lower, or the pivot
        # would flicker between two points that both touch.
        if height[i, now] > 0.004:
            now = int(height[i].argmin())
        path[i] = path[i - 1] - (points[i, now, :2] - points[i - 1, now, :2])
    return path


def plant(toe, heel, yaw, pitch, floor, sole):
    """Hold a foot still whenever its toe joint or heel is down.

    Returns (toe joint, yaw, pitch, roll scale, planted, toe flat) per step.
    toe and heel are world tracks of the two sole points, and sole is the vector
    from heel to toe joint at rest. A foot lands on the heel, rolls flat, then
    rolls off over the toe joint.
    """
    z_toe, z_heel = floor
    dt = 1 / RATE

    def speed(p):
        return np.linalg.norm(np.gradient(p[:, :2], dt, axis=0), axis=1)

    toe_down = tidy((toe[:, 2] < z_toe + 0.022) & (speed(toe) < 0.45), 3, 4)
    heel_down = tidy((heel[:, 2] < z_heel + 0.022) & (speed(heel) < 0.45), 3, 3)
    down = tidy(toe_down | heel_down, 2, 5)
    if not down.any():
        raise ValueError("This foot never touches the floor")
    goal = dict(toe=toe.copy(), yaw=yaw.copy(), pitch=pitch.copy())
    for a, b in runs(down):
        flat = np.flatnonzero(toe_down[a:b] & heel_down[a:b]) + a
        if not len(flat):
            flat = np.flatnonzero(toe_down[a:b]) + a
        if not len(flat):
            flat = np.arange(a, b)
        first, last = flat[0], flat[-1]
        goal["yaw"][a:b] = yaw[flat].mean()
        lean = pitch[a:b] - pitch[flat].mean()
        steps = np.arange(a, b)
        lean = np.where(steps < first, np.maximum(lean, 0), lean)
        lean = np.where(steps > last, np.minimum(lean, 0), lean)
        lean[(steps >= first) & (steps <= last)] = 0
        goal["pitch"][a:b] = smooth(lean, 0.7)
        spot = np.array([*toe[flat, :2].mean(0), z_toe])
        back = spot - about("z", goal["yaw"][a]) @ sole
        # On the heel, the toe joint swings up and back around it.
        up = np.maximum(goal["pitch"][a:b], 0)
        goal["toe"][a:b] = back + foot_turn(goal["yaw"][a:b], up, 0 * up) @ sole
    # Between two plants, fade the correction of one into that of the next.
    out = {}
    raw = dict(toe=toe, yaw=yaw, pitch=pitch)
    solid = np.flatnonzero(down)
    steps = np.arange(len(down))
    prior = np.maximum.accumulate(np.where(down, steps, -1))
    after = np.minimum.accumulate(np.where(down, steps, len(down))[::-1])[::-1]
    prior = np.where(prior < 0, solid[0], prior)
    after = np.where(after >= len(down), solid[-1], after)
    span = np.maximum(after - prior, 1)
    u = ease((steps - prior) / span)
    for key, value in raw.items():
        fix = goal[key] - value
        w = u.reshape(-1, *[1] * (value.ndim - 1))
        mix = fix[prior] * (1 - w) + fix[after] * w
        out[key] = np.where(
            down.reshape(-1, *[1] * (value.ndim - 1)), goal[key], value + mix
        )
    # Roll returns in the air, away from both contacts.
    air = np.sin(np.pi * np.clip((steps - prior) / span, 0, 1)) ** 2
    since = (steps - prior) / RATE
    # Toes stay flat as the heel lifts, then straighten within a fifth second.
    toes = np.where(down, np.minimum(out["pitch"], 0), 0)
    toes = np.where(down, toes, toes[prior] * (1 - ease(since / 0.2)))
    return out["toe"], out["yaw"], out["pitch"], np.where(down, 0, air), down, toes


def tow(grip, heading, case):
    """Axle track, direction and tilt of a two-wheeled case behind a grip.

    The wheels can only roll, so the axle always moves along the case's own
    direction. Returns (axle (T, 3), yaw, tilt from upright, rolled distance).
    """
    grip = np.asarray(grip, float)
    size = math.hypot(case.ahead, case.along)
    rise = grip[:, 2] - WHEEL_R
    if np.any(rise >= size * 0.995):
        raise ValueError(f"A grip at {grip[:, 2].max():.2f} m lifts the wheels")
    # grip = axle + ahead * (cos t, -sin t) + along * (sin t, cos t)
    tilt = np.arccos(rise / size) - math.atan2(case.ahead, case.along)
    trail = case.along * np.sin(tilt) + case.ahead * np.cos(tilt)
    yaw = np.empty(len(grip))
    axle = np.empty((len(grip), 2))
    yaw[0] = heading[0]

    def ahead(angle):
        return np.array([math.sin(angle), -math.cos(angle)])

    axle[0] = grip[0, :2] - trail[0] * ahead(yaw[0])
    rolled = np.zeros(len(grip))
    for i in range(1, len(grip)):
        angle, centre = yaw[i - 1], axle[i - 1]
        for _ in range(12):
            # Midpoint rule: roll along the mean direction of the step.
            way = ahead((angle + yaw[i - 1]) / 2)
            gap = grip[i, :2] - axle[i - 1]
            along, across = gap @ way, gap[0] * way[1] - gap[1] * way[0]
            reach = math.sqrt(max(trail[i] ** 2 - across**2, 0))
            step = along - reach
            centre = axle[i - 1] + step * way
            ray = grip[i, :2] - centre
            angle = math.atan2(ray[0], -ray[1])
            angle += math.tau * round((yaw[i - 1] - angle) / math.tau)
        yaw[i], axle[i] = angle, centre
        rolled[i] = rolled[i - 1] + step
    height = np.full(len(grip), WHEEL_R)
    return np.column_stack([axle, height]), yaw, tilt, rolled


def case_turn(yaw, tilt):
    """Case frame in the world: X ahead, Y left, Z along the rails."""
    ahead = np.stack([np.sin(yaw), -np.cos(yaw), np.zeros_like(yaw)], -1)
    up = np.array([0.0, 0, 1])
    c, s = np.cos(tilt)[..., None], np.sin(tilt)[..., None]
    x, z = c * ahead - s * up, s * ahead + c * up
    return np.stack([x, np.cross(z, x), z], -1)


def skid(axle, yaw):
    """Largest sideways speed of the wheels in m/s."""
    move = np.diff(axle[:, :2], axis=0) * RATE
    mean = (yaw[1:] + yaw[:-1]) / 2
    side = np.stack([np.cos(mean), np.sin(mean)], 1)
    return float(np.abs((move * side).sum(1)).max())


def solve(body, take, heading, case, *, origin=(0.0, 0.0)):
    """Everything needed to pose the character and the case at every step."""
    at = {n: i for i, n in enumerate(body.names)}
    count = len(take)
    heading = np.asarray(heading, float)
    turn = np.einsum("tij,tbjk->tbik", about("z", heading), take)
    rate = np.gradient(heading, 1 / RATE)
    # Look into the turn: the head leads and the chest follows halfway.
    ahead = np.interp(
        np.arange(count) + 0.35 * RATE, np.arange(count), heading, right=heading[-1]
    )
    lead = smooth(np.clip(ahead - heading, -0.5, 0.5), 5)
    depth = {}
    for i, name in enumerate(body.names):
        chain, j = [name], body.parents[i]
        while j >= 0:
            chain.append(body.names[j])
            j = body.parents[j]
        depth[name] = chain
    for i, name in enumerate(body.names):
        if "Neck" in depth[name] and "L Clavicle" not in depth[name]:
            share = 0.45 if "R Clavicle" in depth[name] else 1.0
        elif "Spine1" in depth[name] or "L Clavicle" in depth[name]:
            share = 0.45
        else:
            continue
        turn[:, i] = about("z", lead * share) @ turn[:, i]

    # Sole points relative to the root.
    head = forward(body, turn, np.zeros(3))
    local, floor, tracks = {}, [], []
    for s in "LR":
        foot, toe = at[f"{s} Foot"], at[f"{s} Toe0"]
        ankle = body.head[foot]
        local[s] = dict(
            toe=body.turn[foot].T @ (body.head[toe] - ankle),
            heel=body.turn[foot].T @ (np.asarray(body.marks[s]["heel"]) - ankle),
            tip=body.turn[toe].T @ (np.asarray(body.marks[s]["tip"]) - body.head[toe]),
        )
        tracks += [head[:, toe], head[:, foot] + turn[:, foot] @ local[s]["heel"]]
        floor += [body.head[toe][2], body.marks[s]["heel"][2]]
    points, floor = np.stack(tracks, 1), np.array(floor)
    path = travel(points, floor)
    drop = -(points[..., 2] - floor).min(1)
    speed = np.linalg.norm(np.gradient(smooth(path, 12), 1 / RATE, axis=0), axis=1)
    lean = np.arctan(speed * smooth(rate, 6) / G)
    # Turning left (positive heading rate) needs a lean to the left.
    left = np.stack([np.cos(heading), np.sin(heading)], 1)
    root = np.column_stack([path, smooth(drop, 1.5)])
    root[:, :2] += left * (drop * np.tan(lean))[:, None]
    root[:, :2] += np.asarray(origin) - root[0, :2]
    path = path + np.asarray(origin) - path[0]
    fore = about("z", heading)
    tip_over = fore @ about("y", lean) @ np.swapaxes(fore, -1, -2)
    for i, name in enumerate(body.names):
        if not any(j in depth[name] for j in ("L Thigh", "R Thigh")):
            turn[:, i] = tip_over @ turn[:, i]

    feet = {}
    for k, s in enumerate("LR"):
        foot, toe = at[f"{s} Foot"], at[f"{s} Toe0"]
        base = np.column_stack([path, drop])
        world = [points[:, 2 * k + j] + base for j in (0, 1)]
        yaw, pitch, roll = foot_angles(turn[:, foot] @ body.turn[foot].T)
        spot, yaw, pitch, air, down, toes = plant(
            *world,
            yaw,
            pitch,
            floor[2 * k : 2 * k + 2],
            body.head[toe] - np.asarray(body.marks[s]["heel"]),
        )
        flat = foot_turn(yaw, pitch, roll * air)
        turn[:, foot] = flat @ body.turn[foot]
        turn[:, toe] = foot_turn(yaw, pitch - toes, roll * air) @ body.turn[toe]
        # Lift a swinging foot that would brush the floor. It has to come down
        # steeply: a sole that skims the last steps would visibly skate.
        heel = (turn[:, foot] @ (local[s]["heel"] - local[s]["toe"]))[:, 2]
        low = np.minimum(np.minimum(heel, (turn[:, toe] @ local[s]["tip"])[:, 2]), 0)
        steps = np.arange(count)
        wait = np.abs(steps[:, None] - steps[down]).min(1)
        clear = 0.007 + 0.008 * np.minimum(wait / 5, 1)
        need = np.maximum(0, clear - (low + spot[:, 2])) * ~down
        spot[:, 2] += np.maximum(need, smooth(need, 1.5)) * ~down
        ankle = spot - turn[:, foot] @ local[s]["toe"]
        feet[s] = dict(toe=spot, ankle=ankle, down=down)

    # Lower the hips where a planted foot would otherwise be out of reach.
    for _ in range(4):
        head = forward(body, turn, root)
        need = np.zeros(count)
        for s in "LR":
            i, j, k = (at[f"{s} {n}"] for n in LEG[:3])
            length = np.linalg.norm(body.head[j] - body.head[i]) + np.linalg.norm(
                body.head[k] - body.head[j]
            )
            gap = head[:, i] - feet[s]["ankle"]
            flat = np.linalg.norm(gap[:, :2], axis=1)
            top = np.sqrt(np.maximum((0.9985 * length) ** 2 - flat**2, 0))
            need = np.maximum(need, gap[:, 2] - top)
        if need.max() < 1e-4:
            break
        root[:, 2] -= np.maximum(need, smooth(need, 3))
    head = forward(body, turn, root)

    def point(t, name, child, direction):
        i, j = at[name], at[child]
        rest = turn[t, i] @ (body.turn[i].T @ (body.head[j] - body.head[i]))
        turn[t, i] = between(rest, direction) @ turn[t, i]

    def bones(*chain):
        i, j, k = (at[n] for n in chain)
        return (
            float(np.linalg.norm(body.head[j] - body.head[i])),
            float(np.linalg.norm(body.head[k] - body.head[j])),
        )

    for s in "LR":
        chain = [f"{s} {n}" for n in LEG[:3]]
        sizes = bones(*chain)
        for t in range(count):
            hip, ankle = head[t, at[chain[0]]], feet[s]["ankle"][t]
            knee = limb(hip, sizes, ankle, head[t, at[chain[1]]])
            point(t, chain[0], chain[1], knee - hip)
            point(t, chain[1], chain[2], ankle - knee)
    head = forward(body, turn, root)

    # The case is heavy, so its handle follows the shoulder without the bounce
    # of each step. The hand then follows the handle.
    arm = ("R UpperArm", "R Forearm", "R Hand")
    sizes = bones(*arm)
    shoulder = head[:, at[arm[0]]]
    knuckle = body.head[at["R Finger2"]] - body.head[at["R Hand"]]
    across = body.head[at["R Finger4"]] - body.head[at["R Finger1"]]
    rest = np.stack(
        [unit(knuckle), unit(np.cross(np.cross(knuckle, across), knuckle))], 1
    )
    rest = np.column_stack([rest, np.cross(rest[:, 0], rest[:, 1])])
    palm = float(np.linalg.norm(knuckle))
    calm = smooth(shoulder, 0.12 * RATE)
    facing = smooth(heading, 0.08 * RATE)
    back = np.stack([-np.sin(facing), np.cos(facing), np.zeros(count)], 1)
    right = np.stack([-np.cos(facing), -np.sin(facing), np.zeros(count)], 1)
    # The arm hangs a third of the way back from vertical.
    fall = 0.78 * sum(sizes)
    grip_z = calm[:, 2].mean() - fall - palm * 0.9 - KNUCKLE_M
    # Trail the arm as far as the bouncing shoulder allows without locking it.
    for reach in np.arange(0.94, 0.79, -0.02):
        span = reach * sum(sizes)
        behind = math.sqrt(span**2 - fall**2 - 0.05**2)
        target = calm + back * (behind + PALM_M) + right * 0.05
        grip = np.column_stack([target[:, :2], np.full(count, grip_z)])
        axle, yaw, tilt, rolled = tow(grip, heading, case)
        frame = case_turn(yaw, tilt)
        # The bar lies in the bent fingers: palm to the back, thumb inwards.
        bar = frame[..., 1]
        down = unit(np.array([0, 0, -1.0]) + 0.22 * back)
        down = unit(down - bar * (down * bar).sum(1, keepdims=True))
        hand = np.stack([down, -bar, np.cross(down, -bar)], -1)
        wrist = grip - down * (palm * 0.9 + KNUCKLE_M) - hand[..., 2] * PALM_M
        far = np.linalg.norm(wrist - shoulder, axis=1).max()
        if far < 0.985 * sum(sizes):
            break
    else:
        raise ValueError(f"The arm would have to stretch to {far:.2f} m")
    for t in range(count):
        hint = shoulder[t] + 0.06 * right[t] + 0.5 * back[t] - (0, 0, 0.2)
        elbow = limb(shoulder[t], sizes, wrist[t], hint)
        palm_turn = hand[t] @ rest.T @ body.turn[at[arm[2]]]
        point(t, arm[0], arm[1], elbow - shoulder[t])
        # Turn the forearm with the hand, or the wrist wrings like a cloth.
        i = at[arm[1]]
        turn[t, i] = palm_turn @ body.turn[at[arm[2]]].T @ body.turn[i]
        point(t, arm[1], arm[2], wrist[t] - elbow)
        turn[t, at[arm[2]]] = palm_turn
        curl(body, turn[t], at, hand[t], palm_turn)
    head = forward(body, turn, root)
    return dict(
        turn=turn,
        head=head,
        feet=feet,
        grip=grip,
        wrist=wrist,
        axle=axle,
        case_yaw=yaw,
        tilt=tilt,
        rolled=rolled,
        heading=heading,
        speed=speed,
    )


# Bend of the finger joints in degrees from the palm's direction, base to tip.
# Found by a random search over 2500 grips for both characters: these wrap the bar
# with the fingers at most 6 mm inside it.
CURL = (22, 97, 202)


def curl(body, turn, at, hand, palm_turn):
    """Hook the fingers of the right hand around the bar."""
    down, _, palm = hand.T
    rest_hand = body.turn[at["R Hand"]]
    for finger in range(1, 5):
        names = [f"R Finger{finger}{k}" for k in ("", "1", "2")]
        for k, (name, bend) in enumerate(zip(names, CURL, strict=True)):
            i = at[name]
            turn[i] = palm_turn @ rest_hand.T @ body.turn[i]
            if k < 2:
                j = at[names[k + 1]]
                now = turn[i] @ (body.turn[i].T @ (body.head[j] - body.head[i]))
            else:
                # Finger tips have no child bone. The skin follows local +X.
                now = turn[i][:, 0]
            angle = math.radians(bend)
            aim = math.cos(angle) * down + math.sin(angle) * palm
            turn[i] = between(now, aim) @ turn[i]
    thumb = [f"R Finger0{k}" for k in ("", "1", "2")]
    ways = ((0.75, -0.45, 0.5), (0.7, 0.1, 0.7), (0.45, 0.55, 0.7))
    for k, (name, way) in enumerate(zip(thumb, ways, strict=True)):
        i = at[name]
        turn[i] = palm_turn @ rest_hand.T @ body.turn[i]
        if k < 2:
            j = at[thumb[k + 1]]
            now = turn[i] @ (body.turn[i].T @ (body.head[j] - body.head[i]))
        else:
            now = turn[i][:, 0]
        turn[i] = between(now, hand @ np.asarray(way)) @ turn[i]


def bar_gap(points, frame, axle, case):
    """Distance of points from the surface of the handle bar, negative inside.

    The bar is 163 mm long and oval, 36 by 22 mm. Its mesh has inner faces, so a
    nearest-face test cannot tell inside from outside.
    """
    p = (np.asarray(points) - axle) @ frame - (case.ahead, 0, case.along)
    oval = (np.hypot(p[:, 0] / 0.018, p[:, 2] / 0.011) - 1) * 0.0135
    past = np.maximum(np.abs(p[:, 1]) - 0.0815, 0)
    return np.where(past > 0, np.hypot(np.maximum(oval, 0), past), oval)


def drift(track, down):
    """Largest distance a planted point strays within one plant, in metres."""
    worst = 0.0
    for a, b in runs(down):
        part = np.asarray(track)[a:b, :2]
        worst = max(worst, float(np.linalg.norm(part - part[0], axis=1).max()))
    return worst
