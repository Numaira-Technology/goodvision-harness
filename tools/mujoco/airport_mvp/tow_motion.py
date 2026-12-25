"""Solve a traveller who starts, walks, turns and stops, with a rolling case or none.

A case on two wheels is towed, leaning. A case on four castors stands upright and
is pushed ahead of the right leg. A baggage cart is pushed with both hands.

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
LEAVE_M = 0.013  # Height of a sole one step after it has left the floor.
BRAKE = 0.35  # Share of the walking speed given up per second while stopping.
G = 9.81
# Rocketbox hangs both legs from the spine, so chains come from `parents`.
LEG = ("Thigh", "Calf", "Foot", "Toe0")
LEGS = ("L Thigh", "R Thigh")
WHEEL_R = 0.032
# Seconds to stand the case up. The grip then rests this far beside and ahead of
# the shoulder, with the hand rolled this far over the bar.
STAND_S, ASIDE_M, REST_M = 1.65, 0.15, 0.10
REST_ROLL = math.radians(45)
# From the hand bones to the middle of the bar they close around.
PALM_M, KNUCKLE_M = 0.050, 0.012
FLARE_M = 0.06  # How far out the elbow of a holding arm is turned, at the shoulder.


class Body(NamedTuple):
    """A character's rest pose. Heads and marks are world positions."""

    names: list
    parents: list  # Index of each bone's parent, -1 for the root.
    turn: np.ndarray  # (B, 3, 3) rest rotations.
    head: np.ndarray  # (B, 3) rest joint positions.
    # {"L": {"heel": xyz, "tip": xyz, "edge": (N, 3)}, "R": ...} on the soles. edge,
    # if there, is what touches first as the toes point down: toecaps curve up.
    marks: dict


NARROW_M = 0.111  # Half the width of the first case, which ASIDE_M was found for.


class Upright(NamedTuple):
    """What a case on castors needs besides its bar."""

    castors: tuple  # (x, y) of every swivel axis.
    trail: float  # From the swivel axis back to the wheel's axle.
    back: float  # x of the face towards the traveller.


class Case(NamedTuple):
    """The handle bar's centre in the case frame, whose X is on the rails' side.

    The origin of a towed case is on its axle and X points ahead. An upright one
    has it on the floor in the middle, with X towards the traveller.
    """

    ahead: float
    along: float
    wheel: float = WHEEL_R  # Radius.
    bar: tuple = (0.036, 0.022, 0.163)  # Its oval section, ahead and up, and length.
    half: float = NARROW_M  # Half its width.
    upright: Upright | None = None


class Cart(NamedTuple):
    """A baggage cart. Its origin is on the floor below the rear axle, X points ahead.

    The two rear wheels are fixed, the front ones are castors.
    """

    ahead: float  # The handle bar's centre, behind the axle and so negative.
    along: float
    bar: tuple  # Its section, ahead and up, and length.
    grip: float  # y of the left hand, the right one's is the opposite.
    axle: float  # y of the left rear wheel.
    castors: tuple  # (x, y) of every swivel axis.
    trail: float
    walls: tuple  # (x, low, high): what legs meet at x, between two heights.


def lineage(body, i):
    """A bone's name and those of all its parents."""
    chain = []
    while i >= 0:
        chain.append(body.names[i])
        i = body.parents[i]
    return chain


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


def nearest(clip, pose):
    """The frame of a clip that looks most like a pose."""
    return int(((clip - pose) ** 2).sum((1, 2, 3)).argmin())


def carry(before, part):
    """Start a clip in the pose `before` and fade the difference out."""
    fade = 1 - ease(np.arange(len(part)) / (SEAM_S * CLIP_FPS))
    gap = np.broadcast_to(before @ np.swapaxes(part[0], -1, -2), part.shape)
    return blend(np.broadcast_to(np.eye(3), part.shape), gap, fade) @ part


def join(start, walk, stop, *, loops, idle_s=0.25, hold_s=0.75):
    """One take from three clips, sampled at RATE.

    A clip is (T, B, 3, 3): world rotations of the body's bones, 30 per second.

    Rocketbox cuts its start and stop clips to meet the walk at one phase: the
    first frame for women, half a stride later for men. The small difference
    left at each seam fades out instead of popping.

    Returns the take and the steps at which the walk and the stop begin.
    """
    loop = walk[:-1]
    meet = nearest(loop, start[-1])
    walk = np.concatenate([loop[meet:], loop[: meet + 1]])
    parts = [start[:-1], *[walk[:-1]] * loops, stop]
    arrive = [None, start[-1], *[None] * (loops - 1), walk[-1]]
    out = [
        part if before is None else carry(before, part)
        for part, before in zip(parts, arrive, strict=True)
    ]
    take = np.concatenate(out)
    idle, hold = round(idle_s * CLIP_FPS), round(hold_s * CLIP_FPS)
    take = np.concatenate([take[:1]] * idle + [take] + [take[-1:]] * hold)
    count = int((len(take) - 1) / CLIP_FPS * RATE) + 1
    at = np.arange(count) * CLIP_FPS / RATE
    low = np.minimum(at.astype(int), len(take) - 2)
    walks = idle + len(start) - 1
    stops = walks + loops * (len(walk) - 1)
    seams = [round(k / CLIP_FPS * RATE) for k in (walks, stops)]
    return blend(take[low], take[low + 1], at - low), *seams


def soles(body, turn):
    """Toe joint and heel of both feet relative to the root, and their rest
    heights: (T, 4, 3) and (4,), in the order left toe, left heel, right toe."""
    at = {n: i for i, n in enumerate(body.names)}
    head = forward(body, turn, np.zeros(3))
    tracks, floor = [], []
    for s in "LR":
        foot, toe = at[f"{s} Foot"], at[f"{s} Toe0"]
        heel = np.asarray(body.marks[s]["heel"]) - body.head[foot]
        heel = turn[:, foot] @ (body.turn[foot].T @ heel)
        tracks += [head[:, toe], head[:, foot] + heel]
        floor += [body.head[toe][2], body.marks[s]["heel"][2]]
    return np.stack(tracks, 1), np.array(floor)


def slow_down(body, walk, stop):
    """Make a stop clip take over the walk's stride and pace, then only brake.

    Rocketbox's male stop was captured at 1.5 m/s with 0.8 m steps and his walk
    at 1.0 m/s with 0.6 m steps, so played as it is he speeds up to stop.
    """

    def stride(clip):
        points, _ = soles(body, clip)
        return np.linalg.norm((points[:, 0] - points[:, 2])[:, :2], axis=1).max()

    def pace(clip):
        path = travel(*soles(body, clip))
        return np.linalg.norm(np.gradient(path, 1 / CLIP_FPS, axis=0), axis=1)

    # Before scaling: Rocketbox cut this frame to meet the walk.
    before = walk[nearest(walk[:-1], stop[0])]
    share = min(1.0, stride(walk) / stride(stop))
    still = np.broadcast_to(stop[-1], stop.shape)
    stop = blend(still, stop, np.full(len(stop), share))
    # Closing the gap at the seam moves the feet too, so it counts as speed.
    stop = carry(before, stop)
    cruise = pace(walk)[1:-1].mean()
    own = np.maximum(smooth(pace(stop), 4), 0.05)
    # Ask for a little less speed with every step, but never hurry the clip.
    allowed = cruise * (1 - BRAKE * np.arange(len(stop)) / CLIP_FPS)
    rate = smooth(np.clip(allowed / own, 0.4, 1), 2)
    when = np.concatenate([[0], np.cumsum(2 / (rate[1:] + rate[:-1]))])
    at = np.interp(np.arange(int(when[-1]) + 1), when, np.arange(len(stop)))
    low = np.minimum(at.astype(int), len(stop) - 2)
    return blend(stop[low], stop[low + 1], at - low)


def looped(walk, seconds, phase=0.0, pace=1.0):
    """An endless stride, for clips that must start and end in mid-walk.

    pace scales the tempo. The planted foot drives the travel, so the speed over
    the ground follows without sliding.
    """
    turn = walk[:-1]
    step = pace * CLIP_FPS / RATE
    at = phase * len(turn) + np.arange(round(seconds * RATE) + 1) * step
    low = at.astype(int)
    return blend(turn[low % len(turn)], turn[(low + 1) % len(turn)], at - low)


def settle(body, walk, stop, idle, *, walk_s, seconds, pace=1.0):
    """Walk for walk_s, brake, then stand with the small movements of an idle clip.

    Only what hangs above the hips takes them. Rocketbox's idle stands with the feet
    elsewhere, and stepping over to them would be a slide.
    """
    loop, stop = walk[:-1], slow_down(body, walk, stop)
    meet, frames = nearest(loop, stop[0]), round(walk_s * CLIP_FPS * pace)
    into = loop[(meet - frames + np.arange(frames)) % len(loop)]
    stop = carry(loop[meet], stop)
    need = math.ceil(seconds * CLIP_FPS * pace) + 2 - len(into) - len(stop)
    if need < 1:
        raise ValueError(f"No time to stand after {walk_s} s of walking")
    # There and back again, or the pose would jump where the clip starts over.
    round_trip = np.concatenate([idle, idle[-2:0:-1]])
    calm = round_trip[np.arange(1, need + 1) % len(round_trip)]
    legs = [
        any(leg in lineage(body, i) for leg in LEGS) for i in range(len(body.names))
    ]
    held = np.array([n == "Pelvis" for n in body.names]) | legs
    stand = calm @ np.swapaxes(idle[0], -1, -2) @ stop[-1]
    stand[:, held] = stop[-1][held]
    take = np.concatenate([into, stop, stand])
    at = np.arange(round(seconds * RATE) + 1) * pace * CLIP_FPS / RATE
    low = at.astype(int)
    return blend(take[low], take[low + 1], at - low)


def headings(count, turns):
    """Heading per step from (start s, end s, degrees) turns, eased in and out."""
    t = np.arange(count) / RATE
    total = np.zeros(count)
    for a, b, degrees in turns:
        total += math.radians(degrees) * ease((t - a) / (b - a))
    return total


def steady(x, sigma):
    """Gaussian filter along time that keeps the speed at both ends."""
    x = np.asarray(x, float)
    r = min(math.ceil(3 * sigma), len(x) - 1)
    before = 2 * x[:1] - x[r:0:-1]
    after = 2 * x[-1:] - x[-2 : -r - 2 : -1]
    return smooth(np.concatenate([before, x, after]), sigma)[r : r + len(x)]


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


def ahead_of(yaw):
    return np.stack([np.sin(yaw), -np.cos(yaw)], -1)


def trailer(lead, trail, yaw0, *, parts=1):
    """Roll an axle behind a leading point at the distances `trail`.

    Wheels only roll, so the axle always moves along the trailer's own direction.
    Steps longer than the trail swing it from side to side, which happens to a
    castor of 13 mm at walking speed: cut them into `parts`.
    Returns (axle (T, 2), yaw, rolled distance).
    """
    if parts > 1:
        fine = np.arange((len(lead) - 1) * parts + 1) / parts
        lead = np.stack([np.interp(fine, np.arange(len(lead)), v) for v in lead.T], 1)
        return tuple(v[::parts] for v in trailer(lead, trail, yaw0))
    trail = np.broadcast_to(np.asarray(trail, float), len(lead))
    yaw, rolled = np.empty(len(lead)), np.zeros(len(lead))
    axle = np.empty((len(lead), 2))
    yaw[0] = yaw0
    axle[0] = lead[0] - trail[0] * ahead_of(yaw0)
    for i in range(1, len(lead)):
        angle, centre = yaw[i - 1], axle[i - 1]
        for _ in range(12):
            # Midpoint rule: roll along the mean direction of the step.
            way = ahead_of((angle + yaw[i - 1]) / 2)
            gap = lead[i] - axle[i - 1]
            along, across = gap @ way, gap[0] * way[1] - gap[1] * way[0]
            step = along - math.sqrt(max(trail[i] ** 2 - across**2, 0))
            centre = axle[i - 1] + step * way
            ray = lead[i] - centre
            angle = math.atan2(ray[0], -ray[1])
            angle += math.tau * round((yaw[i - 1] - angle) / math.tau)
        yaw[i], axle[i] = angle, centre
        rolled[i] = rolled[i - 1] + step
    return axle, yaw, rolled


def tow(grip, heading, case):
    """Axle track, direction and tilt of a two-wheeled case behind a grip.

    Returns (axle (T, 3), yaw, tilt from upright, rolled distance).
    """
    grip = np.asarray(grip, float)
    size = math.hypot(case.ahead, case.along)
    rise = grip[:, 2] - case.wheel
    if np.any(rise >= size * 0.995):
        raise ValueError(f"A grip at {grip[:, 2].max():.2f} m lifts the wheels")
    # grip = axle + ahead * (cos t, -sin t) + along * (sin t, cos t)
    tilt = np.arccos(rise / size) - math.atan2(case.ahead, case.along)
    trail = case.along * np.sin(tilt) + case.ahead * np.cos(tilt)
    axle, yaw, rolled = trailer(grip[:, :2], trail, heading[0])
    height = np.full(len(grip), case.wheel)
    return np.column_stack([axle, height]), yaw, tilt, rolled


def stand_up(track, grip, extra, case, begin, end):
    """Let the case coast forward and stand up from step `begin` to `end`.

    A trailer this short would swing round at the slightest sideways move of the
    hand, so from here on the case leads: it keeps its direction, rolls straight
    and the grip follows from its tilt. `extra` is how far the hand moves forward
    past where it would tow. Returns the new track and grip.
    """
    axle, yaw, tilt, rolled = (v.copy() for v in track)
    steps = np.arange(len(yaw))
    late = steps > begin
    u = ease((steps - begin) / (end - begin))
    way = np.array([math.sin(yaw[begin]), -math.cos(yaw[begin])])
    tilt[late] = (tilt[begin] * (1 - u))[late]
    yaw[late] = yaw[begin]
    trail = case.along * np.sin(tilt) + case.ahead * np.cos(tilt)
    gone = (grip[:, :2] - axle[begin, :2]) @ way + extra * u - trail
    axle[late, :2] = axle[begin, :2] + gone[late, None] * way
    rolled[late] = rolled[begin] + gone[late]
    grip = grip.copy()
    grip[late, :2] = axle[late, :2] + trail[late, None] * way
    high = case.along * np.cos(tilt) - case.ahead * np.sin(tilt)
    grip[late, 2] = case.wheel + high[late]
    return (axle, yaw, tilt, rolled), grip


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


def drag(speed, stops, case, *, shoulder, heading, sizes, palm, flare=FLARE_M):
    """Tow a leaning case, and stand it up beside the traveller at a stop."""
    count = len(shoulder)
    calm = smooth(shoulder, 0.12 * RATE)
    facing = smooth(heading, 0.08 * RATE)
    back = np.stack([-np.sin(facing), np.cos(facing), np.zeros(count)], 1)
    right = np.stack([-np.cos(facing), -np.sin(facing), np.zeros(count)], 1)
    # The arm hangs a third of the way back from vertical.
    fall = 0.78 * sum(sizes)
    grip_z = calm[:, 2].mean() - fall - palm * 0.9 - KNUCKLE_M
    steps, aside, rise = np.arange(count), np.full(count, 0.05), np.zeros(count)
    begin = end = None
    if stops is not None:
        slow = speed < 0.75 * speed[: stops + 1].max()
        begin = stops + int(np.argmax(slow[stops:]))
        end = begin + round(STAND_S * RATE)
        if not slow[stops:].any() or end >= count:
            raise ValueError("The take ends before the case can stand up")
        # Swing the case out first, or it would roll into the leg.
        lane = ease((steps - begin) / RATE / 1.4 + 1.3)
        aside += (ASIDE_M + case.half - NARROW_M - 0.05) * lane
        rise = ease((steps - begin) / (end - begin))
    # Trail the arm as far as the bouncing shoulder allows without locking it.
    for reach in np.arange(0.94, 0.79, -0.02):
        span = reach * sum(sizes)
        behind = np.sqrt(np.maximum(span**2 - fall**2 - aside**2, 0))
        target = calm + back * (behind + PALM_M)[:, None] + right * aside[:, None]
        grip = np.column_stack([target[:, :2], np.full(count, grip_z)])
        track = tow(grip, heading, case)
        if begin is not None:
            extra = behind[-1] + PALM_M + REST_M
            track, grip = stand_up(track, grip, extra, case, begin, end)
        axle, yaw, tilt, rolled = track
        frame = case_turn(yaw, tilt)
        # The bar lies in the bent fingers: palm to the back, thumb inwards. On
        # an upright case the hand rolls over the bar and rests on it.
        bar = frame[..., 1]
        roll = (math.radians(-12.4) * (1 - rise) + REST_ROLL * rise)[:, None]
        down = -np.sin(roll) * back - np.cos(roll) * np.array([0, 0, 1.0])
        down = unit(down - bar * (down * bar).sum(1, keepdims=True))
        hand = np.stack([down, -bar, np.cross(down, -bar)], -1)
        wrist = grip - down * (palm * 0.9 + KNUCKLE_M) - hand[..., 2] * PALM_M
        far = np.linalg.norm(wrist - shoulder, axis=1).max()
        if far < 0.985 * sum(sizes):
            break
    else:
        raise ValueError(f"The arm would have to stretch to {far:.2f} m")
    return dict(
        grip=grip,
        wrist=wrist,
        hand=hand,
        axle=axle,
        case_yaw=yaw,
        tilt=tilt,
        rolled=rolled,
        stood=end,
    )


# Radii around the leg joints that an upright case has to stay clear of, and the
# free gap on top of them.
KNEE_M, ANKLE_M, TIP_M, FREE_M = 0.075, 0.055, 0.045, 0.02
# A pushing hand lies over the bar, a little less than flat. Its elbow is bent
# about as much as Travelpro advises for spinners, "approximately 90 degrees".
PUSH_ROLL, ELBOW_DEG, STRAIGHT_DEG = math.radians(68), 100.0, 145.0
LONG_DEG = 160.0  # For the tall, whose handle ends too low for a bent arm.
ROLL_RANGE = math.radians(35), math.radians(88)
# The case stands beside the legs, so the arm reaches outwards. A hand square on
# the bar would have to make up for that in the wrist.
SKEW = math.radians(15)
HAND_M = 0.045  # Half the width of the closed hand.


def elbow_hint(shoulder, aside, back, flare=FLARE_M):
    """The elbow of either arm position points down and backwards, and `flare` out."""
    return shoulder + flare * aside + 0.5 * back - (0, 0, 0.2)


def askew(roll, skew=SKEW):
    """Along a pushing hand, to its right and out of its palm, each as (ahead,
    right, up), when it is rolled that far over the bar."""
    c, s, nil = np.cos(roll), np.sin(roll), 0 * roll
    along, out = np.stack([s, nil, -c], -1), np.stack([-c, nil, -s], -1)
    side = np.array([0, math.cos(skew), 0]) - along * math.sin(skew)
    along = along * math.cos(skew) + np.array([0, math.sin(skew), 0])
    return along, side, out


def lying(roll, palm, skew=SKEW):
    """The axes of a pushing hand, and the way from the bar to its wrist."""
    along, side, out = askew(roll, skew)
    return along, side, out, -along * (palm * 0.9 + KNUCKLE_M) - out * PALM_M


def lay_hand(grip, shoulder, fore, aside, sizes, palm, skew=SKEW, flare=FLARE_M):
    """The axes of a hand on a bar it pushes, and its wrist. `aside` is the way from
    the traveller's middle to that hand, so a left hand's axes are a mirror image.

    The hand rolls on the bar as the forearm rises and falls, or the wrist would
    have to take up all of it.
    """

    def world(offset):
        x, y, z = np.moveaxis(np.broadcast_to(offset, fore.shape), -1, 0)
        up = np.column_stack([0 * z, 0 * z, z])
        return fore * x[:, None] + aside * y[:, None] + up

    roll = np.full(len(grip), PUSH_ROLL)
    for _ in range(4):
        wrist = grip + world(lying(roll, palm, skew)[-1])
        elbow = np.array(
            [
                limb(a, sizes, c, elbow_hint(a, r, -f, flare))
                for a, c, r, f in zip(shoulder, wrist, aside, fore, strict=True)
            ]
        )
        way = unit(wrist - elbow)
        rise = np.arctan2((way * fore).sum(1), -way[:, 2])
        roll = steady(np.clip(rise, *ROLL_RANGE), 0.08 * RATE)
    *axes, lift = lying(roll, palm, skew)
    return np.stack([world(axis) for axis in axes], -1), grip + world(lift)


def elbow_angle(reach, sizes):
    upper, lower = sizes
    c = (upper**2 + lower**2 - np.asarray(reach) ** 2) / (2 * upper * lower)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def nook(shoulder, legs, sizes, case, wrist, straight=STRAIGHT_DEG):
    """Where an upright case goes: (ahead, right) of its middle, from the path.

    All positions are (T, 3) ahead, right and up. legs lists (track, radius) and
    wrist is where the wrist lies from the hand's place on the bar. The case must
    clear both legs, so a wide one has to stand further out. Of the places that
    do, take the one with the most relaxed arm.
    """
    up = case.upright
    inward = max(0.0, case.bar[2] / 2 - case.bar[1] - HAND_M)
    middle = shoulder.mean(0)
    best, place = math.inf, None
    for ahead in np.arange(0.16, 0.52, 0.01):
        face = middle[0] + ahead + case.ahead - up.back
        # The innermost the case may reach is where no leg swings past its face.
        inner = -math.inf
        for track, radius in legs:
            beyond = track[:, 0] + radius + FREE_M > face
            if beyond.any():
                inner = max(inner, track[beyond, 1].max() + radius + FREE_M)
        side = max(inner + case.half, middle[1] + inward)
        hold = np.array([middle[0] + ahead, side - inward, case.along]) + wrist
        reach = np.linalg.norm(hold - shoulder, axis=1)
        if elbow_angle(reach.max(), sizes) > straight:
            continue
        bent = elbow_angle(reach.mean(), sizes)
        cost = ((bent - ELBOW_DEG) / 25) ** 2 + ((hold - middle)[1] / 0.10) ** 2
        if cost < best:
            best, place = cost, (middle[0] + ahead + case.ahead, side, inward)
    if place is None and straight < LONG_DEG:
        return nook(shoulder, legs, sizes, case, wrist, LONG_DEG)
    if place is None:
        raise ValueError("No place beside the legs is within the arm's reach")
    return place


def push(path, legs, case, *, shoulder, heading, sizes, palm, flare=FLARE_M):
    """Push an upright case on castors ahead of the right leg.

    It weighs more than the arm, so it glides along the mean path and the arm
    takes up the sway and the surge of each step.
    """
    facing = steady(heading, 0.15 * RATE)
    fore = np.column_stack([ahead_of(facing), 0 * facing])
    left = np.column_stack([-fore[:, 1], fore[:, 0], 0 * facing])
    glide = np.column_stack([steady(path, 0.35 * RATE), np.zeros(len(path))])

    def seen(points):
        rel = points - glide
        return np.stack([(rel * fore).sum(1), -(rel * left).sum(1), rel[:, 2]], axis=1)

    tracks = [(seen(track), radius) for track, radius in legs]
    lift = lying(np.array(PUSH_ROLL), palm)[-1]
    ahead, side, inward = nook(seen(shoulder), tracks, sizes, case, lift)

    def world(offset):
        x, y, z = np.moveaxis(np.broadcast_to(offset, fore.shape), -1, 0)
        up = np.column_stack([0 * z, 0 * z, z])
        return fore * x[:, None] - left * y[:, None] + up

    axle = glide + world((ahead, side, 0))
    grip = glide + world((ahead - case.ahead, side - inward, case.along))
    yaw = facing + math.pi
    frame = case_turn(yaw, 0 * yaw)
    move = np.gradient(axle[:, :2], axis=0)
    pace = np.linalg.norm(move, axis=1) * RATE
    rolling = pace > 0.05
    first = move[int(np.argmax(rolling))]
    way = math.atan2(first[0], -first[1]) if rolling.any() else facing[0]
    castor, turned = [], []
    for x, y in case.upright.castors:
        pivot = (axle + frame @ np.array([x, y, 0]))[:, :2]
        _, angle, gone = trailer(pivot, case.upright.trail, way, parts=16)
        castor.append(angle)
        turned.append(gone)
    hand, wrist = lay_hand(grip, shoulder, fore, -left, sizes, palm, flare=flare)
    moving = np.flatnonzero(pace > 0.0005)
    return dict(
        grip=grip,
        wrist=wrist,
        hand=hand,
        axle=axle,
        case_yaw=yaw,
        tilt=0 * yaw,
        castor=np.stack(castor, 1),
        rolled=np.stack(turned, 1),
        stood=int(moving[-1]) + 1 if len(moving) else 0,
    )


STEER_M = 0.12
CART_SKEW = -math.radians(14)  # The forearms come in from elbows that stand out.
CART_DEG = 112.0  # Middle of the range that elbows go through behind a cart.


def wheel_on(path, legs, cart, *, shoulders, heading, sizes, palm, flare=FLARE_M):
    """Push a cart with both hands: as near as the legs allow, or where the arms
    are at their most relaxed.

    The rear axle rolls after a point STEER_M before it, so the fixed wheels never
    skid. Led by its front, 0.7 m ahead, the bar swung out of the hands in a bend.
    `shoulders` has a track for "L" and one for "R".
    """
    facing = steady(heading, 0.15 * RATE)
    fore = np.column_stack([ahead_of(facing), 0 * facing])
    # Smoothed as much as a case, it would run ahead of whoever sets it in motion.
    # Sideways it does not follow the sway of the steps.
    calm = steady(path, 0.45 * RATE)
    surge = ((steady(path, 0.2 * RATE) - calm) * fore[:, :2]).sum(1)
    glide = np.column_stack([calm, 0 * surge]) + surge[:, None] * fore

    def before(points):
        return ((points - glide) * fore).sum(1)

    nearest = -math.inf  # Of the bar, ahead of the path.
    for track, radius in legs:
        for x, low, high in cart.walls:
            meets = (track[:, 2] + radius > low) & (track[:, 2] - radius < high)
            if meets.any():
                touch = before(track)[meets].max() + radius + FREE_M
                nearest = max(nearest, touch - (x - cart.ahead))
    lift = lying(np.array(PUSH_ROLL), palm, CART_SKEW)[-1]
    middle = np.mean([before(s) for s in shoulders.values()])

    def put(place):
        """The rear axle's track and both grips, with the bar at `place`."""
        lead = glide + (place - cart.ahead + STEER_M) * fore
        axle, yaw, rolled = trailer(lead[:, :2], STEER_M, facing[0])
        axle = np.column_stack([axle, np.zeros(len(axle))])
        frame = case_turn(yaw, 0 * yaw)
        grips = {
            s: axle + frame @ np.array([cart.ahead, k * cart.grip, cart.along])
            for s, k in (("L", 1), ("R", -1))
        }
        return axle, yaw, rolled, frame, grips

    best, place = math.inf, None
    for ahead in np.arange(0.16, 0.70, 0.01):
        if middle + ahead < nearest:
            continue
        *_, frame, grips = put(middle + ahead)
        far = [
            np.linalg.norm(grips[s] + frame @ (lift * [1, k, 1]) - shoulders[s], axis=1)
            for s, k in (("L", 1), ("R", -1))
        ]
        if np.max(far) > 0.985 * sum(sizes):
            continue
        # As far from a folded arm as from a straight one, over the whole walk.
        folded, stretched = elbow_angle(np.array([np.min(far), np.max(far)]), sizes)
        cost = abs(folded + stretched - 2 * CART_DEG)
        if cost < best:
            best, place = cost, middle + ahead
    if place is None:
        raise ValueError("The arms do not reach over the cart's frame")

    axle, yaw, rolled, frame, grips = put(place)
    castor, turned = [], []
    for x, y in cart.castors:
        pivot = (axle + frame @ np.array([x, y, 0]))[:, :2]
        _, angle, gone = trailer(pivot, cart.trail, facing[0], parts=16)
        castor.append(angle)
        turned.append(gone)
    hands, wrists = {}, {}
    for s, k in (("L", 1), ("R", -1)):
        aside = k * frame[..., 1]
        hands[s], wrists[s] = lay_hand(
            grips[s], shoulders[s], frame[..., 0], aside, sizes, palm, CART_SKEW, flare
        )
    return dict(
        wrists=wrists,
        hands=hands,
        axle=axle,
        case_yaw=yaw,
        tilt=0 * yaw,
        castor=np.stack(castor, 1),
        rolled=np.stack(turned, 1),
        # The outer wheel goes further round a bend. Left one first.
        rear=rolled[:, None] - (yaw - yaw[0])[:, None] * [cart.axle, -cart.axle],
    )


def solve(
    body,
    take,
    heading,
    case,
    *,
    origin=(0.0, 0.0),
    stops=None,
    gaze=0.0,
    flare=FLARE_M,
):
    """Everything needed to pose the character and the case at every step.

    stops is the step at which the stop clip begins. The case is then stood
    upright beside the character while they slow down. Without a case both arms
    swing as in the take. gaze turns the head to the left, in radians per step.
    flare moves the elbows of the arms that hold something away from the body.
    """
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
    depth = {name: lineage(body, i) for i, name in enumerate(body.names)}
    for i, name in enumerate(body.names):
        if "Neck" in depth[name] and "L Clavicle" not in depth[name]:
            share = 0.45 if "R Clavicle" in depth[name] else 1.0
        elif "Spine1" in depth[name] or "L Clavicle" in depth[name]:
            share = 0.45
        else:
            continue
        look = 0.0 if "L Clavicle" in depth[name] else (1 - 0.5 * (name == "Neck"))
        look *= "Neck" in depth[name] and "R Clavicle" not in depth[name]
        turn[:, i] = about("z", lead * share + look * gaze) @ turn[:, i]

    points, floor = soles(body, turn)
    local = {}
    for s in "LR":
        foot, toe = at[f"{s} Foot"], at[f"{s} Toe0"]
        ankle = body.head[foot]
        edge = body.marks[s].get("edge", body.marks[s]["tip"])
        local[s] = dict(
            toe=body.turn[foot].T @ (body.head[toe] - ankle),
            heel=body.turn[foot].T @ (np.asarray(body.marks[s]["heel"]) - ankle),
            tip=body.turn[toe].T @ (np.asarray(body.marks[s]["tip"]) - body.head[toe]),
            edge=(np.atleast_2d(edge) - body.head[toe]) @ body.turn[toe],
        )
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
        if not any(leg in depth[name] for leg in LEGS):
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
        edge = np.einsum("tj,pj->tp", turn[:, toe, 2], local[s]["edge"]).min(1)
        low = np.minimum(np.minimum(heel, edge), 0)
        steps = np.arange(count)
        wait = np.abs(steps[:, None] - steps[down]).min(1)
        clear = 0.007 + 0.008 * np.minimum(wait / 5, 1)
        # It leaves faster than it lands, already on its way forward.
        left = np.concatenate([[False], down[:-1]])
        clear[left] = np.maximum(clear[left], LEAVE_M)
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
    solved = dict(turn=turn, feet=feet, heading=heading, speed=speed, path=path)
    if case is None:
        return solved | dict(head=head)

    # The case is heavy, so its handle follows the shoulder without the bounce
    # of each step. The hand then follows the handle.
    sizes = bones("R UpperArm", "R Forearm", "R Hand")
    shoulders = {s: head[:, at[f"{s} UpperArm"]] for s in "LR"}
    _, palm = open_hand(body, at, "R")
    moving = dict(heading=heading, sizes=sizes, palm=palm, flare=flare)
    legs = []
    for s in "LR":
        toe, tip = at[f"{s} Toe0"], local[s]["tip"]
        legs += [
            (head[:, at[f"{s} Calf"]], KNEE_M),
            (feet[s]["ankle"], ANKLE_M),
            (head[:, toe], ANKLE_M),
            (head[:, toe] + turn[:, toe] @ tip, TIP_M),
        ]
    if isinstance(case, Cart):
        held = wheel_on(path, legs, case, shoulders=shoulders, **moving)
        holds = [(s, held["hands"][s], held["wrists"][s]) for s in "LR"]
    else:
        moving["shoulder"] = shoulders["R"]
        if case.upright:
            held = push(path, legs, case, **moving)
        else:
            held = drag(speed, stops, case, **moving)
        holds = [("R", held["hand"], held["wrist"])]
    facing = smooth(heading, 0.08 * RATE)
    back = np.stack([-np.sin(facing), np.cos(facing), np.zeros(count)], 1)
    right = np.stack([-np.cos(facing), -np.sin(facing), np.zeros(count)], 1)
    towed = isinstance(case, Case) and not case.upright
    ways = THUMB if towed else THUMB_ASKEW
    for s, hand, wrist in holds:
        shoulder, aside = shoulders[s], right if s == "R" else -right
        rest, _ = open_hand(body, at, s)
        arm = [f"{s} {n}" for n in ("UpperArm", "Forearm", "Hand")]
        sizes = bones(*arm)
        for t in range(count):
            hint = elbow_hint(shoulder[t], aside[t], back[t], flare)
            elbow = limb(shoulder[t], sizes, wrist[t], hint)
            palm_turn = hand[t] @ rest.T @ body.turn[at[arm[2]]]
            point(t, arm[0], arm[1], elbow - shoulder[t])
            # Turn the forearm with the hand, or the wrist wrings like a cloth.
            i = at[arm[1]]
            turn[t, i] = palm_turn @ body.turn[at[arm[2]]].T @ body.turn[i]
            point(t, arm[1], arm[2], wrist[t] - elbow)
            turn[t, at[arm[2]]] = palm_turn
            curl(body, turn[t], at, hand[t], palm_turn, ways, s)
    head = forward(body, turn, root)
    held = {k: v for k, v in held.items() if k not in ("hand", "hands", "wrists")}
    return solved | dict(head=head) | held


def open_hand(body, at, side):
    """The axes of a hand at rest, along it, towards the little finger and out of the
    palm, and the length of the palm. A left hand's axes are a mirror image."""
    wrist, *fingers = (body.head[at[f"{side} {n}"]] for n in HAND)
    knuckle, across = fingers[1] - wrist, fingers[2] - fingers[0]
    along = unit(knuckle)
    wide = unit(np.cross(np.cross(knuckle, across), knuckle))
    out = np.cross(along, wide) * (1 if side == "R" else -1)
    return np.column_stack([along, wide, out]), float(np.linalg.norm(knuckle))


HAND = ("Hand", "Finger1", "Finger2", "Finger4")
# Bend of the finger joints in degrees from the palm's direction, base to tip.
# Found by a random search over 2500 grips for both characters: these wrap the bar
# with the fingers at most 6 mm inside it.
CURL = (22, 97, 202)
THUMB = ((0.75, -0.45, 0.5), (0.7, 0.1, 0.7), (0.45, 0.55, 0.7))
THUMB_ASKEW = ((0.75, -0.45, 0.5), (0.5, 0.0, 0.9), (0.1, 0.5, 0.9))


def curl(body, turn, at, hand, palm_turn, ways=THUMB, side="R"):
    """Hook the fingers of a hand around the bar.

    ways are the directions of the thumb's bones in the axes of the hand.
    """
    down, _, palm = hand.T
    rest_hand = body.turn[at[f"{side} Hand"]]
    for finger in range(1, 5):
        names = [f"{side} Finger{finger}{k}" for k in ("", "1", "2")]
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
    thumb = [f"{side} Finger0{k}" for k in ("", "1", "2")]
    for k, (name, way) in enumerate(zip(thumb, ways, strict=True)):
        i = at[name]
        turn[i] = palm_turn @ rest_hand.T @ body.turn[i]
        if k < 2:
            j = at[thumb[k + 1]]
            now = turn[i] @ (body.turn[i].T @ (body.head[j] - body.head[i]))
        else:
            now = turn[i][:, 0]
        turn[i] = between(now, hand @ np.asarray(way)) @ turn[i]


def braking(path, landings, walks, stops):
    """How far the stop departs from plain braking, in percent of the walk.

    path is the root track and landings the (step, place) of every footfall in
    order. walks and stops are the steps at which the walk and the stop begin.
    Speeds are means over one step's time, which hides the bounce of a gait.
    """
    path = np.asarray(path, float)[:, :2]
    along = np.concatenate([[0], np.linalg.norm(np.diff(path, axis=0), axis=1)])
    along = np.cumsum(along)
    cruise = (along[stops] - along[walks]) / (stops - walks)
    half = round(0.3 * RATE)
    steps = np.arange(stops, len(path) - half)
    pace = (along[steps + half] - along[steps - half]) / (2 * half)
    regain = pace - np.minimum.accumulate(pace)
    when = np.array([k for k, _ in landings])
    where = np.array([p for _, p in landings], float)[:, :2]
    stride = np.linalg.norm(np.diff(where, axis=0), axis=1)
    walked = stride[(when[1:] > walks) & (when[1:] <= stops)]
    last = stride[when[1:] > stops]
    return {
        "stop_faster_pct": 100 * (pace.max() / cruise - 1),
        "stop_regain_pct": 100 * regain.max() / cruise,
        "stop_stride_pct": 100 * (last.max() / walked.max() - 1),
    }


def footfalls(feet):
    """(step, place) of every footfall of both feet, in order."""
    falls = [
        (a, foot["toe"][(a + b) // 2])
        for foot in feet.values()
        for a, b in runs(foot["down"])
    ]
    return sorted(falls, key=lambda fall: fall[0])


def standing(tilt, wheels, axle):
    """How badly a case stands: worst values over the given steps.

    tilt is in radians, wheels (T, W) is the lowest point of every wheel and axle
    (T, 3) the case's place. A case that leans on two wheels, floats or still
    rolls does not stand.
    """
    axle = np.asarray(axle, float)
    return {
        "stand_tilt_deg": float(np.degrees(np.abs(tilt).max())),
        "stand_wheel_gap": 1000 * float(np.abs(wheels).max()),
        "stand_creep": 1000 * float(np.linalg.norm(axle - axle[-1], axis=1).max()),
    }


def bar_gap(points, frame, axle, case):
    """Distance of points from the surface of the handle bar, negative inside.

    Its mesh has inner faces, so a nearest-face test cannot tell inside from
    outside.
    """
    p = (np.asarray(points) - axle) @ frame - (case.ahead, 0, case.along)
    deep, high, long = (v / 2 for v in case.bar)
    mean = 2 * deep * high / (deep + high)
    oval = (np.hypot(p[:, 0] / deep, p[:, 2] / high) - 1) * mean
    past = np.maximum(np.abs(p[:, 1]) - long, 0)
    return np.where(past > 0, np.hypot(np.maximum(oval, 0), past), oval)


def bar_open(points, frame, axle, case, near=0.015):
    """The widest angle around the bar, in degrees, with no hand close to it.

    A finger tip can touch a bar it does not hold. Out of a grip that leaves more
    than half of the bar open, the bar slips.
    """
    touching = np.asarray(points)[bar_gap(points, frame, axle, case) < near]
    if not len(touching):
        return 360.0
    p = (touching - axle) @ frame - (case.ahead, 0, case.along)
    around = np.sort(np.degrees(np.arctan2(p[:, 2], p[:, 0])))
    return float(np.diff(around, append=around[0] + 360).max())


def drift(track, down):
    """Largest distance a planted point strays within one plant, in metres."""
    worst = 0.0
    for a, b in runs(down):
        part = np.asarray(track)[a:b, :2]
        worst = max(worst, float(np.linalg.norm(part - part[0], axis=1).max()))
    return worst
