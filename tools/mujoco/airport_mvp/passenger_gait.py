"""Walks whose speed changes on the way, from several recorded walks.

One clip played back slower keeps its long steps, which reads as slow motion: 83
steps a minute of 0.75 m. People shorten the step as well. So a slow, a normal and a
fast walk are blended at equal phase, and below the slowest of them the stride
shrinks towards standing. NumPy only, in the frame and units of tow_motion.py.
"""

import math
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import tow_motion as tow

# Share of the slowest walk's tempo left as someone comes to a halt.
HALT_TEMPO = 0.62
FASTER = 1.15  # How far the fastest walk may be hurried before it looks odd.
# Everything here hangs from the chest: arms, neck and head.
CHEST = "Spine1"


class Gait(NamedTuple):
    """One stride, from left foot foremost to just before it is so again."""

    turn: np.ndarray  # (K, B, 3, 3) world rotations.
    seconds: float
    speed: float  # Metres per second.


def gait(body, walk):
    """A recorded cycle, whose last frame repeats the first, as a Gait."""
    loop = walk[:-1]
    points, _ = tow.soles(body, loop)
    # A person at heading 0 faces -Y.
    first = int((points[:, 0, 1] - points[:, 2, 1]).argmin())
    loop = np.roll(loop, -first, axis=0)
    twice = np.concatenate([loop, loop, loop[:1]])
    path = tow.travel(*tow.soles(body, twice))
    seconds = len(loop) / tow.CLIP_FPS
    return Gait(loop, seconds, float(np.linalg.norm(path[-1] - path[0]) / 2 / seconds))


def at_phase(loop, phase):
    """The pose of a cycle at each phase, in strides."""
    at = np.asarray(phase) % 1 * len(loop)
    low = at.astype(int) % len(loop)
    return tow.blend(loop[low], loop[(low + 1) % len(loop)], at - np.floor(at))


def ramp(count, marks):
    """Values per step through (at s, value) marks, eased, held at both ends."""
    t = np.arange(count) / tow.RATE
    out = np.full(count, float(marks[0][1]))
    for (a, here), (b, there) in pairwise(marks):
        out += (there - here) * tow.ease((t - a) / (b - a))
    return out


def tempo(gaits, speed):
    """Strides per second and share of the slowest stride at each speed."""
    speeds = [g.speed for g in gaits]
    rate = np.interp(speed, speeds, [1 / g.seconds for g in gaits])
    rate = rate * np.maximum(1, speed / speeds[-1])
    slow = np.clip(speed / speeds[0], 0, 1)
    # speed = share * tempo, and the tempo itself falls with the share.
    h = HALT_TEMPO
    share = (np.sqrt(h * h + 4 * (1 - h) * slow) - h) / (2 * (1 - h))
    return rate * np.where(slow > 0, h + (1 - h) * share, 0), share


def stroll(gaits, idle, speed, phase=0.0, brisk=1.0):
    """A take that walks at `speed` per step and stands, breathing, where it is 0.

    gaits come from the same person, idle is a clip of standing. `brisk` people take
    that many times more steps, each as much shorter.
    """
    gaits = sorted(gaits, key=lambda g: g.speed)
    speed = np.asarray(speed, float)
    if speed.max() > gaits[-1].speed * FASTER:
        raise ValueError(f"No recorded walk is as fast as {speed.max():.2f} m/s")
    rate, share = tempo(gaits, speed)
    turned = phase + np.concatenate([[0], np.cumsum(rate[:-1])]) * brisk / tow.RATE
    out = at_phase(gaits[0].turn, turned)
    for slow, fast in pairwise(gaits):
        weight = np.clip((speed - slow.speed) / (fast.speed - slow.speed), 0, 1)
        out = tow.blend(out, at_phase(fast.turn, turned), weight)
    return tow.blend(standing(idle, len(out)), out, share / brisk)


def standing(idle, count):
    """An idle clip, there and back again, at tow.RATE."""
    trip = np.concatenate([idle, idle[-2:0:-1]])
    at = np.arange(count) * tow.CLIP_FPS / tow.RATE
    low = at.astype(int)
    pose = tow.blend(trip[low % len(trip)], trip[(low + 1) % len(trip)], at - low)
    return pose


def overlay(body, take, clip, weight):
    """Let arms and head do what they do in `clip`, as far as `weight` per step says.

    They follow the chest of the take, so someone can look at a phone on the way.
    """
    chest = body.names.index(CHEST)
    act = standing(clip, len(take))
    turn = take[:, chest] @ np.swapaxes(act[:, chest], -1, -2)
    out = take.copy()
    for i in range(len(body.names)):
        if i != chest and CHEST in tow.lineage(body, i):
            out[:, i] = tow.blend(take[:, i], turn @ act[:, i], weight)
    return out


def variety(speed, *, walking=0.4, rate=tow.RATE):
    """How much someone's own pace changes: 80 % of its range over the median.

    Real passengers reach about a third (28 people under the roof of Baiyun T3).
    """
    calm = tow.smooth(speed, rate / 3)
    calm = calm[calm > walking]
    if not len(calm):
        return math.inf
    low, middle, high = np.percentile(calm, (10, 50, 90))
    return float((high - low) / middle)


def reach(body, solved, target, weight, side="R"):
    """Take a hand to a point in the hall, as far as `weight` per step says."""
    at = {n: i for i, n in enumerate(body.names)}
    arm = [at[f"{side} {n}"] for n in ("UpperArm", "Forearm", "Hand")]
    below = [
        [i for i in range(len(body.names)) if body.names[j] in tow.lineage(body, i)]
        for j in arm[:2]
    ]
    turn, head = solved["turn"].copy(), solved["head"]
    sizes = [
        float(np.linalg.norm(body.head[b] - body.head[a])) for a, b in pairwise(arm)
    ]
    for t in np.flatnonzero(np.asarray(weight) > 0):
        shoulder, elbow, wrist = head[t, arm]
        goal = wrist + weight[t] * (np.asarray(target) - wrist)
        way, far = goal - shoulder, 0.97 * sum(sizes)
        goal = shoulder + way * min(1, far / np.linalg.norm(way))
        bent = tow.limb(shoulder, sizes, goal, elbow - (0, 0, 0.05))
        first = tow.between(elbow - shoulder, bent - shoulder)
        turn[t, below[0]] = first @ turn[t, below[0]]
        second = tow.between(first @ (wrist - elbow), goal - bent)
        turn[t, below[1]] = second @ turn[t, below[1]]
    hips = head[:, body.parents.index(-1)]
    return solved | dict(turn=turn, head=tow.forward(body, turn, hips))
