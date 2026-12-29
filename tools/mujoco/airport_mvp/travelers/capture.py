"""CMU 90_18 (rug pull), retargeted from the cgspeed BVH without changing tempo.

The data used in this project was obtained from mocap.cs.cmu.edu.
The database was created with funding from NSF EIA-0196217.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
from people import _mul

from .motion import NAMES, RIG, SIDES, _ease, _q, _relative

# This conversion has a particular bind pose and ZYX order. Never interpret
# another skeleton (or the initial calibration T-pose) as a fall.
SHA256 = "32a6bcf85820af466fb141f7e05a7131fbb7d0b76a4f7d407379c6f9457cac10"
START = 48
FPS = 120


def _world_rotations(header, rows):
    # BVH (forward Z, left X, up Y) -> traveler (forward X, left Y, up Z).
    # Walk the hierarchy including helper joints absent on the target rig.
    world = {}
    stack = []
    channels = iter(rows[:, 3:].reshape(len(rows), -1, 3).transpose(1, 2, 0))
    for line in header.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] in ("ROOT", "JOINT", "End"):
            node = words[1]
        elif words[0] == "{":
            stack.append(node)
        elif words[0] == "}":
            stack.pop()
        elif words[0] == "CHANNELS":
            # Source channels Z, Y, X become rotations around target X, Z, Y.
            x, z, y = np.radians(next(channels)) / 2
            a = (np.cos(x), np.sin(x), 0, 0)
            b = (np.cos(z), 0, 0, np.sin(z))
            c = (np.cos(y), 0, np.sin(y), 0)
            q = _mul(_mul(a, b), c)
            world[node] = _mul(world[stack[-2]], q) if len(stack) > 1 else q
    return world


@lru_cache(maxsize=1)
def load(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"{path}: expected CMU 90_18 from the pinned BVH release")
    header, motion = data.decode("ascii").split("MOTION")
    rows = np.loadtxt(motion.strip().splitlines()[2:])[START:]
    src = _world_rotations(header, rows)
    target = {
        "root": _q(),
        "pelvis": src["Hips"],
        "chest": src["Spine1"],
        "head": src["Head"],
    }
    for (s, sign), side in zip(SIDES, ("Left", "Right"), strict=True):
        # Source legs point 20 degrees outward. Arms extend sideways.
        # Our neutral bones all point down.
        leg = _q(roll=np.radians(sign * 20))
        arm = _q(roll=sign * np.pi / 2)
        for joint, bone in (("thigh", "UpLeg"), ("shin", "Leg"), ("ankle", "Foot")):
            target[joint + "_" + s] = _mul(src[side + bone], leg)
        for joint, bone in (
            ("upperarm", "Arm"),
            ("forearm", "ForeArm"),
            ("wrist", "Hand"),
        ):
            target[joint + "_" + s] = _mul(src[side + bone], arm)

    local = []
    for path_name, _ in RIG[1:]:
        parent, child = path_name.split("/")[-2:]
        local.append(_relative(target[parent], target[child]))
    # Convert the original pelvis trajectory using hip-to-ankle lengths.
    delta = (rows[:, [2, 0, 1]] - rows[0, [2, 0, 1]]) * (0.83 / (7.25 + 8.05))
    return delta, np.asarray(local).transpose(2, 0, 1)


def sample(clip, elapsed, q):
    positions, poses = clip
    frame = min(elapsed * FPS, len(poses) - 1)
    i = int(frame)
    j = min(i + 1, len(poses) - 1)
    k = frame - i
    pose = (1 - k) * poses[i] + k * poses[j]
    # Only blend out of the generated walk at the beginning. The shoes,
    # knees, hands and head must keep their captured order of movement.
    weight = _ease(elapsed, 0, 0.10)
    previous = np.array([q[name] for name in NAMES[1:]])
    pose[(previous * pose).sum(axis=1) < 0] *= -1
    pose = previous * (1 - weight) + pose * weight
    pose /= np.linalg.norm(pose, axis=1, keepdims=True)
    q.update(zip(NAMES[1:], pose, strict=True))
    return (1 - k) * positions[i] + k * positions[j]
