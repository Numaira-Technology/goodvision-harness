"""Authored performances for the terminal rig, timed from the foot plant.

Negative times cover the approach. Columns after time_ms are root translation
in metres and parent-relative wxyz rotations in RIG order (identity root
omitted). These fields are stored as signed integers in units of 1/10000.
"""

from functools import cache
from pathlib import Path
from random import Random

import numpy as np
import people

from .motion import NAMES, _mirror, _q

FILES = {"fall": "stumble.csv", "kneeling_laces": "shoelaces.csv"}

# All four tracks share the same toe catch and reach interval, in seconds.
TRIP_S = 0.16
REACH_S = 0.40


@cache
def _read(filename):
    path = Path(__file__).with_name(filename)
    data = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8")
    times, poses = data[:, 0] / 1000, data[:, 1:] / 10000
    return times, poses, np.gradient(poses, times, axis=0)


def load(action, fall_seed=None):
    """Sample a complete performance once, before stepping the simulation."""
    if fall_seed is None:
        return _read(FILES[action])
    if action != "fall" or type(fall_seed) is not int:
        raise ValueError("fall_seed must be an integer on a keyed fall")
    rng = Random(fall_seed)
    # Keep the feet, trunk and hands together through each contact.
    clip = rng.choice(("brace.csv", "trip.csv", "tumble.csv"))
    mirror = rng.random() < 0.5
    if clip == "trip.csv" and rng.random() > 0.5:
        clip = "stumble.csv"
    times, poses, _ = _read(clip)
    poses = poses.copy()
    if mirror:
        poses[:, 1] *= -1
        for row in poses:
            q = dict(zip(NAMES[1:], row[3:].reshape(-1, 4), strict=True))
            reflected = _mirror({"root": (1, 0, 0, 0), **q})
            row[3:] = np.ravel([reflected[j] for j in NAMES[1:]])
    # Leave the approach alone. Vary arm timing and spread before either palm lands.
    catch = rng.uniform(0.96, 1.06)
    recover = rng.uniform(0.83, 1.21)
    reach = np.sin(np.pi * ((times - TRIP_S) / REACH_S).clip(0, 1)) ** 2
    offset = rng.uniform(-0.035, 0.035) * reach
    joints = poses[:, 3:].reshape(len(times), -1, 4)
    for j, name in enumerate(NAMES[1:]):
        if not name.startswith(("upperarm_", "forearm_", "wrist_")):
            continue
        side = 1 if name.endswith("_l") else -1
        for component in joints[:, j].T:
            component[:] = np.interp(times + side * offset, times, component)
        if name.startswith("upperarm_"):
            roll = side * np.deg2rad(rng.uniform(2, 6))
            for i in np.flatnonzero(reach > 1e-8):
                joints[i, j] = people._mul(_q(roll=roll * reach[i]), joints[i, j])
    joints /= np.linalg.norm(joints, axis=2, keepdims=True)
    times = (
        times
        + (catch - 1) * (times - TRIP_S).clip(0, 1 - TRIP_S)
        + (recover - 1) * (times - 1).clip(0)
    )
    return times, poses, np.gradient(poses, times, axis=0)


def sample(track, seconds, rotations):
    """Interpolate uneven key times with continuous velocity at the joins."""
    times, poses, slopes = track
    t = min(max(seconds, times[0]), times[-1])
    i = max(0, times.searchsorted(t) - 1)
    dt = times[i + 1] - times[i]
    u = (t - times[i]) / dt
    pose = (1 - u) ** 2 * ((1 + 2 * u) * poses[i] + u * dt * slopes[i]) + u**2 * (
        (3 - 2 * u) * poses[i + 1] - (1 - u) * dt * slopes[i + 1]
    )
    # The keys use a continuous quaternion sign along each individual track.
    q = pose[3:].reshape(-1, 4)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rotations.update(zip(NAMES[1:], q, strict=True))
    return pose[:3]
