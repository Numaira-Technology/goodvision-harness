"""Two hand-authored performances for the terminal rig, timed from the foot plant.

Negative times cover the approach. Columns after time_ms are root translation
in metres and parent-relative wxyz rotations in RIG order (identity root
omitted). These fields are stored as signed integers in units of 1/10000.
"""

from functools import cache
from pathlib import Path

import numpy as np

from .motion import NAMES

FILES = {"fall": "stumble.csv", "kneeling_laces": "shoelaces.csv"}


@cache
def load(action):
    path = Path(__file__).with_name(FILES[action])
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    times, poses = data[:, 0] / 1000, data[:, 1:] / 10000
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
