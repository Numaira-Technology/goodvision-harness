"""The ways of travellers of the register through a hall, by id, from a JSON file.

Metres and degrees of the hall. A heading of 0 walks towards -Y, 90 towards +X.
Speeds are shares of the pace in the register, so that everybody keeps their own.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

SECONDS = 10.0


class Way(NamedTuple):
    start: tuple
    heading: float
    speeds: tuple = ((0, 1.0),)  # (at s, share), eased in between. 0 stands.
    bends: tuple = ()  # (from s, to s, degrees to the left)
    glances: tuple = ()  # (at s, degrees to the left), held in between.
    tells: tuple = ()  # (from s, words) for passenger_map.py.


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {who: Way(**way) for who, way in data.items()}


def placed(points, way, first):
    """Points of a take that begins at `first` and walks along -Y, on the way."""
    a = np.radians(way.heading)
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    points = np.array(points, float)
    points[..., :2] = (points[..., :2] - first) @ turn + way.start
    return points
