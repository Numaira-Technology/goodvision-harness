"""Robot camera poses: gliding along a route, or recorded by walk_robot.py.

A pose is (t_s, position, quaternion w x y z) of the camera mount, whose +X
looks forward and +Z is up. Waypoints are x, y in metres and yaw in degrees
(counter-clockwise from +X), keyed by t_s. Needs only numpy.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

Pose = tuple[float, np.ndarray, np.ndarray]


def camera_quat(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Mount orientation: yaw about +Z, then pitch down about the mount's +Y."""
    yaw = np.radians(yaw_deg) / 2
    pitch = np.radians(pitch_deg) / 2
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([cy * cp, -sy * sp, cy * sp, sy * cp])


def interpolate(waypoints: list[dict], t: float) -> tuple[float, float, float]:
    times = [w["t_s"] for w in waypoints]
    x = np.interp(t, times, [w["x"] for w in waypoints])
    y = np.interp(t, times, [w["y"] for w in waypoints])
    yaws = np.unwrap(np.radians([w["yaw_deg"] for w in waypoints]))
    return float(x), float(y), float(np.degrees(np.interp(t, times, yaws)))


def route_poses(route: dict, rate_hz: float) -> list[Pose]:
    """A camera gliding along the route at a fixed height: no gait."""
    waypoints = route["waypoints"]
    height_m = route.get("camera_height_m", 0.66)
    pitch = route.get("camera_pitch_deg", 0.0)
    start, end = waypoints[0]["t_s"], waypoints[-1]["t_s"]
    poses = []
    # Up, not round: the last sample is at or past the end, which interpolate
    # holds, so every rate records the final pose.
    for index in range(math.ceil((end - start) * rate_hz - 1e-9) + 1):
        t = start + index / rate_hz
        x, y, yaw = interpolate(waypoints, t)
        poses.append((t, np.array([x, y, height_m]), camera_quat(yaw, pitch)))
    return poses


def trace_poses(path: Path) -> list[Pose]:
    """Camera poses recorded by walk_robot.py, one row per video frame."""
    with path.open(encoding="utf-8") as handle:
        return [
            (
                float(row["t_s"]),
                np.array([float(row[k]) for k in ("x", "y", "z")]),
                np.array([float(row[k]) for k in ("qw", "qx", "qy", "qz")]),
            )
            for row in csv.DictReader(handle)
        ]
