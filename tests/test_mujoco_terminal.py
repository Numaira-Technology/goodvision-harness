"""The generated terminal patrol route must stay clear of every obstacle.

Runs without MuJoCo: the generator only writes MJCF, which is parsed here.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "tools/mujoco/airport_mvp/generate_terminal.py"
)
spec = importlib.util.spec_from_file_location("generate_terminal", SCRIPT)
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator  # dataclasses resolve their module by name
spec.loader.exec_module(generator)

ROBOT_HEIGHT_M = 1.2
CLEARANCE_M = 0.5


def generate(tmp_path: Path, seed: int) -> tuple[ET.Element, dict]:
    out = tmp_path / f"terminal-{seed}"
    generator.generate(out, seed=seed)
    return ET.parse(out / "scene.xml").getroot(), json.loads(
        (out / "route.json").read_text()
    )


def obstacle_distance(geom: ET.Element, x: float, y: float) -> float | None:
    """Horizontal distance from (x, y) to a geom that a 1.2 m robot could hit."""
    if geom.get("name") == "floor" or geom.get("type") not in ("box", "cylinder"):
        return None
    px, py, pz = map(float, geom.get("pos").split())
    size = list(map(float, geom.get("size").split()))
    if geom.get("type") == "box":
        hx, hy, hz = size
        if pz - hz > ROBOT_HEIGHT_M:
            return None
        dx, dy = max(abs(x - px) - hx, 0.0), max(abs(y - py) - hy, 0.0)
        return math.hypot(dx, dy)
    radius, half_height = size
    if pz - half_height > ROBOT_HEIGHT_M:
        return None
    return max(math.hypot(x - px, y - py) - radius, 0.0)


@pytest.mark.parametrize("seed", range(12))
def test_patrol_route_keeps_clear_of_obstacles(tmp_path: Path, seed: int) -> None:
    scene, route = generate(tmp_path, seed)
    geoms = scene.find("worldbody").findall("geom")
    waypoints = route["waypoints"]
    for a, b in itertools.pairwise(waypoints):
        steps = max(1, int(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) / 0.1))
        for k in range(steps + 1):
            x = a["x"] + (b["x"] - a["x"]) * k / steps
            y = a["y"] + (b["y"] - a["y"]) * k / steps
            for geom in geoms:
                distance = obstacle_distance(geom, x, y)
                assert distance is None or distance >= CLEARANCE_M, (
                    f"seed {seed}: route point ({x:.2f}, {y:.2f}) is {distance:.2f} m from {geom.get('name')}; "
                    f"move the obstacle or the aisle in generate_terminal.py so the robot keeps {CLEARANCE_M} m"
                )


def test_same_seed_gives_same_scene_and_route(tmp_path: Path) -> None:
    first = generate(tmp_path / "a", 5)
    second = generate(tmp_path / "b", 5)
    assert ET.tostring(first[0]) == ET.tostring(second[0])
    assert first[1] == second[1]


def test_route_time_is_monotonic(tmp_path: Path) -> None:
    _, route = generate(tmp_path, 1)
    times = [w["t_s"] for w in route["waypoints"]]
    assert times == sorted(times) and len(set(times)) == len(times)
