"""Generated terminals must keep the robot and people clear of everything.

Runs without MuJoCo: the generator only writes MJCF, which is parsed here,
and people's positions come from the same pure functions the renderer uses.
"""

from __future__ import annotations

import importlib
import itertools
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
generator = importlib.import_module("generate_terminal")
people = importlib.import_module("people")

ROBOT_HEIGHT_M = 1.2
CLEARANCE_M = 0.5
ROBOT_TO_PERSON_M = 1.2
PERSON_TO_PERSON_M = 0.6
SEEDS = range(12)


def generate(tmp_path: Path, seed: int) -> tuple[list[ET.Element], dict, list[dict]]:
    out = tmp_path / f"terminal-{seed}"
    generator.generate(out, seed=seed)
    scene = ET.parse(out / "scene.xml").getroot()
    route = json.loads((out / "route.json").read_text())
    actors = json.loads((out / "people.json").read_text())["actors"]
    return scene.find("worldbody").findall("geom"), route, actors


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


def nearest_obstacle(geoms: list[ET.Element], x: float, y: float) -> tuple[float, str]:
    found = [(obstacle_distance(g, x, y), g.get("name")) for g in geoms]
    return min((d, n) for d, n in found if d is not None)


def robot_at(route: dict, t: float) -> tuple[float, float]:
    waypoints = route["waypoints"]
    for a, b in itertools.pairwise(waypoints):
        if a["t_s"] <= t <= b["t_s"]:
            f = (t - a["t_s"]) / (b["t_s"] - a["t_s"])
            return a["x"] + (b["x"] - a["x"]) * f, a["y"] + (b["y"] - a["y"]) * f
    last = waypoints[-1]
    return last["x"], last["y"]


@pytest.mark.parametrize("seed", SEEDS)
def test_patrol_route_keeps_clear_of_obstacles(tmp_path: Path, seed: int) -> None:
    geoms, route, _ = generate(tmp_path, seed)
    for a, b in itertools.pairwise(route["waypoints"]):
        steps = max(1, int(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) / 0.1))
        for k in range(steps + 1):
            x = a["x"] + (b["x"] - a["x"]) * k / steps
            y = a["y"] + (b["y"] - a["y"]) * k / steps
            distance, name = nearest_obstacle(geoms, x, y)
            assert distance >= CLEARANCE_M, (
                f"seed {seed}: route point ({x:.2f}, {y:.2f}) is {distance:.2f} m "
                f"from {name}; move the obstacle or the aisle in "
                f"generate_terminal.py so the robot keeps {CLEARANCE_M} m"
            )


@pytest.mark.parametrize("seed", SEEDS)
def test_people_stand_and_walk_clear_of_obstacles(tmp_path: Path, seed: int) -> None:
    geoms, _, actors = generate(tmp_path, seed)
    checked_loops = set()
    for actor in actors:
        if actor["kind"] == "stand":
            points = [(actor["x"], actor["y"])]
        else:
            key = json.dumps(actor["path"])
            if key in checked_loops:
                continue
            checked_loops.add(key)
            path = actor["path"]
            points = []
            for (ax, ay), (bx, by) in zip(path, path[1:] + path[:1], strict=True):
                steps = max(1, int(math.hypot(bx - ax, by - ay) / 0.2))
                points += [
                    (ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps)
                    for k in range(steps + 1)
                ]
        for x, y in points:
            distance, name = nearest_obstacle(geoms, x, y)
            assert distance >= people.BODY_RADIUS_M, (
                f"seed {seed}: {actor['name']} at ({x:.2f}, {y:.2f}) is "
                f"{distance:.2f} m from {name}; move the loop or queue spot in "
                "place_people so a person keeps their body radius clear"
            )


@pytest.mark.parametrize("seed", SEEDS)
def test_people_never_meet_the_robot_or_each_other(tmp_path: Path, seed: int) -> None:
    _, route, actors = generate(tmp_path, seed)
    end = route["waypoints"][-1]["t_s"]
    for step in range(int(end / 0.5) + 1):
        t = step * 0.5
        rx, ry = robot_at(route, t)
        spots = [(a["name"], people.actor_state(a, t)) for a in actors]
        for name, state in spots:
            gap = math.hypot(state["x"] - rx, state["y"] - ry)
            assert gap >= ROBOT_TO_PERSON_M, (
                f"seed {seed}, t={t}: {name} is {gap:.2f} m from the robot; keep "
                "people on the side of each corridor away from its centre line"
            )
        for (n1, s1), (n2, s2) in itertools.combinations(spots, 2):
            gap = math.hypot(s1["x"] - s2["x"], s1["y"] - s2["y"])
            assert gap >= PERSON_TO_PERSON_M, (
                f"seed {seed}, t={t}: {n1} and {n2} are {gap:.2f} m apart; "
                "people sharing a loop must share its speed and spacing"
            )


def test_same_seed_gives_same_scene_route_and_people(tmp_path: Path) -> None:
    first = generate(tmp_path / "a", 5)
    second = generate(tmp_path / "b", 5)
    assert [ET.tostring(g) for g in first[0]] == [ET.tostring(g) for g in second[0]]
    assert first[1:] == second[1:]


def test_route_time_is_monotonic(tmp_path: Path) -> None:
    _, route, _ = generate(tmp_path, 1)
    times = [w["t_s"] for w in route["waypoints"]]
    assert times == sorted(times) and len(set(times)) == len(times)
