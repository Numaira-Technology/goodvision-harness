"""Generated terminals must keep the robot and people clear of everything.

Runs without MuJoCo: obstacles come from layout.json, the generator's output
that every renderer reads, and people's positions from the same pure functions
the world recorder uses.
"""

from __future__ import annotations

import importlib
import itertools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
scenario = importlib.import_module("scenario")
hall = importlib.import_module("hall")
generated = importlib.import_module("layouts.generated")
lighting = importlib.import_module("lighting")
xiangan = importlib.import_module("layouts.xiangan_t1")
people = importlib.import_module("people")
variation = importlib.import_module("variation")

ROBOT_HEIGHT_M = 1.2
CLEARANCE_M = 0.5
ROBOT_TO_PERSON_M = 1.2
PERSON_TO_PERSON_M = 0.6
# Each case is a scene and a seed: a dozen generated halls, and Xiang'an T1
# with different people and events; "-vary" cases draw a training clip's
# variation (crowd, light, camera) from the seed, as produce.py --mode train.
SCENES = {"terminal": generated.GeneratedScene(), "xiangan-t1": xiangan.SCENE}
SEEDS = (
    [f"terminal-{seed}" for seed in range(12)]
    + [f"xiangan-t1-{seed}" for seed in range(4)]
    + [f"terminal-vary-{seed}" for seed in range(4)]
    + [f"xiangan-t1-vary-{seed}" for seed in range(2)]
)


def _case(seed: int | str) -> tuple[str, object, int, object]:
    """'xiangan-t1-3' -> its directory name, scene, seed and variation; an int
    is a generated hall."""
    if isinstance(seed, int):
        seed = f"terminal-{seed}"
    scene, number = seed.rsplit("-", 1)
    varied = scene.endswith("-vary")
    scene = scene.removesuffix("-vary")
    vary = variation.sample(int(number)) if varied else variation.DEMO
    return seed, SCENES[scene], int(number), vary


def generate(tmp_path: Path, seed: int | str) -> tuple[list[dict], dict, list[dict]]:
    name, scene, number, vary = _case(seed)
    out = tmp_path / name
    scenario.generate(out, seed=number, scene=scene, variation=vary)
    objects = json.loads((out / "layout.json").read_text(encoding="utf-8"))["objects"]
    route = json.loads((out / "route.json").read_text(encoding="utf-8"))
    actors = json.loads((out / "people.json").read_text(encoding="utf-8"))["actors"]
    return objects, route, actors


def staged_events(tmp_path: Path, seed: int | str) -> list[dict]:
    name = _case(seed)[0]
    return json.loads((tmp_path / name / "events.json").read_text(encoding="utf-8"))[
        "events"
    ]


def segment_points(a: tuple, b: tuple, step: float) -> list[tuple[float, float]]:
    count = max(1, int(math.dist(a, b) / step))
    return [
        (a[0] + (b[0] - a[0]) * k / count, a[1] + (b[1] - a[1]) * k / count)
        for k in range(count + 1)
    ]


def obstacle_distance(obj: dict, x: float, y: float) -> float | None:
    """Horizontal distance from (x, y) to an object a 1.2 m robot could hit."""
    # Match layout_bridge.parts for walkable finishes, including the island carpet.
    if obj["class"] in {"ground", "floor"}:
        return None
    px, py, pz = obj["pos"]
    size = obj["size"]
    if obj["shape"] == "box":
        hx, hy, hz = size
        if pz - hz > ROBOT_HEIGHT_M:
            return None
        dx, dy = max(abs(x - px) - hx, 0.0), max(abs(y - py) - hy, 0.0)
        return math.hypot(dx, dy)
    if obj["shape"] == "ellipsoid":  # within its widest circle, whatever its yaw
        rx, ry, rz = size
        if pz - rz > ROBOT_HEIGHT_M:
            return None
        return max(math.hypot(x - px, y - py) - max(rx, ry), 0.0)
    if obj["shape"] != "cylinder":
        raise ValueError(f"{obj['name']}: add {obj['shape']!r} to obstacle_distance")
    radius, half_height = size
    if pz - half_height > ROBOT_HEIGHT_M:
        return None
    return max(math.hypot(x - px, y - py) - radius, 0.0)


def departure_level(objects: list[dict]) -> list[dict]:
    """Drop geometry wholly below the departure floor: the robot cannot reach it."""
    kept = []
    for obj in objects:
        z = obj["pos"][2]
        if z + math.hypot(*obj["size"]) <= 0:
            continue
        # A long wall's bounding sphere can reach through other levels.
        if not obj.get("euler_deg") and z + obj["size"][-1] <= 0:
            continue
        kept.append(obj)
    return kept


def nearest_obstacle(objects: list[dict], x: float, y: float) -> tuple[float, str]:
    found = [(obstacle_distance(o, x, y), o["name"]) for o in objects]
    return min((d, n) for d, n in found if d is not None)


class ObstacleIndex:
    """Precompute static test geometry, retaining the scalar distance oracle.

    This only speeds up the test's existing axis-aligned-box / circle checks;
    it changes neither their geometry approximation nor their sample points.
    The input objects must stay unchanged while the index is used.
    """

    def __init__(self, objects: list[dict]) -> None:
        # The scalar oracle is also the authority for floor/height exclusion
        # and unsupported-shape validation, which do not depend on the query.
        self.objects = [
            o for o in objects if obstacle_distance(o, 0.0, 0.0) is not None
        ]
        if not self.objects:
            raise ValueError("min() arg is an empty sequence")
        self.centres = np.array([o["pos"][:2] for o in self.objects], dtype=float)
        self.halves = np.array(
            [
                o["size"][:2] if o["shape"] == "box" else (0.0, 0.0)
                for o in self.objects
            ],
            dtype=float,
        )
        self.radii = np.array(
            [
                0.0
                if o["shape"] == "box"
                else max(o["size"][:2])
                if o["shape"] == "ellipsoid"
                else o["size"][0]
                for o in self.objects
            ],
            dtype=float,
        )
        self.scale = max(
            1.0,
            float(np.abs(self.centres).max()),
            float(np.abs(self.halves).max()),
            float(np.abs(self.radii).max()),
        )

    def nearest(self, x: float, y: float) -> tuple[float, str]:
        delta = np.maximum(np.abs(self.centres - (x, y)) - self.halves, 0.0)
        distances = np.maximum(np.hypot(delta[:, 0], delta[:, 1]) - self.radii, 0.0)
        # Re-evaluate all possible ties with math.hypot, as before: NumPy's
        # hypot can round differently. Keep a conservative coordinate-scaled
        # roundoff band, including cancellation near a circle's boundary.
        roundoff = 32 * np.finfo(float).eps * max(self.scale, abs(x), abs(y))
        candidates = np.flatnonzero(distances <= distances.min() + roundoff)
        return min(
            (obstacle_distance(self.objects[i], x, y), self.objects[i]["name"])
            for i in candidates
        )


def test_obstacle_index_matches_scalar_on_generic_shapes() -> None:
    rng = random.Random(438)
    for scale in (1e-4, 1.0, 1e4):
        objects = []
        for i in range(90):
            shape = ("box", "ellipsoid", "cylinder")[i % 3]
            size = [
                rng.uniform(0.01, 3) * scale
                for _ in range(3 if shape != "cylinder" else 2)
            ]
            objects.append(
                {
                    "name": f"shape-{i}",
                    "class": "fixture",
                    "shape": shape,
                    "pos": [
                        rng.uniform(-10, 10) * scale,
                        rng.uniform(-10, 10) * scale,
                        0.0,
                    ],
                    "size": size,
                }
            )
        objects += [
            {
                "name": "floor",
                "class": "floor",
                "shape": "box",
                "pos": [0, 0, 0],
                "size": [100, 100, 0.1],
            },
            {
                "name": "overhead",
                "class": "fixture",
                "shape": "box",
                "pos": [0, 0, 10],
                "size": [100, 100, 1],
            },
        ]
        index = ObstacleIndex(objects)
        for _ in range(100):
            x, y = (rng.uniform(-20, 20) * scale for _ in range(2))
            assert index.nearest(x, y) == nearest_obstacle(objects, x, y)


def test_obstacle_index_keeps_scalar_tie_breaking_and_validation() -> None:
    objects = [
        {
            "name": name,
            "class": "fixture",
            "shape": "box",
            "pos": [0, 0, 0],
            "size": [1, 1, 1],
        }
        for name in ("z", "a")
    ]
    index = ObstacleIndex(objects)
    for point in ((0, 0), (1, 1), (4, 5)):
        assert index.nearest(*point) == nearest_obstacle(objects, *point)
    with pytest.raises(ValueError, match="empty sequence"):
        ObstacleIndex([])
    with pytest.raises(ValueError, match="obstacle_distance"):
        ObstacleIndex(
            [
                {
                    "name": "unknown",
                    "class": "fixture",
                    "shape": "unknown",
                    "pos": [0, 0, 0],
                    "size": [1],
                }
            ]
        )


def robot_at(route: dict, t: float) -> tuple[float, float]:
    waypoints = route["waypoints"]
    for a, b in itertools.pairwise(waypoints):
        if a["t_s"] <= t <= b["t_s"]:
            f = (t - a["t_s"]) / (b["t_s"] - a["t_s"])
            return a["x"] + (b["x"] - a["x"]) * f, a["y"] + (b["y"] - a["y"]) * f
    last = waypoints[-1]
    return last["x"], last["y"]


def test_max_seconds_cuts_the_route_where_the_robot_is_then(tmp_path: Path) -> None:
    _, route, _ = generate(tmp_path, 0)
    full = route["waypoints"]
    # Shorter than the first leg: dropping waypoints left only the start.
    limit = full[1]["t_s"] / 2
    report = scenario.generate(tmp_path / "short", seed=0, max_seconds=limit, events=())
    cut = json.loads((tmp_path / "short" / "route.json").read_text(encoding="utf-8"))
    cut = cut["waypoints"]
    assert report["route_s"] == pytest.approx(limit, abs=1e-3)
    assert cut[0] == full[0] and len(cut) == 2
    for key in ("x", "y"):
        assert cut[1][key] == pytest.approx((full[0][key] + full[1][key]) / 2, abs=1e-3)


@pytest.mark.parametrize("seed", SEEDS)
def test_patrol_route_keeps_clear_of_obstacles(tmp_path: Path, seed: str) -> None:
    geoms, route, _ = generate(tmp_path, seed)
    _assert_patrol_clear(ObstacleIndex(departure_level(geoms)), route, seed)


def _assert_patrol_clear(obstacles: ObstacleIndex, route: dict, seed: str) -> None:
    for a, b in itertools.pairwise(route["waypoints"]):
        steps = max(1, int(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) / 0.1))
        for k in range(steps + 1):
            x = a["x"] + (b["x"] - a["x"]) * k / steps
            y = a["y"] + (b["y"] - a["y"]) * k / steps
            distance, name = obstacles.nearest(x, y)
            assert distance >= CLEARANCE_M, (
                f"seed {seed}: route point ({x:.2f}, {y:.2f}) is {distance:.2f} m "
                f"from {name}; move the obstacle or the aisle in "
                f"the layouts so the robot keeps {CLEARANCE_M} m"
            )


@pytest.mark.parametrize("seed", SEEDS)
def test_people_stand_and_walk_clear_of_obstacles(tmp_path: Path, seed: str) -> None:
    geoms, _, actors = generate(tmp_path, seed)
    _assert_people_clear(ObstacleIndex(departure_level(geoms)), actors, seed)


def test_reviewed_departure_profile_clearance(tmp_path: Path) -> None:
    # The default T1 cases lack the extra aisle piers, kiosks and bridge barriers.
    profile = TOOL / "profiles" / "xiangan_departure.json"
    scenario.generate(
        tmp_path, seed=0, scene=xiangan.SCENE, events=(), t1_profile=profile
    )
    layout = json.loads((tmp_path / "layout.json").read_text(encoding="utf-8"))
    route = json.loads((tmp_path / "route.json").read_text(encoding="utf-8"))
    actors = json.loads((tmp_path / "people.json").read_text(encoding="utf-8"))[
        "actors"
    ]
    names = {o["name"] for o in layout["objects"]}
    assert {"aisle_support_AB", "aisle_support_EF"} <= names
    assert layout["t1_profile"]["bridge_barriers"]
    assert len(route["waypoints"]) > 1 and actors
    obstacles = ObstacleIndex(departure_level(layout["objects"]))
    _assert_patrol_clear(obstacles, route, profile.stem)
    _assert_people_clear(obstacles, actors, profile.stem)


def _assert_people_clear(
    obstacles: ObstacleIndex, actors: list[dict], seed: str
) -> None:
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
            distance, name = obstacles.nearest(x, y)
            assert distance >= people.BODY_RADIUS_M, (
                f"seed {seed}: {actor['name']} at ({x:.2f}, {y:.2f}) is "
                f"{distance:.2f} m from {name}; move the loop or queue spot in "
                "place_people so a person keeps their body radius clear"
            )


@pytest.mark.parametrize("seed", SEEDS)
def test_people_never_meet_the_robot_or_each_other(tmp_path: Path, seed: str) -> None:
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


@pytest.mark.parametrize("seed", SEEDS)
def test_every_event_is_staged_ahead_of_the_robot(tmp_path: Path, seed: str) -> None:
    _, route, actors = generate(tmp_path, seed)
    events = staged_events(tmp_path, seed)
    assert sorted(e["type"] for e in events) == sorted(scenario.EVENT_TYPES)
    names = {a["name"] for a in actors}
    for event in events:
        assert set(event["actors"]) <= names
        assert event["start_s"] <= event["robot_passes_s"] <= event["end_s"], (
            f"seed {seed}: {event['type']} must be under way when the robot "
            "passes it; start it SEE_AHEAD_M before the robot arrives"
        )
        rx, ry = robot_at(route, event["robot_passes_s"])
        gap = math.hypot(event["x"] - rx, event["y"] - ry)
        assert 1.5 <= gap <= 3.0, (
            f"seed {seed}: {event['type']} is {gap:.2f} m from the robot as it "
            "passes; put it on the free side of the corridor, 1.5-3 m off centre"
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_fallen_body_lies_clear(tmp_path: Path, seed: str) -> None:
    """The whole lying body, not just the feet, keeps clear of obstacles."""
    geoms, route, actors = generate(tmp_path, seed)
    obstacles = ObstacleIndex(departure_level(geoms))
    for actor in actors:
        if actor.get("event", {}).get("type") != "fall":
            continue
        length = people.STANDARD_HEIGHT_M * actor["scale"]
        yaw = math.radians(actor["yaw_deg"])
        feet = (actor["x"], actor["y"])
        head = (feet[0] + length * math.cos(yaw), feet[1] + length * math.sin(yaw))
        body = segment_points(feet, head, 0.1)
        for x, y in body:
            distance, name = obstacles.nearest(x, y)
            assert distance >= 0.2, (
                f"seed {seed}: {actor['name']} lies {distance:.2f} m from {name}; "
                "fall along the corridor, on its free side"
            )
        start = actor["event"]["start_s"]
        for step in range(int((route["waypoints"][-1]["t_s"] - start) / 0.5) + 1):
            rx, ry = robot_at(route, start + step * 0.5)
            gap = min(math.hypot(x - rx, y - ry) for x, y in body)
            assert gap >= 1.0, (
                f"seed {seed}: the robot passes {gap:.2f} m from the fallen "
                f"{actor['name']}; keep fallen people off the patrol line"
            )


def test_events_can_be_turned_off(tmp_path: Path) -> None:
    report = scenario.generate(tmp_path / "quiet", seed=3, events=())
    assert report["events"] == []
    actors = json.loads(
        (tmp_path / "quiet" / "people.json").read_text(encoding="utf-8")
    )["actors"]
    assert not any("event" in a for a in actors)


def test_same_seed_gives_same_scene_route_and_people(tmp_path: Path) -> None:
    first = generate(tmp_path / "a", 5)
    second = generate(tmp_path / "b", 5)
    assert first[0] == second[0]
    layout = "terminal-5/layout.json"
    assert (tmp_path / "a" / layout).read_text(encoding="utf-8") == (
        tmp_path / "b" / layout
    ).read_text(encoding="utf-8")
    assert first[1:] == second[1:]
    assert staged_events(tmp_path / "a", 5) == staged_events(tmp_path / "b", 5)


def test_route_time_is_monotonic(tmp_path: Path) -> None:
    _, route, _ = generate(tmp_path, 1)
    times = [w["t_s"] for w in route["waypoints"]]
    assert times == sorted(times) and len(set(times)) == len(times)


def _assert_paired_bank(by_name: dict, k: int, side: int, pitches: list[float]) -> None:
    """Xiang'an's desks mirror in pairs: desk, belt, belt, desk, at a trial 1.826 m."""
    spec = xiangan.ISLAND
    assert spec.paired_intakes and spec.compact_bays
    assert spec.counter_pitch == spec.pier_pitch_m == pytest.approx(1.826)
    assert spec.counter_face_m == 5.75
    assert spec.queue_depth == 4.5
    s = hall.SIDE[side]
    count = 11 if side < 0 else 12
    prefix = f"island_{k}_desk_{s}_"
    assert {n for n in by_name if n.startswith(prefix)} == {
        f"{prefix}{n}" for n in range(count)
    }
    desks = [by_name[f"{prefix}{n}"]["pos"][1] for n in range(count)]
    lanes = [by_name[f"island_{k}_scale_{s}_{n}"]["pos"][1] for n in range(count)]
    row = spec.row(side)
    assert desks == pytest.approx([xiangan.ISLAND_Y0 + y for y in row], abs=2e-3)
    assert desks[0] == pytest.approx(53.84, abs=2e-3)
    expected = [53.84 + 1.826 * n + 0.8466 * (n % 2) for n in range(count)]
    assert desks == pytest.approx(expected, abs=2e-3)
    gaps = [2.6726 if n % 2 == 0 else 0.9794 for n in range(count - 1)]
    assert pitches == pytest.approx(gaps, abs=4e-3)
    # Sliding pairs, so the last gap (to the single desk 10 in the west) counts.
    assert all(1.8 <= (a + b) / 2 <= 2.5 for a, b in itertools.pairwise(pitches))
    assert lanes == pytest.approx(
        [y + (-0.913 if n % 2 else 0.913) for n, y in enumerate(desks)], abs=2e-3
    )
    for n in range(count):
        for kind, centre, half in (
            ("desk", desks[n], 0.4565),
            ("worktop", desks[n], 0.4814),
            ("scale", lanes[n], 0.332),
        ):
            part = by_name[f"island_{k}_{kind}_{s}_{n}"]
            y, hy = part["pos"][1], part["size"][1]
            assert (y - hy, y + hy) == pytest.approx(
                (centre - half, centre + half), abs=2e-3
            ), part["name"]
    for even in range(0, count - 1, 2):
        low, high = desks[even], desks[even + 1]
        assert low + 0.4814 < lanes[even] < lanes[even + 1] < high - 0.4814
    if count % 2:
        assert lanes[-1] > desks[-1] + 0.4814
    if side > 0:
        top = by_name[f"island_{k}_worktop_{s}_{count - 1}"]
        end = top["pos"][1] + top["size"][1]
        assert end == pytest.approx(75.254, abs=2e-3)
        assert end - xiangan.ISLAND_Y0 == pytest.approx(21.904, abs=2e-3)


@pytest.mark.parametrize("seed", SEEDS)
def test_islands_have_the_photographed_dimensions(tmp_path: Path, seed: str) -> None:
    """Counter pitch and queue depth stay within terminal-survey-20261204.md."""
    objects, _, _ = generate(tmp_path, seed)
    by_name = {o["name"]: o for o in objects}
    paired = _case(seed)[1] is xiangan.SCENE
    fronts = {}
    for k in itertools.count():
        if f"island_{k}_belt" not in by_name:
            break
        for side in (-1, 1):
            desks = [
                o
                for n, o in by_name.items()
                if n.startswith(f"island_{k}_desk_{hall.SIDE[side]}_")
            ]
            ys = sorted(o["pos"][1] for o in desks)
            pitches = [b - a for a, b in itertools.pairwise(ys)]
            if paired:
                _assert_paired_bank(by_name, k, side, pitches)
            else:
                assert pitches and all(1.8 <= p <= 2.5 for p in pitches), (
                    f"seed {seed}: island {k} counters {pitches} m apart; the "
                    "photographed halls have 1.8-2.5 m (Hall.counter_pitch)"
                )
            face = desks[0]["pos"][0] + side * desks[0]["size"][0]
            front = by_name[f"island_{k}_post_{hall.SIDE[side]}_0_0"]["pos"][0]
            depth = abs(front - face)
            # T1's 4.5 m sits on the bound; allow only the layout's mm rounding.
            assert 4.5 - 1e-6 <= depth <= 7.6, (
                f"seed {seed}: island {k} queue is {depth:.2f} m deep; ACRP 25 "
                "and the photos give 4.5-7.6 m (Hall.queue_depth)"
            )
            fronts[k, side] = front
    # Island IDs follow the letters. The F03 approach sees F, E, D
    # left to right, so adjacency must come from the physical positions.
    ordered = sorted(range(len(fronts) // 2), key=lambda k: fronts[k, -1])
    for left, right in itertools.pairwise(ordered):
        aisle = fronts[right, -1] - fronts[left, 1]
        assert aisle >= 3.7, (
            f"seed {seed}: {aisle:.2f} m between the queues of islands {left} and "
            f"{right}; ACRP 25 asks at least 3.7 m of cross-circulation"
        )


T1_SEEDS = [f"xiangan-t1-{seed}" for seed in range(4)]


@pytest.mark.parametrize("seed", T1_SEEDS)
def test_t1_walking_lanes_keep_off_the_robot_and_the_stanchions(
    tmp_path: Path, seed: str
) -> None:
    """Islands 27 m apart leave a narrow aisle: its lane sits 1.6-2.6 m from the
    robot's centre line, clear of the queue posts. Wider aisles and the central
    special passage keep their lanes."""
    geoms, _, actors = generate(tmp_path, seed)
    posts = ObstacleIndex(
        departure_level([o for o in geoms if o["class"] == "stanchion"])
    )
    xs = xiangan.island_positions()
    loops = {}
    for actor in actors:
        if actor["kind"] == "loop":
            loops[int(actor["name"].split("_")[1])] = actor["path"]

    narrow = []
    for i, (west, east) in enumerate(itertools.pairwise(xs)):
        aisle = (west + east) / 2 + (-5.6 if i == 2 else 0.0)
        path = loops[2 + i]  # the first two loops are the landside and far aisles
        left, right = path[0][0], path[1][0]
        centre = (west + east) / 2
        if i == 2:  # the special passage, opposite the C/D service counter
            expected = (centre + 5.35, centre + 6.75)
        elif east - west == pytest.approx(27.0):
            expected = (aisle - 2.6, aisle - 1.6)
        else:
            expected = (aisle - 3.2, aisle - 1.8)
        assert (left, right) == pytest.approx(expected), f"aisle {i}"
        if not east - west == pytest.approx(27.0):
            continue
        narrow.append(i)
        # Robot centre line to the lane's near and far edges.
        assert aisle - right == pytest.approx(1.6)
        assert aisle - left == pytest.approx(2.6)
        y0, y1 = path[0][1], path[2][1]
        for x in (left, right, aisle):
            for k in range(int((y1 - y0) / 0.2) + 1):
                distance, name = posts.nearest(x, y0 + 0.2 * k)
                need = CLEARANCE_M if x == aisle else people.BODY_RADIUS_M
                assert distance >= need, (
                    f"seed {seed}: aisle {i} lane x={x:.2f} is {distance:.2f} m "
                    f"from {name}; keep {need} m"
                )
    assert narrow == [1, 3]


# The standard holds the hall as designed, so no "-vary" seeds: a training
# clip's variation dims, brightens and tints it on purpose (variation.sample).
GB_50034_SEEDS = [
    *(f"terminal-{seed}" for seed in range(4)),
    "terminal-10",
    "terminal-11",
    "xiangan-t1-2",
    "xiangan-t1-3",
]
# The lumen method's direct light from new lamps: the maintained 200 lx over
# the utilisation and maintenance factors, about 333 lx.
NEW_LAMP_LUX = lighting.DEPARTURE_HALL_LUX / (
    lighting.UTILISATION_FACTOR * lighting.MAINTENANCE_FACTOR
)


@pytest.mark.parametrize("seed", GB_50034_SEEDS)
def test_luminaires_light_the_floor_as_gb_50034_asks(tmp_path: Path, seed: str) -> None:
    """GB 50034-2013 table 5.3.10: departure hall 200 lx on the floor, U0 0.40.

    Direct light alone, without daylight or reflections, at maintenance
    factor 1 (new lamps): it must reach the maintained 200 lx, stay within
    a tenth of the lumen method's new-lamp level once the scene's own
    fittings are counted (2026-12-07: the grid ignored the islands'
    downlights, 384-400 lx), and light the floor evenly enough.
    """
    generate(tmp_path, seed)
    layout = json.loads(
        (tmp_path / _case(seed)[0] / "layout.json").read_text(encoding="utf-8")
    )
    hall = layout["hall"]
    margin = 6.0  # the walls' half spacing; edges are lit by daylight and walls
    xs = [
        -hall["length"] / 2 + margin + i * 1.5
        for i in range(int((hall["length"] - 2 * margin) / 1.5) + 1)
    ]
    ys = [margin + j * 1.5 for j in range(int((hall["depth"] - 2 * margin) / 1.5) + 1)]
    lux = [lighting.floor_illuminance(layout["lights"], x, y) for x in xs for y in ys]
    mean = sum(lux) / len(lux)
    assert 200 <= mean <= 1.1 * NEW_LAMP_LUX, (
        f"seed {seed}: luminaires give {mean:.0f} lx on the floor; GB 50034 asks a "
        f"maintained 200 lx, {NEW_LAMP_LUX:.0f} lx from new lamps. Count every "
        "luminaire the scene adds (Hall.downlight) in lighting.grid_flux_lm"
    )
    assert min(lux) / mean >= 0.40, (
        f"seed {seed}: uniformity {min(lux) / mean:.2f} < 0.40; narrow beams or "
        "wide spacing leave dark patches (LUMINAIRE_BEAM_HALF_ANGLE_DEG)"
    )
    cct = {lum["cct_k"] for lum in layout["lights"]["luminaires"]}
    assert all(3300 <= k <= 4000 for k in cct), cct


@pytest.mark.parametrize("seed", ["terminal-0", "xiangan-t1-0"])
def test_glazing_is_glass_not_a_light(tmp_path: Path, seed: str) -> None:
    """A facade or skylight is described as glass; the daylight through it
    is the renderer's to add (mjcf.looks.layout_looks), or a path tracer
    would light the hall twice."""
    materials = importlib.import_module("materials")
    objects, _, _ = generate(tmp_path, seed)
    glazing = [o for o in objects if o["class"] in lighting.GLAZING_VIEWS]
    assert {o["class"] for o in glazing} == set(lighting.GLAZING_VIEWS), (
        f"seed {seed}: no facade or no skylight to check"
    )
    for obj in glazing:
        assert materials.MATERIALS[obj["material"]].glow_nits == 0, (
            f"seed {seed}: {obj['name']} ({obj['material']!r}) glows by its "
            "material; glazing glows by the daylight (lighting.Daylight)"
        )


def test_glazing_follows_the_daylight() -> None:
    day = lighting.Daylight(lighting.SUN_LUX, (0.0, 0.0, 1.0), lighting.SKY_LUX)
    dusk = lighting.Daylight(
        0.05 * lighting.SUN_LUX, (0.0, 0.0, 1.0), 0.05 * day.sky_lux
    )
    for cls in lighting.GLAZING_VIEWS:
        assert dusk.glazing_nits(cls) == pytest.approx(0.05 * day.glazing_nits(cls))
    # Seen from inside by day, glass reads far above the hall (photo 286).
    assert day.glazing_nits("glass_facade") > 300
    assert day.glazing_nits("skylight") > day.glazing_nits("glass_facade")
    assert day.glazing_nits("wall") is None
