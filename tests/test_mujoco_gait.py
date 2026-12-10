"""The simulated Go1 must walk the patrol route on the route's clock.

Needs the `sim` extra and the pinned Go1 files from fetch_go1.py. Without the
files the tests skip, unless MUJOCO_GO1_REQUIRED=1 (set in the mujoco-sim CI
job), where a missing download is a failure.
"""

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
pytest.importorskip("pxr")

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
fetch_go1 = importlib.import_module("fetch_go1")
scenario = importlib.import_module("scenario")
camera_track = importlib.import_module("camera_track")
record_world = importlib.import_module("record_world")
walk_robot = importlib.import_module("walk_robot")

ASSETS = Path(__file__).resolve().parents[1] / "outputs/mujoco/assets/go1"
WALK_S = 45.0  # the landside aisle, a corner and most of an island aisle


@pytest.fixture(scope="module")
def assets() -> Path:
    if not fetch_go1.is_complete(ASSETS):
        if os.environ.get("MUJOCO_GO1_REQUIRED") == "1":
            pytest.fail(
                f"Go1 files missing at {ASSETS}; run "
                "python tools/mujoco/airport_mvp/fetch_go1.py before the tests"
            )
        pytest.skip("run tools/mujoco/airport_mvp/fetch_go1.py to test the gait")
    return ASSETS


@pytest.mark.parametrize("seed", [0, 3])
def test_go1_keeps_to_the_route_and_its_clock(
    tmp_path: Path, assets: Path, seed: int
) -> None:
    out = tmp_path / f"terminal-{seed}"
    scenario.generate(out, seed=seed)
    route = json.loads((out / "route.json").read_text(encoding="utf-8"))
    summary = walk_robot.walk(route, assets, out / "go1", max_seconds=WALK_S)

    assert summary["max_path_error_m"] <= walk_robot.MAX_PATH_ERROR_M
    height = summary["camera_height_m"]
    assert abs(height["mean"] - route["camera_height_m"]) < 0.02, (
        f"camera rides at {height['mean']} m, route asks for "
        f"{route['camera_height_m']} m; check the mast in walk_robot.walk"
    )
    assert height["std"] > 0.001, "the camera no longer moves with the gait"

    with (out / "go1" / "robot-trace.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        t = float(row["t_s"])
        x, y, yaw = camera_track.interpolate(route["waypoints"], t)
        mast = walk_robot.MAST_FORWARD_M
        ahead_x = x + mast * math.cos(math.radians(yaw))
        ahead_y = y + mast * math.sin(math.radians(yaw))
        lag = math.hypot(float(row["x"]) - ahead_x, float(row["y"]) - ahead_y)
        assert lag < 0.4, (
            f"seed {seed}, t={t}: the robot is {lag:.2f} m from where the route "
            "is at this time; events are staged on the route's clock, so raise "
            "K_POSITION or slow the route"
        )


def test_trace_drives_the_recorded_camera(tmp_path: Path, assets: Path) -> None:
    world = importlib.import_module("world")
    out = tmp_path / "terminal-1"
    scenario.generate(out, seed=1)
    route = json.loads((out / "route.json").read_text(encoding="utf-8"))
    walk_robot.walk(route, assets, out / "go1", max_seconds=4.0)
    trace = out / "go1" / "robot-trace.csv"
    poses = camera_track.trace_poses(trace)
    assert len(poses) == 4 * world.TIME_CODES_PER_SECOND + 1, (
        "walk_robot must write one row per world time code"
    )
    stage = world.open_world(record_world.record(out, trace=trace))
    assert world.metadata(stage)["goodvision:camera"] == "robot-trace"
    assert world.camera_times(stage) == pytest.approx([t for t, _, _ in poses])
