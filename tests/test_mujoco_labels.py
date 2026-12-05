"""Event visibility labels must match what the robot camera can see.

Needs MuJoCo and usd-core (the `sim` extra) but no OpenGL: labels come from
rays. Every scene goes the production way: written as a world recording, then
compiled to MuJoCo by world_mjcf.py.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("av")
pytest.importorskip("pxr")

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
world = importlib.import_module("world")
world_mjcf = importlib.import_module("world_mjcf")
record_world = importlib.import_module("record_world")
camera_track = importlib.import_module("camera_track")
generator = importlib.import_module("generate_terminal")
labels = importlib.import_module("labels")
people = importlib.import_module("people")
render = importlib.import_module("render_route")

WIDTH, HEIGHT = 960, 540
CAMERA_HEIGHT_M = 0.66
PITCH_DEG = 15.0


DURATION_S = 10.0


def label_once(
    tmp_path: Path, actor: dict, event_type: str, t: float = 5.0, wall_x=None
) -> dict:
    """A camera at the origin facing +X, one person, and an optional wall."""
    actor = {
        "scale": 1.0,
        "shirt": "0.8 0.2 0.2 1",
        "trousers": "0.2 0.2 0.2 1",
        "skin": "0.9 0.8 0.7 1",
    } | actor
    writer = world.WorldWriter(
        tmp_path / "world.usdc",
        DURATION_S,
        {"goodvision:seed": 0, "goodvision:gitCommit": "test"},
    )
    looks = record_world.Looks(writer, None)
    walls = [("floor", "stone_floor", (0, 0, -0.05), (50, 50, 0.05))]
    if wall_x is not None:
        walls.append(("wall", "wall", (wall_x, 0, 1.5), (0.1, 3, 1.5)))
    for name, material, centre, half in walls:
        prim = writer.box("/World/Layout", name, centre, half).GetPrim()
        writer.bind(prim, looks(material))
        writer.label(prim, name)
    record_world.add_clips(writer, [actor], DURATION_S)
    record_world.add_person(writer, actor, looks, DURATION_S)
    writer.camera(90.0, 16 / 9, 0.05, 100.0, record_world.CAMERA_AXES)
    writer.camera_pose(
        0.0, (0, 0, CAMERA_HEIGHT_M), camera_track.camera_quat(0.0, PITCH_DEG)
    )
    writer.event("event_0", event_type, 0.0, DURATION_S, [actor["name"]])
    assert world.validate(writer.stage) == []
    model = mujoco.MjModel.from_xml_string(world_mjcf.compile_mjcf(writer.stage))
    data = mujoco.MjData(model)
    world_mjcf.Player(model, writer.stage).pose(data, t)
    mujoco.mj_forward(model, data)
    labeler = labels.EventLabeler(model, world.events(writer.stage), WIDTH, HEIGHT)
    labeler.frame(data, t)
    return labeler.rows[0]


def standing(x: float, y: float = 0.0, yaw: float = 180.0, **extra) -> dict:
    return {"name": "p", "kind": "stand", "x": x, "y": y, "yaw_deg": yaw, **extra}


def test_person_ahead_is_visible_with_a_pinhole_sized_box(tmp_path: Path) -> None:
    row = label_once(tmp_path, standing(5.0), "fight")
    assert row["visible"] and row["visible_fraction"] > 0.9
    focal = (HEIGHT / 2) / math.tan(math.radians(45))
    # Depth along the pitched optical axis is about 5 m for a person at 5 m.
    expected = focal * people.STANDARD_HEIGHT_M / 5.0
    x0, y0, x1, y1 = row["box_px"]
    assert 0.75 * expected <= y1 - y0 <= 1.1 * expected, (
        f"box is {y1 - y0} px tall, a pinhole camera gives about {expected:.0f}; "
        "check the projection in labels.EventLabeler._project"
    )
    assert x0 < WIDTH / 2 < x1


def test_wall_between_hides_the_person(tmp_path: Path) -> None:
    row = label_once(tmp_path, standing(5.0), "fight", wall_x=2.5)
    assert row["visible_fraction"] == 0 and not row["visible"]


def test_person_behind_the_camera_is_not_visible(tmp_path: Path) -> None:
    row = label_once(tmp_path, standing(-5.0, yaw=0.0), "fight")
    assert row["visible_fraction"] == 0 and row["box_px"] is None


def test_fallen_person_lying_across_the_view_is_visible(tmp_path: Path) -> None:
    """A lying body is wide, not tall: the size check uses the longer side."""
    actor = standing(7.0, y=1.0, yaw=-90.0)
    actor["event"] = {"type": "fall", "start_s": 0.0, "duration_s": 1.0}
    row = label_once(tmp_path, actor, "fall", t=5.0)
    x0, y0, x1, y1 = row["box_px"]
    assert x1 - x0 > y1 - y0
    assert row["visible"], row


def test_knife_held_sideways_is_seen(tmp_path: Path) -> None:
    actor = standing(4.0, y=0.5, yaw=-90.0, knife=True)
    actor["event"] = {"type": "weapon"}
    row = label_once(tmp_path, actor, "weapon")
    assert row["visible"] and row["knife_fraction"] > 0


def record(tmp_path: Path, seed: int) -> Path:
    out = tmp_path / f"terminal-{seed}"
    generator.generate(out, seed=seed)
    return record_world.record(out)


@pytest.mark.parametrize("seed", range(6))
def test_every_staged_event_is_seen_by_the_robot(tmp_path: Path, seed: int) -> None:
    stage, model = world_mjcf.load(record(tmp_path, seed))
    run = tmp_path / "run"
    render.render_route(stage, model, run, WIDTH, HEIGHT, 5, video=False)
    staged = json.loads((run / "labels.json").read_text())["events"]
    for event in staged:
        assert event["visible_s"] >= 1.0, (
            f"seed {seed}: the robot sees the {event['type']} for only "
            f"{event['visible_s']} s; stage it further ahead (SEE_AHEAD_M) or "
            "closer to the patrol line in place_events"
        )


@pytest.mark.parametrize("seed", [0, 7])
def test_camera_draws_from_the_floor_at_its_feet_to_the_far_wall(
    tmp_path: Path, seed: int
) -> None:
    """MuJoCo clip planes are fractions of the model extent, not metres."""
    _, model = world_mjcf.load(record(tmp_path, seed))
    near = model.vis.map.znear * model.stat.extent
    far = model.vis.map.zfar * model.stat.extent
    assert near <= 0.1, (
        f"the camera clips everything nearer than {near:.2f} m, hiding the "
        "floor and people close to the robot; record the camera with a near "
        "distance of CAMERA_NEAR_M and keep world_mjcf's fixed <statistic extent>"
    )
    hall = json.loads((tmp_path / f"terminal-{seed}" / "scene.json").read_text())
    diagonal = math.dist(hall["bounds_min_m"], hall["bounds_max_m"])
    assert far >= diagonal, (
        f"far plane {far:.0f} m is short of the hall {diagonal:.0f} m"
    )
