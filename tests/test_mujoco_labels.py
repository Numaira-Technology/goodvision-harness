"""Event visibility labels must match what the robot camera can see.

Needs MuJoCo (the `sim` extra) but no OpenGL: labels come from rays.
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

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
generator = importlib.import_module("generate_terminal")
materials = importlib.import_module("materials")
labels = importlib.import_module("labels")
people = importlib.import_module("people")
render = importlib.import_module("render_route")

WIDTH, HEIGHT = 960, 540
CAMERA_HEIGHT_M = 0.66
PITCH_DEG = 15.0


def scene(actor: dict, wall_x: float | None = None) -> tuple:
    """A camera at the origin facing +X, one person, and an optional wall."""
    wall = (
        f'<geom type="box" pos="{wall_x} 0 1.5" size="0.1 3 1.5" rgba="0.5 0.5 0.5 1"/>'
        if wall_x is not None
        else ""
    )
    body = people.humanoid_xml(
        actor["name"],
        1.0,
        "0.8 0.2 0.2 1",
        "0.2 0.2 0.2 1",
        "0.9 0.8 0.7 1",
        actor.get("knife", False),
    )
    xml = f"""<mujoco>
  <default><geom contype="0" conaffinity="0"/></default>
  <asset>{materials.mjcf_assets(None)}</asset>
  <worldbody>
    <geom name="floor" type="plane" size="50 50 0.1"/>
    {wall}{body}
    <body name="robot_camera" mocap="true" pos="0 0 {CAMERA_HEIGHT_M}">
      <camera name="front" fovy="90" xyaxes="0 -1 0 0 0 1"/>
    </body>
  </worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.mocap_pos[0] = (0, 0, CAMERA_HEIGHT_M)
    data.mocap_quat[0] = render.camera_quat(0.0, PITCH_DEG)
    return model, data


def label_once(actor: dict, event_type: str, t: float = 5.0, wall_x=None) -> dict:
    model, data = scene(actor, wall_x)
    people.Crowd(model, [actor]).pose(data, t)
    mujoco.mj_forward(model, data)
    event = {"type": event_type, "actors": [actor["name"]], "start_s": 0.0}
    event["end_s"] = 10.0
    labeler = labels.EventLabeler(model, [event], WIDTH, HEIGHT)
    labeler.frame(data, t)
    return labeler.rows[0]


def standing(x: float, y: float = 0.0, yaw: float = 180.0, **extra) -> dict:
    return {"name": "p", "kind": "stand", "x": x, "y": y, "yaw_deg": yaw, **extra}


def test_person_ahead_is_visible_with_a_pinhole_sized_box() -> None:
    row = label_once(standing(5.0), "fight")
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


def test_wall_between_hides_the_person() -> None:
    row = label_once(standing(5.0), "fight", wall_x=2.5)
    assert row["visible_fraction"] == 0 and not row["visible"]


def test_person_behind_the_camera_is_not_visible() -> None:
    row = label_once(standing(-5.0, yaw=0.0), "fight")
    assert row["visible_fraction"] == 0 and row["box_px"] is None


def test_fallen_person_lying_across_the_view_is_visible() -> None:
    """A lying body is wide, not tall: the size check uses the longer side."""
    actor = standing(7.0, y=1.0, yaw=-90.0)
    actor["event"] = {"type": "fall", "start_s": 0.0, "duration_s": 1.0}
    row = label_once(actor, "fall", t=5.0)
    x0, y0, x1, y1 = row["box_px"]
    assert x1 - x0 > y1 - y0
    assert row["visible"], row


def test_knife_held_sideways_is_seen() -> None:
    actor = standing(4.0, y=0.5, yaw=-90.0, knife=True)
    actor["event"] = {"type": "weapon"}
    row = label_once(actor, "weapon")
    assert row["visible"] and row["knife_fraction"] > 0


@pytest.mark.parametrize("seed", range(6))
def test_every_staged_event_is_seen_by_the_robot(tmp_path: Path, seed: int) -> None:
    out = tmp_path / f"terminal-{seed}"
    generator.generate(out, seed=seed)
    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    route = json.loads((out / "route.json").read_text())
    actors = json.loads((out / "people.json").read_text())["actors"]
    events = json.loads((out / "events.json").read_text())["events"]
    render.render_route(
        model,
        render.route_poses(route, 5),
        actors,
        events,
        out / "run",
        WIDTH,
        HEIGHT,
        5,
        video=False,
    )
    staged = json.loads((out / "run" / "labels.json").read_text())["events"]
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
    out = tmp_path / f"terminal-{seed}"
    generator.generate(out, seed=seed)
    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    near = model.vis.map.znear * model.stat.extent
    far = model.vis.map.zfar * model.stat.extent
    assert near <= 0.1, (
        f"the camera clips everything nearer than {near:.2f} m, hiding the "
        "floor and people close to the robot; set <map znear> from "
        "CAMERA_NEAR_M and a fixed <statistic extent> in scene_mjcf.write_scene"
    )
    hall = json.loads((out / "scene.json").read_text())
    diagonal = math.dist(hall["bounds_min_m"], hall["bounds_max_m"])
    assert far >= diagonal, (
        f"far plane {far:.0f} m is short of the hall {diagonal:.0f} m"
    )


def test_crowd_poses_each_model_with_its_own_joints() -> None:
    """Joint indices belong to one model; a second model must not reuse them."""
    standers = [standing(3.0 + n, y=n) | {"name": f"p{n}"} for n in range(3)]
    for actors in (standers, standers[2:]):
        bodies = "".join(
            people.humanoid_xml(
                a["name"], 1.0, "0.5 0.5 0.5 1", "0.2 0.2 0.2 1", "0.8 0.7 0.6 1"
            )
            for a in actors
        )
        assets = materials.mjcf_assets(None)
        xml = (
            f"<mujoco><asset>{assets}</asset>"
            f"<worldbody>{bodies}</worldbody></mujoco>"
        )
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        people.Crowd(model, actors).pose(data, 0.0)
        mujoco.mj_forward(model, data)
        for a in actors:
            x, y, _ = data.xpos[model.body(a["name"]).id]
            assert abs(x - a["x"]) < 0.05 and abs(y - a["y"]) < 0.05, (
                f"{a['name']} stands at ({x:.2f}, {y:.2f}), not ({a['x']}, {a['y']}); "
                "look joint indices up per model (people.Crowd)"
            )
