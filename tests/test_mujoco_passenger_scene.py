import importlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_mujoco_passenger_tow import stick_figure, stride

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(SOURCE))
scene = importlib.import_module("passenger_scene")
people = importlib.import_module("passenger_people")
light = importlib.import_module("passenger_light")
tow = importlib.import_module("tow_motion")


@pytest.fixture(scope="module")
def body():
    return stick_figure()


def solved(body, take, **how):
    return tow.solve(body, take, np.zeros(len(take)), None, **how)


def test_a_faster_tempo_walks_faster_and_still_holds_the_feet(body):
    walk, cycles, speeds = stride(body), 4, []
    for pace in (0.7, 0.85, 1.0):
        seconds = cycles * (len(walk) - 1) / tow.CLIP_FPS / pace
        out = solved(body, tow.looped(walk, seconds, pace=pace))
        speeds.append(np.linalg.norm(out["path"][-1] - out["path"][0]) / seconds)
        flat = [f["toe"][f["down"]][:, 2] for f in out["feet"].values()]
        assert max(np.ptp(z) for z in flat) < 0.05
    # The figure's feet do not roll, so its steps are a little too long when slow.
    assert np.allclose(np.array(speeds) / speeds[-1], (0.7, 0.85, 1), atol=0.08)


def test_without_a_case_the_arms_swing_as_in_the_take(body):
    take = tow.looped(stride(body), 2)
    arm = body.names.index("R UpperArm")
    take[:, arm] = tow.about("x", np.linspace(-0.4, 0.4, len(take)))
    assert np.allclose(solved(body, take)["turn"][:, arm], take[:, arm])


def test_a_glance_turns_the_head_and_leaves_the_chest(body):
    take = tow.looped(stride(body), 2)
    gaze = scene.bearings(len(take), ((0.2, 0), (1.0, 30)))
    plain, glance = (solved(body, take, gaze=g)["turn"] for g in (0.0, gaze))
    at = {n: i for i, n in enumerate(body.names)}
    turned = glance[-1] @ np.swapaxes(plain[-1], -1, -2)
    degrees = np.degrees(np.arctan2(turned[:, 1, 0], turned[:, 0, 0]))
    assert degrees[at["Head"]] == pytest.approx(30)
    assert degrees[at["Neck"]] == pytest.approx(15)
    for still in ("Spine1", "L UpperArm", "R UpperArm", "L Foot"):
        assert degrees[at[still]] == pytest.approx(0, abs=1e-6)


def test_someone_who_stops_keeps_moving_above_the_hips_only(body):
    walk = stride(body)
    stop = tow.blend(walk[:20], np.repeat(walk[:1], 20, 0), np.linspace(0, 1, 20))
    idle = np.tile(np.eye(3), (40, len(body.names), 1, 1))
    head = body.names.index("Head")
    idle[:, head] = tow.about("z", 0.3 * np.sin(np.linspace(0, math.tau, 40)))
    take = tow.settle(body, walk, stop, idle, walk_s=1.5, seconds=6)
    out = solved(body, take)
    assert len(take) == 6 * tow.RATE + 1
    late = slice(-2 * tow.RATE, None)
    assert out["speed"][late].max() < 0.01
    assert np.ptp(out["head"][late, body.names.index("L Foot")], axis=0).max() < 1e-6
    assert np.ptp(out["turn"][late, head], axis=0).max() > 0.2


def test_no_time_to_stand_is_rejected(body):
    walk = stride(body)
    with pytest.raises(ValueError, match="No time to stand"):
        tow.settle(body, walk, walk[:20], walk[:20], walk_s=3, seconds=3)


@pytest.mark.parametrize(
    ("at", "degrees", "row"),
    [
        (((0, 0), (0.2, 2), (-0.1, 4.5)), (0, 5, -5), 3),  # The old shot.
        (((0, 0), (0.2, 2), (-0.1, 4.5)), (0, 180, 0), 3),  # One of them towards us.
        (((0, 0), (1.5, 2), (-0.1, 4.5)), (0, 0, 0), 2),  # One a lane aside.
        (((0, 0), (0.2, 2), (-0.1, 4.5)), (0, 90, 0), 2),  # One only crosses.
        (((0, 0), (0.7, 0.1), (1.4, 0)), (0, 0, 0), 1),  # Side by side.
        (((0, 0), (0.1, 2), (0, 20)), (0, 0, 0), 2),  # Far apart.
    ],
)
def test_people_in_file_are_counted(at, degrees, row):
    assert scene.in_file(np.array(at, float), np.radians(degrees)) == row


def test_review_names_each_fault_of_a_scene(monkeypatch):
    monkeypatch.setattr(scene, "CAST", dict.fromkeys("abc"))
    frames = 40
    way = np.stack([np.zeros(frames), -np.linspace(0, 3, frames)], axis=1)
    paths = np.stack([way + np.array([0, k]) for k in (10.0, 12.0, 14.0)])
    turned, moving = np.zeros((3, frames)), np.ones((3, frames), bool)
    eyes, boxes = np.tile([3.0, 0.0], (frames, 1)), np.array([[5.0, 5, 6, 6]])
    bad = scene.review(paths, turned, eyes, boxes, moving)
    assert bad == ["three or more walk in file for 2.5 s"]
    paths[1, :, 0] += 2
    assert scene.review(paths, turned, eyes, boxes, moving) == []
    beside = way + np.array([0.5, 10])
    bad = scene.review(paths, turned, beside, np.array([[50.0, 5, 51, 6]]), moving)
    assert [b.split()[0] for b in bad] == ["a"]
    boxes = np.array([[0.2, 8, 0.4, 9]])
    assert (
        "something in the hall" in scene.review(paths, turned, eyes, boxes, moving)[0]
    )


def test_everyone_differs_and_has_a_look():
    cast = [*scene.CAST.values()]
    for part in cast:
        assert part.look in people.TRAVELLERS
        assert part.look in light.REFLECTS
    for one in ("look", "model", "start", "phase"):
        values = [getattr(p, one) for p in cast]
        assert len(set(values)) >= len(cast) - (one == "phase"), one


BLENDER, CLIPS = os.environ.get("BLENDER"), os.environ.get("F_TOW")


@pytest.mark.skipif(
    not (BLENDER and CLIPS and os.environ.get("ROCKETBOX")),
    reason="Set BLENDER, F_TOW (clips.npz of passenger_tow.py) and ROCKETBOX",
)
@pytest.mark.parametrize("name", scene.CAST)
def test_the_drawn_soles_of_the_cast_hold_the_floor(name):
    command = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"]
    command += ["--python", str(SOURCE / "passenger_scene.py"), "--", "walk", name]
    done = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", timeout=120
    )
    figures = json.loads(re.search(r"^FEET \w+ (.*)$", done.stdout, re.M)[1])
    assert done.returncode == 0, figures
    assert figures["foot_drift"] < 5
