import math
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
queue = runpy.run_path(str(SOURCE / "passenger_queue.py"))
walk = runpy.run_path(str(SOURCE / "passenger_walk.py"))


def test_floor_patch_is_trimmed_below_the_shoes():
    # A 200 cm2 floor patch at 0-6 mm, then toe caps from 30 mm.
    height = np.concatenate([np.linspace(0, 0.006, 200), np.linspace(0.03, 0.05, 50)])
    up, area = np.ones(250), np.full(250, 0.0001)
    cut = queue["floor_cut"](height, up, area)
    assert 0.006 < cut < 0.03


def test_scan_without_a_gap_is_rejected():
    height = np.linspace(0, 0.05, 500)
    with pytest.raises(ValueError, match="no clear gap"):
        queue["floor_cut"](height, np.ones(500), np.full(500, 0.0002))


def test_sway_keeps_soles_still_and_stays_small():
    z = np.linspace(0, 1.7, 400)
    weights = queue["sway_weights"](z, 1.7)
    np.testing.assert_allclose(sum(weights.values()), 1)
    assert min(w.min() for w in weights.values()) >= 0
    assert np.all(weights["feet"][z < 0.1] == 1)
    poses = np.array([queue["sway"](t, 3) for t in np.arange(0, 60, 0.1)])
    assert np.all(np.abs(poses).max(axis=0) <= (0.6, 0.4, 5.5))
    assert not np.allclose(queue["sway"](1, 0), queue["sway"](1, 1))


def test_robot_mount_looks_forward():
    to_camera = queue["mount_to_camera"]
    # At rest the robot faces +X. The camera sees +X ahead and +Z up.
    np.testing.assert_allclose(to_camera((1, 0, 0, 0)) @ (0, 0, -1), (1, 0, 0))
    np.testing.assert_allclose(to_camera((1, 0, 0, 0)) @ (0, 1, 0), (0, 0, 1))
    half = math.radians(90) / 2
    turned = to_camera((math.cos(half), 0, 0, math.sin(half)))
    np.testing.assert_allclose(turned @ (0, 0, -1), (0, 1, 0), atol=1e-12)
    assert np.linalg.det(turned) == pytest.approx(1)


def test_cast_is_varied():
    cast = queue["CAST"]
    assert len(cast) >= 6
    assert len({c[0] for c in cast}) == len(cast)
    assert len({c[3] for c in cast}) == len(cast)
    seen = {}
    for name, _, _, yaw, _ in cast:
        person = name.split("-")[0]
        # The same person may only return with their back to the first one.
        turned = abs((yaw - seen.get(person, yaw + 180) + 180) % 360 - 180)
        assert turned > 150
        seen[person] = yaw


def test_planted_foot_sets_the_walking_speed():
    n = 60
    s = np.arange(n) / n
    y, height = np.empty((n, 2)), np.empty((n, 2))
    for foot, phase in enumerate((0, 0.5)):
        part = (s + phase) % 1
        down = part < 0.55
        # Slides back 0.55 m while planted, then swings forward.
        y[:, foot] = np.where(down, part, 0.55 * (1 - (part - 0.55) / 0.45))
        height[:, foot] = np.where(down, 0, 0.05)
    travel = walk["planted_travel"](y, height)
    assert travel[-1] == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError, match="planted"):
        walk["planted_travel"](y, height + 0.05)


def test_elbow_keeps_both_arm_lengths():
    shoulder, wrist = np.array([0, 0, 1.3]), np.array([-0.1, -0.1, 0.9])
    elbow = walk["two_bone"](shoulder, wrist, 0.245, 0.236, np.array([0, 0.3, 1.1]))
    assert np.linalg.norm(elbow - shoulder) == pytest.approx(0.245)
    assert np.linalg.norm(elbow - wrist) == pytest.approx(0.236)
    assert elbow[1] > 0
    with pytest.raises(ValueError, match="reach"):
        walk["two_bone"](shoulder, shoulder - (0, 0, 0.5), 0.245, 0.236, elbow)


def test_walk_clip_loops():
    clip = {"pelvis_z": [0.0, 1.0, 2.0], "pelvis_x": [0.0, 0.0, 3.0]}
    first, later = (walk["sample"](clip, t) for t in (0.05, 0.05 + 3 / 30))
    assert first["pelvis_z"] == pytest.approx(1.5)
    assert later["pelvis_z"] == pytest.approx(first["pelvis_z"])


@pytest.mark.skipif(
    not {"BLENDER", "F_PHONE", "F_CAST"} <= os.environ.keys(),
    reason="Needs Blender, the F-island scene and the prepared cast",
)
def test_queue_stands_clear_and_on_the_floor(tmp_path):
    run = subprocess.run(
        [
            os.environ["BLENDER"],
            "-b",
            os.environ["F_PHONE"],
            "--python-exit-code",
            "1",
            "--python",
            str(SOURCE / "passenger_queue.py"),
            "--",
            os.environ["F_CAST"],
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert "CONTACTS []" in run.stdout
    assert "MISSING []" in run.stdout


@pytest.mark.skipif(
    not {"BLENDER", "F_PHONE", "F_WALK"} <= os.environ.keys(),
    reason="Needs Blender, the F-island scene and the extracted walk clip",
)
def test_walk_does_not_skate(tmp_path):
    run = subprocess.run(
        [
            os.environ["BLENDER"],
            "-b",
            os.environ["F_PHONE"],
            "--python-exit-code",
            "1",
            "--python",
            str(SOURCE / "passenger_walk.py"),
            "--",
            os.environ["F_WALK"],
            "--out",
            str(tmp_path),
            "--frames",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("SPEED"))
    assert float(line.split()[4]) < 0.03
