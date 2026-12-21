"""Exercise the offline Go1 recordings, with both renderers using the same files."""

import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def folder():
    root = os.getenv("PASSENGER_TAKES")
    if not root:
        pytest.skip("Set PASSENGER_TAKES to the local passenger_film work directory")
    return Path(root)


@pytest.fixture(scope="module")
def cast(folder):
    return json.loads((folder / "patrol-17/cast.json").read_text())


def test_repeat_in_another_browser(folder):
    rerun = os.getenv("PASSENGER_REPEAT")
    if not rerun:
        pytest.skip("Set PASSENGER_REPEAT to a separate seed 17 recording")
    with np.load(folder / "patrol-17/take.npz") as a, np.load(rerun) as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        with np.load(folder / "patrol-83/take.npz") as other:
            assert not np.array_equal(a["motion"], other["motion"])
            assert not np.array_equal(a["placement"], other["placement"])


@pytest.mark.parametrize(
    "key", ["patrol-17", "patrol-83", "baseline", "fall", "squat", "down"]
)
def test_recorded_cameras_and_samples(folder, key):
    base = folder / key
    with np.load(base / "take.npz") as take:
        total = len(take["camera"])
        assert take["fps"] == 25
        assert total == (200 if key in ("fall", "squat", "down") else 750)
        with np.load(folder / "patrol-17/take.npz") as original:
            timeline = np.rint(take["world_time"] * 25).astype(int)
            np.testing.assert_array_equal(
                timeline, np.arange(750) if total == 750 else np.full(200, 250)
            )
            np.testing.assert_array_equal(take["camera"], original["camera"][timeline])
        for j in (0, total // 2, total - 1):
            cycles = json.loads((base / f"cycles/{j:04}.json").read_text())
            web = json.loads((base / f"{j:04}.json").read_text())
            assert web["frame"] == cycles["frame"] == j
            assert web["events"] == cycles["events"] == json.loads(str(take["events"]))
            np.testing.assert_allclose(
                cycles["camera"], take["camera"][j], rtol=0, atol=1e-5
            )
            np.testing.assert_allclose(
                web["camera"], take["camera"][j].ravel(), rtol=0, atol=1e-5
            )
            for name in take["names"]:
                for field in ("vertices", "prop"):
                    a = cycles["actors"][name][field]
                    b = web["actors"][name][field]
                    if a is None:
                        assert b is None
                    else:
                        np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)


@pytest.mark.parametrize("key", ["patrol-17", "patrol-83"])
def test_grips_and_contacts(folder, cast, key):
    with np.load(folder / key / "take.npz") as take:
        poses = take["motion"]
        root = take["placement"]
        props = take["props"]
        assert set(e["action"] for e in json.loads(str(take["events"]))) >= {
            "phone",
            "look_up",
            "walk",
            "pull_case",
            "talk",
            "advance",
            "scan",
            "point",
        }
        camera = take["camera"][:, :2, 3]
        centres = root[:, :, :2]
        assert np.linalg.norm(camera[:, None] - centres, axis=2).min() > 0.85
        distances = np.linalg.norm(centres[:, :, None] - centres[:, None, :], axis=3)
        assert (distances + np.eye(len(take["names"]))).min() > 0.75
        for i, style in enumerate(take["styles"]):
            joints = cast[style]["bones"]

            def joint(name, i=i, joints=joints):
                return poses[:, i, joints.index(name), :3]

            kind = take["kinds"][i]
            if kind != "none":
                grip = np.linalg.norm(props[:, i, :3] - joint("R Hand"), axis=1)
                assert grip.max() < 0.125
                assert np.ptp(grip) < 0.016
            if kind == "case":
                assert np.ptp(props[:, i, 2]) < 0.001
            head = joint("Head") + root[:, i, :3]
            assert np.linalg.norm(np.diff(head, axis=0), axis=1).max() < 0.07
            for side in ("L", "R"):
                foot = joint(side + " Foot") + root[:, i, :3]
                speed = np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=1)
                contact = foot[:, 2] < foot[:, 2].min() + 0.008
                assert np.quantile(speed[contact[1:] & contact[:-1]], 0.95) < 0.012
                if take["names"][i].startswith("line"):
                    assert foot[0, 1] - foot[-1, 1] == pytest.approx(0.64, abs=0.012)


def test_incident_outcome(folder, cast):
    head = cast["m03"]["bones"].index("Head")

    def height(key):
        with np.load(folder / key / "take.npz") as take:
            return take["motion"][:, 0, head, 2] + take["placement"][:, 0, 2]

    fall, squat, down = map(height, ["fall", "squat", "down"])
    assert fall[:50].min() > 1.4 and fall[100:].max() < 0.35
    assert (
        squat[:40].min() > 1.4 and 0.5 < squat.min() < 1.2 and squat[-25:].min() > 1.4
    )
    assert down.max() < 0.35
    np.testing.assert_allclose(down, fall[-1], atol=0.001)
