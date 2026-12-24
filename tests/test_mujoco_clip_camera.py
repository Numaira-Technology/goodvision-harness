import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(SOURCE))
clip_camera = importlib.import_module("clip_camera")
passenger_clip = importlib.import_module("passenger_clip")
camera_track = importlib.import_module("camera_track")


def test_projection_matches_a_level_camera():
    camera = clip_camera.look_at((0, 0, 1), (0, 5, 1), 90, (480, 832))
    middle, right, up = camera.project([(0, 5, 1), (1, 5, 1), (0, 5, 2)])
    np.testing.assert_allclose(middle, (240, 416, 5))
    # At 90 degrees, one metre at five metres is a tenth of the image height.
    np.testing.assert_allclose(right, (240 + 83.2, 416, 5))
    np.testing.assert_allclose(up, (240, 416 - 83.2, 5))


def rolled(degrees):
    half = math.radians(degrees) / 2
    return np.array([math.cos(half), math.sin(half), 0, 0])


def test_a_level_mount_equals_the_level_camera():
    a = clip_camera.mounted((1, 2, 0.66), rolled(0), 90, (1280, 720))
    b = clip_camera.look_at((1, 2, 0.66), (6, 2, 0.66), 90, (1280, 720))
    np.testing.assert_allclose(a.axes, b.axes, atol=1e-12)


def test_a_robot_that_leans_right_sees_the_hall_lean_left():
    """Positive roll about +X lowers the right side."""
    camera = clip_camera.mounted((0, 0, 0), rolled(10), 90, (1280, 720))
    x, y, _ = camera.project([(5, 0, 2)])[0]
    assert x < 640 - 20
    assert y < 360


def test_rays_undo_the_projection():
    turn = camera_track.camera_quat(97, 15)
    camera = clip_camera.mounted((3, -2, 0.65), turn, 90, (64, 36))
    points = camera.eye + 4 * camera.rays()[20, 11]
    np.testing.assert_allclose(camera.project([points])[0], (11.5, 20.5, 4))


def trace(yaw=0.0):
    """A walk along `yaw` at 50 Hz that bobs, pitches and rolls."""
    out = []
    for i in range(300):
        t = i / 50
        along = 1.2 * t
        a = math.radians(yaw)
        place = np.array(
            [along * math.cos(a), along * math.sin(a), 0.65 + 0.01 * math.sin(9 * t)]
        )
        turn = camera_track.camera_quat(yaw + math.sin(5 * t), 15 + math.cos(7 * t))
        out.append((t, place, turn))
    return out


def test_a_moved_ride_keeps_its_motion():
    where, turn = clip_camera.ride(trace(), 1.0, 65, 16, (-74, 43), 96)
    np.testing.assert_allclose(where[-1, :2], (-74, 43))
    steps = np.diff(where[:, :2], axis=0)
    np.testing.assert_allclose(np.linalg.norm(steps, axis=1), 1.2 / 16, atol=1e-9)
    course = np.degrees(np.arctan2(*(where[-1] - where[0])[1::-1]))
    assert course == pytest.approx(96)
    t = 1 + np.arange(65) / 16
    np.testing.assert_allclose(where[:, 2], 0.65 + 0.01 * np.sin(9 * t), atol=1e-4)
    # Moving the walk must give what walking there would have given.
    there, faced = clip_camera.ride(trace(96), 1.0, 65, 16, (-74, 43), 96)
    np.testing.assert_allclose(where, there, atol=1e-9)
    same = np.abs((turn * faced).sum(axis=1))
    np.testing.assert_allclose(same, 1, atol=1e-9)


def test_a_ride_past_the_end_of_the_trace_is_refused():
    with pytest.raises(ValueError, match="covers"):
        clip_camera.ride(trace(), 4.0, 65, 16, (0, 0), 0)


def test_cameras_survive_the_file_and_a_bad_one_does_not(tmp_path):
    poses = zip(*clip_camera.ride(trace(), 1, 5, 16, (0, 0), 0), strict=True)
    cameras = [clip_camera.mounted(*pose, 90, (1280, 720)) for pose in poses]
    clip_camera.save(tmp_path, cameras, 16)
    got = clip_camera.load(tmp_path)
    assert list(got) == [f"{i:04d}" for i in range(5)]
    point = [(3, 1, 0.4)]
    np.testing.assert_allclose(got["0003"].project(point), cameras[3].project(point))
    path = tmp_path / clip_camera.NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data["frames"]["0003"]["axes"][0][0] += 0.1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="0003"):
        clip_camera.load(tmp_path)


def test_a_camera_from_the_next_frame_is_caught():
    where, turn = clip_camera.ride(trace(), 1, 5, 16, (0, 0), 0)
    now, then = (clip_camera.mounted(where[i], turn[i], 90, (320, 180)) for i in (2, 3))
    fall = now.rays()[..., 2]
    with np.errstate(divide="ignore"):
        depth = np.where(fall < 0, -now.eye[2] / fall, 1e10)
    index = np.zeros(depth.shape)
    assert passenger_clip.floor_gap(index, depth, now) < 1e-6
    assert passenger_clip.floor_gap(index, depth, then) > 0.002


def test_the_wider_view_adds_half_a_picture_around_the_same_one():
    eye, target = (0.0, 0.0, 0.65), (0.4, 5.0, 1.2)
    view = clip_camera.look_at(eye, target, 60.0, (1280, 720))
    points = np.array([[0.5, 4.0, 1.0], [-3.0, 4.0, 1.7], [0.2, 9.0, 0.0]])
    near, far = view.project(points), view.wider().project(points)
    assert view.wider().size == (2560, 1440)
    assert np.allclose(far[:, :2] - near[:, :2], (640, 360))
    assert np.allclose(far[:, 2], near[:, 2])
