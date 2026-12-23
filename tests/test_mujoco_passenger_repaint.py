import runpy
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools" / "mujoco" / "airport_mvp"
repaint = runpy.run_path(str(SOURCE / "passenger_repaint.py"))
checks = runpy.run_path(str(SOURCE / "passenger_repaint_check.py"))
people = runpy.run_path(str(SOURCE / "passenger_people.py"))
mirrors = runpy.run_path(str(SOURCE / "passenger_reflection.py"))
HALPE = checks["HALPE"]


def walker(frames=4):
    """A passenger seen from the front: her left is on the right of the image."""
    rows = {
        "nose": (0, 0.05),
        "head": (0, 0),
        "neck": (0, 0.15),
        "hip": (0, 0.5),
        "shoulder": (0.1, 0.17),
        "elbow": (0.13, 0.33),
        "wrist": (0.14, 0.48),
        "knee": (0.06, 0.73),
        "ankle": (0.07, 0.95),
        "toe": (0.08, 1.0),
        "small_toe": (0.1, 0.99),
        "heel": (0.06, 0.96),
        "eye": (0.02, 0.04),
        "ear": (0.04, 0.05),
    }
    points = []
    for name in HALPE:
        side, joint = name.split("_", 1) if name[:2] in ("l_", "r_") else ("", name)
        x, y = rows["hip" if name in ("l_hip", "r_hip") else joint]
        x = 0.07 if name in ("l_hip", "r_hip") else x
        points.append((200 + 400 * (-x if side == "r" else x), 50 + 400 * y, 0.9))
    return np.repeat(np.array(points)[None], frames, axis=0)


def swapped(points, joints):
    out = points.copy()
    for joint in joints:
        left, right = HALPE.index(f"l_{joint}"), HALPE.index(f"r_{joint}")
        out[:, [left, right]] = points[:, [right, left]]
    return out


def test_same_pose_passes():
    seen = walker()
    report = checks["compare"](seen, seen + np.array([3, -2, 0]))
    assert report["in_place"] == 1
    assert not any(report["swapped_frames"].values())


def test_turned_passenger_is_caught_in_every_group():
    seen = walker()
    everything = [j for group in checks["GROUPS"].values() for j in group]
    report = checks["compare"](seen, swapped(seen, everything))
    assert all(frames == [0, 1, 2, 3] for frames in report["swapped_frames"].values())


def test_crossed_legs_alone_are_caught():
    seen = walker()
    painted = seen.copy()
    painted[2] = swapped(seen, ("hip", "knee", "ankle"))[2]
    report = checks["compare"](seen, painted)
    assert report["swapped_frames"] == {"arms": [], "legs": [2], "feet": []}


def test_head_that_looks_aside_is_caught():
    seen, painted = walker(), walker()
    assert checks["compare"](seen, painted)["head_turn"] == 0
    painted[:, HALPE.index("nose"), 0] += 0.04 * 400
    report = checks["compare"](seen, painted)
    assert report["head_turn"] == pytest.approx(0.04, abs=0.001)
    assert report["head_turn"] > checks["HEAD_TURN"]


def test_unsure_joints_do_not_count():
    seen, painted = walker(), walker() + np.array([90, 0, 0])
    painted[..., 2] = 0.1
    painted[0, :, 2] = 0.9
    assert checks["compare"](seen, painted)["joints"] == 16


def test_only_generated_pixels_may_change():
    render = np.zeros((20, 20, 3), np.uint8)
    painted = render.copy()
    painted[5:9, 5:9] = 90
    allowed = np.zeros((20, 20), bool)
    allowed[5:9, 5:9] = True
    assert checks["stray"](render, painted, allowed) == 0
    painted[0, 0, 1] = 1
    assert checks["stray"](render, painted, allowed) == 1


def test_flicker_ignores_walking_but_sees_brightness():
    points = walker(6)
    points[:, :, 0] += 5 * np.arange(6)[:, None]
    shirt = np.full((6, 500, 500, 3), 120, np.uint8)
    assert checks["flicker"](shirt, points) == 0
    shirt[::2] += 10
    assert checks["flicker"](shirt, points) == pytest.approx(10)


def test_near_arm_covers_the_far_one():
    names = {n for limb in repaint["LIMBS"] for n in limb[:2]}
    points = {n: (5.0, 5.0, 9.0) for n in names}
    points |= {"l_elbow": (50, 20, 2), "l_wrist": (50, 80, 2)}
    points |= {"r_elbow": (20, 50, 3), "r_wrist": (80, 50, 3)}
    image = repaint["stick_figure"](points, (100, 100))
    colour = {limb[:2]: limb[2] for limb in repaint["LIMBS"]}["l_elbow", "l_wrist"]
    assert np.allclose(image[50, 50], np.array(colour) * 0.6, atol=1)


@pytest.mark.parametrize("control", ["mask", "depth", "pose"])
def test_control_leaves_the_render_around_the_passenger(control):
    video = np.random.default_rng(0).integers(0, 255, (2, 16, 12, 3), np.uint8)
    mask = np.zeros((2, 16, 12), bool)
    mask[:, 4:12, 3:9] = True
    data = {
        "video": video,
        "mask": mask,
        "depth": np.full((2, 16, 12), 200, np.uint8),
        "pose": np.zeros_like(video),
    }
    data["pose"][:, 6, 5] = (255, 0, 0)
    seen, _ = repaint["control_image"](data, control, 2)
    assert (seen[~mask] == video[~mask]).all()
    assert (seen[0, 6, 5].tolist() == [255, 0, 0]) == (control == "pose")
    assert (seen[0, 8, 5].tolist() == [200] * 3) == (control == "depth")


def test_photo_and_video_describe_the_same_clothes():
    for who, look in people["TRAVELLERS"].items():
        assert look in people["photo_prompt"](who)
        assert look[1:] in repaint["PROMPT"].format(look=look[0].upper() + look[1:])


def standing_board():
    """A striped board 4 m ahead of a low camera, on a floor at z = 0."""
    camera = mirrors["Camera"]((0, 0, 0.66), (0, 4, 0.66), 60, (160, 240))
    rays = camera.rays()
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(rays[..., 2] < 0, -0.66 / rays[..., 2], 1e6)
    board = camera.eye + 4 * rays
    solid = (np.abs(board[..., 0]) < 0.4) & (board[..., 2] > 0) & (board[..., 2] < 1.5)
    depth = np.where(solid, 4.0, depth)
    height = np.where(solid, board[..., 2], 0)
    return camera, depth, solid, height


def test_reflection_lands_as_far_below_the_floor_as_the_body_is_above():
    camera, depth, solid, height = standing_board()
    image, hit = mirrors["mirror"](height[..., None], solid, depth, camera)
    rows = np.nonzero(hit[:, 80])[0]
    below = -(camera.eye + 4 * camera.rays())[rows, 80, 2]
    inner = (below > 0.1) & (below < 1.2)
    assert inner.sum() > 20
    assert image[rows, 80, 0][inner] == pytest.approx(below[inner], abs=0.03)


def test_floor_mask_excludes_the_body():
    camera, depth, solid, _ = standing_board()
    floor = mirrors["floor_mask"](solid.astype(int), depth, camera)
    assert floor[230, 80] and not floor[solid].any() and not floor[:120].any()


def test_reflectance_is_measured_from_the_render():
    camera, depth, solid, height = standing_board()
    stripes = np.where(np.sin(40 * height) > 0, 0.8, 0.1)[..., None] * np.ones(3)
    image, hit = mirrors["mirror"](stripes, solid, depth, camera)
    floor = mirrors["floor_mask"](solid.astype(int), depth, camera)
    seen = 0.4 + 0.25 * mirrors["blur"](image, 1.2) * hit[..., None]
    match, strength, sigma = mirrors["reflectance"]([(seen, image, hit, floor)])
    assert match > 0.95 and sigma == 1.2
    assert strength == pytest.approx(0.25, abs=0.02)


def test_crop_follows_a_passenger_who_starts_turns_and_stops():
    """One curve for the whole clip left her out of the first frames."""
    t = np.arange(145)
    x = 285 + 7.5 * np.clip(t - 60, 0, 60)
    y = 430 + 0.5 * np.clip(t - 10, 0, 80)
    tall = 250 + 3 * np.clip(t - 10, 0, 80)
    boxes = np.stack([x - tall / 5, y - tall / 2, x + tall / 5, y + tall / 2], axis=1)
    windows = repaint["follow_windows"](boxes, (1440, 816))
    assert np.all(windows[:, :2] <= boxes[:, :2] + 1)
    assert np.all(windows[:, 2:] >= boxes[:, 2:] - 1)
    assert ((boxes - windows)[:, 3] > -0.25 * tall).all()
    boxes[70, 0] = 0
    with pytest.raises(ValueError, match="Frame 70"):
        repaint["follow_windows"](boxes, (1440, 816))


def test_case_in_front_of_the_body_stays_rendered(tmp_path, monkeypatch):
    """The generated band around the body used to cover the handle and the shell."""
    index = np.zeros((64, 64), int)
    index[10:54, 20:40] = repaint["PERSON"]
    index[30:54, 34:46] = repaint["CASE"]
    colour = np.full((64, 64, 3), 100.0)
    saved = []
    inside = repaint["restore"].__globals__
    monkeypatch.setitem(inside, "layers", lambda *_: (colour, index, None))
    monkeypatch.setitem(inside, "save_png", lambda _, image: saved.append(image))
    mask = np.zeros((1, 64, 64), bool)
    mask[0, 4:60, 12:48] = True
    np.savez(tmp_path / "control.npz", mask=mask, windows=[[0, 0, 64, 64]])
    np.savez(tmp_path / "painted.npz", frames=np.full((1, 64, 64, 3), 200, "u1"))
    repaint["restore"](Path("frames"), tmp_path, tmp_path, feather=26)
    assert np.all(saved[0][index == repaint["CASE"]] == 100)
    assert np.all(saved[0][12:28, 22:32] == 200)


def test_long_clip_is_painted_as_a_relay():
    assert repaint["relay"](65, 65) == [(0, 65)]
    assert repaint["relay"](129, 65) == [(0, 65), (64, 129)]
    parts = repaint["relay"](101, 65)
    assert parts == [(0, 65), (64, 101)]
    assert all((last - first) % 4 == 1 for first, last in parts)
    with pytest.raises(ValueError, match="4n"):
        repaint["relay"](64, 65)
