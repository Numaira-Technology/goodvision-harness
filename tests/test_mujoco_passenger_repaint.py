import runpy
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools" / "mujoco" / "airport_mvp"
repaint = runpy.run_path(str(SOURCE / "passenger_repaint.py"))
checks = runpy.run_path(str(SOURCE / "passenger_repaint_check.py"))
people = runpy.run_path(str(SOURCE / "passenger_people.py"))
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


@pytest.mark.parametrize("control", ["mask", "depth", "pose", "both"])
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
    assert (seen[0, 6, 5].tolist() == [255, 0, 0]) == (control in ("pose", "both"))
    assert (seen[0, 8, 5].tolist() == [200] * 3) == (control in ("depth", "both"))


def test_photo_and_video_describe_the_same_clothes():
    for who, look in people["TRAVELLERS"].items():
        assert look in people["photo_prompt"](who)
        assert look[1:] in repaint["PROMPT"].format(look=look[0].upper() + look[1:])
