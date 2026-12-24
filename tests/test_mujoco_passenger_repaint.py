import importlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools" / "mujoco" / "airport_mvp"
sys.path.insert(0, str(SOURCE))
repaint = runpy.run_path(str(SOURCE / "passenger_repaint.py"))
checks = runpy.run_path(str(SOURCE / "passenger_repaint_check.py"))
people = runpy.run_path(str(SOURCE / "passenger_people.py"))
mirrors = runpy.run_path(str(SOURCE / "passenger_reflection.py"))
clip_camera = importlib.import_module("clip_camera")
tones = runpy.run_path(str(SOURCE / "passenger_tone.py"))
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


def body_behind_a_post():
    """A body 5 m away on a floor, with a post 3 m away across its middle."""
    index = np.zeros((60, 60))
    depth = np.tile(np.linspace(60, 4, 60)[:, None], (1, 60))
    index[5:50, 20:40], depth[5:50, 20:40] = repaint["PERSON"], 5.0
    # Floor in front of the shoes, a little nearer than them.
    depth[50:] = np.linspace(4.99, 4.8, 10)[:, None]
    post = np.zeros((60, 60), bool)
    post[:, 28:32] = True
    index[post], depth[post] = 0, 3.0
    return index, depth, post


def test_paint_over_a_post_in_front_is_stray():
    index, depth, post = body_behind_a_post()
    window = (0, 0, 60 * repaint["ASPECT"], 60)
    kept = repaint["kept"](index, depth, window)
    assert kept[5:50][post[5:50]].all()
    assert not kept[~post].any()
    render = np.zeros((60, 60, 3), np.uint8)
    painted = render.copy()
    painted[index == repaint["PERSON"]] = 90
    assert checks["stray"](render, painted, ~kept) == 0
    painted[20, 29] = 90
    assert checks["stray"](render, painted, ~kept) == 1


def test_old_shirt_leaves_the_antialiased_rim_of_a_post():
    """White shirt, black post, and pixels between them that hold some of both."""
    index, depth, _ = body_behind_a_post()
    body = index == repaint["PERSON"]
    white, black, navy = 200.0, 20.0, 60.0
    share = body.astype(float)
    share[5:50, 27], share[5:50, 28] = 0.8, 0.3
    colour = np.repeat((share * white + (1 - share) * black)[..., None], 3, axis=2)
    still = repaint["kept"](index, depth, (0, 0, 60 * repaint["ASPECT"], 60))
    painted = np.where(body[..., None], navy, colour)
    out = repaint["unmix"](colour, painted, index, still)
    row = out[25, 24:32, 0]
    mixed = [0.8 * navy + 0.2 * black, 0.3 * navy + 0.7 * black]
    np.testing.assert_allclose(row, [navy] * 3 + mixed + [black] * 3, atol=2)
    assert painted[25, 28, 0] == pytest.approx(0.3 * white + 0.7 * black)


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


def test_band_around_the_body_shows_the_hall_without_her_old_edge():
    hall, old = 90, 250
    body = np.zeros((1, 48, 32), bool)
    body[:, 14:34, 10:22] = True
    video = np.full((1, 48, 32, 3), hall, "u1")
    video[repaint["grow"](body[0], 1)[None]] = old  # Antialiased edge of the render.
    mask = repaint["grow"](body[0], 8)[None]
    data = {"video": video, "mask": mask, "depth": (body * 180).astype("u1")}
    seen, _ = repaint["control_image"](data, "depth")
    assert (seen[body] == 180).all()
    assert (seen[~body] == hall).all()


def test_photo_and_video_describe_the_same_clothes():
    for who, look in people["TRAVELLERS"].items():
        assert look in people["photo_prompt"](who)
        for action, words in people["ACTIONS"].items():
            said = repaint["prompt"](f"{who}:{action}")
            assert look[1:] in said
            assert words in said
    assert "suitcase" in repaint["prompt"]("mei")
    assert "suitcase" not in repaint["prompt"]("mei:away")


def standing_board():
    """A striped board 4 m ahead of a low camera, on a floor at z = 0."""
    camera = clip_camera.look_at((0, 0, 0.66), (0, 4, 0.66), 60, (160, 240))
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


def test_old_clothes_leave_the_floor():
    """A red shirt over blue jeans turns navy. The floor has to follow."""
    camera, depth, solid, height = standing_board()
    index = solid.astype(int)
    where = mirrors["floor_mask"](index, depth, camera)
    jeans = np.where((height > 0.8)[..., None], 0, (0.05, 0.1, 0.3))
    old = jeans + (height > 0.8)[..., None] * (0.6, 0.1, 0.15)
    new = jeans + (height > 0.8)[..., None] * (0.02, 0.03, 0.12)
    stone = np.array((0.12, 0.1, 0.08))

    def hall(clothes, share=1.0):
        image, _ = mirrors["mirror"](clothes, solid, depth, camera)
        was, _ = mirrors["mirror"](old, solid, depth, camera)
        soft = mirrors["blur"](share * image + (1 - share) * was, 1.2)
        return np.where(solid[..., None], clothes, stone + 0.3 * soft)

    light, truth = hall(old), hall(new)
    painted = np.where(solid[..., None], new, light)
    floor = mirrors["Floor"]()
    image, hit = mirrors["mirror"](light, solid, depth, camera)
    floor.fit([(light, image, hit, where, camera)])
    assert floor.match > 0.95
    done = mirrors["exchange"](floor, light, painted, index, depth, where, camera)
    inside = where & (mirrors["blur"](hit.astype(float), 6) > 0.98)
    assert np.abs(done - truth)[inside].mean() < 0.01

    def left(result):
        shot = (light, painted, result, index, depth, where, camera)
        return mirrors["leftover"]([shot])

    assert left(done) < mirrors["LEFTOVER"] / 2
    assert left(painted) == pytest.approx(1, abs=0.01)
    assert left(hall(new, share=0.5)) > mirrors["LEFTOVER"]
    # Someone else walks in front and hides the whole person for a frame.
    seen = (light, painted, done, index, depth, where, camera)
    hidden = (light, painted, done, np.where(index == 1, 0, index), *seen[4:])
    assert mirrors["leftover"]([hidden, seen]) == left(done)
    assert mirrors["leftover"]([hidden]) is None


def test_drifting_shirt_follows_the_render_and_skin_stays(tmp_path):
    """The shirt fades to half its light over the clip, and the arm does not."""
    points = {
        "nose": (60, 20),
        "neck": (60, 40),
        "l_shoulder": (80, 45),
        "r_shoulder": (40, 45),
        "l_hip": (72, 100),
        "r_hip": (48, 100),
        "l_knee": (72, 150),
        "r_knee": (48, 150),
        "r_heel": (48, 195),
    }
    count, body = 17, np.zeros((200, 120), bool)
    body[45:100, 30:90] = True
    fade = np.linspace(1, 0.5, count)[:, None, None, None]
    grey = mirrors["display"](0.45 * fade * np.ones((200, 120, 3)))
    grey[:, :, 80:] = (200, 140, 110)
    video = np.full((count, 200, 120, 3), mirrors["display"](0.5), "f4")
    frames = tmp_path / "frames"
    frames.mkdir()
    at = {f"{i:04d}": [(*p, 1) for p in points.values()] for i in range(count)}
    text = json.dumps({"names": list(points), "frames": at})
    (frames / "joints.json").write_text(text, encoding="utf-8")
    windows = [[0, 0, 120, 200]] * count
    depth = np.repeat(body[None], count, axis=0)
    np.savez(tmp_path / "control.npz", video=video, depth=depth, windows=windows)
    np.savez(tmp_path / "painted.npz", frames=grey.round().astype("u1"))
    (tmp_path / "run.json").write_text("{}", encoding="utf-8")
    tones["even"](frames, tmp_path, tmp_path, tmp_path / "even", 0.8)
    fresh = np.load(tmp_path / "even" / "painted.npz")["frames"]
    shirt = mirrors["linear"](fresh[:, 60:90, 50:70]).mean(axis=(1, 2, 3))
    np.testing.assert_allclose(shirt, 0.4, atol=0.03)
    np.testing.assert_array_equal(fresh[:, 60:90, 84:], grey[:, 60:90, 84:].round())


def test_crop_follows_a_passenger_who_starts_turns_and_stops():
    """One curve for the whole clip left her out of the first frames."""
    t = np.arange(145)
    x = 285 + 7.5 * np.clip(t - 60, 0, 60)
    y = 430 + 0.5 * np.clip(t - 10, 0, 80)
    tall = 250 + 3 * np.clip(t - 10, 0, 80)
    boxes = np.stack([x - tall / 5, y - tall / 2, x + tall / 5, y + tall / 2], axis=1)
    heads = np.stack([x, boxes[:, 1] + tall / 16], axis=1)
    windows = repaint["follow_windows"](boxes, heads)
    assert np.all(windows[:, :2] <= boxes[:, :2] + 1)
    assert np.all(windows[:, 2:] >= boxes[:, 2:] - 1)
    assert ((boxes - windows)[:, 3] > -0.25 * tall).all()
    boxes[70, 0] = 0
    with pytest.raises(ValueError, match="Frame 70"):
        repaint["follow_windows"](boxes, heads)


def test_head_stays_calm_in_the_crop():
    """The VAE lost the eyes where the bobbing head changed direction."""
    t = np.arange(65)
    bob = 20 * np.abs(np.sin(np.pi * t / 8))
    tall = 500 + 14 * t
    # The feet stay on the floor and the head rises out of the frame at the end.
    boxes = np.stack(
        [300 - tall / 5, 700 - tall / 2 - bob, 300 + tall / 5, 700 + tall / 2], 1
    )
    heads = np.stack([np.full(65, 300.0), boxes[:, 1] + tall / 16], axis=1)
    windows = repaint["follow_windows"](boxes, heads)
    assert windows[-1, 1] < 0
    span = (windows[:, 3] - windows[:, 1])[:, None]
    calm = np.abs(np.diff((heads - windows[:, :2]) / span, 2, axis=0)).max()
    still = np.abs(np.diff(heads / span, 2, axis=0)).max()
    # In crop heights. Faces blurred from 0.013 on.
    assert calm < 0.006
    assert still > 0.013


def test_the_crop_holds_someone_who_brushes_past_the_camera():
    """Their distance falls to a fifth of a metre while they leave the picture."""
    away = np.maximum(12 - 0.075 * np.arange(157), 0.2)
    tall, x = 650 / away, 640 - 330 / away
    boxes = np.stack([x - tall / 5, 360 - tall / 2, x + tall / 5, 360 + tall / 2], 1)
    heads = np.stack([x, 360 - tall * 0.45], axis=1)
    windows = repaint["follow_windows"](boxes, heads)
    assert np.all(windows[:, :2] <= boxes[:, :2])
    assert np.all(windows[:, 2:] >= boxes[:, 2:])
    # Far away the crop stays as close as in any other clip.
    size = windows[:, 3] - windows[:, 1]
    assert np.all(size[:100] < 1.35 * tall[:100])
    assert size[-1] < 1.6 * tall[-1]


def test_someone_who_has_left_the_picture_has_no_extent():
    index = np.zeros((720, 1280), int)
    behind = np.tile([-21000.0, 900.0, 0.02], (13, 1))
    assert repaint["extent"](index, behind) is None
    hidden = np.tile([600.0, 300.0, 9.0], (13, 1)) + np.arange(13)[:, None]
    assert repaint["extent"](index, hidden) == (600, 300, 612, 312)


def test_case_in_front_of_the_body_stays_rendered(tmp_path, monkeypatch):
    """The generated band around the body used to cover the handle and the shell."""
    index = np.zeros((64, 64), int)
    index[10:54, 20:40] = repaint["PERSON"]
    index[30:54, 34:46] = repaint["CASE"]
    colour = np.full((64, 64, 3), 100.0)
    saved = []
    inside = repaint["restore"].__globals__
    monkeypatch.setitem(inside, "layers", lambda *_: (colour, index, index * 0 + 5.0))
    monkeypatch.setitem(inside, "save_png", lambda _, image: saved.append(image))
    mask = np.zeros((1, 64, 64), bool)
    mask[0, 4:60, 12:48] = True
    np.savez(tmp_path / "control.npz", mask=mask, windows=[[0, 0, 64, 64]])
    np.savez(tmp_path / "painted.npz", frames=np.full((1, 64, 64, 3), 200, "u1"))
    repaint["restore"](Path("frames"), tmp_path, tmp_path, feather=26)
    assert np.all(saved[0][index == repaint["CASE"]] == 100)
    assert np.all(saved[0][12:28, 22:32] == 200)


def test_a_frame_with_the_passenger_hidden_stays_rendered(tmp_path, monkeypatch):
    colour = np.random.default_rng(0).integers(0, 255, (64, 64, 3)).astype(float)
    index, saved = np.zeros((64, 64), int), []
    inside = repaint["restore"].__globals__
    monkeypatch.setitem(inside, "layers", lambda *_: (colour, index, index + 5.0))
    monkeypatch.setitem(inside, "save_png", lambda _, image: saved.append(image))
    mask = np.zeros((1, 64, 64), bool)
    np.savez(tmp_path / "control.npz", mask=mask, windows=[[0, 0, 64, 64]])
    np.savez(tmp_path / "painted.npz", frames=np.full((1, 64, 64, 3), 200, "u1"))
    repaint["restore"](Path("frames"), tmp_path, tmp_path)
    assert np.array_equal(saved[0], colour)


def test_long_clip_is_painted_as_a_relay():
    assert repaint["relay"](65, 65) == [(0, 65)]
    assert repaint["relay"](129, 65) == [(0, 65), (64, 129)]
    parts = repaint["relay"](101, 65)
    assert parts == [(0, 65), (64, 101)]
    assert all((last - first) % 4 == 1 for first, last in parts)
    with pytest.raises(ValueError, match="4n"):
        repaint["relay"](64, 65)


def test_words_encoded_before_a_change_of_clothes_are_refused(tmp_path):
    encoded = tmp_path / "prompt.safetensors"

    def write(said):
        header = json.dumps({"__metadata__": said}).encode()
        encoded.write_bytes(len(header).to_bytes(8, "little") + header)

    write({"wen:cross": repaint["prompt"]("wen:cross")})
    repaint["same_words"](encoded, "wen:cross")
    write({"wen:cross": repaint["prompt"]("wen:cross").replace("grey", "yellow")})
    with pytest.raises(SystemExit, match="describe again"):
        repaint["same_words"](encoded, "wen:cross")
    write({})
    with pytest.raises(SystemExit, match="describe again"):
        repaint["same_words"](encoded, "wen:cross")


def test_softening_takes_fine_contrast_and_leaves_the_rest():
    stripes = np.zeros((20, 20, 3), np.float32)
    stripes[:, ::2] = 200
    out = repaint["soften"](stripes)
    assert np.ptp(out[5:-5, 5:-5]) == pytest.approx(200 * (1 - 4 * 0.08), abs=0.5)
    ramp = np.linspace(0, 200, 20, dtype=np.float32)[:, None, None] * np.ones(
        (1, 20, 3)
    )
    assert np.allclose(repaint["soften"](ramp)[1:-1], ramp[1:-1], atol=0.01)
    assert np.allclose(repaint["soften"](np.full((9, 9), 70.0)), 70)


def test_peak_memory_is_in_bytes_on_every_system():
    held = np.ones(200_000_000, np.uint8)
    assert held.nbytes < repaint["peak_memory"]() < 64e9


def test_a_sleeve_at_the_pictures_edge_is_not_drawn_out_into_a_wall():
    """The last pixels of the picture were repeated beyond it, body and all."""
    frame, sleeve = np.full((40, 60, 3), 90.0), np.zeros((40, 60), np.float32)
    frame[10:20, :12], sleeve[10:20, :12] = (200, 0, 0), 1
    window, size = np.array([-30.0, 0.0, 30.0, 40.0]), (60, 40)
    outside = repaint["beyond"](window, (60, 40), size)
    assert outside[:, :30].all() and not outside[:, 30:].any()
    video = repaint["resample"](frame, window, size)
    body = repaint["resample"](sleeve, window, size) > 0.5
    assert video[15, 5, 0] == 200
    out = repaint["hall_only"](video, body, outside)
    assert np.allclose(out[:, :30], 90)
    assert np.array_equal(out[:, 30:], video[:, 30:])
