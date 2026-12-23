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

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(SOURCE))
passenger_tow = importlib.import_module("passenger_tow")
passenger_clip = importlib.import_module("passenger_clip")
passenger_index = importlib.import_module("passenger_index")
passenger_walk = importlib.import_module("passenger_walk")
tow = importlib.import_module("tow_motion")

CASE = tow.Case(ahead=0.03, along=0.97)


def stick_figure():
    """The bones `solve` needs, in a rest pose with the arms hanging."""
    rows = [("Pelvis", None, (0, 0, 0.92))]
    rows += [
        ("Spine", "Pelvis", (0, 0, 1.04)),
        ("Spine1", "Spine", (0, 0, 1.17)),
        ("Neck", "Spine1", (0, 0.02, 1.45)),
        ("Head", "Neck", (0, 0.02, 1.52)),
    ]
    for s, k in (("L", 1), ("R", -1)):
        rows += [
            (f"{s} Thigh", "Spine", (0.09 * k, 0, 0.92)),
            (f"{s} Calf", f"{s} Thigh", (0.09 * k, -0.01, 0.50)),
            (f"{s} Foot", f"{s} Calf", (0.09 * k, 0.02, 0.10)),
            (f"{s} Toe0", f"{s} Foot", (0.10 * k, -0.11, 0.01)),
            (f"{s} Clavicle", "Neck", (0.03 * k, 0.02, 1.42)),
            (f"{s} UpperArm", f"{s} Clavicle", (0.17 * k, 0.02, 1.40)),
            (f"{s} Forearm", f"{s} UpperArm", (0.19 * k, 0.02, 1.13)),
            (f"{s} Hand", f"{s} Forearm", (0.20 * k, 0, 0.88)),
        ]
        for finger in range(5):
            y = -0.03 + 0.015 * finger
            at = [f"{s} Finger{finger}{j}" for j in ("", "1", "2")]
            up = [f"{s} Hand", *at[:2]]
            rows += [
                (n, p, (0.20 * k, y, 0.79 - 0.03 * j))
                for j, (n, p) in enumerate(zip(at, up, strict=True))
            ]
    names = [r[0] for r in rows]
    marks = {
        s: {"heel": (0.09 * k, 0.08, 0), "tip": (0.10 * k, -0.18, 0)}
        for s, k in (("L", 1), ("R", -1))
    }
    return tow.Body(
        names,
        [names.index(r[1]) if r[1] else -1 for r in rows],
        np.tile(np.eye(3), (len(names), 1, 1)),
        np.array([r[2] for r in rows], float),
        marks,
    )


def stride(body, frames=36, swing=0.42):
    """A plain walk cycle with a closing last frame, 30 frames per second."""
    t = np.arange(frames + 1) / frames * math.tau
    turn = np.tile(np.eye(3), (len(t), len(body.names), 1, 1))
    for s, shift in (("L", 0), ("R", math.pi)):
        at = {n: body.names.index(f"{s} {n}") for n in tow.LEG}
        hip = swing * np.sin(t + shift)
        # The knee bends only while the leg swings forward.
        knee = 0.9 * np.maximum(0, np.cos(t + shift)) ** 2
        turn[:, at["Thigh"]] = tow.about("x", -hip)
        turn[:, at["Calf"]] = tow.about("x", knee - hip)
        level = np.maximum(0, knee - hip) * 0.4
        turn[:, at["Foot"]] = turn[:, at["Toe0"]] = tow.about("x", level)
    return turn


@pytest.fixture(scope="module")
def walked():
    body = stick_figure()
    walk = stride(body)
    # Standing still, then the first eighth of a stride, and the way back.
    start = tow.blend(np.repeat(walk[:1], 20, 0), walk[:20], np.linspace(0, 1, 20))
    take, _, _ = tow.join(start, walk, np.repeat(walk[:1], 20, 0), loops=3)
    heading = tow.headings(len(take), ((1.0, 3.0, 60),))
    return body, tow.solve(body, take, heading, CASE)


def test_quaternions_survive_every_kind_of_rotation():
    rng = np.random.default_rng(1)
    m = np.concatenate(
        [
            np.linalg.qr(rng.normal(size=(200, 3, 3)))[0],
            tow.about("x", np.array([math.pi, -math.pi / 2])),
            tow.about("z", np.array([math.pi, 0])),
        ]
    )
    m *= np.linalg.det(m)[:, None, None]
    np.testing.assert_allclose(tow.matrices(tow.quats(m)), m, atol=1e-9)


def test_foot_angles_round_trip():
    yaw, pitch, roll = 0.4, -0.7, 0.1
    turn = tow.foot_turn(np.array([yaw]), np.array([pitch]), np.array([roll]))
    got = [float(v[0]) for v in tow.foot_angles(turn)]
    np.testing.assert_allclose(got, (yaw, pitch, roll), atol=1e-9)
    # Positive pitch lifts the toe of a foot that points along -Y.
    assert (tow.foot_turn(0.0, 0.3, 0.0) @ (0, -1, 0))[2] > 0


def test_planted_feet_do_not_move_through_a_turn(walked):
    _, take = walked
    for foot in take["feet"].values():
        planted = passenger_tow.flat_steps(foot)
        assert planted.mean() > 0.3
        assert tow.drift(foot["toe"], planted) < 1e-6


def test_legs_reach_the_feet(walked):
    body, take = walked
    for s in "LR":
        ankle = take["head"][:, body.names.index(f"{s} Foot")]
        np.testing.assert_allclose(ankle, take["feet"][s]["ankle"], atol=2e-3)


def test_wrist_stays_a_fixed_distance_from_the_bar(walked):
    body, take = walked
    wrist = take["head"][:, body.names.index("R Hand")]
    np.testing.assert_allclose(wrist, take["wrist"], atol=1e-6)
    reach = np.linalg.norm(wrist - take["grip"], axis=1)
    assert np.ptp(reach) < 1e-6
    frame = tow.case_turn(take["case_yaw"], take["tilt"])
    bar = take["axle"] + np.einsum("tij,j->ti", frame, (CASE.ahead, 0, CASE.along))
    np.testing.assert_allclose(bar, take["grip"], atol=1e-6)


def test_wheels_roll_and_never_skid(walked):
    _, take = walked
    assert tow.skid(take["axle"], take["case_yaw"]) < 1e-6
    np.testing.assert_allclose(take["axle"][:, 2], tow.WHEEL_R)
    # The case cuts the corner, so it turns later than the person.
    middle = len(take["heading"]) // 2
    assert take["case_yaw"][middle] < take["heading"][middle]


def hurried_stop(body, walk):
    """A stop clip that arrives with longer, faster steps, as Rocketbox's male
    one does: a step with each foot, then feet together."""
    rush = stride(body, frames=24, swing=0.55)
    stand = np.broadcast_to(np.eye(3), walk[0].shape)
    rush = np.concatenate([rush[:-1], rush])
    still = np.repeat(stand[None], 12, 0)
    close = tow.blend(rush[21:33], still, tow.ease(np.arange(12) / 11))
    return np.concatenate([rush[:21], close, still])


def stopped(body, walk, stop):
    start = tow.blend(np.repeat(walk[:1], 20, 0), walk[:20], np.linspace(0, 1, 20))
    turn, walks, stops = tow.join(start, walk, stop, loops=4, hold_s=4)
    take = tow.solve(body, turn, np.zeros(len(turn)), CASE, stops=stops)
    falls = tow.footfalls(take["feet"])
    return take, tow.braking(take["path"], falls, walks, stops)


def test_a_hurried_stop_clip_is_caught_and_slowed():
    body = stick_figure()
    walk = stride(body)
    stop = hurried_stop(body, walk)
    slowed = tow.slow_down(body, walk, stop)
    limit = passenger_tow.STOP_LIMITS["stop_faster_pct"]
    assert stopped(body, walk, stop)[1]["stop_faster_pct"] > limit
    assert stopped(body, walk, slowed)[1]["stop_faster_pct"] < limit

    def spread(clip):
        points, _ = tow.soles(body, clip)
        return np.linalg.norm((points[:, 0] - points[:, 2])[:, :2], axis=1).max()

    assert spread(stop) > 1.1 * spread(walk)
    assert spread(slowed) < 1.05 * spread(walk)


@pytest.mark.parametrize(
    ("speeds", "strides", "failing"),
    [
        ((1.0, 0.6, 0.2), (0.6, 0.6, 0.4), None),
        # What the male take did: 1.07 m/s, then 1.39 m/s and longer steps.
        ((1.37, 0.8, 0.2), (0.6, 0.78, 0.4), "stop_faster_pct"),
        ((1.0, 0.6, 0.2), (0.6, 0.78, 0.4), "stop_stride_pct"),
        # Never too fast, but it surges again after slowing down.
        ((0.5, 0.95, 0.2), (0.6, 0.6, 0.4), "stop_regain_pct"),
    ],
    ids=["brakes", "speeds up", "lunges", "surges"],
)
def test_braking_names_what_is_wrong(speeds, strides, failing):
    walks, stops, step = 0, 4 * tow.RATE, round(0.6 * tow.RATE)
    speed = np.concatenate(
        [np.full(stops, 1.0), *[np.full(step, v) for v in speeds], np.zeros(48)]
    )
    path = np.column_stack([0 * speed, -np.cumsum(speed) / tow.RATE])
    steps = np.cumsum([0, *[0.6] * 6, *strides])
    falls = [(i * step + 1, (0, -d, 0)) for i, d in enumerate(steps)]
    figures = tow.braking(path, falls, walks, stops)
    good = dict.fromkeys(passenger_tow.LIMITS | passenger_tow.STOP_LIMITS, 0.0)
    bad = passenger_tow.verdict(good | figures, [], stops=True)
    if failing is None:
        assert bad == []
    else:
        assert any(failing in reason for reason in bad), (figures, bad)


def test_the_case_stands_up_beside_the_traveller():
    body = stick_figure()
    walk = stride(body)
    take, _ = stopped(body, walk, tow.slow_down(body, walk, hurried_stop(body, walk)))
    end = take["stood"]
    assert take["tilt"][0] > math.radians(15)
    np.testing.assert_allclose(take["tilt"][end:], 0, atol=1e-9)
    # Still rolling straight, and still in the hand, all the way up.
    assert tow.skid(take["axle"], take["case_yaw"]) < 1e-6
    frame = tow.case_turn(take["case_yaw"], take["tilt"])
    bar = take["axle"] + np.einsum("tij,j->ti", frame, (CASE.ahead, 0, CASE.along))
    np.testing.assert_allclose(bar, take["grip"], atol=1e-6)
    wrist = take["head"][:, body.names.index("R Hand")]
    np.testing.assert_allclose(wrist, take["wrist"], atol=1e-6)


def test_a_take_too_short_to_stand_the_case_up_is_rejected():
    body = stick_figure()
    walk = stride(body)
    turn = tow.looped(walk, 3)
    with pytest.raises(ValueError, match="before the case can stand"):
        tow.solve(body, turn, np.zeros(len(turn)), CASE, stops=48)


@pytest.mark.parametrize(
    ("spoil", "failing"),
    [
        (lambda t, w, a: (t, w, a), None),
        # Left leaning on two wheels, which is how the first version ended.
        (lambda t, w, a: (t + 0.5, w + np.array([0, 0.11]), a), "stand_tilt_deg"),
        (lambda t, w, a: (t, w + 0.01, a), "stand_wheel_gap"),
        (lambda t, w, a: (t, w - 0.01, a), "stand_wheel_gap"),
        (lambda t, w, a: (t, w, a + np.linspace(0, 0.05, 17)[:, None]), "stand_creep"),
    ],
    ids=["stands", "leans", "floats", "sinks", "rolls on"],
)
def test_standing_names_what_is_wrong(spoil, failing):
    figures = tow.standing(*spoil(np.zeros(17), np.zeros((17, 2)), np.zeros((17, 3))))
    good = dict.fromkeys(passenger_tow.LIMITS | passenger_tow.STOP_LIMITS, 0.0)
    bad = passenger_tow.verdict(good | figures, [], stops=True)
    assert [reason.split()[0] for reason in bad][:1] == ([failing] if failing else [])


def test_a_stop_cannot_skip_its_checks():
    contact = dict.fromkeys(passenger_tow.LIMITS, 0.0)
    with pytest.raises(KeyError):
        passenger_tow.verdict(contact, [], stops=True)


def test_a_dragged_case_is_reported_as_skidding():
    t = np.arange(0, 2, 1 / tow.RATE)
    axle = np.column_stack([0.5 * t, -t, 0 * t])
    assert tow.skid(axle, np.zeros(len(t))) == pytest.approx(0.5)


def test_a_bar_lifted_above_the_rails_is_rejected():
    grip = np.tile([0, 0, 1.2], (10, 1))
    with pytest.raises(ValueError, match="lifts the wheels"):
        tow.tow(grip, np.zeros(10), CASE)


def test_a_gliding_foot_is_reported():
    rng = np.random.default_rng(0)
    sole = np.column_stack([rng.uniform(-0.1, 0.1, (40, 2)), np.full(40, 0.001)])
    still = np.repeat(sole[None], 30, 0)
    assert passenger_tow.slide(still) == 0
    glide = still + np.linspace(0, 0.03, 30)[:, None, None] * (0, 1, 0)
    assert passenger_tow.slide(glide) == pytest.approx(0.03)
    # The same travel in the air is a normal step.
    lifted = glide + np.array([0, 0, 0.05])
    assert passenger_tow.slide(lifted) == 0


def test_verdict_names_each_failure():
    good = dict.fromkeys(passenger_tow.LIMITS, 0.0)
    assert passenger_tow.verdict(good, []) == []
    for key, limit in passenger_tow.LIMITS.items():
        assert key in passenger_tow.verdict(good | {key: limit + 0.1}, [])[0]
    assert "Rail" in passenger_tow.verdict(good, [(3, "Rail.003")])[0]


def test_bar_gap_knows_inside_from_outside():
    frame, axle = np.eye(3), np.zeros(3)
    middle = np.array([CASE.ahead, 0, CASE.along])
    points = middle + np.array([[0, 0, 0], [0, 0, 0.021], [0, 0.2, 0]])
    inside, above, beside = tow.bar_gap(points, frame, axle, CASE)
    assert inside < -0.01
    assert above > 0.01
    assert beside == pytest.approx(0.2 - 0.0815)


def test_seams_between_clips_do_not_jump():
    body = stick_figure()
    walk = stride(body)
    # Start and stop clips that meet the walk half a stride in, as Rocketbox's
    # male clips do, and that differ slightly at the seam.
    half = tow.about("x", 0.05) @ walk[18]
    take, _, _ = tow.join(np.repeat(half[None], 15, 0), walk, walk[18:30], loops=2)
    step = np.linalg.norm(np.diff(take, axis=0), axis=(2, 3)).max(1)
    usual = np.linalg.norm(np.diff(tow.looped(walk, 2), axis=0), axis=(2, 3)).max()
    assert step.max() < 1.5 * usual


def rendered_frame():
    """A person at x 40-60 with a case beside them, and joints down the body."""
    index = np.zeros((200, 120))
    index[20:180, 40:60] = passenger_clip.PERSON
    index[120:180, 70:100] = passenger_clip.CASE
    depth = np.where(index > 0, 5.0, 1e10)
    joints = [[50, y, 5.0] for y in np.linspace(25, 175, passenger_clip.BODY)]
    return index, depth, joints, (120, 200)


def test_a_sound_frame_has_no_faults():
    assert passenger_clip.faults(*rendered_frame()) == []


def test_joints_behind_a_post_are_no_fault_but_beside_the_body_are():
    index, depth, joints, size = rendered_frame()
    index[60:140, 30:68], depth[60:140, 30:68] = 0, 3.0
    assert passenger_clip.faults(index, depth, joints, size) == []
    depth[60:140, 30:68] = 9.0
    assert "joints" in passenger_clip.faults(index, depth, joints, size)[0]


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (lambda i, d, j, s: (i, d, [[119 - x, y, z] for x, y, z in j], s), "joints"),
        (lambda i, d, j, s: (np.where(i == 1, 0, i), d, j, s), "person covers 0"),
        (lambda i, d, j, s: (i, d * 100, j, s), "depth"),
        (lambda i, d, j, s: (i, d, j, (60, 100)), "EXR is"),
    ],
    ids=["mirrored joints", "no person", "wrong depth", "wrong size"],
)
def test_a_spoiled_frame_is_rejected(spoil, message):
    wrong = passenger_clip.faults(*spoil(*rendered_frame()))
    assert any(message in w for w in wrong), wrong


def test_a_case_may_hide_for_a_moment_but_not_be_missing():
    index, *_ = rendered_frame()
    without = np.where(index == passenger_clip.CASE, 0, index)
    assert passenger_clip.lost_case([index, index, without]) == []
    assert passenger_clip.lost_case([index, without, without])


def group_of_two():
    """The second passenger, 3 and 4, stands partly behind the first."""
    index, depth, _, _ = rendered_frame()
    other = np.zeros_like(index)
    other[30:170, 52:75], other[110:170, 95:115] = 3, 4
    return np.where(index > 0, index, other), np.where(index > 0, depth, 7.0)


def test_each_passenger_of_a_group_can_be_taken_alone():
    index, _ = group_of_two()
    first, second = (passenger_index.alone(index, n) for n in (1, 2))
    assert set(np.unique(first)) == set(np.unique(second)) == {0, 1, 2}
    assert ((first == 1) == (index == 1)).all()
    assert ((second == 1) == (index == 3)).all()
    assert ((second == 2) == (index == 4)).all()


def test_a_case_without_an_owner_is_rejected(tmp_path, monkeypatch):
    index, depth = group_of_two()
    layers = {"Object Index.X": index, "Depth.Z": depth}
    monkeypatch.setattr(passenger_clip, "layers", lambda _: layers)
    for kind in ("png", "exr"):
        (tmp_path / f"0000.{kind}").touch()
    joints = [[50, y, 5.0] for y in np.linspace(35, 165, passenger_clip.BODY)]
    beside = [[65, y, 7.0] for _, y, _ in joints]
    passenger_walk.save_joints(tmp_path, (120, 200), [{"0000": joints}])
    assert "index holds" in passenger_clip.check(tmp_path, 1)[0]
    both = [{"0000": joints}, {"0000": beside}]
    passenger_walk.save_joints(tmp_path, (120, 200), both)
    assert passenger_clip.check(tmp_path, 1) == []


def test_an_unfinished_clip_is_rejected(tmp_path):
    record = {"size": [120, 200], "frames": {"0000": []}}
    (tmp_path / "joints.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "0000.png").touch()
    wrong = passenger_clip.check(tmp_path, 2)
    assert len(wrong) == 3


BLENDER, KIT = os.environ.get("BLENDER"), os.environ.get("F_TOW")


@pytest.mark.skipif(
    not (BLENDER and KIT and os.environ.get("ROCKETBOX")),
    reason="Set BLENDER, F_TOW (tow-kit.blend, clips.npz) and ROCKETBOX",
)
@pytest.mark.parametrize("take", passenger_tow.TAKES)
@pytest.mark.parametrize("actor", passenger_tow.ACTORS)
def test_real_characters_pass_the_contact_check(actor, take):
    command = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"]
    command += ["--python", str(SOURCE / "passenger_tow.py")]
    done = subprocess.run(
        [*command, "--", "check", actor, take],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    figures = json.loads(re.search(r"^CHECK (.*)$", done.stdout, re.M)[1])
    assert done.returncode == 0, done.stdout[-600:]
    assert figures["foot_drift"] < 5
