import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from test_mujoco_passenger_tow import stick_figure

sys.path.insert(0, str(Path(__file__).parents[1] / "tools/mujoco/airport_mvp"))
gait = importlib.import_module("passenger_gait")
tow = importlib.import_module("tow_motion")


@pytest.fixture(scope="module")
def body():
    return stick_figure()


def march(body, frames, speed):
    """A cycle at exactly `speed`: feet stay level, each is down 60 % of the time."""
    turn = np.tile(np.eye(3), (frames + 1, len(body.names), 1, 1))
    phase = np.arange(frames + 1) / frames
    reach = speed * frames / tow.CLIP_FPS * 0.6
    for side, shift in (("L", 0), ("R", 0.5)):
        hip, knee, foot = (body.names.index(f"{side} {n}") for n in tow.LEG[:3])
        sizes = [
            np.linalg.norm(body.head[b] - body.head[a])
            for a, b in ((hip, knee), (knee, foot))
        ]
        for i, p in enumerate((phase + shift) % 1):
            air = max(0, (p - 0.6) / 0.4)
            back = p / 0.6 - 0.5 if p < 0.6 else 0.5 - tow.ease(air)
            goal = body.head[foot] + (
                0,
                reach * back,
                0.09 + 0.06 * np.sin(np.pi * air),
            )
            bent = tow.limb(body.head[hip], sizes, goal, body.head[knee] - (0, 0.3, 0))
            for bone, child, way in (
                (hip, knee, bent - body.head[hip]),
                (knee, foot, goal - bent),
            ):
                turn[i, bone] = tow.between(body.head[child] - body.head[bone], way)
    return turn


@pytest.fixture(scope="module")
def gaits(body):
    walks = march(body, 42, 0.6), march(body, 32, 1.0)
    return [gait.gait(body, walk) for walk in walks]


def test_a_gait_knows_its_speed(gaits):
    assert [g.speed for g in gaits] == pytest.approx([0.6, 1.0], abs=0.02)


@pytest.fixture(scope="module")
def idle(body):
    clip = np.tile(np.eye(3), (60, len(body.names), 1, 1))
    clip[:, body.names.index("Head")] = tow.about("z", np.linspace(0, 0.3, 60))
    return clip


def walked(body, gaits, idle, speed, **how):
    take = gait.stroll(gaits, idle, speed, **how)
    return tow.solve(body, take, np.zeros(len(take)), None)


def lands(out):
    """How often a foot comes down."""
    return sum(len(tow.runs(f["down"])) for f in out["feet"].values())


def test_slower_people_take_shorter_steps_not_only_slower_ones(body, gaits, idle):
    count, seen = 8 * tow.RATE, []
    for wanted in (gaits[1].speed, gaits[0].speed, gaits[0].speed * 0.6):
        out = walked(body, gaits, idle, np.full(count, wanted))
        gone = np.linalg.norm(out["path"][-1] - out["path"][0])
        assert gone / 8 == pytest.approx(wanted, rel=0.15)
        seen.append((lands(out), gone / lands(out)))
    steps, lengths = zip(*seen, strict=True)
    assert steps[0] > steps[1] > steps[2]
    assert lengths[0] > lengths[1] > lengths[2]


def test_brisk_people_cover_the_same_ground_in_more_steps(body, gaits, idle):
    speed = np.full(8 * tow.RATE, gaits[0].speed)
    plain, brisk = (
        walked(body, gaits, idle, speed, brisk=b)["path"][-1] for b in (1.0, 1.2)
    )
    assert np.linalg.norm(brisk) == pytest.approx(np.linalg.norm(plain), rel=0.1)


def test_someone_can_stand_then_walk_then_stand(body, gaits, idle):
    fast = gaits[1].speed
    marks = ((0, 0), (1.5, 0), (3, fast), (4, fast), (5.5, 0))
    speed = gait.ramp(8 * tow.RATE, marks)
    out = walked(body, gaits, idle, speed)
    assert out["speed"][: tow.RATE].max() < 0.02
    assert out["speed"][-tow.RATE :].max() < 0.02
    assert np.linalg.norm(out["path"][-1]) > 1.8 * fast
    # Still breathing while the feet rest.
    head = out["turn"][-tow.RATE :, body.names.index("Head")]
    assert np.ptp(head, axis=0).max() > 0.05


def test_nobody_is_hurried_beyond_the_recorded_walks(gaits, idle):
    with pytest.raises(ValueError, match=r"No recorded walk is as fast as 3\.00"):
        gait.stroll(gaits, idle, np.full(10, 3.0))


def test_a_phone_takes_the_arms_and_leaves_the_legs(body, gaits, idle):
    take = gait.stroll(gaits, idle, np.full(96, gaits[0].speed))
    clip, arm = idle.copy(), body.names.index("R Forearm")
    clip[:, arm] = tow.about("x", -1.2)
    held = gait.overlay(body, take, clip, gait.ramp(96, ((0, 1), (1, 1), (1.5, 0))))
    legs = [i for i, n in enumerate(body.names) if "Thigh" in n or "Foot" in n]
    assert np.allclose(held[:, legs], take[:, legs])
    assert np.allclose(held[0, arm], tow.about("x", -1.2))
    assert np.allclose(held[-1], take[-1])


def test_a_hand_reaches_the_spot_and_comes_back(body, gaits, idle):
    out = walked(body, gaits, idle, np.zeros(97))
    hand = body.names.index("R Hand")
    rest = out["head"][-1, hand]
    spot = out["head"][-1, body.names.index("R UpperArm")] + (0, -0.35, -0.1)
    marks = ((0, 0), (0.5, 1), (1, 1), (1.5, 0))
    done = gait.reach(body, out, spot, gait.ramp(97, marks))
    assert np.allclose(done["head"][36, hand], spot, atol=1e-6)
    assert np.allclose(done["head"][-1, hand], rest)
    lengths = np.linalg.norm(
        done["head"][:, hand] - done["head"][:, body.names.index("R Forearm")], axis=1
    )
    assert np.ptp(lengths) < 1e-9


def test_one_steady_pace_has_no_variety():
    count = 10 * tow.RATE
    assert gait.variety(np.full(count, 1.2)) == pytest.approx(0)
    marks = ((0, 1.4), (4, 0.7), (8, 1.3))
    assert gait.variety(gait.ramp(count, marks)) > 0.33
    # Standing does not count as walking slowly.
    assert gait.variety(gait.ramp(count, ((4, 0), (4.1, 1.2)))) < 0.33
