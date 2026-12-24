import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_body  # noqa: E402
import passenger_gait  # noqa: E402
import passenger_rig as rig  # noqa: E402

ASSETS = Path(__file__).parents[3] / "outputs/mujoco/assets"
FILES = [ASSETS / "passenger-body" / f for f in ("shapes.npz", "rig.npz")]
FILES.append(ASSETS / "passenger-scene/clips.npz")
MAN, BOY = (0.56, 1.0, 0.4, -0.2, 0.7, 0.5), (0.6, 0.7, 0, 0, 0, 0)


def test_every_bone_hangs_from_an_earlier_one():
    for i, name in enumerate(rig.NAMES[1:], 1):
        assert rig.NAMES.index(rig.UP[name]) < i
    assert len(set(rig.MIXAMO.values())) == len(rig.NAMES) == 52


needs_assets = pytest.mark.skipif(
    not all(f.exists() for f in FILES), reason="needs the exported bodies and clips"
)


@pytest.fixture(scope="module")
def world():
    shapes, bones = passenger_body.Shapes(FILES[0]), rig.Rig(FILES[1])
    clips = np.load(FILES[2])

    def make(sex, years, x):
        points = shapes.mesh(sex, years, x)
        return points, bones.body(points, sex)

    return shapes, bones, clips, make


@needs_assets
def test_the_rest_pose_leaves_the_body_as_it_is(world):
    _, bones, _, make = world
    points, body = make("m", 42, MAN)
    still = rig.skin(body, points, bones.weights, body.turn, body.head[0])
    assert still == pytest.approx(points, abs=1e-5)


@needs_assets
def test_a_clip_brings_the_arms_down_and_keeps_the_limbs_as_long(world):
    shapes, bones, clips, make = world
    points, body = make("m", 42, MAN)
    pose = rig.clip(clips, "m_idle_neutral_01")[0]
    stands = rig.skin(body, points, bones.weights, pose, body.head[0])
    skin, before = stands[shapes.body], points[shapes.body]
    assert np.ptp(skin[:, 0]) < 0.75 * np.ptp(before[:, 0])
    assert np.ptp(skin[:, 2]) == pytest.approx(np.ptp(before[:, 2]), abs=0.04)


@needs_assets
def test_a_child_takes_the_same_steps_slower_over_the_ground(world):
    *_, clips, make = world
    walk = rig.clip(clips, "m_walk_neutral_01")
    man, boy = (
        passenger_gait.gait(make("m", years, x)[1], walk)
        for years, x in ((42, MAN), (7, BOY))
    )
    assert 0.9 < man.speed < 1.4
    assert boy.speed < 0.85 * man.speed
