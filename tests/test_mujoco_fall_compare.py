import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools/mujoco/airport_mvp"))
import fall_compare


@pytest.mark.parametrize("seconds", [0.5, 1.0])
@pytest.mark.parametrize("fps", [15, 60])
def test_descent_times_a_steady_drop(seconds, fps):
    t = np.arange(0, 6, 1 / fps)
    start, end = fall_compare.descent(t, ((t - 2) / seconds).clip(0, 1))
    assert end - start == pytest.approx(0.8 * seconds, abs=2.1 / fps)
    assert 2 <= start < end <= 2 + seconds + 1 / fps


LIMBS = ("shin_l", "shin_r", "wrist_l", "wrist_r")


def test_tiptoe_keeps_the_shoe_on_the_floor():
    rig = (
        ("root", (0.0, 0.0, 0.0)),
        ("root/pelvis", (0.0, 0.0, 0.9)),
        ("root/pelvis/ankle_l", (0.0, 0.1, -0.81)),
        ("root/pelvis/ankle_r", (0.0, -0.1, -0.81)),
        *((f"root/pelvis/{n}", (0.0, 0.0, 0.0)) for n in LIMBS),
    )
    flat = np.array([1.0, 0, 0, 0])
    pitch = np.radians(30)
    tiptoe = np.array([np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
    _, sole, *_ = fall_compare.heights(
        rig, np.r_[0, 0, 0, flat, flat, flat, np.tile(flat, 4)]
    )
    assert sole == pytest.approx(0)
    lift = 0.16 * np.sin(pitch) - 0.09 * (1 - np.cos(pitch))
    _, sole, *_ = fall_compare.heights(
        rig, np.r_[0, 0, lift, flat, tiptoe, tiptoe, np.tile(flat, 4)]
    )
    assert lift > 0.06
    assert sole == pytest.approx(0)
