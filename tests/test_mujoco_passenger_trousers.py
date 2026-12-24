import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_trousers as trousers  # noqa: E402


def standing(width, gap=80, sure=0.9):
    """Two upright legs `width` pixels wide with shins of 100 pixels."""
    matte, points = np.zeros((420, 200)), np.zeros((26, 3))
    for side, x in (("l", 100 + gap / 2), ("r", 100 - gap / 2)):
        points[trousers.HALPE.index(f"{side}_knee")] = (x, 280, sure)
        points[trousers.HALPE.index(f"{side}_ankle")] = (x, 380, sure)
        matte[200:390, round(x - width / 2) : round(x + width / 2)] = 1
    return matte, points


@pytest.mark.parametrize("width", [16, 30, 50])
def test_the_width_is_a_share_of_the_shin(width):
    assert trousers.leg_width(*standing(width)) == pytest.approx(width / 100, abs=0.02)


def test_the_size_of_the_picture_does_not_matter():
    matte, points = standing(30)
    big = points * (2, 2, 1)
    assert trousers.leg_width(matte.repeat(2, 0).repeat(2, 1), big) == pytest.approx(
        trousers.leg_width(matte, points), abs=0.02
    )


@pytest.mark.parametrize(
    "legs", [{"width": 20, "gap": 24}, {"width": 90}, {"width": 20, "sure": 0.2}]
)
def test_legs_that_touch_or_hide_are_not_measured(legs):
    assert trousers.leg_width(*standing(**legs)) is None


def test_a_strip_falls_apart_at_its_white_bars():
    views = [np.full((420, w, 3), 90, np.uint8) for w in (150, 170, 160)]
    bar = np.full((420, 6, 3), 255, np.uint8)
    strip = np.concatenate([views[0], bar, views[1], bar, views[2]], axis=1)
    assert [v.shape[1] for v in trousers.panels(strip)] == [150, 170, 160]
