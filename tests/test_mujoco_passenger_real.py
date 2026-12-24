import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "passenger_real", ROOT / "passenger_real.py"
)
real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(real)

AT = {
    "nose": (200, 60),
    "head": (200, 40),
    "shoulder": (30, 110),
    "elbow": (40, 160),
    "wrist": (42, 200),
    "hip": (18, 210),
    "knee": (18, 290),
    "ankle": (18, 370),
}


def standing(sure=0.9):
    points = np.zeros((26, 3))
    points[:, 2] = sure
    points[:, :2] = (200, 200)
    for i, name in enumerate(real.HALPE):
        side, _, joint = name.partition("_")
        if side in "lr" and joint in AT:
            dx, y = AT[joint]
            points[i, :2] = (200 + (dx if side == "l" else -dx), y)
        elif name in AT:
            points[i, :2] = AT[name]
        elif side in "lr" and ("toe" in joint or joint == "heel"):
            points[i, :2] = (200 + (18 if side == "l" else -18), 380)
    return points


def picture(top, legs, floor=160):
    image = np.full((420, 400, 3), 230, np.uint8)
    image[380:] = floor
    image[100:215, 165:236] = top
    image[215:380, 165:236] = legs
    return image


def test_a_white_shirt_over_black_trousers_reads_as_such():
    row = real.person(picture(245, 20), standing(), white=1.0)
    assert row["top"] > real.LIGHT and row["legs"] < real.DARK
    assert row["folds"] == 0
    assert row["floor"] == pytest.approx(float(real.luminance([160] * 3)), abs=0.01)


def test_the_same_clothes_in_a_darker_picture_read_the_same():
    bright = picture(200, 90)
    light = real.linear(bright) / 2
    dark = np.where(
        light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055
    )
    dark = (dark * 255).round().astype(np.uint8)
    a = real.person(bright, standing(), white=real.luminance(bright).max())
    b = real.person(dark, standing(), white=real.luminance(dark).max())
    assert a["top"] == pytest.approx(b["top"], abs=0.02)
    assert a["legs"] == pytest.approx(b["legs"], abs=0.02)


def test_people_too_small_or_half_hidden_are_left_out():
    small = standing()
    small[:, :2] /= 5
    hidden = standing()
    hidden[real.HALPE.index("l_knee"), 2] = 0.1
    for points in (small, hidden, standing(sure=0.1)):
        assert real.person(picture(245, 20), points, white=1.0) is None


def test_summary_counts_light_tops_and_black_legs():
    rows = [
        real.person(picture(a, b), standing(), white=1.0)
        for a, b in ((245, 20), (60, 20), (60, 120), (245, 200))
    ]
    out = real.summary(rows)
    assert out["people"] == 4
    assert out["light_tops"] == 0.5
    assert out["black_legs"] == 0.5
