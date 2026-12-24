import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_colours as colours  # noqa: E402
from passenger_repaint_check import HALPE  # noqa: E402


def scene(light):
    """A red shirt over dark trousers before a white wall, under `light`."""
    hall = np.ones((200, 100, 3)) * 0.8
    hall[40:100, 25:75] = (0.4, 0.05, 0.05)
    hall[100:180, 25:75] = 0.03
    seen = np.clip(hall * light, 0, 1)
    coded = np.where(seen <= 0.0031308, seen * 12.92, 1.055 * seen ** (1 / 2.4) - 0.055)
    points = np.zeros((len(HALPE), 3))
    for name, x, y in (
        *(("l_shoulder", 70, 42), ("r_shoulder", 30, 42), ("l_hip", 62, 100)),
        *(("r_hip", 38, 100), ("l_knee", 62, 140), ("r_knee", 38, 140)),
    ):
        points[HALPE.index(name)] = x, y, 0.9
    return (coded * 255).round().astype(np.uint8), points


@pytest.mark.parametrize("light", [(1, 1, 1), (0.5, 0.5, 0.5), (0.9, 0.7, 0.5)])
def test_dim_and_yellow_light_do_not_change_a_shirt(light):
    found = colours.garments(*scene(np.array(light)))
    assert found["top"] == pytest.approx([0.4, 0.05, 0.05], abs=0.02)
    assert found["low"] == pytest.approx([0.03] * 3, abs=0.01)


def test_hidden_hips_give_no_colour():
    view, points = scene(np.ones(3))
    points[HALPE.index("l_hip"), 2] = 0.1
    assert colours.garments(view, points) == {"top": None, "low": None}
