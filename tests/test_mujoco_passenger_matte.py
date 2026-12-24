import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_matte as matte  # noqa: E402


@pytest.mark.parametrize("h, w", [(420, 180), (420, 516), (300, 300), (31, 20)])
def test_a_tall_and_a_wide_crop_come_back_unchanged(h, w):
    image = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)
    square = matte.squared(image)
    assert square.shape == (max(h, w), max(h, w), 3)
    assert (square[matte.inset(h, w)] == image).all()
