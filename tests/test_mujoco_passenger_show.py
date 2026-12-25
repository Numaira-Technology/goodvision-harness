import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_show as show  # noqa: E402


@pytest.mark.parametrize("name", ["d716.npz", "out/v2/d716.npz", "716.npz"])
def test_a_file_belongs_to_the_row_it_is_named_after(name):
    assert show.person(name) == "716"


def test_faces_of_different_sizes_come_back():
    assert show.split(np.arange(7), np.array([4, 3])) == [[0, 1, 2, 3], [4, 5, 6]]
