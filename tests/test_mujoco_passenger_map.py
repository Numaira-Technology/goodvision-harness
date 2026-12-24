import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools/mujoco/airport_mvp"))
above = importlib.import_module("passenger_map")
scene = importlib.import_module("passenger_scene")


def test_north_is_up_and_everything_fits():
    corners = np.array([[-80.0, 30], [-70, 50]])
    ground = above.Ground(corners, (380, 506))
    (x0, y0), (x1, y1) = ground(corners[0]), ground(corners[1])
    assert 0 < x0 < x1 < 380
    assert 0 < y1 < y0 < 506
    assert (x1 - x0) / (y0 - y1) == pytest.approx(10 / 20)


@pytest.mark.parametrize(
    ("seconds", "words"), [(0, "waits"), (4.2, "waits"), (4.3, "goes"), (9, "goes")]
)
def test_words_hold_until_the_next(seconds, words):
    assert above.told(((0, "waits"), (4.3, "goes")), seconds) == words


def test_labels_keep_off_each_other_and_inside():
    room, size, taken = (200, 200), (60, 14), []
    for spot in ((100, 100), (104, 108), (190, 100)):
        x, y = above.settle(spot, size, taken, room)
        box = (x, y, x + size[0], y + size[1])
        assert not any(above.overlap(box, other) for other in taken)
        assert x >= 0 and box[2] <= room[0]
        taken.append(box)


def test_everyone_says_what_they_do_from_the_start():
    assert len(scene.CAST) <= len(above.INKS)
    for part in scene.CAST.values():
        assert part.tells[0][0] == 0
        assert [t for t, _ in part.tells] == sorted(t for t, _ in part.tells)
