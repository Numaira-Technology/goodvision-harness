import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_drape as drape  # noqa: E402
import passenger_hall as hall  # noqa: E402
import passenger_ways as ways  # noqa: E402


@pytest.mark.parametrize(
    ("heading", "ahead"), [(0, (0, -1)), (90, (1, 0)), (180, (0, 1)), (-90, (-1, 0))]
)
def test_a_way_begins_at_its_start_and_goes_where_it_heads(heading, ahead):
    way = ways.Way(start=(-75.0, 40.0), heading=heading)
    walked = np.array([[1.0, 2.0, 0.5], [1.0, 1.0, 0.5]])  # A metre along -Y.
    first, last = ways.placed(walked, way, walked[0, :2])
    assert first == pytest.approx([-75, 40, 0.5])
    assert last - first == pytest.approx([*ahead, 0])


def test_ways_in_the_repository_are_complete():
    for path in (ROOT / "ways").glob("*.json"):
        for way in ways.load(path).values():
            assert way.speeds[0][0] == way.tells[0][0] == 0
            assert all(a < b <= ways.SECONDS for a, b, _ in way.bends)


def test_a_misspelt_way_is_refused(tmp_path):
    (tmp_path / "ways.json").write_text(
        json.dumps({"7": {"start": [0, 0], "heading": 0, "bend": []}})
    )
    with pytest.raises(TypeError):
        ways.load(tmp_path / "ways.json")


def garments(frames=9, count=50):
    rng = np.random.default_rng(1)
    still = rng.uniform(-0.8, 0.8, (count, 3))
    # Someone who walks far from where they began, with arms that swing past a metre.
    way = np.arange(frames)[:, None, None] * np.array([0.0, -3.0, 0.0])
    swing = 0.6 * (-1.0) ** np.arange(frames)[:, None, None] * np.sign(still)
    cloth = {k: (still + swing + way).astype(np.float32) for k in drape.CLOTH}
    return cloth | {f"{k}_{x}": np.arange(4) for k in drape.CLOTH for x in "fn"}


def test_garments_survive_the_journey_in_16_bits():
    cloth = garments()
    back = drape.unpacked(drape.packed(cloth, 2))
    for key in drape.CLOTH:
        assert np.abs(back[key] - cloth[key][2:]).max() < 1e-4


def test_garments_that_do_not_fit_are_refused():
    cloth = garments()
    cloth["top"][5, 0, 0] += 3
    with pytest.raises(ValueError, match="top"):
        drape.packed(cloth, 0)


def test_who_touches_whom():
    cube = np.stack(np.meshgrid(*[np.linspace(0, 0.3, 11)] * 3), -1).reshape(-1, 3)
    assert hall.gap(cube, np.add(cube, (0.35, 0, 0))) == pytest.approx(0.05)
    assert hall.gap(cube, np.add(cube, (5, 0, 0))) == pytest.approx(0.4)
