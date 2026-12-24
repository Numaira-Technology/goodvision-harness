import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_body as body  # noqa: E402

SHAPES = Path(__file__).parents[3] / "outputs/mujoco/assets/passenger-body/shapes.npz"


def drum(radius, height, x=0.0, sides=48):
    """Triangles of an upright tube."""
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.stack([x + radius * np.cos(turn), radius * np.sin(turn)], 1)
    low = np.column_stack([ring, np.zeros(sides)])
    high = np.column_stack([ring, np.full(sides, height)])
    after = np.roll(np.arange(sides), -1)
    return np.concatenate(
        [
            np.stack([low, low[after], high], 1),
            np.stack([low[after], high[after], high], 1),
        ]
    )


def test_the_tape_goes_around_the_trunk_and_not_the_arms():
    trunk, arm = drum(0.15, 1.0), drum(0.04, 1.0, x=0.4)
    both = np.concatenate([trunk, arm])
    around = 2 * np.pi * 15
    assert body.girth(both, 0.5, 0.3) == pytest.approx(around, rel=0.01)


def test_a_value_between_the_corners_and_past_the_last():
    assert body.spot(0.25, body.WEIGHTS) == (0, 0.5)
    i, share = body.spot(1.5, body.WEIGHTS)
    assert (i, share) == (1, 2.0)


@pytest.mark.skipif(not SHAPES.exists(), reason="needs the shapes exported from MPFB")
@pytest.mark.parametrize(
    "sex, age, wanted",
    [
        ("m", 42, (169.4, 73.2, 89.0, 97.3)),
        ("f", 32, (159.1, 58.0, 76.5, 93.2)),
        ("m", 45, (172.0, 104.0, 112.0, 112.0)),
        ("f", 72, (148.0, 45.0, 76.0, 86.0)),
        ("m", 7, (125.5, 26.0, 60.0, 70.0)),
    ],
)
def test_the_average_the_heavy_the_old_and_the_child(sex, age, wanted):
    _, got = body.fit(body.Shapes(SHAPES), sex, age, wanted)
    assert abs(got - np.array(wanted)) == pytest.approx(0, abs=4.5)
    assert abs(got[0] - wanted[0]) < 1.6
