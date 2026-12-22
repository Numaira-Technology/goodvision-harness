import math
import runpy
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
placement = runpy.run_path(str(SOURCE / "passenger_comparison.py"))["placement"]


@pytest.mark.parametrize("yaw", [0, math.pi / 2, -0.7])
def test_anchor_and_body_proportions(yaw):
    origin = (-100.43, 37.90, 0.017)
    transform = np.asarray(
        placement(((-20, 40, -37), (80, 70, 143)), origin, 1.64, yaw)
    )
    np.testing.assert_allclose(transform @ [30, 55, -37, 1], [*origin, 1])
    np.testing.assert_allclose(
        transform @ [30, 55, 143, 1], [*origin[:2], origin[2] + 1.64, 1]
    )
    axes = transform[:3, :3]
    np.testing.assert_allclose(axes.T @ axes, (1.64 / 180) ** 2 * np.eye(3), atol=1e-12)
    assert np.linalg.det(axes) > 0
    np.testing.assert_allclose(
        axes[:, 0], np.array([math.cos(yaw), math.sin(yaw), 0]) * 1.64 / 180, atol=1e-12
    )


@pytest.mark.parametrize(
    "height,z", [(0, 1), (-1, 2), (math.nan, 1), (1.64, 0), (1.7, math.inf)]
)
def test_degenerate_inputs(height, z):
    with pytest.raises(ValueError):
        placement(((0, 0, 0), (1, 1, z)), (0, 0, 0), height, 0)
