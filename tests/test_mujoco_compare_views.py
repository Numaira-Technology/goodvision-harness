"""Layer 1's registration and scoring, without Blender."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
compare_views = importlib.import_module("compare_views")
reference_views = importlib.import_module("reference_views")
xiangan_t1 = importlib.import_module("xiangan_t1")

DOC = reference_views.load("xiangan-t1")


def test_the_anchor_island_lands_on_its_pod_with_its_axis_into_the_hall() -> None:
    rotation, shift = compare_views.registration(DOC)
    anchors = DOC["registration"]
    head = rotation @ np.array([*anchors["head_centre_m"], 0.0]) + shift
    k = xiangan_t1.ISLAND_LETTERS.index(anchors["island"])
    expected = [xiangan_t1.island_positions()[k], xiangan_t1.POD_Y, 0.0]
    assert np.allclose(head, expected, atol=1e-9)
    assert np.allclose(
        rotation @ np.array([*anchors["axis"], 0.0]), [0, 1, 0], atol=1e-3
    )


def test_cameras_keep_their_height_and_stay_in_the_hall() -> None:
    rotation, shift = compare_views.registration(DOC)
    for view in DOC["views"]:
        camera = compare_views.scene_camera(DOC, view, rotation, shift)
        x, y, z = camera["centre"]
        assert z == round(view["camera_centre_m"][2], 4)
        assert abs(x) < xiangan_t1.HALL["length"] / 2 and 0 < y < xiangan_t1.POD_Y
        rows = np.array(camera["camera_from_world"])
        assert np.allclose(rows @ rows.T, np.eye(3), atol=1e-5)


def test_scores_leave_out_unlabelled_excluded_and_people() -> None:
    classes = DOC["classes"]
    column, floor = classes.index("column"), classes.index("floor")
    reference = np.full((4, 4), column, np.int16)
    reference[0] = 0  # unlabelled
    reference[1] = classes.index("exclude")
    render = np.full((4, 4), floor, np.int16)
    render[2] = column
    render[3, :2] = -2  # a person in the render
    result = compare_views.scores(DOC, reference, render)
    assert result["column"]["iou"] == round(4 / 6, 3)
    assert result["floor"]["iou"] == 0.0
