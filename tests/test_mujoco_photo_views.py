"""The reference photos' views (references/xiangan_t1/photo_views.json).

compare_photos.py renders the world from where each photo was taken; the
photos themselves stay outside the repo. These tests keep the view table
honest: every view parses, stands in the hall at a person's eye height, and
cites a note listed in the survey's sources.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
compare = importlib.import_module("compare_photos")
scenario = importlib.import_module("scenario")
xiangan = importlib.import_module("layouts.xiangan_t1")
landmarks = importlib.import_module("landmarks")

VIEWS = compare.photo_views("xiangan_t1")
SURVEY = TOOL / "xiangan-t1-survey-20261205.md"


@pytest.fixture(scope="module")
def hall_bounds(tmp_path_factory: pytest.TempPathFactory):
    out = tmp_path_factory.mktemp("xiangan-t1")
    scenario.generate(out, seed=0, scene=xiangan.SCENE)
    objects = json.loads((out / "layout.json").read_text(encoding="utf-8"))["objects"]
    boxes = [o for o in objects if o["shape"] == "box"]  # floor, walls, roof
    corners = np.array([c for o in boxes for c in landmarks._corners(o)])
    return corners.min(axis=0), corners.max(axis=0)


def test_camera_axes_follow_heading_and_pitch() -> None:
    view = VIEWS[0]
    level = compare.PhotoView(
        **{**view.__dict__, "heading_deg": 90.0, "pitch_deg": 0.0}
    )
    right, up, forward = level.axes()
    assert forward == pytest.approx([1, 0, 0], abs=1e-9), "heading 90 looks along +x"
    assert up == pytest.approx([0, 0, 1], abs=1e-9)
    assert right == pytest.approx([0, -1, 0], abs=1e-9)
    tilted = compare.PhotoView(
        **{**view.__dict__, "heading_deg": 0.0, "pitch_deg": 30.0}
    )
    assert tilted.axes()[2][2] == pytest.approx(0.5), "pitch is up from level"


@pytest.mark.parametrize("view", VIEWS, ids=[v.photo for v in VIEWS])
def test_each_view_stands_in_the_hall(view, hall_bounds) -> None:
    lo, hi = hall_bounds
    x, y, z = view.eye
    assert lo[0] < x < hi[0] and lo[1] < y < hi[1], (
        f"photo {view.photo}'s eye {view.eye} is outside the layout "
        f"({lo[:2]} to {hi[:2]}); fix its pose in photo_views.json"
    )
    assert 1.0 <= z <= 2.0, f"photo {view.photo}: eye {z} m is not a standing person's"
    assert 20 <= view.fovy_deg <= 100 and min(view.size) >= 320


@pytest.mark.parametrize("view", VIEWS, ids=[v.photo for v in VIEWS])
def test_each_view_cites_a_listed_source(view) -> None:
    sources = SURVEY.read_text(encoding="utf-8").split("## Sources", 1)[1]
    assert f"- {view.note} " in sources, (
        f"photo {view.photo}'s note {view.note} is not in the survey's Sources; "
        "add it there with its title and the photo numbers taken from it"
    )
