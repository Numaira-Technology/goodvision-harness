"""Modular assets: placed where and facing where the layout says."""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "mujoco" / "airport_mvp"
sys.path.insert(0, str(TOOL))
assets = importlib.import_module("assets")
scenario = importlib.import_module("scenario")
hall_mod = importlib.import_module("hall")
xiangan_t1 = importlib.import_module("layouts.xiangan_t1")


def test_a_placement_turns_the_front_to_its_heading():
    at = assets.Placement((85.0, 21.0), -90.0, 8.0, 4.0)
    # Front-left corner, front-right corner, and a point inside.
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(
        at.place(0, 0, 0), (83.0, 25.0, 0), strict=True))  # fmt: skip
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(
        at.place(8, 0, 0), (83.0, 17.0, 0), strict=True))  # fmt: skip
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(
        at.place(4, 2, 1), (85.0, 21.0, 1), strict=True))  # fmt: skip


def test_the_entrance_lift_stays_in_its_footprint_and_names_its_classes():
    hall = hall_mod.Hall()
    x0, x1, y0, y1 = xiangan_t1.ENTRANCE_LIFT
    assets.glass_lift(
        hall,
        90,
        assets.Placement(((x0 + x1) / 2, (y0 + y1) / 2), -90.0, y1 - y0, x1 - x0),
        top=8.15,
        doors=xiangan_t1.ENTRANCE_LIFT_DOORS,
    )
    classes = {o["class"] for o in hall.objects}
    assert classes == {"elevator", "sign"}
    for o in hall.objects:
        x, y = o["pos"][:2]
        assert x0 - 0.3 < x < x1 + 0.3 and y0 - 0.3 < y < y1 + 0.3, o["name"]
    signs = [o for o in hall.objects if o["class"] == "sign"]
    assert len(signs) == 2 and all(o["screen"]["content"] == "lift" for o in signs)
    # The signs hang on the front, the face toward the hall's -x.
    assert all(o["pos"][0] < x0 for o in signs)
