"""Reference views must be well formed and speak the scene's classes.

The frames themselves are internal reference and not in the repo; these
checks cover what is: cameras, labels, prompts and the annotation guard.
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
generator = importlib.import_module("generate_terminal")
reference_views = importlib.import_module("reference_views")
annotate_reference = importlib.import_module("annotate_reference")

DOC = reference_views.load("xiangan-t1")


def test_labels_fit_the_camera_and_name_known_classes() -> None:
    for view in DOC["views"]:
        label = reference_views.label(DOC, view)
        assert (label > 0).mean() > 0.5, f"{view['name']}: most of the frame unlabelled"


def test_reference_classes_map_onto_the_scene_classes() -> None:
    scene_classes = {cls for _, cls in generator.OBJECT_CLASSES}
    for name, targets in DOC["class_to_scene"].items():
        unknown = set(targets) - scene_classes
        assert not unknown, (
            f"{name} maps to {unknown}, not in generate_terminal.OBJECT_CLASSES"
        )


def test_cameras_are_held_at_a_walker_s_height() -> None:
    for view in DOC["views"]:
        height = view["camera_centre_m"][2]
        assert 1.2 < height < 1.8, f"{view['name']}: camera {height} m above the floor"


def test_prompts_cover_every_view_with_known_classes() -> None:
    prompts = json.loads((DOC["folder"] / "sam_prompts.json").read_text())
    assert set(prompts["frames"]) == {v["name"] for v in DOC["views"]}
    for view, items in prompts["frames"].items():
        for cls, box, *_ in items:
            assert cls in DOC["classes"], f"{view}: prompt for unknown class {cls}"
            assert box[0] < box[2] and box[1] < box[3], f"{view} {cls}: empty box {box}"


def test_undistortion_without_distortion_is_the_identity() -> None:
    doc = json.loads(json.dumps(DOC, default=str))
    pinhole = doc["camera"]["undistorted"]
    f, cx, cy = pinhole["f_px"], pinhole["cx_px"], pinhole["cy_px"]
    doc["camera"]["distorted"]["params"] = [f, f, cx, cy, 0, 0, 0, 0]
    rng = np.random.default_rng(0)
    image = rng.integers(
        0, 256, (pinhole["height"], pinhole["width"], 3), dtype=np.uint8
    )
    out = reference_views.undistort(image, doc)
    assert np.abs(out.astype(int) - image.astype(int))[:-1, :-1].max() <= 1


def test_a_mask_cut_by_its_box_stops_the_annotation() -> None:
    mask = np.zeros((100, 100), bool)
    mask[10:90, 40:60] = True  # a column 80 px tall
    with pytest.raises(ValueError, match="widen the box"):
        annotate_reference.clip_to_box(mask, [40, 60, 60, 61], "v column")
    kept = annotate_reference.clip_to_box(mask, [40, 30, 60, 70], "v column")
    assert kept.sum() == mask.sum()
