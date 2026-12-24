import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(SOURCE))
light = importlib.import_module("passenger_light")
index = importlib.import_module("passenger_index")
repaint = importlib.import_module("passenger_repaint")


def standing(h=120, w=80):
    body = np.zeros((h, w), bool)
    body[10:110, 25:55] = True
    return body


def test_cloth_is_as_bright_as_its_share_of_the_light():
    body = standing()
    fall = np.zeros((*body.shape, 3))
    fall[:] = np.linspace(2.0, 0.5, len(body))[:, None, None]
    cloth = np.full((*body.shape, 3), 0.9)  # Painted far too bright.
    lit = light.shade(cloth, fall, body, share=0.07 / 0.9)
    assert np.allclose(lit[body], 0.07 * fall[body])
    even = light.shade(cloth, fall, body, share=0.07 / 0.9, strength=0)
    assert np.allclose(even[body], 0.07 * fall[body].mean())


def test_folds_and_weave_survive_the_light():
    body, rng = standing(), np.random.default_rng(1)
    weave = 0.5 * (1 + 0.2 * rng.standard_normal((*body.shape, 1)).repeat(3, 2))
    lit = light.shade(weave, np.ones((*body.shape, 3)), body, share=0.2)
    assert np.std(lit[body]) / np.mean(lit[body]) == pytest.approx(0.2, abs=0.02)


def test_light_is_carried_past_the_outline_and_not_darkened_there():
    body = standing()
    fall = np.where(body[..., None], 3.0, 0.0) * np.ones(3)
    out = light.spread_out(fall, body, 4)
    beyond = repaint.grow(body, 6)
    assert np.allclose(out[beyond], 3.0, atol=0.02)


def test_new_cloth_beyond_the_old_outline_is_lit_and_the_hall_is_not():
    body = standing()
    plate = np.full((*body.shape, 3), 200, np.uint8)
    painted = plate.copy()
    painted[body] = 40
    painted[50:60, 55:58] = 40  # A sleeve three pixels wider than before.
    mine = light.person(painted, plate, body)
    assert mine[30:90, 28:52].min() > 0.95
    assert mine[53:57, 55:57].min() > 0.5
    assert mine[53:57, 63:].max() == 0
    assert mine[20:40, 57:].max() < 0.1


def test_the_view_transform_goes_there_and_back(tmp_path):
    oiio = pytest.importorskip("OpenImageIO")
    note = {"config": "ocio://studio-config-latest", "look": "", "exposure": 0.44}
    note |= {"display": "sRGB - Display", "view": "Un-tone-mapped"}
    (tmp_path / light.VIEW).write_text(json.dumps(note))
    view = light.View(tmp_path)
    grey = np.full((4, 4, 3), 118, np.uint8)
    probe = oiio.ImageBufAlgo.ociodisplay(
        oiio.ImageBuf(oiio.ImageSpec(4, 4, 3, oiio.FLOAT)),
        note["display"],
        note["view"],
        "scene_linear",
        colorconfig=note["config"],
    )
    if probe.has_error:
        pytest.skip(probe.geterror())
    assert np.allclose(view.picture(view.scene(grey)), 118, atol=1)
    assert view.scene(grey).mean() < 0.2


def test_part_of_a_clip_counts_from_zero_again(tmp_path):
    path = tmp_path / "joints.json"
    frames = {f"{i:04d}": [[i, 0, 1]] for i in range(9)}
    path.write_text(json.dumps({"size": [4, 4], "frames": frames}))
    part = index.renumbered(path, 3, 8)
    assert [*part["frames"]] == [f"{i:04d}" for i in range(5)]
    assert part["frames"]["0000"] == [[3, 0, 1]]
    assert part["size"] == [4, 4]
