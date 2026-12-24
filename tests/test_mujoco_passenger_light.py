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
matte = importlib.import_module("passenger_matte")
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
    out = light.spread_out(*light.gather(fall, body, 4))
    beyond = repaint.grow(body, 6)
    assert np.allclose(out[beyond], 3.0, atol=0.02)


def test_a_distant_passenger_gets_no_blotches_from_the_renderers_noise():
    """One sample per pixel of the picture, enlarged with a passenger 80 pixels tall."""
    rng, frames, scale = np.random.default_rng(0), 9, 8
    body = np.zeros((416, 240), bool)
    body[60:380, 80:160] = True
    grid = rng.gamma(1.0, 1.0, (frames, 104, 60, 1))
    noise = grid.repeat(scale // 2, 1).repeat(scale // 2, 2) * np.ones(3)
    bodies = np.repeat(body[None], frames, axis=0)
    windows = np.tile([0.0, 0.0, 480 / scale, 832 / scale], (frames, 1))
    out = np.array(light.steadied(noise, bodies, windows))[:, body]
    assert out.mean() == pytest.approx(1, abs=0.1)
    assert out.std() < 0.12


def test_the_side_that_faces_the_window_stays_brighter():
    body = np.zeros((416, 240), bool)
    body[60:380, 80:160] = True
    fall = np.where(np.arange(240)[None, :, None] < 120, 3.0, 1.0)
    lights = np.repeat((fall * np.ones((416, 1, 3)))[None], 3, axis=0)
    windows = np.tile([0.0, 0.0, 60.0, 104.0], (3, 1))
    out = light.steadied(lights, np.repeat(body[None], 3, axis=0), windows)[1]
    assert out[200, 85].mean() > 2.2 * out[200, 155].mean()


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


def test_the_view_shows_scene_light_with_its_exposure():
    pytest.importorskip("OpenImageIO")
    view = {"config": "ocio://studio-config-latest", "look": "", "exposure": 1.0}
    view |= {"display": "sRGB - Display", "view": "Un-tone-mapped"}
    shown = light.develop(np.full((4, 4, 3), 0.09), view)
    assert np.allclose(shown, 118, atol=1.5)  # 0.18 in sRGB.


def test_painted_skin_and_cloth_come_as_far_apart_as_real_ones():
    """Colours of a face and a navy blouse in a flatly lit photo."""
    pair = np.array([[[196, 152, 126], [48, 58, 88]]], np.uint8)
    skin, blouse = light.cloth_in(pair)[0] @ light.LUMA
    assert skin / blouse * 0.07 == pytest.approx(0.36, abs=0.06)


def test_the_matte_lines_up_with_the_crop():
    """A stand-in model that calls everything bright a person."""

    class Bright:
        def get_inputs(self):
            return [type("Input", (), {"name": "x"})]

        def run(self, _, feed):
            red = feed["x"][:, :1] * matte.SPREAD[0] + matte.MEAN[0]
            return [(red > 0.75).astype(np.float32)]

    image = np.full((208, 120, 3), 40, np.uint8)
    image[30:180, 50:90] = 250
    found = matte.cut(Bright(), image)
    assert found.shape == (208, 120)
    assert found[35:175, 53:87].min() > 250
    assert max(found[:, :46].max(), found[:, 94:].max(), found[:26].max()) == 0


def test_part_of_a_clip_counts_from_zero_again(tmp_path):
    path = tmp_path / "joints.json"
    frames = {f"{i:04d}": [[i, 0, 1]] for i in range(9)}
    path.write_text(json.dumps({"size": [4, 4], "frames": frames}))
    part = index.renumbered(path, 3, 8)
    assert [*part["frames"]] == [f"{i:04d}" for i in range(5)]
    assert part["frames"]["0000"] == [[3, 0, 1]]
    assert part["size"] == [4, 4]
