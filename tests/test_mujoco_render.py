"""Both renderers must draw the hall the robot sees; the floor atlas must tile.

The atlas test needs only numpy and Pillow. Rendering needs an OpenGL context,
which macOS provides and Linux provides when MUJOCO_GL names a backend (egl,
osmesa); elsewhere, as on the CPU-only CI runner, the renderer tests skip.
Filament's Python helpers need Python 3.12.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
fetch_textures = importlib.import_module("fetch_textures")


def synthetic_maps(seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "rgb": rng.uniform(80, 200, (1024, 1024, 3)).astype(np.float32),
        "roughness": rng.uniform(60, 120, (1024, 1024)).astype(np.float32),
        "normal": np.full((1024, 1024, 3), (128, 128, 255), np.float32),
    }


def test_floor_atlas_is_polished_tiles_with_joints() -> None:
    atlas = fetch_textures.build_atlas(synthetic_maps())
    n, t = fetch_textures.FLOOR_ATLAS_TILES, fetch_textures.TILE_PX
    assert atlas["rgb"].shape == (n * t, n * t, 3)
    assert atlas["roughness"].shape == (n * t, n * t)
    tile = atlas["rgb"][t // 4 : t // 2, t // 4 : t // 2].mean()
    joint = atlas["rgb"][t - 1, t // 4 : t // 2].mean()
    assert joint < 0.7 * tile, "joints between tiles must read darker than the stone"
    polished = atlas["roughness"][t // 4 : t // 2, t // 4 : t // 2].mean() / 255
    assert polished < 0.2, f"tile roughness {polished:.2f}; polished stone is ~0.1"
    again = fetch_textures.build_atlas(synthetic_maps())
    assert all(np.array_equal(atlas[k], again[k]) for k in atlas), (
        "atlas must be reproducible"
    )


mujoco = pytest.importorskip("mujoco")
pytest.importorskip("av")
generator = importlib.import_module("generate_terminal")
people = importlib.import_module("people")
render = importlib.import_module("render_route")


def make_renderer(name: str, model, width: int, height: int):
    if sys.platform != "darwin" and not os.environ.get("MUJOCO_GL"):
        pytest.skip("no OpenGL context; set MUJOCO_GL=egl or osmesa to render")
    if name == "filament" and sys.version_info < (3, 12):
        pytest.skip("MuJoCo's Filament helpers need Python 3.12")
    return render.RENDERERS[name](model, width, height)


@pytest.mark.parametrize("name", ["classic", "filament"])
def test_renderer_draws_the_floor_in_front_of_the_robot(
    tmp_path: Path, name: str
) -> None:
    out = tmp_path / "terminal-0"
    generator.generate(out, seed=0)
    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    data = mujoco.MjData(model)
    route = json.loads((out / "route.json").read_text())
    _, position, quat = render.route_poses(route, 5)[0]
    data.mocap_pos[0], data.mocap_quat[0] = position, quat
    people.Crowd(model, []).pose(data, 0.0)
    mujoco.mj_forward(model, data)
    renderer = make_renderer(name, model, 320, 180)
    frame = renderer.render(data)
    assert frame.shape == (180, 320, 3)
    bottom = frame[-18:].astype(float)
    assert bottom.mean() > 60 and bottom.std() < 60, (
        f"{name}: the bottom of the frame (floor 0.4-1 m ahead) has mean "
        f"{bottom.mean():.0f}; the floor is missing, check the clip planes "
        "in scene_mjcf.write_scene and the lights"
    )
