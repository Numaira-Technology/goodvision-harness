"""Both renderers must draw the hall the robot sees; the floor atlas must tile.

The atlas test needs only numpy and Pillow. Rendering needs an OpenGL context,
which macOS provides and Linux provides when MUJOCO_GL names a backend (egl,
osmesa); elsewhere, as on the CPU-only CI runner, the renderer tests skip.
Filament's Python helpers need Python 3.12.
"""

from __future__ import annotations

import importlib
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
    assert joint < 0.9 * tile, "joints between tiles must read darker than the stone"
    polished = atlas["roughness"][t // 4 : t // 2, t // 4 : t // 2].mean() / 255
    assert polished < 0.2, f"tile roughness {polished:.2f}; polished stone is ~0.1"
    again = fetch_textures.build_atlas(synthetic_maps())
    assert all(np.array_equal(atlas[k], again[k]) for k in atlas), (
        "atlas must be reproducible"
    )


def test_floor_atlas_is_flat_and_near_grey() -> None:
    """Polished stone: no relief from a honed scan, and grey as the photos'."""
    maps = synthetic_maps()
    # A honed scan's relief: every normal leans 0.4 (resampling keeps it).
    lean = np.array([0.4, 0.0, 1.0]) / np.hypot(0.4, 1.0)
    maps["normal"] = np.broadcast_to(lean, (1024, 1024, 3)).copy()
    maps["normal"] = ((maps["normal"] + 1) * 127.5).astype(np.float32)
    maps["rgb"] = np.full((1024, 1024, 3), (180, 150, 130), np.float32)  # pinkish
    atlas = fetch_textures.build_atlas(maps)
    normal = atlas["normal"].astype(float) / 127.5 - 1
    slope = np.hypot(normal[..., 0], normal[..., 1]).mean()
    assert slope < 0.1, (
        f"floor normals tilt {slope:.2f} on average; polished stone is flat, so "
        "fetch_textures.NORMAL_STRENGTH must keep a scan's relief small"
    )
    rgb = atlas["rgb"].astype(float)
    chroma = (rgb.max(-1) - rgb.min(-1)).mean()
    source = (maps["rgb"].max(-1) - maps["rgb"].min(-1)).mean()
    assert chroma < 0.6 * source, (
        f"floor chroma {chroma:.0f} of the source's {source:.0f}; photos 51, 172 "
        "and 284 are near grey, so fetch_textures.CHROMA must damp it"
    )


mujoco = pytest.importorskip("mujoco")
pytest.importorskip("av")
pytest.importorskip("pxr")
scenario = importlib.import_module("scenario")
record_world = importlib.import_module("record_world")
mjcf = importlib.import_module("mjcf")
world = importlib.import_module("world")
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
    scenario.generate(out, seed=0)
    stage, model = mjcf.load(record_world.record(out))
    data = mujoco.MjData(model)
    mjcf.Player(model, stage).pose(data, 0.0)
    mujoco.mj_forward(model, data)
    renderer = make_renderer(name, model, 320, 180)
    frame = renderer.render(data)
    assert frame.shape == (180, 320, 3)
    bottom = frame[-18:].astype(float)
    assert bottom.mean() > 60 and bottom.std() < 60, (
        f"{name}: the bottom of the frame (floor 0.4-1 m ahead) has mean "
        f"{bottom.mean():.0f}; the floor is missing, check the clip planes "
        "and lights in mjcf.compile_mjcf"
    )


def test_the_luminaires_alone_light_the_floor(tmp_path: Path) -> None:
    """With the image light and the sun off, the floor is lit by the
    luminaires: if they emit nothing (a black colour, a short range) it
    stays black and the hall is lit only flat."""
    import re

    out = tmp_path / "terminal-0"
    scenario.generate(out, seed=0)
    # The luminaires alone: no baked daylight to meter the exposure for.
    stage = world.open_world(record_world.record(out, bake_light=False))
    xml = mjcf.compile_mjcf(stage, True)
    xml = re.sub(r'<light (directional="true"|type="image")[^>]*/>', "", xml)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mjcf.Player(model, stage).pose(data, 0.0)
    mujoco.mj_forward(model, data)
    frame = make_renderer("filament", model, 320, 180).render(data)
    floor = frame[-60:].astype(float).mean()
    assert floor > 40, (
        f"the luminaires light the floor to {floor:.0f} of 255; check their "
        "colour, range and the exposure in mjcf.lights and mjcf.filament"
    )


def _roofed(alpha: float | None) -> str:
    """A floor in the sun under a roof of the given opacity (None: no roof)."""
    roof = ""
    if alpha is not None:
        roof = (
            f'<geom type="box" size="20 20 0.02" pos="0 0 6" rgba=".9 .9 .9 {alpha}"/>'
        )

    return f"""<mujoco><worldbody>
  <light directional="true" pos="0 0 40" dir="0.3 0.4 -1" intensity="20000"
         castshadow="true"/>
  <geom type="box" size="20 20 0.05" pos="0 0 -0.05" rgba="0.7 0.7 0.7 1"/>
  {roof}
  <camera name="{mjcf.CAMERA_NAME}" pos="0 0 3" xyaxes="1 0 0 0 1 0" fovy="60"/>
</worldbody></mujoco>"""


def test_the_sun_comes_in_through_glass() -> None:
    """A glazed roof is translucent: it must cast no shadow, every frame,
    or the sun never reaches the floor under a skylight."""
    floor = {}
    for name, alpha in (("open", None), ("glass", 0.5), ("solid", 1.0)):
        model = mujoco.MjModel.from_xml_string(_roofed(alpha))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        renderer = make_renderer("filament", model, 160, 90)
        renderer.render(data)
        floor[name] = renderer.render(data).astype(float).mean()
    assert floor["solid"] < 0.5 * floor["open"], f"the sun casts no shadow: {floor}"
    assert floor["glass"] > 0.9 * floor["open"], (
        f"floor under glass {floor['glass']:.0f}, in the open {floor['open']:.0f}: "
        "the glass shadows it; FilamentRenderer.render must turn the translucent "
        "geoms' shadows off after every scene.update"
    )


def _plane(light_lux: float, look: str, extra: str = "") -> str:
    opts = "".join(
        f'<numeric name="filament.{k}" data="{v}"/>'
        for k, v in mjcf.filament.FILAMENT_OPTIONS.items()
    ) + "".join(
        f'<text name="filament.{k}" data="{v}"/>'
        for k, v in mjcf.filament.FILAMENT_TEXT_OPTIONS.items()
    )
    return f"""<mujoco><custom>{opts}</custom><asset>{extra}{look}</asset><worldbody>
  <light directional="true" pos="0 0 10" dir="0 0 -1" intensity="{light_lux:g}"
         diffuse="1 1 1" castshadow="false"/>
  <geom type="box" size="20 20 0.05" pos="0 0 -0.05" material="m"/>
  <camera name="{mjcf.CAMERA_NAME}" pos="0 0 3" xyaxes="1 0 0 0 1 0"/>
</worldbody></mujoco>"""


def _mean_rgb(xml: str) -> np.ndarray:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = make_renderer("filament", model, 64, 36)
    renderer.render(data)
    return renderer.render(data)[10:26, 20:44].reshape(-1, 3).mean(0)


def test_image_light_gives_its_calibrated_illuminance() -> None:
    """The baked ambient light is an image light of intensity E / 3.9: it
    must light a surface as a directional light of E lux would."""
    lux = 200.0
    look = '<material name="m" rgba="0.5 0.5 0.5 1" roughness="1"/>'
    lit = _mean_rgb(_plane(lux, look))
    image = (
        f'<light type="image" texture="environment" '
        f'intensity="{lux / mjcf.filament.FILAMENT_IBL_LUX:g}" castshadow="false"/>'
    )
    xml = _plane(1e-6, look, mjcf.filament.ENVIRONMENT_TEXTURE).replace(
        "<worldbody>", f"<worldbody>{image}"
    )
    ambient = _mean_rgb(xml)
    assert abs(ambient.mean() - lit.mean()) < 6, (
        f"image light {ambient.mean():.0f} against {lux:g} lx {lit.mean():.0f}: "
        "re-measure mjcf.filament.FILAMENT_IBL_LUX"
    )


def _glowing(rgb, nits: float, opacity: float = 1.0) -> str:
    look = mjcf.looks.MjMaterial(
        "m", (0.0, 0.0, 0.0, opacity), 1.0, 0.0, tuple(nits * c for c in rgb)
    )
    textures, material = look.xml()
    return _mean_rgb(_plane(1e-6, material, "".join(textures)))


def test_emission_shows_its_luminance_in_its_colour() -> None:
    """A surface glowing at L cd/m2 must look like a white one lit to the
    same luminance, keep its colour, and glass as bright as it says:
    mjcf.looks.MjMaterial.xml."""
    lux, albedo = 200.0, 0.5
    lit = _mean_rgb(
        _plane(lux, '<material name="m" rgba="0.5 0.5 0.5 1" roughness="1"/>')
    )
    nits = albedo * lux / np.pi
    glow = _glowing((1.0, 1.0, 1.0), nits)
    assert abs(glow.mean() - lit.mean()) < 6, (
        f"glow {glow.mean():.0f} against lit {lit.mean():.0f}: "
        "re-measure mjcf.filament.FILAMENT_EMISSION_NITS"
    )
    orange = _glowing((1.0, 0.3, 0.1), nits)
    assert orange[0] > 2 * orange[1] > 0, f"an orange glow drew as {orange}"
    glass = _glowing((1.0, 1.0, 1.0), nits, opacity=0.35)
    assert abs(glass.mean() - lit.mean()) < 6, (
        f"glowing glass {glass.mean():.0f} against lit {lit.mean():.0f}: "
        "Filament's emission no longer scales with opacity? see MjMaterial.xml"
    )
