"""bake.py against cases with known answers."""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("pxr")
pytest.importorskip("warp")

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
world = importlib.import_module("world")
bake = importlib.import_module("bake")
materials = importlib.import_module("materials")

SKY_LUX = 10_000.0
SUN_LUX = 20_000.0
TAU = materials.GLAZING_TRANSMITTANCE


def _world(tmp_path: Path, sun: bool, roof: bool, plate: bool):
    writer = world.WorldWriter(
        tmp_path / "w.usdc", 1.0, {"goodvision:seed": 0, "goodvision:gitCommit": "x"}
    )
    grey = writer.material("grey", (0.5, 0.5, 0.5), 1.0)
    parts = [("floor", (0, 0, -0.05), (20, 20, 0.05), "floor")]
    if roof:  # far wider than the floor: almost no sky reaches it
        parts.append(("roof", (0, 0, 5.05), (60, 60, 0.05), "ceiling"))
    if plate:  # a thin plate facing down, 0.5 m over the floor's middle
        parts.append(("plate", (1, 1, 0.5), (0.3, 0.3, 0.005), "ceiling"))
    for name, centre, half, cls in parts:
        prim = writer.box("/World/Layout", name, centre, half).GetPrim()
        writer.bind(prim, grey)
        writer.label(prim, cls)
    if sun:  # 30 degrees up: the plate's shadow falls 0.87 m aside
        elevation = math.radians(30)
        direction = (0.0, -math.cos(elevation), -math.sin(elevation))
        writer.light("distant", "sun", SUN_LUX, "lux", direction=direction)
    writer.light("dome", "sky", 0.0 if sun else SKY_LUX, "lux")
    return writer.stage


def test_open_ground_receives_the_sky_through_the_glazing(tmp_path: Path) -> None:
    lux = bake.bake(_world(tmp_path, sun=False, roof=False, plate=False))
    assert lux["/World/Layout/floor"] == pytest.approx(TAU * SKY_LUX, rel=0.01), (
        "a floor open to a uniform sky gathers tau x sky lux; see bake.bake's "
        "escaped radiance"
    )


def test_a_roof_keeps_the_sky_off_the_floor(tmp_path: Path) -> None:
    lux = bake.bake(_world(tmp_path / "a", sun=False, roof=True, plate=False))
    assert lux["/World/Layout/floor"] < 0.05 * TAU * SKY_LUX, (
        f"a roofed floor gathers {lux['/World/Layout/floor']:.0f} lx of sky: "
        "rays pass through opaque parts (bake.Scene)"
    )


def test_a_surface_over_a_lit_floor_receives_its_reflection(tmp_path: Path) -> None:
    """A plate facing a uniformly lit floor of albedo rho, which fills its
    view: E = rho x E_floor (Lambertian, L = rho E / pi)."""
    lux = bake.bake(_world(tmp_path, sun=True, roof=False, plate=True))
    floor_lux = SUN_LUX * TAU * math.sin(math.radians(30))
    expected = 0.5 * floor_lux
    assert lux["/World/Layout/plate"] == pytest.approx(expected, rel=0.1), (
        f"the plate gathers {lux['/World/Layout/plate']:.0f} lx under a floor "
        f"lit to {floor_lux:.0f} lx; expected {expected:.0f}"
    )


@pytest.mark.parametrize("large_first", [False, True])
def test_ground_is_the_largest_floor_in_either_part_order(
    tmp_path: Path, large_first: bool
) -> None:
    writer = world.WorldWriter(
        tmp_path / "floors.usdc",
        1.0,
        {"goodvision:seed": 0, "goodvision:gitCommit": "x"},
    )
    grey = writer.material("grey", (0.5, 0.5, 0.5), 1.0)
    floors = [("small", (1, 1, 0.05)), ("large", (10, 10, 0.05))]
    if large_first:
        floors.reverse()
    for name, half in floors:
        z = 2.0 if name == "small" else -0.05
        prim = writer.box("/World/Layout", name, (0, 0, z), half).GetPrim()
        writer.bind(prim, grey)
        writer.label(prim, "floor")
    scene = bake.Scene(writer.stage, bake.lighting.Daylight(0, (0, 0, 1), 0))
    assert scene.prims[scene.ground].GetName() == "large"


def test_ground_selection_after_a_shape_with_more_triangles_than_vertices(
    tmp_path: Path,
) -> None:
    writer = world.WorldWriter(
        tmp_path / "sphere-floor.usdc",
        1.0,
        {"goodvision:seed": 0, "goodvision:gitCommit": "x"},
    )
    grey = writer.material("grey", (0.5, 0.5, 0.5), 1.0)
    sphere = writer.ellipsoid("/World/Layout", "sphere", (0, 0, 2), (1, 1, 1)).GetPrim()
    writer.bind(sphere, grey)
    writer.label(sphere, "rock")
    floor = writer.box(
        "/World/Layout", "floor", (0, 0, -0.05), (10, 10, 0.05)
    ).GetPrim()
    writer.bind(floor, grey)
    writer.label(floor, "floor")
    scene = bake.Scene(writer.stage, bake.lighting.Daylight(0, (0, 0, 1), 0))
    assert scene.prims[scene.ground].GetName() == "floor"
