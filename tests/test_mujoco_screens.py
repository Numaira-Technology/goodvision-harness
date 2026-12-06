"""Screens must show their pictures the right way round, in every renderer.

A ring's segments share one picture: each must face out of the ring and
show the next slice of it, read left to right from outside. The recorded
USD must pass OpenUSD's validators with the picture wired to emissiveColor,
and MuJoCo, which cannot map it, must show the picture's mean colour.
Needs the `sim` extra (MuJoCo and usd-core) but no OpenGL and no download:
the pictures here are flat colours, not screen_content's drawings.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pxr")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
world = importlib.import_module("world")
world_mjcf = importlib.import_module("world_mjcf")
record_world = importlib.import_module("record_world")
screen_content = importlib.import_module("screen_content")
scenario = importlib.import_module("scenario")
materials = importlib.import_module("materials")
xiangan = importlib.import_module("layouts.xiangan_t1")

from pxr import Gf, UsdGeom, UsdValidation  # noqa: E402

RED = (200, 30, 50)


def _lit_island(lit: bool):
    """Xiang'an's island with its ring lit or dark."""
    island = xiangan.ISLAND
    return dataclasses.replace(island, ring=dataclasses.replace(island.ring, lit=lit))


def _rings(lit: bool = True) -> dict[str, list[dict]]:
    """Each island's ring segments; lit, as when the ring shows its picture
    (CheckinIsland.ring.lit), the mode these tests check the mapping of."""
    hall = xiangan.SCENE.hall(None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xiangan, "ISLAND", _lit_island(lit))
        xiangan.SCENE.build(hall, None)
    rings = defaultdict(list)
    for obj in hall.objects:
        match = re.fullmatch(r"island_(\d+)_ring_(\d+)", obj["name"])
        if match:
            rings[match[1]].append(obj)
    assert len(rings) == xiangan.ISLANDS
    return rings


def _outward(obj: dict) -> np.ndarray:
    """The box's -y axis in the world, for a box turned only about z."""
    yaw = math.radians(obj.get("yaw_deg", 0.0))
    return np.array([math.sin(yaw), -math.cos(yaw)])


def test_a_dark_ring_shows_no_picture_and_gives_no_light() -> None:
    for island, segments in _rings(lit=False).items():
        for s in segments:
            assert "screen" not in s, (island, s["name"])
            assert materials.MATERIALS[s["material"]].emission == 0, s["name"]


def test_ring_segments_face_out_and_wrap_one_picture() -> None:
    for island, segments in _rings().items():
        centre = np.mean([s["pos"][:2] for s in segments], axis=0)
        u = 0.0
        for s in segments:
            screen = s["screen"]
            assert screen["u0"] == pytest.approx(u, abs=1e-5), (island, s["name"])
            assert screen["u1"] > screen["u0"]
            u = screen["u1"]
            away = np.asarray(s["pos"][:2]) - centre
            assert np.dot(_outward(s), away) > 0, f"{s['name']} faces into the ring"
        assert u == pytest.approx(1.0, abs=1e-5), island


def test_screen_pictures_fit_blenders_textures() -> None:
    """Blender refuses textures over 16384 px a side; small screens get
    enough pixels for their text."""
    hall = xiangan.SCENE.hall(None)
    xiangan.SCENE.build(hall, None)
    for obj in hall.objects:
        if "screen" not in obj:
            continue
        w, h = screen_content.pixel_size(obj["screen"])
        assert max(w, h) <= 16384, (
            f"{obj['name']}: picture {w}x{h} px is over Blender's 16384; "
            "screen_content.MAX_PX must bound pixel_size"
        )
        if max(obj["screen"]["width_m"], obj["screen"]["height_m"]) < 1.0:
            assert min(w, h) >= screen_content.MIN_PX, (
                f"{obj['name']}: picture {w}x{h} px is too small to read"
            )


def test_screen_box_reads_left_to_right_from_outside(tmp_path: Path) -> None:
    writer = world.WorldWriter(
        tmp_path / "w.usdc", 1.0, {"goodvision:seed": 0, "goodvision:gitCommit": "x"}
    )
    yaw = 90.0  # the -y face looks along +x
    mesh = writer.screen_box(
        "/World/Layout", "s", (0, 0, 0), (2, 0.01, 0.5), (0, 0, yaw), (0.2, 0.4)
    )
    to_world = UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(0)
    points = mesh.GetPointsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()
    seen = []
    for face in range(len(indices) // 4):
        corners = range(4 * face, 4 * face + 4)
        world_points = [
            to_world.Transform(Gf.Vec3d(points[indices[c]])) for c in corners
        ]
        if all(p[0] > 0.005 for p in world_points):  # the -y face, now facing +x
            seen += [
                (p[1], st[c][0], p[2], st[c][1])
                for p, c in zip(world_points, corners, strict=True)
            ]
    assert len(seen) == 4
    # A viewer out on +x looking back along -x, z up, has +y on the right.
    for y, u, z, v in seen:
        assert u == pytest.approx(0.2 if y < 0 else 0.4)
        assert v == pytest.approx(0.0 if z < 0 else 1.0)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("screens")
    out = tmp / "xiangan"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xiangan, "ISLAND", _lit_island(True))
        scenario.generate(out, 0, xiangan.SCENE, max_seconds=5.0, events=())
    picture = tmp / "red.png"
    Image.new("RGB", (8, 4), RED).save(picture)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(screen_content, "image", lambda folder, screen: picture)
        return record_world.record(out, screens=tmp)


def test_screens_pass_openusd_validators(recorded: Path) -> None:
    stage = world.open_world(recorded)
    assert world.validate(stage) == []
    registry = UsdValidation.ValidationRegistry()
    context = UsdValidation.ValidationContext(registry.GetOrLoadAllValidators())
    errors = [
        f"{e.GetName()}: {e.GetMessage()}"
        for e in context.Validate(stage)
        if e.GetType() == UsdValidation.ValidationErrorType.Error
    ]
    assert errors == [], "\n".join(errors[:10])


def test_mujoco_shows_a_screen_as_its_pictures_mean_colour(recorded: Path) -> None:
    stage = world.open_world(recorded)
    mjcf = world_mjcf.compile_mjcf(stage)
    geom = re.search(r'<geom name="island_0_ring_0"[^>]*material="([^"]+)"', mjcf)
    assert geom, "the ring's first screen is not in the MJCF"
    material = re.search(rf'<material name="{geom[1]}"[^>]*>', mjcf)[0]
    rgba = [float(v) for v in re.search(r'rgba="([^"]+)"', material)[1].split()]
    linear = [((c / 255 + 0.055) / 1.055) ** 2.4 for c in RED]
    assert rgba[:3] == pytest.approx(linear, abs=1e-3)
    # It glows as its picture: radiance = colour x the screen's emission, in
    # Filament's units (world_mjcf._glow), its hue in an emissive layer.
    emission = float(re.search(r'emission="([^"]+)"', material)[1])
    radiance = max(linear) * materials.MATERIALS["led_screen"].emission
    expected = (
        radiance * world_mjcf.LUMINOUS_EFFICACY / world_mjcf.FILAMENT_EMISSION_NITS
    )
    assert emission == pytest.approx(expected, rel=1e-3)
