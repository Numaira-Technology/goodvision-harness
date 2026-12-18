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
import random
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
mjcf = importlib.import_module("mjcf")
record_world = importlib.import_module("record_world")
screen_content = importlib.import_module("screen_content")
scenario = importlib.import_module("scenario")
materials = importlib.import_module("materials")
generated = importlib.import_module("layouts.generated")
xiangan = importlib.import_module("layouts.xiangan_t1")
variation = importlib.import_module("variation")

from pxr import Gf, UsdGeom, UsdValidation  # noqa: E402

RED = (200, 30, 50)


def _seed(lit: bool) -> int:
    """The first generated hall whose islands carry a ring, lit or dark."""
    for seed in range(100):
        ring = generated.GeneratedScene().hall(random.Random(seed)).island.ring
        if ring is not None and ring.lit == lit:
            return seed
    raise AssertionError(f"no generated hall in 100 seeds has a {lit=} ring")


def _hall(lit: bool = True):
    """A generated hall with rings; lit, as when a ring shows its picture
    (CheckinIsland.ring.lit), the mode these tests check the mapping of."""
    scene, rng = generated.GeneratedScene(), random.Random(_seed(lit))
    hall = scene.hall(rng)
    scene.build(hall, rng, variation.DEMO)
    return hall


def _ring_segments(hall) -> dict[str, list[dict]]:
    rings = defaultdict(list)
    for obj in hall.objects:
        match = re.fullmatch(r"island_(\d+)_ring_(\d+)", obj["name"])
        if match:
            rings[match[1]].append(obj)
    assert len(rings) == hall.islands
    return rings


def _rings(lit: bool = True) -> dict[str, list[dict]]:
    """Each island's ring segments."""
    return _ring_segments(_hall(lit))


def _xiangan_rings() -> dict[str, list[dict]]:
    """Xiang'an's rings, lit: only they carry the desk numbers (counter_u)."""
    island = xiangan.ISLAND
    lit = dataclasses.replace(island, ring=dataclasses.replace(island.ring, lit=True))
    hall = xiangan.SCENE.hall(None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xiangan, "ISLAND", lit)
        xiangan.SCENE.build(hall, None)
    return _ring_segments(hall)


def _outward(obj: dict) -> np.ndarray:
    """Projection of the ring panel's outward normal onto the floor."""
    tilt, _, yaw = map(
        math.radians, obj.get("euler_deg", (0, 0, obj.get("yaw_deg", 0)))
    )
    return np.array([math.sin(yaw), -math.cos(yaw)]) * math.cos(tilt)


def test_ring_pitch_preserves_screen_heights_and_desk_numbers() -> None:
    spec = xiangan.ISLAND
    for segments in _xiangan_rings().values():
        marks = segments[0]["screen"]["counter_u"]
        count = sum(len(spec.row(side)) for side in (-1, 1))
        assert [n for n, _ in marks] == list(range(1, count + 1))
        assert len({u for _, u in marks if 0 < u < 1}) == count
        for s in segments:
            assert s["screen"]["counter_u"] == marks
            tilt = math.radians(s["euler_deg"][0])
            assert 0 < tilt < math.pi / 2
            z = s["pos"][2] - s["size"][1] * math.sin(tilt)
            half = s["size"][2] * math.cos(tilt)
            assert (z - half, z + half) == pytest.approx(spec.ring.z, abs=0.002)


def test_a_dark_ring_shows_no_picture_and_gives_no_light() -> None:
    for island, segments in _rings(lit=False).items():
        for s in segments:
            assert "screen" not in s, (island, s["name"])
            assert materials.MATERIALS[s["material"]].glow_nits == 0, s["name"]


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
    for obj in _hall().objects:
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
    out = tmp / "terminal"
    scenario.generate(out, _seed(True), max_seconds=5.0, events=())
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
    look = mjcf.looks.layout_looks(stage)["island_0_ring_0"]
    linear = [((c / 255 + 0.055) / 1.055) ** 2.4 for c in RED]
    assert look.rgba[:3] == pytest.approx(linear, abs=1e-3)
    # It glows as its picture: its colour times the screen's glow_nits.
    nits = materials.MATERIALS["led_screen"].glow_nits
    expected = [c * nits for c in linear]
    assert look.glow == pytest.approx(expected, abs=1e-3 * nits)


def test_ceiling_colour_tracks_fascia_uv_and_orientation(tmp_path):
    spill = importlib.import_module("screen_spill").ceiling_spill
    floor = {"class": "floor", "name": "floor", "size": [24, 24, 0.1], "pos": [5, 6, 0]}
    image = tmp_path / "bands.png"
    bands = Image.new("RGB", (60, 2), "white")
    bands.paste("red", (0, 0, 20, 2))
    bands.paste("blue", (20, 0, 40, 2))
    bands.save(image)
    panel = {
        "class": "led_screen",
        "material": "ring",
        "pos": [5, 6, 4],
        "size": [10, 0.02, 0.45],
        "quat": [1, 0, 0, 0],
        "u": [0, 2 / 3],
    }
    looks = {"ring": {"screen_nits": 90, "maps": {"emissiveColor": 0}}}

    def field(**overrides):
        return spill([floor, dict(panel, **overrides)], looks, [image])

    def array(f):
        return np.array(f["rgba"]).reshape(f["height"], f["width"], 4)

    original = field()
    assert original["origin"] == [-19, -18]
    xy = array(original)
    assert xy[24, 18, 0] > xy[24, 18, 2]
    assert xy[24, 29, 0] < xy[24, 29, 2]
    turn = math.sqrt(0.5)
    rotated = array(field(quat=[turn, 0, 0, turn]))
    assert rotated[18, 24, 0] > rotated[18, 24, 2]
    assert rotated[29, 24, 0] < rotated[29, 24, 2]
    assert field(u=[2 / 3, 1]) is None
    looks["ring"]["screen_nits"] = 0
    assert field() is None
    assert spill([floor], {}, []) is None


def test_xiangan_f_approach_matches_islands_and_desk_sides_in_f03_and_f05():
    hall = xiangan.SCENE.hall(None)
    navigation = xiangan.SCENE.build(hall, None)
    parts = {o["name"]: o for o in hall.objects}
    # Keep navigation west to east and IDs alphabetical. A traveller looking
    # along +Y from the doors sees the F, E and D signs from left to right.
    xs = [parts[f"island_{i}_pod_wall"]["pos"][0] for i in reversed(range(6))]
    assert xs == sorted(navigation["island_xs"])
    assert [parts[f"island_{i}_ring_0"]["screen"]["label"] for i in (5, 4, 3)] == [
        "F",
        "E",
        "D",
    ]
    assert parts["entrance_sign_0"]["pos"][0] == pytest.approx(xs[0] - 13)
    assert xiangan.ENTRANCE_LIFT[:2] == pytest.approx((xs[0] - 7, xs[0] - 3))
    ribbon = dict(parts["island_5_ring_0"]["screen"]["counter_u"])
    for side, numbers in (("w", range(13, 24)), ("e", range(1, 13))):
        for j, number in enumerate(numbers):
            monitor = parts[f"island_5_display_{side}_{j}"]
            assert monitor["screen"]["label"] == f"F{number}"
            assert (monitor["pos"][0] < xs[0]) == (side == "w")
            assert (ribbon[number] > 0.5) == (side == "w")
