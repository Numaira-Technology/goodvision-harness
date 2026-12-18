"""The world recording must hold what the generator staged, and MuJoCo must see it.

Round trip: generate a terminal, record it as world.usdc, compile that into
MuJoCo with mjcf and pose it; every object, person and event must
match the generator's own description. Needs the `sim` extra (MuJoCo and
usd-core) but no OpenGL.
"""

from __future__ import annotations

import importlib
import itertools
import json
import math
import sys
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("pxr")
np = pytest.importorskip("numpy")

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
world = importlib.import_module("world")
mjcf = importlib.import_module("mjcf")
record_world = importlib.import_module("record_world")
scenario = importlib.import_module("scenario")
people = importlib.import_module("people")
camera_track = importlib.import_module("camera_track")

from pxr import Usd  # noqa: E402

POSITION_TOLERANCE_M = 0.005
# Walk and stand clips are sampled at the time code rate and interpolated.
JOINT_TOLERANCE_DEG = 1.5
FPS = 25


@pytest.fixture(scope="module")
def terminal(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("world") / "terminal-3"
    scenario.generate(out, seed=3)
    record_world.record(out)
    return out


@pytest.fixture(scope="module")
def compiled(terminal: Path):
    return mjcf.load(terminal / "world.usdc")


def test_world_is_valid_and_carries_its_provenance(terminal: Path) -> None:
    stage = world.open_world(terminal / "world.usdc")
    assert world.validate(stage) == []
    meta = world.metadata(stage)
    assert meta["goodvision:seed"] == 3
    assert meta["goodvision:camera"] == "route-glide"


def test_every_recorded_part_collides_by_standard_usd_physics(terminal: Path) -> None:
    """What another physics engine sees: UsdPhysics alone says what is solid."""
    from pxr import UsdGeom, UsdPhysics

    stage = world.open_world(terminal / "world.usdc")
    colliders = stage.GetPrimAtPath("/World/Colliders").GetChildren()
    proxied = {world.collider_entity(prim) for prim in colliders}
    for prim in colliders:
        assert prim.HasAPI(UsdPhysics.CollisionAPI), prim.GetPath()
        # Guide purpose: a renderer or importer leaves it out by default.
        purpose = UsdGeom.Imageable(prim).GetPurposeAttr().Get()
        assert purpose == UsdGeom.Tokens.guide, prim.GetPath()
    parts = stage.GetPrimAtPath("/World/Layout").GetChildren()
    assert parts
    passable = [
        str(prim.GetPath())
        for prim in parts
        if not prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetPath() not in proxied
    ]
    assert passable == [], (
        "record_world._layout must call WorldWriter.solid on every part; "
        f"a robot would walk through {passable[:5]}"
    )


def test_openusd_validators_find_no_errors(tmp_path: Path) -> None:
    """OpenUSD's own validators (UsdValidation): types, skinning, materials.

    Recorded with placeholder floor textures, so the texture network is
    checked too.
    """
    from PIL import Image
    from pxr import UsdValidation

    textures = tmp_path / "textures"
    textures.mkdir()
    for role in ("rgb", "roughness", "normal"):
        Image.new("RGB", (1, 1)).save(textures / f"floor_{role}.png")
    out = tmp_path / "terminal-2"
    scenario.generate(out, seed=2, max_seconds=5.0, events=())
    stage = world.open_world(record_world.record(out, floor_textures=textures))
    registry = UsdValidation.ValidationRegistry()
    context = UsdValidation.ValidationContext(registry.GetOrLoadAllValidators())
    errors = [
        f"{e.GetName()}: {e.GetMessage()}"
        for e in context.Validate(stage)
        if e.GetType() == UsdValidation.ValidationErrorType.Error
    ]
    assert errors == [], "\n".join(errors[:10])


def test_every_object_keeps_its_class_place_and_size(terminal: Path, compiled) -> None:
    stage, model = compiled
    layout = json.loads((terminal / "layout.json").read_text(encoding="utf-8"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for obj in layout["objects"]:
        prim = stage.GetPrimAtPath(f"/World/Layout/{obj['name']}")
        assert world.semantic_class(prim) == obj["class"], obj["name"]
        geom = model.geom(obj["name"])
        assert np.allclose(data.geom_xpos[geom.id], obj["pos"], atol=1e-4), obj["name"]
        assert np.allclose(geom.size[: len(obj["size"])], obj["size"], atol=1e-4), (
            f"{obj['name']}: MuJoCo size {geom.size} vs layout {obj['size']}; "
            "check the shape conversion in mjcf.geometry.geom"
        )
    ids = [
        world.instance_id(p) for p in stage.GetPrimAtPath("/World/Layout").GetChildren()
    ]
    assert len(set(ids)) == len(ids)


def test_events_match_events_json(terminal: Path, compiled) -> None:
    stage, _ = compiled
    staged = json.loads((terminal / "events.json").read_text(encoding="utf-8"))[
        "events"
    ]
    recorded = world.events(stage)
    assert len(recorded) == len(staged)
    for got, want in zip(recorded, staged, strict=True):
        for key, value in got.items():
            assert value == pytest.approx(want[key]), (key, got, want)


def _angle_deg(a, b) -> float:
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(a, b))))))


def test_people_in_mujoco_move_as_the_motion_model_says(
    terminal: Path, compiled
) -> None:
    """Walkers, standers and event actors, before, during and after events.

    Checked at video frame times (25 fps), which fall on recorded time codes;
    between codes poses are interpolated.
    """
    stage, model = compiled
    actors = json.loads((terminal / "people.json").read_text(encoding="utf-8"))[
        "actors"
    ]
    staged = json.loads((terminal / "events.json").read_text(encoding="utf-8"))[
        "events"
    ]
    frames = [0, 80, 426, 833, 1542]
    for event in staged:
        first = max(0, round(event["start_s"] * FPS) - 2)
        frames += [first + 3 * k for k in range(16)]
    times = [frame / FPS for frame in frames]
    player = mjcf.Player(model, stage)
    data = mujoco.MjData(model)
    for t in times:
        player.pose(data, t)
        mujoco.mj_forward(model, data)
        for actor in actors:
            state = people.actor_state(actor, t)
            body = model.body(actor["name"]).id
            where = (actor["name"], round(t, 2))
            expect = [state["x"], state["y"], state["z"]]
            assert np.abs(data.xpos[body] - expect).max() < POSITION_TOLERANCE_M, where
            heading = people.heading_quat(state["yaw_deg"], state["pitch_deg"])
            assert _angle_deg(data.xquat[body], heading) < 0.1, where
            rotations = people.joint_rotations(state["joints"])
            for joint, rotation in zip(
                people.JOINT_NAMES[1:], rotations[1:], strict=True
            ):
                adr = model.joint(f"{actor['name']}_{joint}").qposadr[0]
                got = _angle_deg(data.qpos[adr : adr + 4], rotation)
                assert got < JOINT_TOLERANCE_DEG, (*where, joint, got)


def test_camera_follows_the_route(terminal: Path, compiled) -> None:
    stage, model = compiled
    route = json.loads((terminal / "route.json").read_text(encoding="utf-8"))
    player = mjcf.Player(model, stage)
    data = mujoco.MjData(model)
    camera = model.body(mjcf.CAMERA_BODY).mocapid[0]
    for t, position, quat in camera_track.route_poses(route, 2)[::7]:
        player.pose(data, t)
        assert np.allclose(data.mocap_pos[camera], position, atol=1e-4), t
        assert _angle_deg(data.mocap_quat[camera], quat) < 0.05, t  # float32


def test_a_recording_without_labels_is_refused(tmp_path: Path) -> None:
    writer = world.WorldWriter(
        tmp_path / "w.usdc", 1.0, {"goodvision:seed": 0, "goodvision:gitCommit": "x"}
    )
    looks = record_world.Looks(writer, None)
    prim = writer.box("/World/Layout", "floor", (0, 0, 0), (1, 1, 0.1)).GetPrim()
    writer.bind(prim, looks("stone_floor"))
    writer.camera(90.0, 16 / 9, 0.05, 100.0, record_world.CAMERA_AXES)
    problems = world.validate(writer.stage)
    assert any("/World/Layout/floor" in p for p in problems), problems


def test_an_aimed_luminaire_keeps_its_aim_in_mujoco(tmp_path: Path) -> None:
    """A wall-washer leans toward its wall; MuJoCo's spot must lean too."""
    writer = world.WorldWriter(
        tmp_path / "w.usdc", 1.0, {"goodvision:seed": 0, "goodvision:gitCommit": "x"}
    )
    aim = (0.6, 0.0, -1.2)
    writer.light(
        "spot",
        "washer",
        1000.0,
        "candela",
        position=(1, 2, 3),
        cone_deg=30.0,
        direction=aim,
    )
    writer.light("spot", "down", 1000.0, "candela", position=(4, 5, 6), cone_deg=30.0)
    lights = {
        line.split('pos="')[1].split('"')[0]: line.split('dir="')[1].split('"')[0]
        for line in mjcf.lights.lights(writer.stage)
    }
    norm = math.hypot(*aim)
    washer = [float(v) for v in lights[mjcf.geometry.fmt((1, 2, 3))].split()]
    assert washer == pytest.approx([a / norm for a in aim], abs=1e-3), (
        "the spot lost its aim: mjcf.lights must take dir from the light's orientation"
    )
    down = [float(v) for v in lights[mjcf.geometry.fmt((4, 5, 6))].split()]
    assert down == pytest.approx([0, 0, -1], abs=1e-6)


def test_lights_in_mujoco_reach_the_floor_in_their_colour(terminal: Path) -> None:
    """Filament takes a light's colour from diffuse and stops it at range: a
    black or short light leaves the hall to the uniform image light, flat."""
    import re

    stage = world.open_world(terminal / "world.usdc")
    lines = mjcf.lights.lights(stage)
    spots = [line for line in lines if 'type="spot"' in line]
    assert spots
    for line in spots:
        colour = [float(v) for v in re.search(r'diffuse="([^"]+)"', line)[1].split()]
        assert max(colour) > 0.5, (
            f"a luminaire's colour is {colour}: Filament draws it as no light; "
            "give it its colour temperature's colour (mjcf.lights.lights)"
        )
        height = float(re.search(r'pos="([^"]+)"', line)[1].split()[2])
        reach = float(re.search(r'range="([^"]+)"', line)[1])
        assert reach > height, (
            f"a luminaire {height:.1f} m up reaches {reach:.1f} m: its light "
            "stops short of the floor; see mjcf.lights.LIGHT_REACH_LUX"
        )
    sun = next(line for line in lines if 'directional="true"' in line)
    assert 'castshadow="true"' in sun, (
        "an unshadowed sun lights the floor through the roof; keep its shadow"
    )
    assert mjcf.filament.EXPOSURE_EV == pytest.approx(8.64, abs=0.01), (
        "Filament's default exposure is metered for 80,000 lx of sunlight; an "
        "indoor hall needs log2(80,000 / design lux) more"
    )


def test_an_ellipsoid_keeps_its_semi_axes_in_mujoco(tmp_path: Path) -> None:
    writer = world.WorldWriter(
        tmp_path / "w.usdc", 1.0, {"goodvision:seed": 0, "goodvision:gitCommit": "x"}
    )
    prim = writer.ellipsoid(
        "/World/Layout", "rock", (1, 2, 0.5), (1.5, 0.8, 0.6), (0, 0, 30)
    )
    matrix = prim.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    geom = mjcf.geometry.geom(prim.GetPrim(), "rock", matrix, "stone")
    assert 'type="ellipsoid"' in geom, geom
    size = [float(v) for v in geom.split('size="')[1].split('"')[0].split()]
    assert size == pytest.approx([1.5, 0.8, 0.6], abs=1e-5), (
        "mjcf.geometry.geom must read an unevenly scaled sphere as an ellipsoid"
    )


def test_the_batched_layout_stops_rays_where_its_geoms_do(terminal: Path, compiled):
    """Static batching (mjcf.geometry.batches) merges the layout into a mesh per
    look; the merged surface must stand where the geoms stood: rays from
    points along the route hit at the same distances."""
    stage, plain = compiled
    batched = mujoco.MjModel.from_xml_string(mjcf.compile_mjcf(stage, batch=True))
    layout = json.loads((terminal / "layout.json").read_text(encoding="utf-8"))
    assert batched.ngeom - plain.ngeom < -0.8 * len(layout["objects"]), (
        "batching left most layout geoms apart; check mjcf.looks.MjMaterial.batchable"
    )
    rng = np.random.default_rng(0)
    route = json.loads((terminal / "route.json").read_text(encoding="utf-8"))
    corners = np.array([(p["x"], p["y"]) for p in route["waypoints"]], float)
    # Points along the route, not only its corners.
    points = np.concatenate(
        [
            a + np.linspace(0, 1, 20)[:, None] * (b - a)
            for a, b in itertools.pairwise(corners)
        ]
    )
    hits, agree = 0, 0
    data = [mujoco.MjData(m) for m in (plain, batched)]
    for m, d in zip((plain, batched), data, strict=True):
        mujoco.mj_forward(m, d)
    geomid = np.zeros(1, np.int32)
    for _ in range(400):
        x, y = points[rng.integers(len(points))]
        origin = np.array([x, y, rng.uniform(0.3, 3.0)])
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        distances = [
            mujoco.mj_ray(m, d, origin, direction, None, 1, -1, geomid)
            for m, d in zip((plain, batched), data, strict=True)
        ]
        if distances[0] < 0:
            continue
        hits += 1
        # Curved shapes are 16-sided in the mesh: a few centimetres off.
        agree += abs(distances[0] - distances[1]) < 0.05 + 0.02 * distances[0]
    assert hits > 300
    assert agree >= 0.98 * hits, f"{hits - agree} of {hits} rays disagree"


def test_glazing_glows_as_the_daylight_through_it(terminal: Path) -> None:
    """Filament draws nothing outside the hall: mjcf.looks gives a facade
    or skylight the outdoors' luminance through its glass, from the
    world's own sun and sky, so it follows the daylight's variation."""
    stage = world.open_world(terminal / "world.usdc")
    lighting = importlib.import_module("lighting")
    daylight = lighting.Daylight(*world.daylight(stage))
    looks = mjcf.looks.layout_looks(stage)
    glazing = {
        prim.GetName(): world.semantic_class(prim)
        for prim in stage.GetPrimAtPath("/World/Layout").GetChildren()
        if world.semantic_class(prim) in lighting.GLAZING_VIEWS
    }
    assert glazing, "the hall has no facade or skylight to check"
    for name, cls in glazing.items():
        assert max(looks[name].glow) == pytest.approx(
            daylight.glazing_nits(cls), abs=1
        ), f"{name} ({cls}) glows {looks[name].glow}; see mjcf.looks.layout_looks"
