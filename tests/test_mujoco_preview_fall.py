"""USD-to-WebGL bridge and the existing recorded-track protocol. No GPU."""

import importlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pxr")
np = pytest.importorskip("numpy")
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp")
)
pilot = importlib.import_module("preview_fall")
world = importlib.import_module("world")
people = importlib.import_module("people")


def test_control_matches_camera_but_excludes_event(tmp_path):
    writer = world.WorldWriter(
        tmp_path / "test.usdc",
        13,
        {"goodvision:seed": 1, "goodvision:gitCommit": "test"},
    )
    writer.camera(73, 16 / 9, 0.05, 200, [(0, -1, 0), (0, 0, 1), (-1, 0, 0)])
    joints, xyz = zip(*people.SKELETON, strict=True)
    root, skel = writer.person("passenger", joints, xyz, 1.0)
    writer.person_motion_baked(
        skel, joints, xyz, [(0, [(1, 0, 0, 0)] * len(joints), None)]
    )
    for t in [0, 4, 5, 13]:
        writer.camera_pose(world.code(t), (t, 3, 0.63), (1, 0, 0, 0))
        writer.person_pose(
            root, world.code(t), (12, 5, 0 if t <= 4 else 0.12), (1, 0, 0, 0)
        )
    writer.event("test", "fall", 4.07, 13, ["passenger"], position=(12, 5))
    stage = world.open_world(writer.save())
    actual = pilot.sample(stage)
    idle = pilot.sample(stage, control=True)
    assert len(actual["frames"]) == 300
    assert actual["event"]["start_s"] == 3.07
    assert idle["event"] is None
    assert actual["fovy"] == pytest.approx(73)
    assert actual["source_start_s"] == 1
    assert actual["translation_xy_m"] == [0, 0]
    assert actual["frames"][0]["camera"][12:15] == [1, 3, 0.63]
    for a, b in zip(actual["frames"], idle["frames"], strict=True):
        assert a["camera"] == b["camera"]
        assert b["bones"][0][14] == 0
    first = actual["frames"][0]
    assert first["camera"][:3] == [0, -1, 0]
    assert np.subtract(
        first["bones"][0][12:15], first["camera"][12:15]
    ) == pytest.approx([11, 2, -0.63])
    assert actual["frames"][-1]["bones"][0][14] == pytest.approx(0.12)


def test_floor_clearance_preserves_articulation():
    names = ["upperarm_l", "forearm_l", "upperarm_r", "forearm_r"]
    bones = []
    for z in [0.48, 0.19, 0.92, 0.63]:
        m = np.eye(4)
        m[2, 3] = z
        bones.append(m.T.ravel().tolist())
    before = [np.array(b).reshape(4, 4).T for b in bones]
    assert pilot.clear_floor(names, bones).keys() == {"l"}
    after = [np.array(b).reshape(4, 4).T for b in bones]
    assert (after[1] @ [0, 0, -0.28, 1])[2] >= 0.06
    np.testing.assert_allclose(
        np.linalg.inv(after[0]) @ after[1],
        np.linalg.inv(before[0]) @ before[1],
        atol=1e-6,
    )
    np.testing.assert_array_equal(before[2:], after[2:])


def test_observations_do_not_leak_answers(tmp_path):
    from goodvision_harness.rich_labeling import RichLabelSnapshot

    pilot.write_tracks(
        tmp_path,
        [
            {"i": 0, "t_s": 0, "box_px": [480, 270, 960, 540]},
            {"i": 1, "t_s": 0.04, "box_px": None},
        ],
    )
    text = (tmp_path / "tracks.jsonl").read_text(encoding="utf-8")
    assert "fall" not in text
    a, b = [RichLabelSnapshot.from_dict(json.loads(line)) for line in text.splitlines()]
    assert a.objects[0].bbox.x1 == 0.5
    assert a.objects[0].bbox.y2 == 1.0
    assert b.objects == ()


def test_chrome_batch_reads_only_rendered_frames_in_order():
    dom = b'<pre>placeholder</pre><pre id="frames">[{"i":50},{"i":51}]</pre>'
    assert pilot.parse_batch(dom, 50, 52) == [{"i": 50}, {"i": 51}]
    with pytest.raises(RuntimeError, match="Incomplete"):
        pilot.parse_batch(dom, 50, 53)
    with pytest.raises(RuntimeError, match="Incomplete"):
        pilot.parse_batch(dom.replace(b"51", b"50"), 50, 52)


def test_web_layout_and_go1_collisions_use_the_same_usd_prims(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    bridge = importlib.import_module("layout_bridge")
    writer = world.WorldWriter(
        tmp_path / "geometry.usdc",
        1,
        {"goodvision:seed": 0, "goodvision:gitCommit": "test"},
    )
    look = writer.material("plaster", (0.8, 0.8, 0.8), 0.5)
    layout = "/World/Layout"
    prims = {}
    for obj, label in [
        (writer.box(layout, "floor", (0, 0, -0.1), (10, 10, 0.1)), "floor"),
        (writer.cylinder(layout, "column", (2, 3, 4), 0.4, 4), "column"),
        (
            writer.box(layout, "counter", (-1, 0, 0.6), (0.9, 0.5, 0.6), (0, 0, 30)),
            "checkin_counter",
        ),
        (writer.box(layout, "sign", (0, 0, 5), (2, 0.1, 0.5)), "sign"),
        (
            writer.ellipsoid(layout, "shrub", (6, 0, 0.5), (0.4, 0.1, 0.2), (0, 0, 30)),
            "plant",
        ),
        (writer.box(layout, "mural", (-6, 0, 0.5), (0.5, 0.5, 0.5)), "wall"),
    ]:
        prims[obj.GetPrim().GetName()] = obj.GetPrim()
        writer.label(obj.GetPrim(), label)
        writer.bind(obj.GetPrim(), look)
    # Everything collides but the mural, which is recorded for rendering only.
    for name in ("floor", "column", "counter", "sign", "shrub"):
        writer.solid(prims[name])
    writer.contact("counter_kick", prims["counter"], (-1, 2, 0.1), (0.2, 0.2, 0.1))
    stage = world.open_world(writer.save())
    data, images = bridge.web_layout(stage)
    assert not images
    by_name = {p["name"]: p for p in data["parts"]}
    assert {p["name"] for p in data["parts"] if p["obstacle"]} == {
        "column",
        "counter",
        "shrub",
    }
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody>
        <body><freejoint/><geom type="sphere" size="0.01" group="3"
        contype="0" conaffinity="0"/></body></worldbody></mujoco>""")
    names = bridge.add_obstacles(spec, stage)
    model = spec.compile()
    assert names == {
        "layout_column": by_name["column"]["id"],
        "layout_counter": by_name["counter"]["id"],
        "layout_shrub": by_name["shrub"]["id"],
        # A contact reports the entity it belongs to.
        "layout_counter_kick": by_name["counter"]["id"],
    }
    for key in ["column", "counter"]:
        part = by_name[key]
        geom = model.geom("layout_" + key)
        assert geom.user[0] == part["id"]
        np.testing.assert_allclose(geom.pos, part["pos"])
        np.testing.assert_allclose(geom.quat, part["quat"])
        np.testing.assert_allclose(geom.size[: len(part["size"])], part["size"])
    kick = model.geom("layout_counter_kick")
    np.testing.assert_array_equal(kick.pos, (-1, 2, 0.1))
    np.testing.assert_array_equal(kick.size, (0.2, 0.2, 0.1))
    assert model.geom("layout_shrub").type == mujoco.mjtGeom.mjGEOM_MESH
    state = mujoco.MjData(model)
    turn = np.radians(30)
    along, across = (np.cos(turn), np.sin(turn)), (-np.sin(turn), np.cos(turn))

    def shrub(distance, axis):
        return (6 + distance * axis[0], distance * axis[1], 0.5)

    for where, touches in [
        ((2.4, 3, 0.4), True),  # column, radius 0.4
        ((2.7, 3, 0.4), False),
        (shrub(0.38, along), True),  # the ellipsoid's 0.4 m semi-axis, turned
        (shrub(0.43, along), False),
        (shrub(0.08, across), True),  # its 0.1 m semi-axis
        (shrub(0.13, across), False),
        ((-6, 0, 0.5), False),  # inside the mural
    ]:
        state.qpos[:3] = where
        mujoco.mj_forward(model, state)
        assert bool(state.ncon) is touches, where


def test_an_ellipsoid_collides_through_a_hull_that_openusd_accepts(tmp_path):
    """UsdPhysics rejects an unevenly scaled Sphere as a collider."""
    from pxr import UsdGeom, UsdPhysics, UsdValidation

    writer = world.WorldWriter(
        tmp_path / "hull.usdc", 1, {"goodvision:seed": 0, "goodvision:gitCommit": "t"}
    )
    look = writer.material("leaf", (0.2, 0.5, 0.2), 0.5)
    shapes = {
        "leaf": writer.ellipsoid("/World/Layout", "leaf", (1, 2, 3), (0.4, 0.1, 0.2)),
        "ball": writer.ellipsoid("/World/Layout", "ball", (4, 2, 3), (0.3, 0.3, 0.3)),
    }
    for name, shape in shapes.items():
        writer.label(shape.GetPrim(), "plant")
        writer.bind(shape.GetPrim(), look)
        collider = writer.solid(shape.GetPrim())
        # An even scale is a sphere, which UsdPhysics does have.
        assert (collider == shape.GetPrim()) is (name == "ball")
    stage = world.open_world(writer.save())
    leaf = stage.GetPrimAtPath("/World/Layout/leaf")
    hull = stage.GetPrimAtPath("/World/Colliders/leaf")
    assert not leaf.HasAPI(UsdPhysics.CollisionAPI)
    assert hull.HasAPI(UsdPhysics.CollisionAPI)
    assert world.collider_entity(hull) == leaf.GetPath()
    assert UsdGeom.Imageable(hull).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
    reach = np.linalg.norm(UsdGeom.Mesh(hull).GetPointsAttr().Get(), axis=1)
    np.testing.assert_allclose(reach, 1, atol=1e-6)

    def collider_problems():
        return [p for p in world.validate(stage) if "/World/Colliders/" in p]

    assert collider_problems() == []
    registry = UsdValidation.ValidationRegistry()
    context = UsdValidation.ValidationContext(registry.GetOrLoadAllValidators())
    assert [e.GetMessage() for e in context.Validate(stage)] == []
    # The same Sphere with the collider on itself is what the validator refuses.
    UsdPhysics.CollisionAPI.Apply(leaf)
    assert any("Non-uniform scale" in e.GetMessage() for e in context.Validate(stage))
    # A collider that names no entity could not report what was touched.
    hull.GetRelationship(world.COLLIDER_ENTITY).ClearTargets(True)
    assert "names no recorded entity" in collider_problems()[0]
