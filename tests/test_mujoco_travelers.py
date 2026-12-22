"""Offline checks for the optional traveler rig. No network or Blender needed."""

from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path

import pytest

mj = pytest.importorskip("mujoco")
pytest.importorskip("pxr")
np = pytest.importorskip("numpy")
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp")
)

world = importlib.import_module("world")
scenario = importlib.import_module("scenario")
record = importlib.import_module("record_world")
mjcf = importlib.import_module("mjcf")
actors = importlib.import_module("travelers.body")
assets = importlib.import_module("travelers.assets")
motion = importlib.import_module("travelers.motion")
export = importlib.import_module("export_traveler").export


def _fixture(folder):
    """An invented four-vertex shirt on the same input pivots as the FBX bake."""
    from PIL import Image

    pivots = {"Pelvis": (0, 0, 0.92), "Neck": (0, 0, 1.45), "Spine2": (0, 0, 1.33)}
    for s, side in (("L ", 1), ("R ", -1)):
        for joint, z in zip(
            ("UpperArm", "Forearm", "Hand", "Finger22"),
            (1.39, 1.10, 0.86, 0.695),
            strict=True,
        ):
            pivots[s + joint] = (0, 0.2 * side, z)
        for joint, z in zip(
            ("Thigh", "Calf", "Foot", "Toe0"), (0.92, 0.48, 0.09, 0.04), strict=True
        ):
            pivots[s + joint] = (0.1 if joint == "Toe0" else 0, 0.1 * side, z)
    img = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(img, "PNG")
    folder.mkdir()
    (folder / "LICENSE.md").write_text("fixture", encoding="utf-8")
    np.savez(
        folder / assets.archive("Male_Adult_01"),
        names=list(pivots),
        pivots=list(pivots.values()),
        xyz=np.array(
            [[0, 0, 0], [0.07, 0.18, 1.37], [0.07, -0.18, 1.37], [0.0, 0.0, 1.7]]
        ),
        ids=np.array([[0], [2], [2], [2]]),
        weights=np.ones((4, 1)),
        vi=np.arange(4),
        uv=np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        faces=[[0, 1, 2], [1, 2, 3], [0, 3, 2], [0, 1, 3]],
        groups=[0] * 4,
        materials=["fixture_body"],
        fixture_body=np.frombuffer(img.getvalue(), dtype=np.uint8),
    )


def test_mixed_scene_and_portable_second_actor(tmp_path):
    from pxr import Usd, UsdGeom, UsdSkel

    scenario.generate(tmp_path, seed=3, max_seconds=3.0, events=())
    script = json.loads((tmp_path / "people.json").read_text(encoding="utf-8"))[
        "actors"
    ]
    one, two, plain = [a["name"] for a in script[:3]]
    _fixture(tmp_path / "avatars")
    cast = tmp_path / "cast.json"
    cast.write_text(
        json.dumps(
            {
                one: {"model": "Male_Adult_01"},
                two: {"model": "Male_Adult_01", "height_m": 1.45},
            }
        ),
        encoding="utf-8",
    )
    file = record.record(tmp_path, cast=cast, bake_light=False)
    xml = tmp_path / "run" / "scene.xml"
    stage, model = mjcf.load(file, xml)
    assert str(tmp_path.resolve()) not in xml.read_text(encoding="utf-8")
    assert not world.validate(stage)
    assert model.nskin == 2
    assert not stage.GetPrimAtPath(f"/World/People/{plain}/Appearance")
    assert len(stage.GetPrimAtPath("/World/Events").GetChildren()) == 0
    out = tmp_path / "standalone" / "one.usdz"
    export(file, two, out, 0.50, 1.50)
    solo = Usd.Stage.Open(str(out))
    assert solo.GetEndTimeCode() == 50
    assert not solo.GetPrimAtPath(f"/World/People/{one}")
    root = UsdSkel.Root(solo.GetPrimAtPath(f"/World/People/{two}"))
    cache = UsdSkel.Cache()
    cache.Populate(root, Usd.PrimDefaultPredicate)
    sk = cache.GetSkelQuery(UsdSkel.Skeleton(root.GetPrim().GetChild("Skeleton")))
    assert len(sk.GetJointOrder()) == 16
    assert sk.ComputeSkinningTransforms(0) != sk.ComputeSkinningTransforms(23)
    mesh = root.GetPrim().GetChild("Appearance").GetChild("body")
    assert cache.GetSkinningQuery(mesh)
    assert UsdGeom.Mesh(mesh).GetPointsAttr().Get()
    textures = [
        p.GetAttribute("inputs:file").Get()
        for p in solo.Traverse()
        if p.HasAttribute("inputs:file")
    ]
    assert len(textures) == 1 and "one.usdz[" in textures[0].resolvedPath


def test_activities_are_optional_and_cannot_relabel_an_event(tmp_path):
    actor = dict(name="a", kind="stand", x=0.0, y=0.0, yaw_deg=0.0, scale=1.0)
    path = tmp_path / "roles.json"
    for kind in motion.ACTIONS:
        path.write_text(
            json.dumps(
                {
                    "a": {
                        "model": "Female_Adult_05",
                        "walk_in_s": 1.0,
                        "action": {"type": kind, "mirror": True, "start_s": 1.0},
                    }
                }
            ),
            encoding="utf-8",
        )
        (role,) = actors.assign([actor], path)
        assert "event" not in role and "appearance" not in actor
        for t in (0.25, 1.0, 2.2, 3.0, 6.0):
            q = motion.TravelerMotion().state(role, t)["rotations"]
            np.testing.assert_allclose(
                np.linalg.norm(q, axis=1), np.ones(16), atol=1.0e-6
            )
    with pytest.raises(ValueError, match="free standing"):
        actors.assign([dict(actor, event={"type": "fall"})], path)


def test_side_fall_and_kneeling_share_walk_in_only(tmp_path):
    actor = dict(name="a", kind="stand", x=0.0, y=0.0, yaw_deg=0.0, scale=1.0)
    event = dict(type="fall", start_s=1.6, duration_s=1.0)
    role = dict(model="Male_Adult_10", walk_in_s=1.6)
    path = tmp_path / "roles.json"
    path.write_text(json.dumps({"a": dict(role, fall_style="side")}), encoding="utf-8")
    with pytest.raises(ValueError, match="staged fall"):
        actors.assign([actor], path)
    (fall,) = actors.assign([dict(actor, event=event)], path)
    role["action"] = dict(type="kneeling_laces", start_s=1.6)
    path.write_text(json.dumps({"a": role}), encoding="utf-8")
    (shoe,) = actors.assign([actor], path)
    state = motion.TravelerMotion().state
    assert "event" not in shoe and event["duration_s"] == 1.0
    for t in (0.0, 0.5, 1.2, 1.6):
        assert state(fall, t) == state(shoe, t)
    assert state(fall, 3.6)["z"] < state(shoe, 3.6)["z"] < -0.35
    assert state(fall, 8.4)["z"] < -0.7 and state(shoe, 8.4)["z"] == 0


def test_captured_fall_keeps_source_time_and_rotates_displacement():
    poses = np.tile([1.0, 0.0, 0.0, 0.0], (61, 15, 1))
    path = np.linspace([0.0, 0.0, 0.0], [1.0, 0.2, -0.8], len(poses))
    event = dict(type="fall", start_s=1.0, duration_s=0.5, capture=(path, poses))
    actor = dict(x=0.0, y=0.0, yaw_deg=90, scale=1.0, event=event)
    for t, fraction in ((0.9, 0.0), (1.25, 0.5), (3.0, 1.0)):
        result = motion.TravelerMotion().state(actor, t)
        np.testing.assert_allclose(
            [result["x"], result["y"], result["z"]],
            fraction * np.array([-0.2, 1.0, -0.8]),
        )
