import ast
import json
import math
import os
import runpy
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
person = runpy.run_path(str(SOURCE / "passenger_metahuman.py"))
export = runpy.run_path(str(SOURCE / "metahuman_export.py"))
sys.path.insert(0, str(SOURCE))
local = runpy.run_path(str(SOURCE / "metahuman_local.py"))
drape = runpy.run_path(str(SOURCE / "metahuman_drape.py"))


def install(root, version, folder=""):
    editor = root / folder / export["EDITOR"]
    editor.parent.mkdir(parents=True)
    editor.touch()
    build = root / folder / "Engine/Build/Build.version"
    build.parent.mkdir(parents=True)
    major, minor, patch = version
    data = {"MajorVersion": major, "MinorVersion": minor, "PatchVersion": patch}
    build.write_text(json.dumps(data), encoding="utf-8")
    return editor


def test_newest_usable_engine_wins(tmp_path):
    # The Launcher makes a UE_5.x folder, unless the user picked the exact one.
    install(tmp_path / "shared", (5, 9, 0), "UE_5.9")
    newest = install(tmp_path / "ours", (5, 9, 1))
    roots = (tmp_path / "shared", tmp_path / "ours", tmp_path / "missing")
    assert export["find_editor"](roots) == (newest, (5, 9, 1))


def test_old_engine_is_named_in_the_error(tmp_path):
    install(tmp_path, (5, 8, 2), "UE_5.8")
    with pytest.raises(FileNotFoundError, match=r"5\.8\.2"):
        export["find_editor"]((tmp_path,))


def test_only_the_build_opens_a_window(tmp_path):
    job = {"mode": "check", "out": str(tmp_path)}
    check = export["command"]("editor", "a.uproject", job)
    assert {"-run=pythonscript", "-nullrhi", "-unattended"} <= set(check)
    build = export["command"]("editor", "a.uproject", job | {"mode": "build"})
    assert not {"-nullrhi", "-unattended", "-run=pythonscript"} & set(build)
    assert any(a.startswith("-ExecutePythonScript=/") for a in build)


def test_local_export_stays_off_screen_but_keeps_the_gpu(tmp_path):
    job = {"mode": "local", "out": str(tmp_path)}
    local = export["command"]("editor", "a.uproject", job)
    assert "-RenderOffscreen" in local
    assert "-nullrhi" not in local


def test_embedded_pngs_come_out_whole():
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + b"crc!"

    # A chunk may hold any bytes, also the name of the last chunk.
    one = b"\x89PNG\r\n\x1a\n" + chunk(b"IDAT", b"IEND") + chunk(b"IEND", b"")
    two = b"\x89PNG\r\n\x1a\n" + chunk(b"IEND", b"")
    cut = one[:-6]
    assert export["embedded_pngs"](b"a" + one + b"bc" + two + cut) == [one, two]


def test_every_unreal_class_in_use_is_checked_first():
    tree = ast.parse((SOURCE / "metahuman_export.py").read_text(encoding="utf-8"))
    used = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "unreal"
    }
    functions = {"get_editor_subsystem", "load_asset", "log_error"}
    # The compiler checks this one: its source is in this repository.
    ours = {"TensorDumpLibrary"}
    assert used - functions - ours <= export["NEEDS"].keys()


def test_project_enables_metahuman(tmp_path):
    path = export["write_project"](tmp_path / "new", (5, 9, 0))
    project = json.loads(path.read_text(encoding="utf-8"))
    assert project["EngineAssociation"] == "5.9"
    enabled = {p["Name"] for p in project["Plugins"] if p["Enabled"]}
    assert {"MetaHumanCharacter", "PythonScriptPlugin"} <= enabled


def test_asset_names_must_be_unambiguous():
    paths = ["/A/Hair_Bob", "/A/Hair_BobLong", "/A/Hair_Afro"]
    assert export["pick"](paths, "hair_bob") == "/A/Hair_Bob"
    assert export["pick"](paths, "afro") == "/A/Hair_Afro"
    for wanted in ("bob", "braid"):
        with pytest.raises(LookupError):
            export["pick"](paths, wanted)


def test_traveller_options_belong_to_worn_items():
    text = (SOURCE / "metahuman_traveller.json").read_text(encoding="utf-8")
    spec = json.loads(text)
    assert {"name", "preset", "wardrobe"} <= spec.keys()
    assert spec["options"].keys() <= spec["wardrobe"].keys()


def test_shortest_turn_and_its_parts():
    a, b = np.array([0.2, -0.5, 1]), np.array([-1, 0.1, 0.4])
    whole = person["turn"](a, b)
    np.testing.assert_allclose(whole @ person["unit"](a), person["unit"](b), atol=1e-12)
    third = person["part_turn"](whole, 1 / 3)
    np.testing.assert_allclose(third @ third @ third, whole, atol=1e-12)
    with pytest.raises(ValueError, match="Opposite"):
        person["turn"](a, -a)


def test_shared_joints_reveal_units_and_axes():
    rng = np.random.default_rng(0)
    metres = rng.normal(size=(20, 3))
    turn = person["spin"](person["unit"]([1, 2, 3]), 100)
    centimetres = metres @ turn.T * 100 + (5, 6, 7)
    frame, miss = person["fit_frame"](centimetres, metres)
    assert miss < 1e-9
    back = centimetres @ frame[:3, :3].T + frame[:3, 3]
    np.testing.assert_allclose(back, metres, atol=1e-9)
    metres[0] += 0.05
    assert person["fit_frame"](centimetres, metres)[1] > 0.02


@pytest.mark.parametrize(("s", "side"), [("l", 1), ("r", -1)])
def test_fingers_close_towards_the_palm(s, side):
    # A hanging hand: index finger in front (-Y), palm towards the thigh.
    joints = {f"hand_{s}": np.array([side * 0.3, 0, 0.8])}
    for finger, y in (("index", -0.03), ("middle", -0.01), ("pinky", 0.03)):
        joints[f"{finger}_01_{s}"] = np.array([side * 0.3, y, 0.7])
    frame = person["hand_frame"](joints, s)
    np.testing.assert_allclose(frame[:, 2], (-side, 0, 0), atol=0.02)
    bent = person["curl"](frame, (90, 0, 0))[0] @ frame[:, 0]
    np.testing.assert_allclose(bent, frame[:, 2], atol=1e-9)


@pytest.mark.parametrize("scale", [0.85, 1, 1.2])
@pytest.mark.parametrize("flexed", [0, 15])
def test_fingers_of_any_size_close_on_the_bar(scale, flexed):
    # Palm inwards (+X), knuckles just above the outer edge of a 36 x 22 mm bar.
    frame = np.array([[0, 0, 1], [0, -1, 0], [-1, 0, 0]], float)
    bar = np.array([[-0.018, -0.08, -0.011], [0.018, 0.08, 0.011]])
    knuckle = np.array([-0.028, 0, 0.012])
    bones = np.array([[0, 0, -z] for z in (0.042, 0.025, 0.02)]) * scale
    straight = np.concatenate([[knuckle], knuckle + np.cumsum(bones, axis=0)])
    # Resting fingers are slightly bent already.
    finger = person["bend"](straight, person["curl"](frame, [flexed] * 3))
    angles = person["wrap"](finger, frame, bar)
    held = person["bend"](finger, person["curl"](frame, angles))
    assert 0.009 <= person["clearance"](held, bar) < 0.011
    assert held[-1][0] > bar[0][0]
    # The same grip, whatever the finger looked like at rest.
    total = np.cumsum(np.add(angles, flexed))
    np.testing.assert_allclose(total[0], 0, atol=2)


def test_bones_without_a_turn_follow_their_parent():
    names = ["root", "calf", "foot"]
    parents = {"root": None, "calf": "root", "foot": "calf"}
    joints = {n: np.array([0, 0, 2.0 - i]) for i, n in enumerate(names)}
    kick = person["spin"]((1, 0, 0), 90)
    at, done = person["chain"](names, parents, joints, {"calf": kick}, np.zeros(3))
    np.testing.assert_allclose(at["calf"], (0, 0, 1))
    np.testing.assert_allclose(at["foot"], (0, 1, 1), atol=1e-12)
    np.testing.assert_allclose(done["foot"], kick)
    assert math.isclose(np.linalg.norm(at["foot"] - at["calf"]), 1)


def test_handle_comes_out_only_as_far_as_the_arm_needs():
    shoulder, wrist = np.array([-0.16, 0, 1.3]), np.array([-0.28, -0.1, 0.8])
    rise = person["handle_rise"](shoulder, wrist, 0.5)
    reached = np.linalg.norm(shoulder - wrist - (0, 0, rise))
    assert reached == pytest.approx(person["STRETCH"] * 0.5)
    assert person["handle_rise"](shoulder, wrist, 0.7) == 0
    with pytest.raises(ValueError, match="too far to the side"):
        person["handle_rise"](shoulder, wrist, 0.15)


def test_safetensors_come_back_as_written(tmp_path):
    points = np.arange(6, dtype="<f4").reshape(2, 3)
    counts = np.array([[7]], "<u2")
    header = {
        "__metadata__": {"bones": "root pelvis"},
        "points": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
        "counts": {"dtype": "U16", "shape": [1, 1], "data_offsets": [24, 26]},
    }
    text = json.dumps(header).encode()
    path = tmp_path / "a.safetensors"
    path.write_bytes(
        struct.pack("<Q", len(text)) + text + points.tobytes() + counts.tobytes()
    )
    tensors, meta = local["read_safetensors"](path)
    assert (tensors["points"] == points).all()
    assert tensors["counts"].tolist() == [[7]]
    assert meta["bones"].split() == ["root", "pelvis"]


def test_face_bones_fall_back_to_the_nearest_kept_bone():
    names = ["Root", "neck_01", "head", "FACIAL_C_Root", "FACIAL_L_Eye"]
    kept = local["keep_bones"](names, [-1, 0, 1, 2, 3], {"neck_01", "head"})
    assert kept == [None, "neck_01", "head", "head", "head"]


def test_welding_joins_the_two_sides_of_a_seam():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1e-9], [0, 1, 0]], float)
    first, joined = local["weld"](points)
    assert len(first) == 3
    assert joined[0] == joined[2]
    assert np.allclose(points[first][joined], points, atol=1e-6)


def test_hair_moves_with_the_head_it_was_groomed_on():
    rng = np.random.default_rng(1)
    head = rng.normal(size=(80, 3)) * 0.1
    move = local["warp"](head, head * (1.1, 0.9, 1) + (0, 0.02, 0.03))
    # An affine change must carry over exactly, also away from the head.
    far = rng.normal(size=(50, 3)) * 0.3
    assert np.allclose(move(far), far * (1.1, 0.9, 1) + (0, 0.02, 0.03), atol=1e-6)
    dent = head.copy()
    dent[0] += 0.01
    assert np.allclose(local["warp"](head, dent)(head), dent, atol=1e-6)


def test_body_texture_is_read_from_any_udim_tile():
    picture = np.arange(16).reshape(4, 4, 1)
    uv = np.array([[0.1, 0.1], [0.6, 0.9]])
    here = local["look_up"](picture, uv)
    assert here.ravel().tolist() == [0, 14]
    assert (local["look_up"](picture, uv + np.array([1, 0])) == here).all()


def leg_joints(hip, thigh, calf, spread=0.0):
    joints = {}
    for s, side in (("l", 1), ("r", -1)):
        x = side * hip
        joints[f"thigh_{s}"] = np.array([x, 0, thigh + calf])
        joints[f"calf_{s}"] = np.array([x + side * spread, 0, calf])
        joints[f"foot_{s}"] = np.array([x + 2 * side * spread, 0, 0.0])
    return joints


def test_refitted_trousers_keep_their_joints_and_grow_with_the_hips():
    old, new = leg_joints(0.10, 0.34, 0.38), leg_joints(0.12, 0.42, 0.40, 0.03)
    bones = local["LOWER"]
    refit = local["refit"]
    for bone, joint in (("thigh_l", "calf_l"), ("calf_l", "calf_l")):
        weights = np.eye(len(bones))[[bones.index(bone)]]
        assert np.allclose(refit(old[joint][None], weights, old, new), new[joint])
    weights = np.eye(len(bones))[[bones.index("calf_r")]]
    aside = old["calf_r"] + (0, -0.05, 0)
    moved = refit(aside[None], weights, old, new) - new["calf_r"]
    assert np.allclose(moved, (0, -0.06, 0))


def test_shirt_settles_before_the_first_video_frame():
    plan = drape["schedule"](8, 10, 16)
    assert [frame for *_, frame in plan if frame is not None] == [8, 9, 10]
    times = np.array([time for time, *_ in plan])
    assert np.allclose(np.diff(times), 1 / 16 / drape["STEPS"])
    shares = [share for _, share, _ in plan]
    assert shares[0] == 0
    assert shares == sorted(shares)
    settled = [frame is None for _, share, frame in plan if share == 1]
    assert sum(settled) >= drape["SETTLE"]


def test_only_the_collar_is_pinned():
    neck = (0, 0, 1.4)
    points = [(0.08, 0, 1.38), (0.2, 0, 1.36), (0.08, 0, 1.2)]
    assert drape["collar"](points, neck).tolist() == [1, 0, 0]


def test_eye_line_rises_when_the_face_tilts_back():
    level = {"l_eye": (0.03, -0.1, 1.5), "r_eye": (-0.03, -0.1, 1.5)}
    level |= {"l_ear": (0.07, 0, 1.5), "r_ear": (-0.07, 0, 1.5)}
    assert person["eye_line"](level) == pytest.approx(0)
    # The nod that takes 8 degrees away again is the one Follow applies.
    back = person["spin"]((1, 0, 0), -8)
    tilted = {k: back @ np.array(v) for k, v in level.items()}
    assert person["eye_line"](tilted) == pytest.approx(8)


NEEDS = {"BLENDER", "F_PHONE", "F_WALK", "BLENDER_USER_RESOURCES"}


@pytest.mark.skipif(
    not os.environ.keys() >= NEEDS,
    reason="Needs Blender with MetaHuman for Blender, the F scene and the clip",
)
def test_stand_in_walks_and_holds_the_handle(tmp_path):
    """Checks the wiring on a made-up character. No real MetaHuman is involved."""

    def blender(script, *args):
        run = subprocess.run(
            [
                *(os.environ["BLENDER"], "-b", os.environ["F_PHONE"]),
                *("--python-exit-code", "1", "--python", str(script), "--", *args),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
        words = (line.split(maxsplit=1) for line in run.stdout.splitlines())
        return {w[0]: w[1] for w in words if len(w) == 2}

    stand_in = str(tmp_path / "stand-in")
    blender(Path(__file__).with_name("mujoco_metahuman_stand_in.py"), stand_in)
    out = tmp_path / "frames"
    said = blender(
        SOURCE / "passenger_metahuman.py",
        *(os.environ["F_WALK"], stand_in, "--out", str(out)),
        *("--samples", "4", "--scale", "0.5", "--frames", "20"),
    )
    assert said["METAHUMAN"].startswith("3 meshes, 2 worn, raised 0.020")
    assert float(said["SPEED"].split()[3]) < 0.03
    assert float(said["JOINTS_MM"]) < 0.5
    grip = ast.literal_eval(said["GRIP_MM"].split(" ANGLES")[0])
    # Half a finger's thickness: touching the bar, neither through it nor off it.
    assert all(9 <= gap < 11 for gap in grip.values()), grip
    assert (out / "0020.png").is_file()
