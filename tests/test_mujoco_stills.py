"""One set of cameras, lights and source checks for the two Xiang'an renderers."""

import importlib
import itertools
import math
import sys
from pathlib import Path

import pytest
from mujoco_pipeline_stub import Pipeline

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
review = importlib.import_module("review_views")


def test_review_cameras_follow_the_recording():
    def views(x):
        parts = [
            {"name": "floor", "pos": [0, 69, -0.05]},
            {"name": "boat_spine", "pos": [0, 104, 17.7]},
            {"name": "island_5_pod_wall", "pos": [x, 50, 1.25]},
            {"name": "island_5_desk_e_0", "pos": [x + 1.9, 54.85, 0.53]},
        ]
        poses = review.cameras({"parts": parts})
        assert tuple(p["key"] for p in poses) == review.PRESETS
        return {p["key"]: p for p in poses}

    a, b = views(90), views(76)
    for key, pose in a.items():
        dx, dy, dz = [t - e for t, e in zip(pose["target"], pose["eye"], strict=True)]
        assert pose["yaw"] == pytest.approx(math.atan2(dx, dy))
        assert pose["pitch"] == pytest.approx(math.atan2(dz, math.hypot(dx, dy)))
        delta = -14 if key in ("island", "service", "counter") else 0
        for field in ("target", "eye"):
            assert b[key][field][0] == pytest.approx(pose[field][0] + delta)


@pytest.mark.parametrize(
    "extra",
    [
        ["--pack-only"],
        ["--pack-only", "--baseline"],
        ["--pack-only", "--studio", "--views", "F01"],
    ],
)
def test_pack_only_rejects_invalid_combinations(extra):
    pytest.importorskip("pxr")
    stills = importlib.import_module("render_stills")
    with pytest.raises(SystemExit) as exit_info:
        stills.parse_args(["w.usdc", *extra])
    assert exit_info.value.code == 2


def test_pack_only_skips_stills_without_changing_defaults():
    pytest.importorskip("pxr")
    stills = importlib.import_module("render_stills")
    _, pack = stills.parse_args(["w.usdc", "--studio", "--pack-only"])
    _, studio = stills.parse_args(["w.usdc", "--studio"])
    assert pack.views == []
    assert "F03" in studio.views


def test_stale_photos_are_never_embedded(tmp_path):
    pytest.importorskip("pxr")
    image = pytest.importorskip("PIL.Image")
    preview = importlib.import_module("preview_fall")
    cameras = [{"key": "island"}]
    image.new("RGB", (32, 18)).save(tmp_path / "island.png")
    (tmp_path / "island.sha256").write_text("first\n", encoding="utf-8")
    assert 'id="photo0"' in next(preview.gallery(tmp_path, cameras, "first"))
    with pytest.raises(ValueError, match="Stale Cycles view"):
        list(preview.gallery(tmp_path, cameras, "second"))


def test_mounts_and_aim_reach_both_renderers(tmp_path):
    pytest.importorskip("pxr")
    world = importlib.import_module("world")
    bridge = importlib.import_module("layout_bridge")
    writer = world.WorldWriter(
        tmp_path / "light.usdc",
        1,
        {"goodvision:seed": 0, "goodvision:gitCommit": "test"},
    )
    writer.light(
        "spot",
        "task",
        410,
        "candela",
        position=(7, 9, 3),
        direction=(0, 3, -4),
        cone_deg=43,
        colour_temperature_k=3600,
    )
    (light,) = bridge.spots(writer.stage)
    assert light["pos"] == [7, 9, 3]
    assert light["aim"] == pytest.approx([0, 0.6, -0.8])
    assert (light["cd"], light["half"], light["temp"]) == (410, 43, 3600)


def test_viewer_rebuilds_when_a_render_is_missing(tmp_path, monkeypatch):
    produce = importlib.import_module("produce")
    folder = tmp_path / "xiangan-t1-0"
    stub = Pipeline(views=review.PRESETS)
    monkeypatch.setattr(produce, "_run", stub)

    def build(stills=True):
        stub.calls.clear()
        produce.clip(tmp_path, "xiangan-t1", 0, "demo", True, web=True, stills=stills)

    build()
    assert stub.steps[-2:] == ["render_stills.py", "preview_fall.py"]
    build()
    assert not stub.calls
    (folder / "stills/atrium.png").unlink()
    build()
    assert "render_stills.py" in stub.steps
    build(False)
    assert not list((folder / "stills").iterdir())
    assert "render_stills.py" not in stub.steps


def test_architecture_views_follow_f_and_face_the_correct_counter_rows():
    studio = importlib.import_module("studio_views")

    def views(x, y):
        return studio.cameras([{"name": "island_5_pod_wall", "pos": [x, y, 1.37]}])

    a, b = views(-90, 50), views(-83, 48)
    assert {"F01", "F02", "F03", "F04", "F05", "low"} <= a.keys()
    assert a["F02"]["aspect"] == pytest.approx(4 / 3)
    assert a["F04"]["eye"][0] < -90 < a["F05"]["eye"][0]
    assert a["F05"]["target"][0] < a["F05"]["eye"][0]
    assert a["low"]["eye"][2] == pytest.approx(0.65)
    for name, pose in a.items():
        assert pose["target"][2] == pose["eye"][2]
        assert pose["lens"] > 0
        for key in ("eye", "target"):
            x, y, z = pose[key]
            assert b[name][key] == pytest.approx([x + 7, y - 2, z])


def test_studio_track_preserves_camera_cut_and_rejects_bad_poses(tmp_path):
    import json

    studio = importlib.import_module("studio_views")
    path = tmp_path / "track.json"
    eye = [[-102, 2, 1.63], [0, 0, 0, 1], 54]
    low = [[-101.62, 52.3, 0.65], [0, 0, 0, 1], 66]
    frames = [eye] * 528 + [low] * 192
    path.write_text(json.dumps(frames), encoding="utf-8")
    assert studio.load_track(path)[527:529] == [eye, low]
    for invalid in (frames[:-1], [*frames[:-1], [low[0], [0, 0, 0, 0], 66]]):
        path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            studio.load_track(path)


def test_studio_review_rejects_incomparable_or_replaced_plates(tmp_path):
    import json
    import struct

    studio = importlib.import_module("studio_review")
    settings = dict(
        width=16,
        samples=6,
        exposure=0.6,
        blender="test",
        layout_sha256="base",
        cameras={key: {"aspect": 9 / 16} for key in studio.SURVEY_KEYS},
    )
    ref, original = tmp_path / "ref", tmp_path / "baseline"
    ref.mkdir()
    original.mkdir()
    blend = tmp_path / "F.blend"
    blend.write_bytes(b"example")
    review = dict(study=studio.digest(blend), details=[], views={}, images={})
    sources = {}
    for folder in (tmp_path, original):
        (folder / "cameras.json").write_text(json.dumps(settings), encoding="utf-8")
        for key in studio.SURVEY_KEYS:
            picture = folder / (key + ".png")
            picture.write_bytes(
                b"\x89PNG\r\n\x1a\n" + b"\0" * 8 + struct.pack(">II", 16, 9)
            )
            (folder / (key + ".sha256")).write_text("base", encoding="utf-8")
            review["images"][picture.relative_to(tmp_path).as_posix()] = studio.digest(
                picture
            )
            photo = ref / (key + ".webp")
            photo.write_bytes(b"reference")
            sources[key] = dict(
                source="https://example.com", sha256=studio.digest(photo)
            )
            review["views"][key] = [key, "</script>", "check"]
    (ref / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    (tmp_path / "review.json").write_text(json.dumps(review), encoding="utf-8")
    studio.build(tmp_path)
    body = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "__SURVEY__" not in body and body.count("</script>") == 1
    (tmp_path / "cameras.json").write_text(
        json.dumps(dict(settings, exposure=1.4)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="exposure"):
        studio.build(tmp_path)
    (tmp_path / "cameras.json").write_text(json.dumps(settings), encoding="utf-8")
    (original / "F02.png").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Changed render"):
        studio.build(tmp_path)


def test_f_side_pan_and_west_return_are_reproducible():
    studio = importlib.import_module("studio_views")

    def paths(x, y):
        return studio.inspection_paths(
            [dict(name="island_5_pod_wall", pos=[x, y, 1.37])]
        )

    a = paths(-90, 50)
    b = paths(-83, 48)
    pan = a["pan"]["poses"]
    assert len(pan) == 4 * a["pan"]["fps"] + 1
    assert pan[-1][0] == pytest.approx([-110.941146, 31.14983, 1.55])
    assert pan[0][0][0] - pan[-1][0][0] == pytest.approx(0.076)
    eave = a["eave"]["poses"]
    assert len(eave) == a["eave"]["fps"] * 3 + 1
    assert eave[-1][1][2] > eave[0][1][2] and eave[0][0] == eave[-1][0]
    assert eave[-1][1][2] - eave[0][1][2] < 0.01
    walk = a["self_service"]["poses"]
    assert len(walk) == 5 * a["self_service"]["fps"] + 1
    assert all(eye[0] < aim[0] and eye[2] > aim[2] for eye, aim, _ in walk)
    assert all(i[0][1] > j[0][1] for i, j in itertools.pairwise(walk))
    bridge = a["bridge"]["poses"]
    assert len(bridge) == 55 and a["bridge"]["fps"] == 12
    assert all(i[0][1] > j[0][1] for i, j in itertools.pairwise(bridge))
    assert bridge[18][0] == pytest.approx([9.667846, 107.820743, 4.936016])
    assert bridge[36][0][0] > 0 > bridge[-1][0][0]
    enquiry = a["enquiry"]["poses"]
    assert len(enquiry) == 4 * a["enquiry"]["fps"] + 1
    assert all(i[0][0] > j[0][0] for i, j in itertools.pairwise(enquiry))
    assert all(eye[1] > 69.46 > aim[1] for eye, aim, _ in enquiry)
    entrance = a["entrance"]["poses"]
    last = (len(entrance) - 1) / a["entrance"]["fps"]
    assert 35.5 + last < 40.38 < 35.5 + last + 1 / a["entrance"]["fps"]
    assert all(i[0][1] > j[0][1] for i, j in itertools.pairwise(entrance))
    assert all(eye[0] > aim[0] and eye[1] > aim[1] for eye, aim, _ in entrance)
    assert (
        entrance[0][0][1] - entrance[1][0][1] < entrance[-2][0][1] - entrance[-1][0][1]
    )
    assert entrance[42][0][1] > 67.45 > entrance[54][0][1]
    assert len({fov for _, _, fov in entrance}) == 1
    tilt = a["tilt_up"]["poses"]
    assert len(tilt) == 5 * a["tilt_up"]["fps"] + 1
    assert all(eye == tilt[0][0] for eye, _, _ in tilt)
    assert all(i[1][2] < j[1][2] for i, j in itertools.pairwise(tilt))
    yaw = [math.atan2(q[1] - p[1], q[0] - p[0]) for p, q, _ in tilt]
    assert abs(yaw[24] - yaw[0]) < 0.01
    assert yaw[60] - yaw[24] > 0.15
    loading = a["loading"]["poses"]
    assert len(loading) == 2 * a["loading"]["fps"] + 1
    assert all(i[0][1] > j[0][1] for i, j in itertools.pairwise(loading))
    assert loading[0][0][1] > 50 > loading[-1][0][1]
    assert len({fov for _, _, fov in loading}) == 1
    assert all(
        eye[0] < -90 < aim[0] and eye[1] < aim[1] and eye[2] > aim[2]
        for eye, aim, _ in loading
    )
    shell = a["shell"]["poses"]
    assert len(shell) == 6 * a["shell"]["fps"] + 1
    assert shell[0][0][0] < -90 < shell[-1][0][0]
    assert all(eye[1] > 82.9 > aim[1] for eye, aim, _ in shell)
    ledge = a["ledge"]["poses"]
    assert len(ledge) == a["ledge"]["fps"] * 4 + 1
    assert all(eye[0] > -108 and eye[1] < 89 and eye[2] > 7 for eye, _, _ in ledge)
    assert all(p[0][0] < q[0][0] for p, q in itertools.pairwise(ledge))
    kiosk = a["kiosk_pass"]
    assert len(kiosk["poses"]) == 37 and kiosk["fps"] == 12
    assert kiosk["aspect_y"] == 0.75 and 0 < kiosk["shift_y"] < 0.05
    assert kiosk["poses"][18][0] == pytest.approx([-109.610666, 40.674685, 1.853926])
    assert math.dist(kiosk["poses"][0][0], kiosk["poses"][-1][0]) == pytest.approx(1.8)
    roof = a["well_tilt"]
    track = roof["poses"]
    assert len(track) == 3.25 * roof["fps"] + 1
    assert all(
        eye == track[0][0] and aim[1] < eye[1] and eye[2] < aim[2]
        for eye, aim, _ in track
    )
    assert len({fov for _, _, fov in track}) == 1
    assert all(i[1][2] > j[1][2] for i, j in itertools.pairwise(track))
    turn = a["island_turn"]
    points = turn["poses"]
    assert len(points) == len(turn["rolls"]) == 3.5 * turn["fps"] + 1
    assert all(eye == points[0][0] for eye, _, _ in points)
    assert len({fov for _, _, fov in points}) == 1
    assert all(math.isfinite(r) and abs(r) < 0.1 for r in turn["rolls"])
    assert points[0][1][1] > points[0][0][1] > points[-1][1][1]
    assert all(math.dist(p[1], q[1]) < 0.05 for p, q in itertools.pairwise(points))
    assert len(a["ridge"]["poses"]) == 7
    court = a["court"]["poses"]
    assert len(court) == 16 * a["court"]["fps"]
    assert all(-45.2 < eye[0] < -38.79 and eye[2] == 1.67 for eye, _, _ in court[64:96])
    counter = a["counter"]["poses"]
    mid = 3 * a["counter"]["fps"]
    assert len(counter) == 2 * mid
    assert all(eye[0] < target[0] < -90 for eye, target, _ in counter[:mid])
    assert all(eye[0] > target[0] > -90 for eye, target, _ in counter[mid:])
    west = a["west"]["poses"]
    cut = 19 * a["west"]["fps"]
    assert len(west) == 30 * a["west"]["fps"]
    assert west[cut - 1][1][1] > west[cut - 1][0][1]
    assert west[cut][1][1] < west[cut][0][1]
    for key, route in a.items():
        for prev, new in zip(route["poses"], b[key]["poses"], strict=True):
            for n in (0, 1):
                x, y, h = prev[n]
                assert new[n] == pytest.approx([x + 7, y - 2, h])
            assert 0 < prev[2] == new[2] < 180


def test_f_cameras_stay_on_the_grid_when_the_island_head_moves():
    studio = importlib.import_module("studio_views")

    def views(head, core):
        parts = [
            {"name": "floor", "pos": [0, 69, -0.05]},
            {"name": "boat_spine", "pos": [0, 104, 17.7]},
            {"name": "column_0_2", "pos": [-90, 50, 9]},
            {"name": "island_5_pod_wall", "pos": [-90, core, 1.37]},
            {"name": "island_5_carpet_head", "pos": [-90, head, 0.01]},
            {"name": "island_5_desk_e_0", "pos": [-88.1, 54.85, 0.53]},
        ]
        return (
            review.cameras({"parts": parts}),
            studio.cameras(parts),
            studio.inspection_paths(parts),
        )

    assert views(50, 50) == views(49.45, 48.45)
