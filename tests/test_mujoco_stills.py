"""One set of cameras, lights and source checks for the two Xiang'an renderers."""

import importlib
import math
import sys
from pathlib import Path

import pytest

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


def test_stale_photos_are_never_embedded(tmp_path):
    pytest.importorskip("pxr")
    image = pytest.importorskip("PIL.Image")
    preview = importlib.import_module("preview_fall")
    cameras = [{"key": "island"}]
    image.new("RGB", (32, 18)).save(tmp_path / "island.png")
    (tmp_path / "island.sha256").write_text("first\n")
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
    calls = []

    def mock_pipeline(step, *args):
        calls.append(step)
        if step == "scenario.py":
            folder.mkdir(exist_ok=True)
            (folder / "scene.json").write_text('{"events": [], "variation": {}}')
            (folder / "layout.json").write_text("{}")
        elif step == "record_world.py":
            (folder / "world.usdc").touch()
            (folder / "go1").mkdir(exist_ok=True)
            for name in ("robot-trace.csv", "walk.json"):
                (folder / "go1" / name).touch()
        elif step == "render_route.py":
            (folder / "run").mkdir(exist_ok=True)
            for name in ("labels.json", "result.json"):
                (folder / "run" / name).write_text("{}")
        elif step == "render_stills.py":
            assert args == (folder / "world.usdc", "--views", *review.PRESETS)
            (folder / "stills").mkdir(exist_ok=True)
            for name in review.PRESETS:
                for ext in ("png", "sha256"):
                    (folder / "stills" / f"{name}.{ext}").touch()
        else:
            assert step == "preview_fall.py"
            if "--stills" in args:
                assert args[-1] == folder / "stills"
                assert calls[-2] == "render_stills.py"
            (folder / "web").mkdir(exist_ok=True)
            for name in ("track.json", "layout.json", "replay.html"):
                (folder / "web" / name).touch()

    monkeypatch.setattr(produce, "_run", mock_pipeline)

    def build(stills=True):
        calls.clear()
        produce.clip(tmp_path, "xiangan-t1", 0, "demo", True, web=True, stills=stills)

    build()
    assert calls[-2:] == ["render_stills.py", "preview_fall.py"]
    build()
    assert not calls
    (folder / "stills/atrium.png").unlink()
    build()
    assert "render_stills.py" in calls
    build(False)
    assert not list((folder / "stills").iterdir())
    assert "render_stills.py" not in calls
