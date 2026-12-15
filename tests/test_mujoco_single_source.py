"""A scene edit must reach all consumers and invalidate previous output."""

import importlib
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
produce = importlib.import_module("produce")
assets = importlib.import_module("assets")
hall = importlib.import_module("hall")


def test_resume_checks_assets_and_requested_outputs(tmp_path, monkeypatch):
    tools = tmp_path / "tool"
    tools.mkdir()
    monkeypatch.setattr(produce, "TOOL", tools)
    source = tools / "island.py"
    source.write_text("radius = 2", encoding="utf-8")
    output = tmp_path / "out"
    folder = output / "xiangan-t1-0"
    calls = []

    def run(step, *args):
        calls.append(step)
        if step == "scenario.py":
            build = args[args.index("--out") + 1]
            (build / "scene.json").write_text(
                '{"events":[],"variation":{}}', encoding="utf-8"
            )
            for name in ("layout.json", "people.json", "events.json", "route.json"):
                (build / name).write_text("{}", encoding="utf-8")
        elif step == "record_world.py":
            build, flag = args
            assert flag == "--go1"
            (build / "go1").mkdir()
            for name in ("world.usdc", "go1/robot-trace.csv", "go1/walk.json"):
                (build / name).touch()
        elif step == "preview_fall.py":
            world, *_, web = args
            assert world.name == "world.usdc" and web == world.parent / "web"
            web.mkdir()
            for name in ("track.json", "replay.html", "layout.json"):
                (web / name).touch()
        else:
            assert step == "render_route.py"
            world, flag, run_dir, *rest = args
            assert flag == "--out" and run_dir == world.parent / "run"
            assert rest == ["--sensor", world.parent / "scene.json", "--labels-only"]
            run_dir.mkdir()
            (run_dir / "result.json").write_text("{}", encoding="utf-8")
            (run_dir / "labels.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(produce, "_run", run)

    def build():
        calls.clear()
        return produce.clip(output, "xiangan-t1", 0, "demo", True, True)

    first = build()
    assert first["clip"] is None
    assert (output / first["viewer"]).is_file()
    assert first == build() and not calls
    source.write_text("radius = 3", encoding="utf-8")
    assert build()["build_sha256"] != first["build_sha256"]
    assert calls == [
        "scenario.py",
        "record_world.py",
        "preview_fall.py",
        "render_route.py",
    ]
    (folder / "web/replay.html").unlink()
    build()
    assert "preview_fall.py" in calls
    # A later build without the viewer must not leave the old one in place.
    assert produce.clip(output, "xiangan-t1", 0, "demo", True)["viewer"] is None
    assert not (folder / "web/replay.html").exists()


def test_moving_one_island_moves_visuals_and_contacts(tmp_path):
    pytest.importorskip("pxr")
    mujoco = pytest.importorskip("mujoco")
    bridge = importlib.import_module("layout_bridge")
    recorder = importlib.import_module("record_world")
    world = importlib.import_module("world")
    h = hall.Hall()
    h.box("floor", (0, 0, -0.1), (100, 100, 0.1), "stone_floor", cls="floor")
    spec = assets.CheckinIsland(ring=assets.Ring(lit=True))
    for k, x in enumerate((12, 45)):
        assets.checkin_island(h, k, assets.Pose(x, 4), spec, assets.IslandLooks(), "F")
    writer = world.WorldWriter(
        tmp_path / "two.usdc", 1, {"goodvision:seed": 1, "goodvision:gitCommit": "test"}
    )
    recorder._layout(writer, {"objects": h.objects}, recorder.Looks(writer, None))
    data, _ = bridge.web_layout(writer.stage)
    by_name = {p["name"]: p for p in data["parts"]}
    assert len(by_name) == len(h.objects)
    model_spec = mujoco.MjSpec()
    names = bridge.add_obstacles(model_spec, writer.stage)
    model = model_spec.compile()
    assert set(names.values()) == {p["id"] for p in data["parts"] if p["obstacle"]}
    for name in (
        "desk_e_0",
        "roller_e_0_0",
        "pod_panel_0",
        "pod_screen_0",
        "kiosk_0",
        "welcome_e_0",
        "ring_0",
    ):
        left, right = (by_name[f"island_{k}_{name}"] for k in (0, 1))
        assert right["pos"][0] - left["pos"][0] == pytest.approx(33)
        if right["obstacle"]:
            geom = model.geom("layout_" + right["name"])
            assert geom.user[0] == right["id"]
            assert list(geom.pos) == pytest.approx(right["pos"])
    assert len(spec.row(-1)) == 12
    assert len(spec.row(1)) == 11
