import importlib.util
import json
import math
import shutil
import signal
import sys
import types
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom

source = Path(__file__).resolve().parent
outputs = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("trial", source / "run_spot.py")
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)
original = json.loads((source / "route.json").read_text())
initial_handler = signal.getsignal(signal.SIGINT)
outputs.mkdir(parents=True)


def module(name, **exports):
    if name not in sys.modules:
        obj = types.ModuleType(name)
        obj.__path__ = []
        sys.modules[name] = obj
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(module(parent), child, obj)
    obj = sys.modules[name]
    obj.__dict__.update(exports)
    return obj


class Robot:
    def __init__(self, position, orientation, **kw):
        self.robot = self
        self.x, self.y = position[:2]
        self.yaw = 2 * math.atan2(orientation[3], orientation[0])

    def initialize(self):
        pass

    def forward(self, dt, command):
        u, v, omega = command
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += dt * (c * u - s * v)
        self.y += dt * (s * u + c * v)
        self.yaw += dt * omega

    def get_world_pose(self):
        return (self.x, self.y, 0.48), (
            math.cos(self.yaw / 2),
            0.0,
            0.0,
            math.sin(self.yaw / 2),
        )


class World:
    def __init__(self, physics_dt, **kw):
        self.dt = physics_dt

    def reset(self):
        pass

    def play(self):
        pass

    def stop(self):
        pass

    def is_playing(self):
        return True

    def add_physics_callback(self, name, callback_fn):
        self.callback = callback_fn
        sim.callback = callback_fn

    def step(self, render):
        for _ in range(10):
            self.callback(self.dt)
        sim.tick += 1
        if case == "ctrl_c" and list(out_dir.glob("spot-*/spot-04-23.png")):
            signal.raise_signal(signal.SIGINT)


class Capturer:
    def set_capture_on_play(self, value):
        assert value is False

    def step(self, delta_time, pause_timeline, rt_subframes, wait_for_render):
        assert (
            delta_time == 0.0
            and not pause_timeline
            and rt_subframes > 0
            and wait_for_render
        )
        rig = UsdGeom.Xform(stage.GetPrimAtPath("/World/MeasuredBody"))
        xf = rig.GetLocalTransformation()
        self.eye = tuple(xf.Transform(Gf.Vec3d(*trial.MOUNT)))
        forward = xf.TransformDir(Gf.Vec3d(1, 0, 0.014))
        self.yaw = math.degrees(math.atan2(forward[1], forward[0]))
        self.frame_id = 1 if case == "frozen_clock" else sim.tick
        self.rendered = getattr(self, "rendered", 0) + 1
        if case == "startup_tick" and self.rendered == 1:
            sim.callback(0.002)


class Annotator:
    def __init__(self, kind):
        self.kind = kind

    def attach(self, product):
        assert product == ["fake-product"]

    def detach(self):
        pass

    def get_data(self):
        if self.kind == "ReferenceTime":
            if case == "missing_clock" or (case == "delayed" and renderer.rendered < 6):
                return {}
            return dict(
                referenceTimeNumerator=renderer.frame_id, referenceTimeDenominator=50
            )
        if case == "empty_rgb":
            return np.zeros(0, dtype=np.uint8)
        level = 25 if case == "calibrate" and renderer.rendered < 6 else 115
        pixels = np.full((540, 960, 4), level, dtype=np.uint8)
        values = [*renderer.eye, renderer.yaw]
        if case == "frozen_rgb" or (
            case == "transient_stale_rgb" and renderer.rendered < 8
        ):
            values = [0.0] * 4
        pixels[0, :32, 0] = np.frombuffer(
            np.array(values, dtype="<f8").tobytes(), dtype=np.uint8
        )
        return pixels


class App:
    def __init__(self, cfg):
        assert cfg["headless"] and cfg["fast_shutdown"] is False
        signal.signal(signal.SIGINT, lambda s, f: sys.exit(0))
        if case == "startup_interrupt":
            signal.raise_signal(signal.SIGINT)

    def is_running(self):
        return True

    def close(self):
        (report,) = out_dir.glob("spot-*/result.json")
        assert json.loads(report.read_text())["status"] != "running"
        if case == "close_interrupt":
            raise KeyboardInterrupt()


module("isaacsim", SimulationApp=App)
module("isaacsim.core.api", World=World)
module(
    "isaacsim.core.utils.stage",
    open_stage=lambda p: Path(p).is_file(),
    get_current_stage=lambda: stage,
)
module("isaacsim.robot.policy.examples.robots", SpotFlatTerrainPolicy=Robot)
module("isaacsim.storage.native", get_assets_root_path=lambda: "simulated-assets")
module(
    "omni.timeline",
    get_timeline_interface=lambda: types.SimpleNamespace(set_end_time=lambda t: None),
)
rep = module(
    "omni.replicator.core",
    create=types.SimpleNamespace(
        render_product=lambda *a: types.SimpleNamespace(path="fake-product")
    ),
    AnnotatorRegistry=types.SimpleNamespace(
        get_annotator=lambda kind, **k: Annotator(kind)
    ),
)

expected = {
    "startup_tick": ("passed", 0, 3),
    "normal": ("passed", 0, 3),
    "shifted": ("passed", 0, 3),
    "fractional": ("passed", 0, 3),
    "frozen_clock": ("failed", 1, 0),
    "missing_clock": ("failed", 1, 0),
    "empty_rgb": ("failed", 1, 0),
    "frozen_rgb": ("failed", 1, 1),
    "delayed": ("passed", 0, 3),
    "transient_stale_rgb": ("passed", 0, 3),
    "calibrate": ("passed", 0, 3),
    "bad_bounds": ("failed", 1, 0),
    "bad_order": ("failed", 1, 0),
    "stationary": ("passed", 0, 3),
    "ctrl_c": ("interrupted", 130, 1),
    "startup_interrupt": ("interrupted", 130, 0),
    "close_interrupt": ("interrupted", 130, 3),
    "exit_zero": ("interrupted", 130, 0),
    "exit_error": ("failed", 1, 0),
}
for case, (status, code, count) in expected.items():
    root = outputs / case
    root.mkdir()
    route = json.loads(json.dumps(original))
    if case in ("shifted", "fractional"):
        shift = 60 if case == "shifted" else 0.125
        for key in route["waypoints"]:
            key["video_s"] += shift
        route["start_video_s"] += shift
        route["end_video_s"] += shift
    if case == "bad_bounds":
        route["start_video_s"] -= 60
    if case == "bad_order":
        route["waypoints"][1]["video_s"] = route["waypoints"][0]["video_s"]
    if case == "stationary":
        for key in route["waypoints"]:
            key.update({k: route["waypoints"][0][k] for k in ("x", "y", "yaw_deg")})
    (root / "route.json").write_text(json.dumps(route))
    shutil.copyfile(source / route["scene"], root / route["scene"])
    trial.ROOT = root
    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str(source / route["scene"])))
    sim = types.SimpleNamespace(tick=0)
    renderer = rep.orchestrator = Capturer()
    out_dir = root / "trials"
    with patch.object(sys, "argv", ["run_spot.py", "--headless"]):
        if case in ("exit_zero", "exit_error"):
            with patch.object(
                trial, "run", side_effect=SystemExit(0 if case == "exit_zero" else 2)
            ):
                actual_code = trial.main()
        else:
            actual_code = trial.main()
    (folder,) = out_dir.iterdir()
    result = json.loads((folder / "result.json").read_text())
    captures = result["captures"]
    files = sorted(folder.glob("*.png"))
    assert not (folder / "result.tmp").exists()
    assert (result["status"], actual_code, len(files), len(captures)) == (
        status,
        code,
        count,
        count,
    ), (case, result)
    assert signal.getsignal(signal.SIGINT) == initial_handler
    if case in ("missing_clock", "empty_rgb", "frozen_rgb", "frozen_clock"):
        assert "fresh RGB" in result["reason"]
    if case == "calibrate":
        assert len(result["lighting"]["calibration"]) >= 3
    if count:
        stamps = [c["video_s"] for c in captures]
        ref_times = [Fraction(c["render_reference_time"]) for c in captures]
        assert all(a < b for a, b in pairwise(ref_times))
        for capture in captures:
            with Image.open(folder / capture["image"]) as img:
                pixels = np.asarray(img)
            values = np.frombuffer(pixels[0, :32, 0].tobytes(), dtype="<f8")
            if case not in ("frozen_rgb", "transient_stale_rgb"):
                assert np.allclose(
                    values, [*capture["eye_xyz_m"], capture["eye_yaw_deg"]]
                )
        if status == "passed":
            assert stamps == list(trial.checkpoint_times(route))
            if case != "stationary":
                distance = math.dist(
                    captures[0]["eye_xyz_m"], captures[-1]["eye_xyz_m"]
                )
                assert distance > 5, distance
        if case in ("normal", "shifted", "fractional"):
            sec = "05" if case == "shifted" else "04"
            frac = ".125" if case == "fractional" else ""
            assert [f.name for f in files] == [
                f"spot-{sec}-{s}{frac}.png" for s in (23, 33, 43)
            ]
    print(f"OK {case}: {status}, exit {actual_code}, {count} captures")
print(f"Passed {len(expected)} cases")
