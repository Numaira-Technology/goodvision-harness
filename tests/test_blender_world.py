"""Blender Cycles must render the world recording with its materials and people.

Needs the `sim` extra and Blender from fetch_blender.py; skips without it
(the CI runner has no Blender). Renders one tiny frame: the point is what the
adapter adds to Blender's USD import, not the picture.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pxr")

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
fetch_blender = importlib.import_module("fetch_blender")
generator = importlib.import_module("generate_terminal")
record_world = importlib.import_module("record_world")
people = importlib.import_module("people")
world = importlib.import_module("world")

from pxr import UsdShade  # noqa: E402

BLENDER = Path(__file__).resolve().parents[1] / "outputs/mujoco/assets/blender"


def test_cycles_binds_every_material_and_carries_every_proxy(tmp_path: Path) -> None:
    if not fetch_blender.is_complete(BLENDER):
        pytest.skip("run tools/mujoco/airport_mvp/fetch_blender.py to test Blender")
    out = tmp_path / "terminal-0"
    generator.generate(out, seed=0, max_seconds=4.0, events=())
    path = record_world.record(out)
    run = subprocess.run(
        [
            str(fetch_blender.binary(BLENDER)),
            "-b",
            "--factory-startup",
            "-P",
            str(TOOL / "world_blender.py"),
            "--",
            str(path),
            "--out",
            str(tmp_path / "cycles"),
            "--times",
            "2.0",
            "--width",
            "64",
            "--height",
            "36",
            "--samples",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    report = json.loads((tmp_path / "cycles" / "cycles.json").read_text())

    stage = world.open_world(path)
    layout = len(stage.GetPrimAtPath("/World/Layout").GetChildren())
    persons = len(stage.GetPrimAtPath("/World/People").GetChildren())
    proxies = persons * len(people.PROXIES)
    assert report["materials_bound"] == layout + proxies, (
        "Blender's importer leaves primitive shapes without their material; "
        "world_blender._bind_materials must bind every one"
    )
    assert report["proxies_parented"] == proxies, (
        "rigidly bound proxies must follow their bone; see "
        "world_blender._parent_proxies"
    )
    dome = stage.GetPrimAtPath("/World/Lights/sky")
    sky_lux = dome.GetAttribute("goodvision:photometric:intensity").Get()
    assert report["sky_lux"] == pytest.approx(sky_lux, rel=1e-3), (
        f"Cycles' sky gives {report['sky_lux']} lx, the recording {sky_lux} lx; "
        "world_blender._lights must set the background's colour and strength"
    )
    looks = {}
    for look in stage.GetPrimAtPath("/World/Looks").GetChildren():
        opacity = UsdShade.Shader(look.GetChild("Surface")).GetInput("opacity")
        if opacity and opacity.Get() < 1:
            looks[look.GetName()] = pytest.approx(opacity.Get(), abs=1e-4)
    assert looks, "the test world should have glass"
    assert report["translucent"] == looks, (
        "Blender's USD importer drops opacity, so glass renders opaque; "
        "world_blender._apply_opacity must set every material's Alpha"
    )
    assert (tmp_path / "cycles" / "t0002.000.png").exists()
    for frame in report["frames"]:
        assert 2000 <= frame["white_balance_k"] <= 12000, (
            f"auto white balance gave {frame['white_balance_k']} K; "
            "world_blender._grey_world_k should estimate the scene's light"
        )
