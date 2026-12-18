"""A packaged recording keeps its textures after the originals are gone."""

from __future__ import annotations

import importlib
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("pxr")
from PIL import Image

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
world = importlib.import_module("world")
package_world = importlib.import_module("package_world")
from pxr import Ar, Usd, UsdShade  # noqa: E402

META = {"goodvision:seed": 0, "goodvision:gitCommit": "test"}


def _recording(folder: Path, textures: Path) -> Path:
    textures.mkdir(parents=True)
    Image.new("RGB", (4, 4), (200, 30, 30)).save(textures / "floor_rgb.png")
    writer = world.WorldWriter(folder / "clip/world.usdc", 1, META)
    look = writer.material(
        "stone",
        (0.5, 0.5, 0.5),
        0.5,
        textures={"diffuseColor": textures / "floor_rgb.png"},
        texture_metres=1.0,
    )
    floor = writer.textured_box("/World/Layout", "floor", (0, 0, 0), (2, 2, 0.1))
    writer.bind(floor.GetPrim(), look)
    writer.label(floor.GetPrim(), "floor")
    return writer.save()


def test_a_package_opens_elsewhere_with_its_textures(tmp_path):
    recording = _recording(tmp_path / "made", tmp_path / "made/assets/textures")
    packed = package_world.package(recording, tmp_path / "out/t1.usdz")
    assert sorted(zipfile.ZipFile(packed).namelist())[-1] == "world.usdc"
    # Another machine: only the package survives.
    elsewhere = tmp_path / "elsewhere/t1.usdz"
    elsewhere.parent.mkdir()
    shutil.move(packed, elsewhere)
    shutil.rmtree(tmp_path / "made")

    assert package_world.unpacked(elsewhere) == []
    stage = Usd.Stage.Open(str(elsewhere))
    shader = next(
        UsdShade.Shader(p)
        for p in stage.Traverse()
        if p.GetAttribute("info:id").Get() == "UsdUVTexture"
    )
    file = shader.GetInput("file").Get()
    assert "t1.usdz[" in file.resolvedPath
    pixels = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(file.resolvedPath))
    assert pixels.GetBuffer()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_recording_with_a_missing_texture_is_not_packaged(tmp_path):
    recording = _recording(tmp_path / "made", tmp_path / "made/assets/textures")
    (tmp_path / "made/assets/textures/floor_rgb.png").unlink()
    out = tmp_path / "t1.usdz"
    with pytest.raises(RuntimeError, match=r"floor_rgb\.png.*Record the world again"):
        package_world.package(recording, out)
    assert not out.exists()
