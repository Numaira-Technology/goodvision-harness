"""Package one animated traveler for an external USD stage, e.g. Isaac Sim."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import world
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


def export(
    scene: Path, actor: str, out: Path, start: float = 0.0, end: float | None = None
):
    if not Sdf.Path.IsValidIdentifier(actor) or out.suffix != ".usdz":
        raise ValueError("Pass a person name and a .usdz destination")
    stage = Usd.Stage.Open(str(scene))
    path = Sdf.Path("/World/People").AppendChild(actor)
    look = stage.GetPrimAtPath(path.AppendChild("Appearance"))
    if not look:
        raise ValueError(f"{actor}: no skinned appearance in {scene}")
    begin = round(world.code(start))
    stop = round(world.code(end) if end is not None else stage.GetEndTimeCode())
    if not 0 <= begin < stop <= stage.GetEndTimeCode():
        raise ValueError("Select a non-empty time interval inside this recording")

    # Keep material bindings inside the default prim, without the terminal,
    # camera or annotation proxies. Flatten resolves shared mesh and motion refs.
    mask = Usd.StagePopulationMask()
    mask.Add(look.GetPath())
    mask.Add(path.AppendChild("Skeleton"))
    for mesh in look.GetChildren():
        mask.Add(world.bound_look(mesh).GetPath())
    subset = Usd.Stage.OpenMasked(stage.GetRootLayer(), mask)
    layer = subset.Flatten(False)
    asset = Usd.Stage.Open(layer)
    asset.SetStartTimeCode(0)
    asset.SetEndTimeCode(stop - begin)
    asset.SetFramesPerSecond(world.TIME_CODES_PER_SECOND)
    layer.customLayerData = {}
    layer.comment = (scene.parent / "avatars" / "LICENSE.md").read_text(
        encoding="utf-8"
    )
    UsdGeom.Imageable(asset.GetPrimAtPath(look.GetPath())).GetPurposeAttr().Clear()
    # Some DCC importers round fractional keys on retimed shared walk cycles.
    # Resample the resolved pose and root on the original 50 Hz control clock.
    root = stage.GetPrimAtPath(path)
    p = UsdGeom.Xformable(root).GetOrderedXformOps()[0].Get(begin)
    origin = Gf.Vec3d(p[0], p[1], 0.0)
    for prim in (root, root.GetChild("Skeleton").GetChild("Motion")):
        for attr in prim.GetAttributes():
            if not attr.GetNumTimeSamples():
                continue
            dest = asset.GetAttributeAtPath(attr.GetPath())
            dest.Clear()
            for time in range(begin, stop + 1):
                value = attr.Get(time)
                if attr.GetName() == "xformOp:translate":
                    value -= origin
                if time == begin:
                    # Show the first frame even before the player starts.
                    dest.Set(value)
                dest.Set(value, time - begin)

    # Engines that support opacity maps can resolve finer wisps than the
    # silhouette used by MuJoCo. Only the hair carries an alpha channel.
    hair = asset.GetPrimAtPath(look.GetPath().AppendChild("opacity"))
    if hair:
        mat = world.bound_look(hair).GetPrim()
        alpha = UsdShade.Shader(mat.GetChild("diffuseColorTexture")).CreateOutput(
            "a", Sdf.ValueTypeNames.Float
        )
        surface = UsdShade.Shader(mat.GetChild("Surface"))
        surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(alpha)

    textures = {}
    for shader in asset.Traverse():
        tex = shader.GetAttribute("inputs:file")
        if not tex:
            continue
        resolved = tex.Get().resolvedPath
        if not resolved:
            raise FileNotFoundError(f"Missing texture {tex.Get()}")
        key = "textures/" + Path(resolved).name
        textures[key] = resolved
        tex.Set(Sdf.AssetPath(key))

    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        usd = Path(folder) / "traveler.usdc"
        layer.Export(str(usd))
        package = Path(folder) / "traveler.usdz"
        with Sdf.ZipFileWriter.CreateNew(str(package)) as archive:
            archive.AddFile(str(usd), usd.name)
            for name, source in textures.items():
                archive.AddFile(source, name)
        package.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("actor")
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=float, default=0.0, help="seconds")
    parser.add_argument("--end", type=float, help="seconds")
    export(**vars(parser.parse_args()))
