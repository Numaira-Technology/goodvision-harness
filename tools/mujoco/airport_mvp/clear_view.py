"""Export an occlusion control next to a recorded T1 world.

Remove only the E/F pier or the west arc of the information counter.
Reuse the original motion, camera, textures and baked indirect light.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import world  # register the scene schemas before importing pxr
from pxr import Sdf


def clear_view(source: Path, fixture: str) -> Path:
    out = source.with_name(f"{source.stem}-without-{fixture}.usdc")
    if out.exists():
        raise FileExistsError(out)
    stage = world.open_world(source)
    layout = stage.GetPrimAtPath("/World/Layout")
    if fixture == "pillar":
        pier = layout.GetChild("aisle_support_EF")
        remove = {pier.GetPath()} if pier else set()
    elif fixture == "counter":
        parts = ("enquiry_plinth_0_", "enquiry_shell_0_", "enquiry_cap_0_")
        remove = {
            p.GetPath() for p in layout.GetChildren() if p.GetName().startswith(parts)
        }
    else:
        raise ValueError(f"Unknown fixture: {fixture}")
    if not remove:
        raise ValueError(f"No {fixture} in {source}")
    colliders = stage.GetPrimAtPath("/World/Colliders")
    if colliders:
        remove |= {
            p.GetPath()
            for p in colliders.GetChildren()
            if world.collider_entity(p) in remove
        }

    # Edit an anonymous layer so cached stages and the input file stay intact.
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(stage.GetRootLayer())
    edit = Sdf.BatchNamespaceEdit()
    for path in sorted(remove):
        edit.Add(path, Sdf.Path.emptyPath)
    if not layer.Apply(edit):
        raise ValueError(f"Failed to remove {fixture}")
    metadata = dict(layer.customLayerData)
    metadata["goodvision:removedFixture"] = fixture
    metadata.pop("goodvision:layoutSHA256", None)
    layer.customLayerData = metadata
    if not layer.Export(str(out)):
        raise OSError(f"Failed to write {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("fixture", choices=("pillar", "counter"))
    args = parser.parse_args()
    print(clear_view(args.world, args.fixture))
