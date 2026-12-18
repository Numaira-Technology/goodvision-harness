"""Pack a world recording with every file it references into one .usdz.

    python package_world.py outputs/mujoco/<clip>/world.usdc --out t1.usdz

A recording names its textures by path into the shared asset folder, so
world.usdc alone loses them on another machine. The package opens anywhere
OpenUSD does (Blender, Isaac Sim, usdview) and needs none of our code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import world  # registers our USD schemas before any other pxr use
from pxr import Sdf, Usd, UsdUtils


def package(recording: Path, out: Path) -> Path:
    world.open_world(recording)  # refuses a recording of another schema version
    source = Sdf.AssetPath(str(recording))
    missing = UsdUtils.ComputeAllDependencies(source)[2]
    if missing:
        raise RuntimeError(
            f"{recording} references files that do not exist: {missing[:5]}. "
            "Record the world again so they do"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    # The packager warns once per texture while it rewrites their paths, yet
    # the package is complete (OpenUSD 26.11). Collect the warnings and check
    # the result below instead.
    quiet = UsdUtils.CoalescingDiagnosticDelegate()
    made = UsdUtils.CreateNewUsdzPackage(source, str(out))
    del quiet
    outside = unpacked(out) if made else ["the package itself"]
    if outside:
        out.unlink(missing_ok=True)
        raise RuntimeError(f"OpenUSD left out of {out}: {outside[:5]}")
    return out


def unpacked(usdz: Path) -> list[str]:
    """Asset paths in a package that do not resolve to a file inside it."""
    stage = Usd.Stage.Open(str(usdz))
    inside = f"{usdz.name}["
    return sorted(
        {
            value.path
            for prim in stage.Traverse()
            for attribute in prim.GetAttributes()
            if isinstance(value := attribute.Get(), Sdf.AssetPath)
            and value.path
            and inside not in value.resolvedPath
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path, help="world.usdc")
    parser.add_argument("--out", type=Path, required=True, help="the .usdz to write")
    args = parser.parse_args()
    print(package(args.recording, args.out))


if __name__ == "__main__":
    main()
