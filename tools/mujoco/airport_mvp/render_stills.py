"""Path-trace the recorded architecture with Blender Cycles. No .blend input."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import layout_bridge
import review_views
import world

BLENDER = "outputs/mujoco/assets/blender/Blender.app/Contents/MacOS/Blender"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("--blender", default=shutil.which("blender") or BLENDER)
    parser.add_argument("--views", nargs="+", default=["island", "atrium", "counter"])
    parser.add_argument("--width", type=int, default=2304)
    parser.add_argument("--samples", type=int, default=72)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    out = args.out or args.world.parent / "stills"
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.world.read_bytes()).hexdigest()
    scene, images = layout_bridge.web_layout(world.open_world(args.world))
    scene["cameras"] = {v["key"]: v for v in review_views.cameras(scene)}
    scene.update(
        images=images,
        width=args.width,
        samples=args.samples,
        views=args.views,
        cpu=args.cpu,
    )
    if not set(args.views) <= scene["cameras"].keys():
        parser.error(f"Use views from {list(scene['cameras'])}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        job = Path(tmp) / "render.json"
        job.write_text(json.dumps(scene))
        subprocess.run(
            [
                args.blender,
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).with_name("cycles_scene.py")),
                "--",
                str(job.resolve()),
            ],
            check=True,
        )
        if hashlib.sha256(args.world.read_bytes()).hexdigest() != digest:
            raise RuntimeError("USD changed while rendering")
        for name in args.views:
            path = Path(tmp) / f"{name}.png"
            path.replace(out / path.name)
            (out / f"{name}.sha256").write_text(digest + "\n")


if __name__ == "__main__":
    main()
