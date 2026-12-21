"""Build the offline Three.js motion comparison with existing terminal assets."""

import argparse
import base64
import html
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from preview_fall import WEB, three_archive, three_script
from render_stills import BLENDER

ASSETS = Path("outputs/mujoco/assets/rocketbox")


def texture(name):
    with Image.open(ASSETS / f"{name}_color.tga") as src:
        alpha = name.endswith("_opacity")
        bitmap = src.convert("RGBA" if alpha else "RGB")
        bitmap.thumbnail((1024, 1024))
        fmt = "png" if alpha else "jpeg"
        output = io.BytesIO()
        bitmap.save(output, fmt, quality=94)
        encoded = base64.b64encode(output.getvalue()).decode()
        return f"data:image/{fmt};base64,{encoded}"


def character(path):
    with np.load(path) as data:
        if not np.allclose(data["weights"].sum(axis=1), 1):
            raise ValueError(f"{path}: unweighted vertex, check the FBX skin")
        materials = data["materials"].tolist()
        slots = data["slots"].ravel()
        # The FBX shares positions at UV seams. Expand only after computing
        # smooth normals in the browser, in the original triangle order.
        result = {
            key: data[key].tolist()
            for key in ("parents", "bones", "distance", "handle", "joints", "tri")
        }
        for key in ("uv", "poses", "bind_xyz", "rest", "weights", "phones"):
            result[key] = data[key].astype(float).round(6).tolist()
        result["textures"] = [texture(n) for n in materials]
        result["sizes"] = (np.bincount(slots, minlength=len(materials)) * 3).tolist()
        result["order"] = np.argsort(slots, kind="stable").tolist()
        return result


def build(folder, out):
    cast = {p.stem: character(p) for p in sorted(folder.glob("*.npz"))}
    template = (WEB / "motion.html").read_text()
    source = (WEB / "passenger.js").read_text() + (WEB / "motion.js").read_text()
    page = (
        template.replace("/* THREE */", three_script(three_archive()))
        .replace(
            "/* CAST */",
            json.dumps(
                cast, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ),
        )
        .replace("/* MOTION */", source)
        .replace("/* LICENSE */", html.escape((ASSETS / "LICENSE.md").read_text()))
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/mujoco/reports/motion/index.html")
    )
    parser.add_argument("--blender", default=shutil.which("blender") or BLENDER)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            [
                args.blender,
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(WEB.parent / "terminal_people.py"),
                "--",
                "--motion-study",
                directory,
            ],
            check=True,
        )
        build(Path(directory), args.out)


if __name__ == "__main__":
    main()
