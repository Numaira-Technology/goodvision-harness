"""Build the offline Xiang'an walk from the simulation's static architecture."""

import argparse
import base64
import hashlib
import json
import random
import sys
import tarfile
import urllib.request
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import fetch_textures
import materials
import screen_content
from layouts import xiangan_t1
from lighting import light_hall
from variation import DEMO

THREE_URL = "https://registry.npmjs.org/three/-/three-0.180.0.tgz"
THREE_SHA = "ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144"


def three_js(out):
    archive = out / "three.tgz"
    if not archive.exists():
        with urllib.request.urlopen(THREE_URL, timeout=90) as response:
            archive.write_bytes(response.read())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != THREE_SHA:
        raise ValueError(f"Unexpected Three.js archive at {archive}")
    with tarfile.open(archive) as package:
        license_text = package.extractfile("package/LICENSE").read().decode()
        js = package.extractfile("package/build/three.cjs").read().decode()
    return f"/* {license_text} */\nconst THREE={{}}; (function(exports){{{js}}})(THREE);"


def png(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def scene_data(assets):
    scene = xiangan_t1.XiangAnScene()
    rng = random.Random(0)
    hall = scene.hall(rng)
    # Select the asset's illuminated variant only while building this presentation.
    island = xiangan_t1.ISLAND
    lit = replace(island, ring=replace(island.ring, lit=True))
    with patch.object(xiangan_t1, "ISLAND", lit):
        scene.build(hall, rng, DEMO)
    lights = light_hall(hall, random.Random("0-lights"), scene, DEMO)
    images = {}
    for part in hall.objects:
        mat = materials.MATERIALS[part["material"]]
        if "rgba" not in part:
            part["rgba"] = list(map(float, mat.rgba.split()))
        if screen := part.get("screen"):
            path = screen_content.image(assets / "screens", screen)
            if path.name not in images:
                images[path.name] = png(path)
            part["screen"] = [path.name, screen.get("u0", 0), screen.get("u1", 1)]
    floor = fetch_textures.fetch(assets / "textures")
    views = HERE.parent / "references/xiangan_t1/photo_views.json"
    return {
        "parts": hall.objects,
        "lamps": [light["pos"] for light in lights["luminaires"]],
        "images": images,
        "stone": png(floor / "floor_rgb.png"),
        "roughness": png(floor / "floor_roughness.png"),
        "views": {v["photo"]: v["pose"] for v in json.loads(views.read_text())["views"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/mujoco/xiangan-walk"))
    parser.add_argument("--assets", type=Path, default=Path("outputs/mujoco/assets"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    library = three_js(args.out)
    data = scene_data(args.assets)
    html = (HERE / "index.html").read_text()
    html = html.replace("/* ENGINE */", library).replace("/* VIEWER */", (HERE / "walk.js").read_text())
    target = args.out / "xiangan-t1.html"
    target.write_text(html.replace("/* SCENE */", json.dumps(data, separators=(",", ":"))))
    print(target, len(data["parts"]), "parts,", len(data["images"]), "screen textures")


if __name__ == "__main__":
    main()
