"""Pack local meshes and recorded states for an offline WebGL viewer."""

import base64
import json
import os
import subprocess
from pathlib import Path

import trimesh
from cell import ROOT


def encode(arr, dt):
    return base64.b64encode(arr.astype(dt).tobytes()).decode()


def pack(js=None, template=None, dest=None):
    path = ROOT / "outputs"
    node = Path(os.environ.get("NODE_PATH", ROOT / "node_modules"))
    lic = (
        (node / "three/LICENSE").read_text(encoding="utf-8")
        + "\n"
        + (ROOT / "assets/LICENSE.PiPER").read_text(encoding="utf-8")
    )
    script = subprocess.check_output(
        [str(node / ".bin/esbuild"), "--bundle", "--minify", "--legal-comments=none"],
        cwd=ROOT,
        input=js or (ROOT / "viewer.js").read_text(encoding="utf-8"),
        text=True,
    )
    meshes = []
    for name in [
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "gripper_base",
        "link7",
        "link8",
    ]:
        mesh = trimesh.load(ROOT / "assets/meshes" / f"{name}.STL")
        if len(mesh.faces) > 4900:
            mesh = mesh.simplify_quadric_decimation(face_count=4900)
        meshes.append([encode(mesh.vertices, "<f4"), encode(mesh.faces, "<u2")])
    replay = json.loads((path / "replay.json").read_text(encoding="utf-8"))
    if [v["id"] for v in replay["clips"]] != [
        "nominal",
        "offset",
        "corrected",
        "slip",
    ] or len(replay["grid"]) != 36:
        raise ValueError("Generate demo with run.py --suite before packing.")
    original = json.loads((ROOT / "station.json").read_text(encoding="utf-8"))
    if replay["clips"][0]["settings"] != original or (
        original["shell_mm"],
        original["part_dx_mm"],
        original["base_mm"],
        original["pad_mu"],
        original["mass_g"],
    ) != ([96, 36, 100], 0, 120, 0.55, 100):
        raise ValueError("Default demo only. Use CSV and JSON for new dimensions.")
    data = json.dumps(
        dict(**replay, meshes=meshes), separators=(",", ":"), ensure_ascii=False
    ).replace("<", "\\u003c")
    html = (
        (template or (ROOT / "viewer.html").read_text(encoding="utf-8"))
        .replace("/*JS*/", script)
        .replace("/*JSON*/", data)
        .replace("<!--LICENSE-->", "<!--\n" + lic + "-->")
    )
    (dest or path / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    pack()
