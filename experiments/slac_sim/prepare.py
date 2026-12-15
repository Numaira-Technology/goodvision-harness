"""Build local display meshes from pinned, verified public model sources."""

import argparse
import base64
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from cell import ROOT
from compare.source import extract, fp, here, models, verify


def fetch(row):
    repo, revision = models[row["id"]][1:3]
    prefix = f"https://github.com/{repo}/blob/{revision}/"
    upstream = row["source"].removeprefix(prefix)
    base = fp(row["id"]).resolve()
    target = (base / row["file"]).resolve()
    if not row["source"].startswith(prefix) or not target.is_relative_to(base):
        raise ValueError(f"Invalid model path: {row['file']}")
    if target.is_file():
        if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Local model differs from manifest: {target}")
        return
    url = f"https://raw.githubusercontent.com/{repo}/{revision}/{upstream}"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=35) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {url}")
    target.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, target)


def display_mesh(path):
    import trimesh

    mesh = trimesh.load(path)
    if len(mesh.faces) > 4100:
        mesh = mesh.simplify_quadric_decimation(face_count=4100)
    if mesh.faces.max() >= 65536:
        raise ValueError(f"Display mesh indices exceed uint16: {path}")
    return [
        base64.b64encode(a.astype(dtype).tobytes()).decode("ascii")
        for a, dtype in ((mesh.vertices, "<f4"), (mesh.faces, "<u2"))
    ]


def build():
    meshes = {
        k: [display_mesh(fp(k) / name) for name in extract(k)["files"]] for k in models
    }
    fingers = [
        display_mesh(fp("piper") / "meshes" / (name + ".STL"))
        for name in ("gripper_base", "link7", "link8")
    ]
    (here / "meshes.json").write_text(json.dumps(meshes), encoding="utf-8")
    (ROOT / "live-mesh.json").write_text(json.dumps(fingers), encoding="utf-8")
    notices = [
        ROOT / "node_modules/three/LICENSE",
        ROOT / "assets/LICENSE.PiPER",
        fp("elite") / "LICENSE",
    ]
    (here / "credits.txt").write_text(
        "\n".join(p.read_text(encoding="utf-8") for p in notices), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="verify locally provisioned files only"
    )
    parser.add_argument(
        "--models-only", action="store_true", help="skip rendering assets"
    )
    args = parser.parse_args()
    if not args.offline:
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(
                pool.map(
                    fetch,
                    json.loads((here / "checksums.json").read_text(encoding="utf-8")),
                )
            )
    verify()
    if not args.models_only:
        build()
    print("Models verified.")
