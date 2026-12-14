"""Bake the selected MIT Rocketbox people once, using headless Blender 4.5."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

# Blender --python does not add the script's directory to the module path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from travelers.assets import LICENSE_SHA, MODELS, SOURCE, archive, files


def make_cast(people: Path, cast: Path, seed: int):
    """Balance the roster across roles. Keep labels and motion in the scenario."""
    actors = json.loads(people.read_text(encoding="utf-8"))["actors"]
    file = Path(__file__).parent / "travelers" / "roster.json"
    roster = json.loads(file.read_text(encoding="utf-8"))
    random.Random(seed).shuffle(roster)
    roles = {}
    for actor in actors:
        if (actor.get("event") or {}).get("type") in {None, "fall"}:
            roles[actor["name"]] = roster[len(roles) % len(roster)]
    cast.parent.mkdir(parents=True, exist_ok=True)
    # A human may already have edited the assignments and activities.
    with cast.open("x", encoding="utf-8") as out:
        json.dump(roles, out, indent=2)
        out.write("\n")


def _xyz(points):
    # Blender +X is the actor's left, -Y is forward.
    return np.array([(-v.y, v.x, v.z) for v in points], dtype="f4")


def _extract(file: Path):
    import bpy

    if not bpy.app.background:
        raise RuntimeError("Run this importer in background mode with blender -b")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(file), use_anim=False, use_image_search=False)
    scene = bpy.context.scene
    (rig,) = [o for o in scene.objects if o.type == "ARMATURE"]
    (body,) = [o for o in scene.objects if o.type == "MESH"]
    mesh = body.data
    mesh.calc_loop_triangles()
    bones = rig.data.bones
    pivots = _xyz(rig.matrix_world @ b.head_local for b in bones)
    xyz = _xyz(body.matrix_world @ v.co for v in mesh.vertices)
    index = [bones.find(g.name) for g in body.vertex_groups]
    ids = np.zeros((len(xyz), 4), dtype=np.int32)
    weights = np.zeros_like(ids, dtype="f4")
    for v in mesh.vertices:
        for i, g in enumerate(sorted(v.groups, key=lambda g: -g.weight)[:4]):
            ids[v.index, i] = index[g.group]
            weights[v.index, i] = g.weight
    # Some FBX files have loose vertices that are not part of any triangle.
    vi = np.array([loop.vertex_index for loop in mesh.loops], dtype=np.int32)
    if np.min(ids[vi]) < 0 or np.any(weights[vi].sum(1) == 0):
        raise ValueError(f"{file}: missing skin influences")
    # Preserve UV splits: one geometric vertex can have several texture coordinates.
    triangles = list(mesh.loop_triangles)
    corners = np.array([t.loops[:] for t in triangles], dtype=np.int32)
    uv = mesh.uv_layers.active.data
    return dict(
        names=np.array([b.name.split(" ", 1)[-1] for b in bones]),
        pivots=pivots,
        xyz=xyz,
        ids=ids,
        weights=weights,
        vi=vi,
        uv=np.array([entry.uv[:] for entry in uv], dtype="f4"),
        faces=corners,
        materials=np.array([m.name for m in mesh.materials]),
        groups=np.array([t.material_index for t in triangles], dtype=np.int32),
    )


def fetch(cast: Path, source: Path | None = None):
    def read(name):
        if source is not None:
            return (source / name).read_bytes()
        with urllib.request.urlopen(SOURCE + name, timeout=90) as reply:
            return reply.read()

    folder = cast.parent / "avatars"
    folder.mkdir(exist_ok=True)
    roles = json.loads(cast.read_text(encoding="utf-8"))
    license_file = folder / "LICENSE.md"
    license_text = (
        license_file.read_bytes() if license_file.is_file() else read("LICENSE.md")
    )
    if hashlib.sha256(license_text).hexdigest() != LICENSE_SHA:
        raise ValueError("Rocketbox licence changed")
    if not license_file.is_file():
        license_file.write_bytes(license_text)
    for model in sorted({r["model"] for r in roles.values()}):
        out = folder / archive(model)
        if out.exists():
            continue
        data, *textures = [read(name) for name in files(model)]
        digest = hashlib.sha256(data)
        for texture in textures:
            digest.update(texture)
        prefix, layers, expected = MODELS[model]
        if digest.hexdigest() != expected:
            raise ValueError(f"Invalid source asset: {model}")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{model}.fbx"
            path.write_bytes(data)
            cache = _extract(path)
        for layer, image in zip(layers.split(), textures, strict=True):
            key = prefix + "_" + layer.removesuffix("_opacity")
            cache[key] = np.frombuffer(image, dtype="u1")
        for name in cache["materials"]:
            if name not in cache:
                raise ValueError(f"Missing {name} in {model}")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            new = Path(tmp) / out.name
            np.savez_compressed(new, **cache)
            new.replace(out)
        print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cast", type=Path)
    parser.add_argument(
        "--people", type=Path, help="Create a new cast from people.json"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Roster shuffle for --people"
    )
    parser.add_argument(
        "--source", type=Path, help="Optional offline Rocketbox checkout"
    )
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None
    )
    if args.people:
        make_cast(args.people, args.cast, args.seed)
    fetch(args.cast, args.source)
