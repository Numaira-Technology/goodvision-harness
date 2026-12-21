"""Bake the visible base colour of the F-island study in its original UV set."""

import argparse
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from appearance_study import HEIGHTS, MODELS


def bake(obj, dest):
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    obj.modifiers.clear()
    mesh = obj.data
    mesh.calc_loop_triangles()
    mesh.uv_layers.active_index = 0
    mesh.uv_layers[0].active_render = True
    tree = mesh.materials[0].node_tree
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    emission = tree.nodes.new("ShaderNodeEmission")
    bpy.context.view_layer.update()
    mat = obj.matrix_world.copy()
    mat.translation = (0, 0, 0)
    xyz = np.array([mat @ v.co for v in mesh.vertices])
    xyz[:, 2] -= xyz[:, 2].min()
    if abs(xyz[:, 2].max() - HEIGHTS[MODELS.index(obj.name)]) > 0.002:
        raise ValueError(f"{obj.name}: update Blender transforms before UV baking")
    color = bs.inputs["Base Color"].links[0].from_socket
    tree.links.new(color, emission.inputs[0])
    tree.links.new(emission.outputs[0], output.inputs["Surface"])
    target = tree.nodes.new("ShaderNodeTexImage")
    atlas = bpy.data.images.new(obj.name, 2048, 2048, alpha=False)
    target.image = atlas
    tree.nodes.active = target
    bpy.ops.object.bake(type="EMIT", margin=6, margin_type="EXTEND", use_clear=True)
    atlas.filepath_raw = str(dest / (obj.name + ".png"))
    atlas.file_format = "PNG"
    atlas.save()
    tri = np.array([t.vertices[:] for t in mesh.loop_triangles])
    uv = np.array(
        [
            [mesh.uv_layers[0].data[j].uv[:] for j in t.loops]
            for t in mesh.loop_triangles
        ]
    )
    np.savez(dest / (obj.name + ".npz"), xyz=xyz, tri=tri, uv=uv)
    obj.select_set(False)
    print(obj.name, xyz.min(0), xyz.max(0), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    source, out = args.source, args.out
    out.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    with bpy.data.libraries.load(str(source.resolve())) as (library, link):
        if not set(MODELS) <= set(library.objects):
            raise ValueError("Provide the F-island.blend saved by appearance_study.py")
        link.objects = list(MODELS)
    for obj in link.objects:
        bake(obj, out.resolve())


if __name__ == "__main__":
    main()
