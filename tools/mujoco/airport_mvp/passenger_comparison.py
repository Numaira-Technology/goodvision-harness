"""Compare a local full-body asset with the fitted passenger in a disposable F scene."""

import math
import sys
from pathlib import Path


def placement(bounds, origin, height, yaw):
    # Uniform scaling preserves differences in build. Use the standing subject
    # alone: a detached bag would bias the horizontal centre.
    if not all(map(math.isfinite, (*origin, height, yaw))) or height <= 0:
        raise ValueError("Use a positive standing height and finite pose")
    lo, hi = bounds
    if not all(
        math.isfinite(a) and math.isfinite(b) and a < b
        for a, b in zip(lo, hi, strict=True)
    ):
        raise ValueError("Select a 3D subject with nonzero bounds")
    scale = height / (hi[2] - lo[2])
    x, y = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    c = scale * math.cos(yaw)
    s = scale * math.sin(yaw)
    return (
        (c, -s, 0, origin[0] - c * x + s * y),
        (s, c, 0, origin[1] - s * x - c * y),
        (0, 0, scale, origin[2] - scale * lo[2]),
        (0, 0, 0, 1),
    )


def compare(source, out, height, degrees):
    import bpy
    from mathutils import Matrix, Vector
    from passenger_views import TERMINAL_VIEWS, setup, shot

    load = {
        ".glb": bpy.ops.import_scene.gltf,
        ".gltf": bpy.ops.import_scene.gltf,
        ".fbx": bpy.ops.import_scene.fbx,
        ".obj": bpy.ops.wm.obj_import,
    }
    if source.suffix.lower() not in load:
        raise ValueError("Choose GLB, glTF, FBX or OBJ")
    scene = setup(9)
    origin = scene.objects["Traveller"].matrix_world.translation.copy()
    traveller = bpy.data.collections["F traveller"]
    out.mkdir(parents=True, exist_ok=False)

    def render(tag):
        for view in ("full", "hall", "low"):
            eye, target, lens, w, h = TERMINAL_VIEWS[view]
            shot(
                scene,
                out / f"{tag}-{view}.png",
                origin + Vector(eye),
                origin + Vector(target),
                lens,
                w * 3 // 4,
                h * 3 // 4,
            )

    original = set(scene.objects)
    camera = scene.camera
    load[source.suffix.lower()](filepath=str(source.resolve()))
    objects = set(scene.objects) - original
    scene.camera = camera
    for ob in objects:
        if ob.type in {"LIGHT", "CAMERA"}:
            ob.hide_render = True
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    meshes = [
        ob.evaluated_get(graph)
        for ob in objects
        if ob.type == "MESH" and not ob.hide_render
    ]
    if not meshes:
        raise ValueError("Import a visible full-body mesh")
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for ob in meshes:
        world = ob.matrix_world
        for vertex in ob.data.vertices:
            for i, x in enumerate(world @ vertex.co):
                lo[i] = min(x, lo[i])
                hi[i] = max(x, hi[i])
    visible = [ob.original for ob in meshes]
    transform = Matrix(placement((lo, hi), origin, height, math.radians(degrees)))
    for ob in objects:
        if ob.parent is None:
            ob.matrix_world = transform @ ob.matrix_world
    for ob in visible:
        ob.hide_render = True
    traveller.hide_render = False
    render("baseline")
    for ob in visible:
        ob.hide_render = False
    traveller.hide_render = True
    render("candidate")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    asset, directory, height, yaw = sys.argv[sys.argv.index("--") + 1 :]
    compare(Path(asset), Path(directory), float(height), float(yaw))
