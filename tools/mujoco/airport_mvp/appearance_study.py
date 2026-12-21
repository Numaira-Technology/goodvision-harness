"""Render passenger look development inside a local, approved T1 Blender file."""

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

MODELS = ("chinese-woman-in-casual-clothes", "realistic-young-asian-man")
HEIGHTS = (1.64, 1.78)


def smooth(v, a, b):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def projection(obj, index):
    # Canonical 1.75 m orthos share a 1520 x 1920 plate, 1 mm per pixel.
    mesh = obj.data
    xyz = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
    normals = np.array(
        [obj.matrix_world.to_3x3().normalized() @ v.normal for v in mesh.vertices]
    )
    x = xyz[:, 0] * 1000
    y = 1850 - (xyz[:, 2] - xyz[:, 2].min()) * 1000
    front = smooth(-normals[:, 1], -0.06, 0.56)
    # Suppress projected hair on the cheek, jaw and neck behind the fringe.
    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromPolygons(xyz, [p.vertices[:] for p in mesh.polygons])
    for k, point in enumerate(xyz):
        if front[k] == 0:
            continue
        hit = bvh.ray_cast(Vector(point) + Vector((0, -0.5, 0)), (0, 1, 0), 0.51)[0]
        if hit is not None:
            front[k] *= 1 - float(smooth(point[1] - hit.y, 0.002, 0.019))
    if index == 0:
        front *= 1 - smooth(y, 244, 284) * (1 - smooth(y, 367, 411)) * smooth(
            x, 36, 65
        ) * (1 - smooth(x, 79, 97))
    front *= 1 - smooth(y, 287, 330) * (1 - smooth(y, 362, 400)) * smooth(
        abs(x), 31, 58
    ) * (1 - smooth(abs(x), 76, 98))

    # The atlas is painted in bind space. Do not project it from the film camera.
    loop = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop)

    def layer(name, u, v, alpha):
        uv = mesh.uv_layers.new(name=name, do_init=False)
        uv.data.foreach_set("uv", np.stack((u, 1 - v), 1)[loop].astype("f").ravel())
        attr = mesh.attributes.new(name=name + " mix", type="FLOAT", domain="POINT")
        attr.data.foreach_set("value", alpha.astype("f"))

    layer(
        "Clothes",
        ((385, 1135)[index] + 0.977 * x) / 1520,
        (y + (960 - y) * 0.006) / 1920,
        front,
    )
    # Register eyes, nose base, lip line and chin independently of the garment.
    if index == 0:
        u = 420 + (x + 1) * 2.80
        v = np.interp(
            y, [100, 160, 233, 278, 301, 341, 405], [43, 207, 424, 546, 614, 729, 912]
        )
    else:
        u = 1156 + (x - 1) * 2.72
        v = np.interp(
            y, [100, 172, 237, 282, 305, 347, 425], [28, 221, 418, 541, 614, 740, 953]
        )
    face = front * (1 - smooth(y, 337, 396)) * (1 - smooth(abs(x), 85, 119))
    layer("Portrait", u / 1536, v / 1024, face)
    mesh.uv_layers.active_index = 0
    mesh.uv_layers[0].active_render = True


def wrap(obj, xyz, color, plate):
    from mathutils.bvhtree import BVHTree

    # Six orthos in pairs, rear and both profiles. Mask occlusion in bind
    # space so a sleeve never prints onto the side of the sweater.
    mesh = obj.data
    tree = mesh.materials[0].node_tree
    normal = obj.matrix_world.to_3x3().normalized()
    nx, ny, _ = np.array([normal @ v.normal for v in mesh.vertices]).T
    x, y, z = xyz.T * (1750 / xyz[:, 2].max())
    index = MODELS.index(obj.name)
    bvh = BVHTree.FromPolygons(xyz, [p.vertices[:] for p in mesh.polygons])
    for i, (horizontal, facing, direction) in enumerate(
        [(-x, ny, (0, 1, 0)), (-y, -nx, (-1, 0, 0)), (y, nx, (1, 0, 0))]
    ):
        weight = smooth(facing, 0.29, 0.78)
        if i:
            weight *= 1 - smooth(z, 1370, 1460) * (1 - smooth(y, -85, -15))
        if index == 1:
            # The raised rear collar on the reference sits above the GLB neckline.
            weight *= 1 - (1 - smooth(abs(x), 58, 102)) * smooth(z, 1440, 1475) * (
                1 - smooth(z, 1515, 1540)
            )
        axis = Vector(direction)
        for k in np.flatnonzero(weight):
            point = Vector(xyz[k])
            hit = bvh.ray_cast(point + axis * 0.7, -axis, 0.71)[0]
            if hit is not None:
                weight[k] *= 1 - float(smooth((hit - point).dot(axis), 0.003, 0.022))
        center = 375 + 750 * index + 1500 * i
        coords = np.stack(
            ((center + 0.963 * horizontal) / 4500, 1 - (1850 - z) / 1920, weight),
            axis=1,
        )
        attr = mesh.attributes.new(
            name=f"Ortho{i}", type="FLOAT_VECTOR", domain="POINT"
        )
        attr.data.foreach_set("vector", coords.astype("f").ravel())
        data = tree.nodes.new("ShaderNodeAttribute")
        data.attribute_name = attr.name
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = plate
        split = tree.nodes.new("ShaderNodeSeparateXYZ")
        mix = tree.nodes.new("ShaderNodeMixRGB")
        tree.links.new(data.outputs["Vector"], tex.inputs[0])
        tree.links.new(data.outputs["Vector"], split.inputs[0])
        tree.links.new(split.outputs["Z"], mix.inputs[0])
        tree.links.new(color, mix.inputs[1])
        tree.links.new(tex.outputs[0], mix.inputs[2])
        color = mix.outputs[0]
    return color


def finish(obj, folder, reverse=None):
    mat = obj.data.materials[0].copy()
    obj.data.materials[0] = mat
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    bs = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")

    def node(kind):
        return nodes.new("ShaderNode" + kind)

    def mix(a, b, factor, mode="MIX"):
        blend = node("MixRGB")
        blend.blend_type = mode
        for slot, value in zip(blend.inputs, (factor, a, b), strict=True):
            if isinstance(value, bpy.types.NodeSocket):
                link(value, slot)
            else:
                slot.default_value = value
        return blend.outputs[0]

    colour = bs.inputs["Base Color"].links[0].from_socket
    for key, file in [("Clothes", "textile.png"), ("Portrait", "portrait.png")]:
        coord = node("UVMap")
        coord.uv_map = key
        image = node("TexImage")
        image.image = bpy.data.images.load(str(folder / file), check_existing=True)
        image.extension = "EXTEND"
        link(coord.outputs[0], image.inputs["Vector"])
        amount = node("Attribute")
        amount.attribute_name = key + " mix"
        colour = mix(colour, image.outputs[0], amount.outputs["Fac"])
    if reverse:
        mat_world = obj.matrix_world.copy()
        mat_world.translation = (0, 0, 0)
        xyz = np.array([mat_world @ v.co for v in obj.data.vertices])
        xyz[:, 2] -= xyz[:, 2].min()
        plate = bpy.data.images.load(str(reverse.resolve()), check_existing=True)
        colour = wrap(obj, xyz, colour, plate)
        obj["surface"] = (
            "Portrait and textiles with visibility-masked rear and profile views"
        )
    link(colour, bs.inputs["Base Color"])
    for k, v in [("Roughness", 0.64), ("Metallic", 0.0), ("Specular IOR Level", 0.24)]:
        for connection in list(bs.inputs[k].links):
            mat.node_tree.links.remove(connection)
        bs.inputs[k].default_value = v
    detail = node("TexNoise")
    detail.inputs["Scale"].default_value = 540.0
    detail.inputs["Detail"].default_value = 2.0
    link(node("TexCoord").outputs["Object"], detail.inputs[0])
    bump = node("Bump")
    bump.inputs["Distance"].default_value = 0.00027
    bump.inputs["Strength"].default_value = 0.32
    link(detail.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs[0], bs.inputs["Normal"])


def strands(obj, index):
    # Crown flyaways are curves anchored on the actual surface. The stock
    # hair volume underneath still carries the silhouette and colour.
    import random

    from mathutils.bvhtree import BVHTree

    rng = random.Random(310 + index)
    local = obj.matrix_world.copy()
    local.translation = Vector((0, 0, 0))
    vs = [local @ v.co for v in obj.data.vertices]
    top = max(v.z for v in vs)
    bvh = BVHTree.FromPolygons(vs, [p.vertices[:] for p in obj.data.polygons])
    inv = local.inverted()
    hair = bpy.data.curves.new("Crown", "CURVE")
    hair.dimensions = "3D"
    hair.bevel_depth = 0.000085
    hair.bevel_resolution = 0
    cap = bpy.data.objects.new(obj.name + " strands", hair)
    bpy.context.collection.objects.link(cap)
    cap.parent = obj
    mat = bpy.data.materials.new("Espresso")
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (0.011, 0.008, 0.007, 1)
    shader.inputs["Roughness"].default_value = 0.5
    hair.materials.append(mat)
    for j in range(1350):
        side = rng.choice((-1, 1))
        start = rng.uniform(0.0, 1.16)
        span = rng.uniform(0.25, 1.12)
        depth = rng.uniform(-0.079, 0.083)
        drift = rng.uniform(-0.023, 0.023)
        lift = rng.uniform(0.001, 0.0045) * (2.5 if j % 19 == 0 else 1.0)
        pts = []
        for u in np.linspace(0.0, 1.0, 16):
            theta = start + span * u
            if theta > (1.67 if index else 2.14):
                break
            direction = Vector((side * math.sin(theta), 0, math.cos(theta)))
            center = Vector((0, depth + drift * u, top - 0.103))
            hit = bvh.ray_cast(center + 0.21 * direction, -direction, 0.16)[0]
            if hit is None:
                break
            p = hit + direction * (lift * math.sin(u * math.pi) ** 0.72 - 0.0007)
            if pts and (p - pts[-1]).length > 0.021:
                break
            pts.append(p)
        if len(pts) < 6:
            continue
        curve = hair.splines.new("POLY")
        curve.points.add(len(pts) - 1)
        for k, (v, p) in enumerate(zip(curve.points, pts, strict=True)):
            v.co = (*(inv @ p), 1.0)
            v.radius = 1 - (k / (len(pts) - 1)) ** 3 * 0.94
    return cap


def cast(folder, reverse=None):
    for i, stem in enumerate(MODELS):
        bpy.ops.import_scene.gltf(filepath=str(folder / (stem + ".glb")))
        (obj,) = [v for v in bpy.context.selected_objects if v.type == "MESH"]
        obj.name = stem
        obj["source"] = "https://mint.gg/free-3d-models/" + stem
        obj["surface"] = "Generated portrait and textile plates, frontal UV projection"
        # GLTF splits vertices at UV seams. Subdivision opens those seams
        # unless co-located vertices share an edge before smoothing.
        edit = bmesh.new()
        edit.from_mesh(obj.data)
        bmesh.ops.remove_doubles(edit, verts=list(edit.verts), dist=1e-6)
        boundaries = sum(e.is_boundary for e in edit.edges)
        if boundaries:
            raise ValueError(
                f"{stem}: weld UV seams before subdivision ({boundaries} open edges)"
            )
        edit.to_mesh(obj.data)
        edit.free()
        obj.data.update()
        obj.scale *= 1.75 / obj.dimensions.z
        bpy.context.view_layer.update()
        projection(obj, i)
        hair = strands(obj, i)
        obj.modifiers.new("Contour", "SUBSURF").render_levels = 1
        obj.scale *= HEIGHTS[i] / 1.75
        bpy.context.view_layer.update()
        min_z = min((obj.matrix_world @ v.co).z for v in obj.data.vertices)
        obj.location += Vector((-100.7 + 0.76 * i, 38 - 0.19 * i, -min_z))
        obj.rotation_euler.z = math.radians((-5, -33)[i])
        if abs(obj.dimensions.z - HEIGHTS[i]) > 0.002:
            raise ValueError(f"{stem}: recheck the GLB scale and upright orientation")
        old = obj.data.materials[0]
        finish(obj, folder, reverse)
        yield obj, old, obj.data.materials[0], hair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument(
        "--views", nargs="+", default=["pair", "woman", "man", "side", "full", "low"]
    )
    parser.add_argument("--only-new", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    s = bpy.context.scene
    if not s.camera:
        raise ValueError("Open the approved T1 departure .blend first")
    pref = bpy.context.preferences.addons["cycles"].preferences
    if sys.platform == "darwin":
        pref.compute_device_type = "METAL"
        pref.get_devices()
        for d in pref.devices:
            d.use = d.type == "METAL"
        s.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
    s.render.engine = "CYCLES"
    s.render.use_persistent_data = True
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.cycles.samples = args.samples
    s.cycles.use_denoising = True
    c = s.camera
    c.data.sensor_fit = "HORIZONTAL"
    c.data.sensor_width = 36
    c.rotation_mode = "QUATERNION"
    c.data.shift_x = c.data.shift_y = 0
    c.data.dof.use_dof = True
    c.data.dof.aperture_fstop = 5.6
    c.data.dof.focus_object = None
    models = list(cast(args.folder.resolve(), args.reverse))
    views = {
        "rear": ((-99.72, 41.05, 1.55), (-100.32, 37.9, 1.36), 61, 9 / 16),
        "pair": ((-101.46, 34.34, 1.51), (-100.32, 37.88, 1.29), 69, 9 / 16),
        "woman": ((-100.93, 36.66, 1.51), (-100.7, 37.96, 1.445), 78, 1),
        "man": ((-100.58, 36.45, 1.63), (-99.94, 37.75, 1.535), 85, 1),
        "side": ((-98.13, 36.1, 1.56), (-100.4, 38, 1.34), 53, 9 / 16),
        "low": ((-101.43, 35.69, 0.66), (-100.29, 37.9, 1.00), 27, 3 / 4),
        "full": ((-101.64, 33.9, 1.42), (-100.3, 37.90, 0.96), 45, 2 / 3),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for key in args.views:
        eye, target, lens, aspect = views[key]
        delta = Vector(target) - Vector(eye)
        c.location = eye
        c.rotation_quaternion = delta.to_track_quat("-Z", "Y")
        c.data.lens = lens
        c.data.dof.focus_distance = delta.length - 0.08
        s.render.resolution_x = args.width
        s.render.resolution_y = round(args.width * aspect)
        for status, slot in [("new", 2), ("base", 1)]:
            if slot == 1 and args.only_new:
                continue
            for row in models:
                row[0].data.materials[0] = row[slot]
                row[3].hide_render = slot == 1
            s.render.filepath = str(args.out.resolve() / f"{key}-{status}.png")
            if args.save and key == args.views[0] and slot == 2:
                for area in bpy.context.screen.areas:
                    if area.type == "VIEW_3D":
                        area.spaces.active.region_3d.view_perspective = "CAMERA"
                        area.spaces.active.shading.color_type = "TEXTURE"
                for model in models:
                    for node in model[2].node_tree.nodes:
                        if (
                            node.type == "TEX_IMAGE"
                            and node.image
                            and not node.image.packed_file
                        ):
                            node.image.pack()
                    model[1].use_fake_user = True
                filename = args.out.resolve() / "F-island.blend"
                if filename == Path(bpy.data.filepath).resolve():
                    raise ValueError("Choose an output separate from the source file")
                bpy.ops.wm.save_as_mainfile(
                    filepath=str(filename), copy=True, compress=True
                )
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
