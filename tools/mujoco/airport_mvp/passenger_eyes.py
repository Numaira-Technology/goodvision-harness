"""Fit shallow tear-film surfaces to the registered portrait in bind space."""

import random

import bpy
from mathutils import Matrix
from mathutils.bvhtree import BVHTree


def add_glints(col, rig, body):
    rest = rig.data.pose_position
    try:
        rig.data.pose_position = "REST"
        bpy.context.view_layer.update()
        bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
    finally:
        rig.data.pose_position = rest
        bpy.context.view_layer.update()

    def surface(u, v):
        # Inverse of the female Portrait UV projection near the eye line.
        x = ((u - 420) / 2.8 - 1) * 0.00164 / 1.75
        z = (
            (1850 - 233 - (v - 424) * (45 / 122 if v >= 424 else 73 / 217))
            * 0.00164
            / 1.75
        )
        point = bvh.ray_cast((x, -0.3, z), (0, 1, 0))[0]
        if point is None:
            raise ValueError("Register the portrait UVs before fitting the eye surface")
        return point

    mat = bpy.data.materials.new("Tear film")
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    photo = tree.nodes.new("ShaderNodeTexImage")
    photo.image = next(
        n.image
        for n in body.data.materials[0].node_tree.nodes
        if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("portrait")
    )
    tree.links.new(photo.outputs[0], bs.inputs[0])
    bs.inputs["Roughness"].default_value = 0.175
    bs.inputs["IOR"].default_value = 1.36
    bs.inputs["Specular IOR Level"].default_value = 0.33
    centers = ((-1, 326), (1, 513))
    pts, faces, coords = [], [], []
    # Inner and outer corners are asymmetrical in the source portrait.
    for sign, center in centers:
        for i in range(41):
            t = (i - 20) / 20
            u = center + sign * t * 38
            curve = max(0, 1 - t * t)
            for j in range(17):
                a = j / 16
                v = 428 - 5 * t + ((a - 0.5) * 23 - 3) * curve**0.76
                p = surface(u, v)
                p.y -= 0.00117 * (4 * a * (1 - a) * curve) ** 0.84 - 0.00011
                k = len(pts)
                pts.append(p)
                coords.append((u / 1536, 1 - v / 1024))
                if i and j:
                    f = (k - 18, k - 17, k, k - 1)
                    faces.append(f if sign > 0 else f[::-1])
    mesh = bpy.data.meshes.new("Corneal reflections")
    mesh.from_pydata(pts, [], faces)
    mesh.materials.append(mat)
    uv = mesh.uv_layers.new(name="Portrait")
    for loop in mesh.loops:
        uv.data[loop.index].uv = coords[loop.vertex_index]
    mesh.shade_smooth()
    mesh.update()
    o = bpy.data.objects.new("Traveller.eyes", mesh)
    col.objects.link(o)
    o.parent = rig
    o.parent_type = "BONE"
    o.parent_bone = "head"
    o.matrix_parent_inverse = (
        rig.data.bones["head"].matrix_local
        @ Matrix.Translation((0, rig.data.bones["head"].length, 0))
    ).inverted()
    # Short fibres follow the upper lid. The crown guides use the same
    # bind-space head transform, so there is no camera-specific placement.
    rng = random.Random(65)
    hair = bpy.data.curves.new("Lid fibres", "CURVE")
    hair.dimensions = "3D"
    hair.bevel_depth = 0.000054
    hair.bevel_resolution = 0
    pigment = bpy.data.materials.new("Eyelash")
    pigment.use_nodes = True
    shader = pigment.node_tree.nodes["Principled BSDF"]
    shader.inputs[0].default_value = (0.014, 0.008, 0.006, 1)
    shader.inputs["Roughness"].default_value = 0.64
    hair.materials.append(pigment)
    for sign, center in centers:
        for _ in range(89):
            t = rng.uniform(-0.76, 1)
            u = center + sign * t * 38
            v = 428 - 5 * t - 15.5 * (1 - t * t) ** 0.76 + rng.uniform(-1.3, 0.5)
            start = surface(u, v)
            curve = hair.splines.new("POLY")
            curve.points.add(6)
            size = rng.uniform(0.0037, 0.0066) * (1 - 0.45 * abs(t - 0.32))
            sweep = rng.uniform(0.09, 0.38) + 0.48 * t
            drop = rng.uniform(0.25, 0.48)
            for i, p in enumerate(curve.points):
                a = i / 6
                p.co = (
                    start.x + size * sign * sweep * a,
                    start.y + 0.0001 - size * a * 0.84,
                    start.z + size * (a * a * 0.55 - a * drop),
                    1.0,
                )
                p.radius = 1 - a * 0.93
    lashes = bpy.data.objects.new("Traveller.lashes", hair)
    col.objects.link(lashes)
    lashes.parent = rig
    lashes.parent_type = "BONE"
    lashes.parent_bone = "head"
    lashes.matrix_parent_inverse = o.matrix_parent_inverse.copy()
    return o
