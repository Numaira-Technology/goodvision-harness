"""Ribbed crew neck for the registered traveller sweater in bind space."""

from math import cos, pi, sin

import bpy
from mathutils.bvhtree import BVHTree
from passenger_knit import add_knit, smooth


def add_collar(body, rig, col):
    # Hair and fabric share one surface. Tuck the ends under the hair
    # and use the exposed shoulder as a depth guide on the covered side.
    height, thick = 1.355, 0.0045
    m = body.data
    bvh = BVHTree.FromPolygons(
        [v.co[:] for v in m.vertices], [p.vertices[:] for p in m.polygons]
    )
    pts, faces, coords = [], [], []
    count = 300
    profile = [
        (-0.03, -0.002),
        (0, 0),
        (0.04, 0.66),
        (0.09, 0.76),
        (0.14, 0.56),
        (0.18, 0.77),
        (0.35, 0.84),
        (0.55, 0.96),
        (0.74, 1),
        (0.90, 1.15),
        (0.974, 1.04),
        (1, 0.62),
        (0.96, 0.06),
        (0.83, -0.55),
        (0.43, -0.55),
        (0.15, -0.55),
    ]
    rows = len(profile)
    for i in range(count + 1):
        u = i / count
        centre = -0.076 + 0.276 * u
        ridge = 0.0005 * cos(2 * pi * (u * 70 + 0.11 * sin(15 * u))) + 0.00014 * sin(
            u * 235
        )
        for j, (a, h) in enumerate(profile):
            theta = centre / 0.084
            x = (0.077 + 0.024 * (1 - a)) * sin(theta)
            z = (
                height
                + (0.015 + 0.011 * (1 - a)) * (1 - cos(theta))
                - 0.029 * (1 - a)
                + 0.0006 * sin(12 * u)
            )
            z += (0.016 - 0.01 * a) * smooth(theta, 1.03, 1.94)
            p = bvh.ray_cast((abs(x), -0.24, z), (0, 1, 0), 0.32)[0]
            if p is None:
                raise ValueError(f"Register the neckline at x={x}, z={z} first.")
            inset = 0.025 * smooth(theta, 1.94, 2.36)
            y = p.y
            if x < 0:
                actual = bvh.ray_cast((x, -0.24, z), (0, 1, 0), 0.32)[0]
                if actual is not None:
                    y = min(actual.y, y) if y - actual.y < 0.012 else y - 0.012
                inset += 0.024 * smooth(x, -0.033, -0.044)
            d = (h * thick + ridge * smooth(h, 0, 0.7)) * (
                1 - 0.68 * smooth(theta, 1.37, 1.91)
            )
            y += inset - d * (1 - 0.26 * smooth(theta, 0.92, 1.4))
            z += 0.58 * d * smooth(theta, 0.52, 1.32) - 0.009 * smooth(
                theta, 1.94, 2.35
            )
            pts.append((x, y, z))
            coords.append((centre, 0.028 * a))
            if i:
                n = i * rows + j
                k = i * rows + (j + 1) % rows
                faces.append((n - rows, n, k, k - rows))
    faces.extend(
        [tuple(range(rows)), tuple(reversed(range(len(pts) - rows, len(pts))))]
    )
    data = bpy.data.meshes.new("Ribbing")
    data.from_pydata(pts, [], faces)
    data.update()
    data.shade_smooth()
    uv = data.uv_layers.new(name="Rib")
    for loop in data.loops:
        uv.data[loop.index].uv = coords[loop.vertex_index]
    mat = bpy.data.materials.new("Crew neck")
    mat.use_nodes = True
    data.materials.append(mat)
    t = mat.node_tree
    bs = t.nodes["Principled BSDF"]
    bs.inputs["Roughness"].default_value = 0.78
    bs.inputs["Sheen Weight"].default_value = 0.16
    bs.inputs["Base Color"].default_value = (0.64, 0.589, 0.543, 1)
    mask = t.nodes.new("ShaderNodeValue")
    mask.outputs[0].default_value = 0.8
    tex = t.nodes.new("ShaderNodeUVMap")
    tex.uv_map = uv.name
    add_knit(t, bs, mask.outputs[0], tex.outputs[0])
    obj = bpy.data.objects.new("Traveller.collar", data)
    col.objects.link(obj)
    head = obj.vertex_groups.new(name="head")
    spine = obj.vertex_groups.new(name="spine_03")
    for k, p in enumerate(pts):
        a = smooth(p[2], 1.309, 1.434)
        head.add([k], a, "REPLACE")
        spine.add([k], 1 - a, "REPLACE")
    mod = obj.modifiers.new("Weight transfer", "ARMATURE")
    mod.object = rig
    mod.use_deform_preserve_volume = True
    mod = obj.modifiers.new("Fold", "SUBSURF")
    mod.levels = mod.render_levels = 1
    return obj
