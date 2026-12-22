"""Padded rucksack straps and the corresponding left-hand grasp."""

from math import copysign, cos, sin, tau

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


def grip_strap(rig, point_bone):
    def joint(n):
        return rig.matrix_world @ rig.pose.bones[n + "_l"].head

    def frame(x, y):
        x = x.normalized()
        z = x.cross(y).normalized()
        return Matrix((x, z.cross(x), z)).transposed()

    def point(n, direction):
        point_bone(rig, n + "_l", direction)

    # Solve the elbow for the standing MPFB rig without stretching the forearm.
    wrist = Vector((0.236, -0.159, 1.295))
    pivot = joint("upperarm")
    elbow = joint("lowerarm")
    end = joint("hand")
    axis = wrist - pivot
    distance = axis.length
    length = (pivot - elbow).length
    height = (distance**2 + length**2 - (end - elbow).length ** 2) / (2 * distance)
    axis.normalize()
    pole = Vector((0.80, -0.37, -1))
    if abs(height) >= length:
        raise ValueError("Move the strap grip inside the reach of the arm")
    mid = (
        pivot
        + height * axis
        + (length**2 - height**2) ** 0.5 * (pole - axis * axis.dot(pole)).normalized()
    )
    point("upperarm", mid - pivot)
    point("lowerarm", wrist - mid)
    # A single bone direction leaves the roll across the knuckles unconstrained.
    cur = frame(
        joint("middle_01") - joint("hand"), joint("index_01") - joint("pinky_01")
    )
    new = frame(Vector((-0.078, -0.011, 0.068)), Vector((0.03, 0.02, 0.064)))
    b = rig.pose.bones["hand_l"]
    t = Matrix.Translation(b.head)
    b.matrix = t @ (new @ cur.transposed()).to_4x4() @ t.inverted() @ b.matrix
    bpy.context.view_layer.update()
    for digit, roll, curl in [
        ("index", -0.35, 0.07),
        ("middle", 0.015, -0.017),
        ("ring", 0.014, 0.15),
        ("pinky", -0.104, 0.07),
    ]:
        for j, d in enumerate(
            [(-1, roll, 0.15), (-0.8, 0.45, -0.12), (curl, 0.85, -0.4)], 1
        ):
            point(f"{digit}_0{j}", d)
    for j, d in enumerate(
        [(-0.53, 0.93, 0.41), (-0.84, 0.85, 0.57), (-0.97, -0.48, 0.25)], 1
    ):
        point(f"thumb_0{j}", d)


def webbing(parent, slate, piping, sign, shirt):
    # Pad centre and half extents in mm. Shoulder slopes differ with the raised arm.
    points = [
        (95, 152, 1355, 26, 6),
        (112, 119, 1416, 30, 8),
        (128, 75, 1455, 31, 8),
        (137, 29, 1472, 31, 8),
        (139, -6, 1474, 31, 8),
        (133, -55, 1451, 31, 8),
        (124, -83, 1418, 31, 8),
        (128, -111, 1390, 30, 7),
        (132, -133, 1350, 29, 7),
        (138, -148, 1310, 28, 7),
        (143, -151, 1265, 26, 7),
        (151, -140, 1226, 23, 6),
        (158, -127, 1208, 15, 2),
        (178, -85, 1167, 14, 1.6),
        (191, 0, 1109, 14, 1.6),
        (172, 86, 1060, 14, 1.6),
        (145, 182, 1020, 15, 1.6),
    ]
    if sign < 0:
        points[3] = (137, 29, 1478, 31, 8)
        points[4] = (139, -6, 1481, 31, 8)
        points[5] = (133, -59, 1455, 31, 8)
        points[14] = (184, 0, 1109, 12, 1.6)
    rows = []
    for i in range(len(points) - 1):
        a, b, c, d = [
            Vector(points[k][:3])
            for k in (max(0, i - 1), i, i + 1, min(i + 2, len(points) - 1))
        ]
        for j in range(6):
            t = j / 6
            mid = b + 0.5 * t * (
                (c - a) + t * ((2 * a - 5 * b + 4 * c - d) + t * (3 * (b - c) + d - a))
            )
            mid.x *= sign
            w, h = [points[i][k] * (1 - t) + points[i + 1][k] * t for k in (3, 4)]
            rows.append((mid, w, h))
    x, y, z, w, h = points[-1]
    rows.append((Vector((x * sign, y, z)), w, h))
    v, f = [], []
    sides = 48
    for i, (center, width, depth) in enumerate(rows):
        tangent = (
            rows[min(i + 1, len(rows) - 1)][0] - rows[max(0, i - 1)][0]
        ).normalized()
        normal = Vector((0, tangent.z, -tangent.y)).normalized()
        across = normal.cross(tangent)
        roll = sign * min(1, max(0, (center.z - 1418) / 44)) * 0.36
        normal, across = (
            normal * cos(roll) + across * sin(roll),
            across * cos(roll) - normal * sin(roll),
        )
        for j in range(sides):
            a = tau * j / sides
            x = copysign(abs(cos(a)) ** 0.45, cos(a))
            y = copysign(abs(sin(a)) ** 0.60, sin(a))
            v.append((center + across * (x * width) + normal * (depth * y)) * 0.001)
            if i:
                k = i * sides + j
                m = i * sides + (j + 1) % sides
                f.append((k - sides, m - sides, m, k))
    # Move the whole padded section toward the posed shirt, preserving its
    # thickness. Stop before the grip where the hand pulls the strap forward.

    ev = shirt.evaluated_get(bpy.context.evaluated_depsgraph_get())
    surface = BVHTree.FromPolygons(
        [ev.matrix_world @ p.co for p in ev.data.vertices],
        [p.vertices[:] for p in ev.data.polygons],
    )
    for i, (center, _, _) in enumerate(rows):
        weight = min(1, max(0, (center.z - 1419) / 39))
        if not weight:
            continue
        section = range(i * sides, (i + 1) * sides)
        distance = min(surface.find_nearest(v[j])[3] for j in section)
        step = weight * max(0, distance - 0.0022)
        axis = (v[i * sides + sides // 4] - v[i * sides + 3 * sides // 4]).normalized()
        for j in section:
            v[j] -= step * axis
    f.extend((tuple(reversed(range(sides))), tuple(range(len(v) - sides, len(v)))))
    data = bpy.data.meshes.new("Shoulder strap")
    data.from_pydata(v, [], f)
    data.update()
    obj = bpy.data.objects.new("Webbing L" if sign == 1 else "Webbing R", data)
    parent.users_collection[0].objects.link(obj)
    obj.parent = parent
    data.materials.append(slate)
    data.materials.append(piping)
    for poly in data.polygons:
        poly.use_smooth = True
        if (poly.index + 4) % 24 < 8:
            poly.material_index = 1
    return obj


def woven(mat):
    # Object coordinates are in metres on the bag and both straps.
    tree = mat.node_tree
    bs = tree.nodes["Principled BSDF"]
    coords = tree.nodes.new("ShaderNodeTexCoord")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 840
    noise.inputs["Detail"].default_value = 1.4
    tree.links.new(coords.outputs["Object"], noise.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00043
    bump.inputs["Strength"].default_value = 0.56
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    tint = tree.nodes.new("ShaderNodeMixRGB")
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 0.85
    tint.inputs[1].default_value = mat.diffuse_color
    tree.links.new(noise.outputs["Fac"], tint.inputs[2])
    tree.links.new(tint.outputs[0], bs.inputs["Base Color"])
