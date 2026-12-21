"""Local accessories fitted in metres to the standing look-development pose."""

import bpy
from mathutils import Vector


def add_props(role, rig):
    def joint(bone):
        return rig.matrix_world @ rig.pose.bones[bone].head

    parent = bpy.data.objects.new(role + ".accessories", None)
    bpy.context.collection.objects.link(parent)

    def paint(label, colour, rough=0.57, metal=0):
        mat = bpy.data.materials.new(label)
        mat.use_nodes = True
        mat.diffuse_color = (*colour, 1)
        shader = mat.node_tree.nodes["Principled BSDF"]
        shader.inputs[0].default_value = mat.diffuse_color
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Metallic"].default_value = metal
        return mat

    def box(name, p, size, mat, r=0.003):
        bpy.ops.mesh.primitive_cube_add(size=1, location=p)
        o = bpy.context.object
        o.name = name
        o.parent = parent
        o.data.materials.append(mat)
        for v in o.data.vertices:
            v.co = Vector([a * b for a, b in zip(v.co, size, strict=True)])
        m = o.modifiers.new("Edge", "BEVEL")
        m.segments = 5
        m.width = r
        o.modifiers.new("Normals", "WEIGHTED_NORMAL")
        return o

    def cord(name, pts, mat, w, flatten=1):
        curve = bpy.data.curves.new(name, "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = w
        curve.bevel_resolution = 3
        path = curve.splines.new("BEZIER")
        path.bezier_points.add(len(pts) - 1)
        for p, co in zip(path.bezier_points, pts, strict=True):
            p.co = (co[0] / flatten, co[1], co[2])
            p.handle_left_type = p.handle_right_type = "AUTO"
        obj = bpy.data.objects.new(name, curve)
        obj.scale.x = flatten
        bpy.context.collection.objects.link(obj)
        obj.parent = parent
        curve.materials.append(mat)

    black = paint("Trim", (0.013, 0.016, 0.022), 0.42)
    nickel = paint("Nickel", (0.5, 0.49, 0.44), 0.28, 0.85)
    if role == "A":
        ice = paint("Shell", (0.23, 0.41, 0.49), 0.32, 0.18)
        fabric = paint("Unbleached cotton", (0.49, 0.39, 0.27))
        x, y, z = joint("hand_r")
        z -= 0.093
        y -= 0.004
        mid = x - 0.13
        box("Carry-on", (mid, y, 0.319), (0.33, 0.222, 0.49), ice, 0.043)
        box("Zip", (mid, y, 0.319), (0.335, 0.017, 0.493), black, 0.008)
        for i in range(-4, 5):
            for sign in (-1, 1):
                box(
                    "Flute",
                    (mid + i * 0.031, y + 0.111 * sign, 0.32),
                    (0.015, 0.01, 0.403),
                    ice,
                    0.0049,
                )
        for sign in (-1, 1):
            box(
                "Rail",
                (x + 0.009, y + sign * 0.069, (z + 0.548) / 2),
                (0.014, 0.016, z - 0.548),
                nickel,
            )
            for dx in (-0.122, 0.122):
                base = (mid + dx, y + sign * 0.072)
                box("Caster", (*base, 0.069), (0.047, 0.04, 0.04), black, 0.012)
                for offset in (-0.012, 0.012):
                    bpy.ops.mesh.primitive_cylinder_add(
                        vertices=24,
                        radius=0.032,
                        depth=0.019,
                        location=(base[0], base[1] + offset, 0.032),
                        rotation=(1.5708, 0, 0),
                    )
                    wheel = bpy.context.object
                    wheel.parent = parent
                    wheel.data.materials.append(black)
        box("Handle", (x + 0.021, y, z), (0.036, 0.163, 0.022), black, 0.011)
        box(
            "Tag", (mid + 0.065, y - 0.121, 0.46), (0.051, 0.005, 0.086), fabric
        ).rotation_euler.y = -0.16
        box("Tote", (0.269, 0.023, 0.876), (0.1, 0.31, 0.327), fabric, 0.043)
        for x in (0.236, 0.292):
            cord(
                "Strap",
                [
                    (x, -0.084, 1.0),
                    (0.202, -0.13, 1.21),
                    (0.14, -0.007, 1.35),
                    (0.19, 0.097, 1.26),
                    (x, 0.129, 1.0),
                ],
                fabric,
                0.007,
                1.6,
            )
        box("Hem", (0.27, 0.023, 1.014), (0.104, 0.31, 0.018), fabric, 0.007)
    elif role == "B":
        slate = paint("Cordura", (0.026, 0.031, 0.044), 0.76)
        piping = paint("Binding", (0.046, 0.053, 0.062), 0.65)
        back = 0.215
        main = box("Backpack", (0, back, 1.154), (0.356, 0.215, 0.476), slate, 0.094)
        main.modifiers["Edge"].segments = 12
        box("Pocket", (0, back + 0.116, 1.084), (0.31, 0.078, 0.225), black, 0.037)
        box(
            "Pocket facing",
            (0, back + 0.152, 1.084),
            (0.264, 0.009, 0.174),
            slate,
            0.004,
        )
        box("Pocket welt", (0, back + 0.158, 1.133), (0.25, 0.005, 0.011), black, 0.002)
        box(
            "Slider", (0.077, back + 0.163, 1.122), (0.008, 0.004, 0.031), nickel, 0.002
        ).rotation_euler.y = 0.26
        for s in (-1, 1):
            cord(
                "Webbing",
                [
                    (s * x, y, z)
                    for x, y, z in [
                        (0.095, back - 0.053, 1.36),
                        (0.117, 0.01, 1.466),
                        (0.133, -0.112, 1.365),
                        (0.146, -0.135, 1.253),
                        (0.178, -0.02, 1.113),
                        (0.145, back - 0.034, 1.02),
                    ]
                ],
                slate,
                0.014,
                2.05,
            )
            box(
                "Buckle", (s * 0.159, -0.121, 1.216), (0.055, 0.017, 0.032), black
            ).rotation_euler.x = -0.64
            cord(
                "Zip track",
                [
                    (s * x, back + 0.017, z)
                    for x, z in [
                        (0, 1.392),
                        (0.088, 1.392),
                        (0.151, 1.362),
                        (0.177, 1.30),
                        (0.178, 1.19),
                        (0.178, 1.05),
                    ]
                ],
                black,
                0.004,
            )
            cord(
                "Pocket piping",
                [
                    (s * x, back + 0.147, z)
                    for x, z in [
                        (0, 1.181),
                        (0.106, 1.181),
                        (0.138, 1.16),
                        (0.14, 1.11),
                        (0.14, 1.025),
                        (0.125, 0.996),
                        (0.079, 0.986),
                        (0, 0.986),
                    ]
                ],
                piping,
                0.002,
            )
            box(
                "Zip pull",
                (s * 0.01, back + 0.018, 1.396),
                (0.016, 0.011, 0.005),
                nickel,
                0.002,
            )
        cord(
            "Loop",
            [
                (-0.047, back - 0.017, 1.37),
                (0, back - 0.035, 1.424),
                (0.047, back - 0.017, 1.37),
            ],
            black,
            0.01,
        )
    elif role == "C":
        leather = paint("Chestnut", (0.053, 0.019, 0.014), 0.41)
        x, y, z = joint("hand_l")
        y -= 0.006
        z -= 0.096
        box("Satchel", (x + 0.025, y, z - 0.234), (0.13, 0.286, 0.207), leather, 0.038)
        for dx in (-0.019, 0.052):
            cord(
                "Handles",
                [
                    (x + dx, y - 0.097, z - 0.17),
                    (x - 0.018, y - 0.041, z - 0.004),
                    (x - 0.018, y + 0.04, z - 0.004),
                    (x + dx, y + 0.095, z - 0.17),
                ],
                leather,
                0.008,
            )
        trim = paint("Satchel binding", (0.026, 0.009, 0.006), 0.5)
        box("Satchel zip", (x + 0.026, y, z - 0.131), (0.009, 0.22, 0.005), trim)
        box("Zip tab", (x + 0.031, y - 0.075, z - 0.128), (0.012, 0.029, 0.004), nickel)
        for sign in (-1, 1):
            box(
                "Reinforcement",
                (x + 0.09, y + sign * 0.081, z - 0.185),
                (0.005, 0.022, 0.058),
                trim,
                0.002,
            )
            box(
                "Rivet",
                (x + 0.093, y + sign * 0.081, z - 0.176),
                (0.003, 0.008, 0.008),
                nickel,
                0.001,
            )
            cord(
                "Edge binding",
                [
                    (x + 0.09, y + sign * t, z + h)
                    for t, h in [
                        (0, -0.22),
                        (0.078, -0.22),
                        (0.11, -0.206),
                        (0.112, -0.188),
                    ]
                ],
                trim,
                0.0019,
            )
        box("Lock", (x + 0.092, y, z - 0.195), (0.007, 0.048, 0.024), nickel)
    else:
        red = paint("Silk", (0.44, 0.012, 0.029), 0.35)
        ivory = paint("Badge", (0.69, 0.72, 0.76))
        blue = paint("Stripe", (0.015, 0.077, 0.23))
        cord(
            "Scarf",
            [
                (-0.047, 0.01, 1.436),
                (-0.045, -0.072, 1.4),
                (0.028, -0.115, 1.37),
                (0.058, -0.07, 1.4),
                (0.05, 0.013, 1.438),
            ],
            red,
            0.024,
        )
        box(
            "Knot", (0.03, -0.13, 1.367), (0.049, 0.038, 0.049), red, 0.017
        ).rotation_euler.y = 0.5
        for tilt in (-0.27, 0.55):
            box(
                "Fold",
                (0.03 - tilt * 0.065, -0.155, 1.313),
                (0.043, 0.014, 0.126),
                red,
                0.006,
            ).rotation_euler = (-0.34, tilt, 0)
        box("ID", (0.102, -0.177, 1.233), (0.076, 0.005, 0.036), ivory)
        box("Band", (0.102, -0.18, 1.245), (0.076, 0.002, 0.009), blue)
        box("Mark", (0.079, -0.18, 1.227), (0.013, 0.002, 0.017), blue)
