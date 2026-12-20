"""Display millwork for the T1 counter. Also upgrades earlier editable study files."""

from math import cos, pi, sin, sqrt

import bpy
import enquiry_design as design


def decorate(positions, images):
    x, y, _ = positions["enquiry_core"]
    core = bpy.data.objects["Enquiry core"]
    if abs(x - core.location.x) + abs(y - core.location.y) > 0.001:
        raise ValueError("Rebuild studio for the changed enquiry anchor")
    col = bpy.data.collections.get("T1 · Inquiry")
    if col:
        # A base freshly built from USD already contains the continuous mesh.
        # Swap just its three image layers without placing a second counter.
        for key, path in images.items():
            mat = bpy.data.materials["Inquiry " + key]
            node = next(n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE")
            node.image = bpy.data.images.load(str(path), check_existing=True)
        return
    col = bpy.data.collections.new("T1 · Inquiry")
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    # Obsolete lettering in archived base studies. Keep adjacent wayfinding intact.
    for o in bpy.data.collections["Studio · Enquiry"].objects:
        if o.name.split(".")[0] in {
            "Idle crescent",
            "Information plaque",
            "Enquiry type",
        }:
            o.hide_render = o.hide_viewport = True
    # Apply the same setback to the continuous display mesh in archived
    # bases. Fresh studies build this dimension directly in the profile.
    from math import hypot

    for name, key in (("Desk plinth", "plinth"), ("Counter shell", "shell")):
        arc = bpy.data.objects[name + ".001"]
        radius = max(hypot(v.co.x, v.co.y) for v in arc.data.vertices)
        sample = positions[f"enquiry_{key}_1_0"]
        base = design.sections(design.ARCS[1][2])[key]
        target = hypot(sample[0] - x, sample[1] - y) + (base[1] - base[0]) / 2
        for v in arc.data.vertices:
            k = 1 + (target - radius) / hypot(v.co.x, v.co.y)
            v.co.x *= k
            v.co.y *= k
        arc.data.update()
    for o in bpy.data.collections["Studio · Enquiry"].objects:
        if o.name.startswith("Tie rod"):
            o.hide_render = o.hide_viewport = True

    def finish(name, rgb, glow=0):
        m = bpy.data.materials.new("Inquiry " + name)
        m.use_nodes = True
        q = m.node_tree.nodes["Principled BSDF"].inputs
        q["Base Color"].default_value = (*rgb, 1)
        q["Emission Color"].default_value = (*rgb, 1)
        q["Emission Strength"].default_value = glow
        return m

    def artwork(key, gain):
        m = finish(key, (0.013, 0.016, 0.023))
        t = m.node_tree
        tex = t.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(images[key]), check_existing=True)
        tex.extension = "EXTEND"
        q = t.nodes["Principled BSDF"].inputs
        t.links.new(tex.outputs["Color"], q["Emission Color"])
        q["Emission Strength"].default_value = gain
        q["Roughness"].default_value = 0.28
        return m

    def place(name, mesh, mat, p):
        ob = bpy.data.objects.new("Inquiry " + name, mesh)
        col.objects.link(ob)
        ob.location = x + p[0], y + p[1], p[2]
        mesh.materials.append(mat)
        return ob

    def solid(name, mat, p, size, bevel=0):
        mesh = bpy.data.meshes.new(name)
        a, b, c = (k * 0.5 for k in size)
        mesh.from_pydata(
            [(i * a, j * b, k * c) for k in [-1, 1] for j in [-1, 1] for i in [-1, 1]],
            [],
            [
                (0, 2, 3, 1),
                (4, 5, 7, 6),
                (0, 1, 5, 4),
                (2, 6, 7, 3),
                (0, 4, 6, 2),
                (1, 3, 7, 5),
            ],
        )
        ob = place(name, mesh, mat, p)
        if bevel:
            mod = ob.modifiers.new("Edge", "BEVEL")
            mod.width = bevel
            mod.segments = 4
            ob.modifiers.new("Smooth", "WEIGHTED_NORMAL")
        return ob

    def strip(name, mat, steps, point):
        mesh = bpy.data.meshes.new(name)
        uvs = [(i / steps, j) for i in range(steps + 1) for j in (0, 1)]
        mesh.from_pydata(
            [point(u, v) for u, v in uvs],
            [],
            [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(steps)],
        )
        layer = mesh.uv_layers.new()
        for loop in mesh.loops:
            layer.data[loop.index].uv = uvs[loop.vertex_index]
        for f in mesh.polygons:
            f.use_smooth = True
        return place(name, mesh, mat, (0, 0, 0))

    def pixel(u, v):
        t = design.HALF_ANGLE * (2 * u - 1)
        # The display narrows to a point at each end in the side view V18.
        mask = sqrt(max(0.001, 1 - abs(2 * u - 1) ** 2))
        f = 0.5 + (v - 0.5) * mask
        r = design.R0 + (design.R1 - design.R0) * f + 0.004
        return r * sin(t), -r * cos(t), design.Z0 + (design.Z1 - design.Z0) * f

    strip("welcome", artwork("led", 1.13), 192, pixel)
    white = finish("backlit text", (0.93, 0.95, 1), 1.6)
    green = finish("routing", (0.052, 0.152, 0.124))
    charcoal = finish("workstation", (0.037, 0.042, 0.048))
    ivory = bpy.data.materials["Porcelain"]
    silver = bpy.data.materials["Silver edge"]
    for i, a in enumerate(design.ARCS[1][:2]):
        px, py, pz = positions[f"enquiry_cheek_{i}"]
        solid(
            "end return", ivory, (px - x, py - y, pz), (0.054, 0.712, 0.8), 0.015
        ).rotation_euler.z = a
    for key, w, strength in (("emblem", 0.52, 1.18), ("access", 0.31, 0.78)):
        px, py, pz = positions["enquiry_" + key]
        dx, dy = px - x, py - y
        solid("mount", silver, (dx, dy, pz), (w, 0.034, w), 0.008)
        strip(
            key,
            artwork(key, strength),
            1,
            lambda u, v, dx=dx, dy=dy, w=w, pz=pz: (
                dx + w * (u - 0.5),
                dy - 0.018,
                pz + w * (v - 0.5),
            ),
        )

    def label(text, dx, z, width, mat):
        curve = bpy.data.curves.new(text, "FONT")
        curve.body = text
        curve.font = bpy.data.fonts["Noto Sans SC Bold"]
        curve.align_x = curve.align_y = "CENTER"
        curve.extrude = 0.004
        curve.size = 1
        ob = place(text, curve, mat, (dx, -1.9, z))
        ob.rotation_euler.x = pi / 2
        return ob, width

    signs = [
        label("问询", 0.244, 2.94, 0.52, white),
        label("Inquiry", 0.244, 2.716, 0.58, white),
    ]
    for side, cn, en in [
        (-1, "国际/港澳台值机", "International / HK, Macao & Taiwan"),
        (1, "国内值机", "Domestic Check-in"),
    ]:
        cx = 2.38 * side
        signs.extend(
            [
                label(cn, cx, 2.29, 0.153 * len(cn), green),
                label(en, cx, 2.125, 0.042 * len(en), green),
            ]
        )
        solid("arrow", green, (cx, -1.9, 2.634), (0.277, 0.014, 0.023))
        for turn in (-1, 1):
            ob = solid(
                "arrow tip",
                green,
                (cx + side * 0.085, -1.9, 2.634 + 0.058 * turn),
                (0.17, 0.014, 0.022),
            )
            ob.rotation_euler.y = side * turn * pi / 4
    bpy.context.view_layer.update()
    for ob, width in signs:
        ob.scale = (width / ob.dimensions.x,) * 3
    for a in (-0.61, -0.34, 0.49, 0.74):
        # Workstations are loose fittings inferred from V19.
        for name, r, h, size in [
            ("monitor", 4.24, 1.287, (0.46, 0.048, 0.277)),
            ("arm", 4.25, 1.101, (0.05, 0.05, 0.17)),
            ("foot", 4.25, 1.024, (0.229, 0.176, 0.019)),
        ]:
            solid(
                name, charcoal, (r * sin(a), -r * cos(a), h), size, 0.009
            ).rotation_euler.z = a
    for a in (-0.245, 0.30):
        solid(
            "leaflet holder",
            ivory,
            (4.48 * sin(a), -4.48 * cos(a), 1.135),
            (0.19, 0.071, 0.24),
            0.006,
        ).rotation_euler.z = a
        for i in range(3):
            solid(
                "notice",
                green,
                (4.52 * sin(a), -4.52 * cos(a), 1.16 + i * 0.022),
                (0.131, 0.008, 0.009),
            ).rotation_euler.z = a
