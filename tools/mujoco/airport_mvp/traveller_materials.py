"""Register local look-development plates in the fitting pose, before animation."""

import bpy
import numpy as np

# Source and target pixel landmarks at hairline, eyes, nose, lips and chin.
LANDMARKS = [
    ((180, 279, 339, 374, 427), (215, 330, 397, 436, 495), 273, 1.08),
    ((198, 307, 375, 415, 472), (239, 355, 426, 470, 542), 817, 1.12),
    ((163, 261, 319, 352, 402), (196, 313, 380, 419, 479), 1358, 1.14),
    ((181, 284, 346, 380, 438), (222, 336, 403, 444, 505), 1903, 1.065),
]
CLOTH = [
    [(0.65, 0.52, 0.385), (0.085, 0.135, 0.21), (0.68, 0.67, 0.62)],
    [(0.092, 0.122, 0.182), (0.049, 0.047, 0.054), (0.024, 0.019, 0.019)],
    [(0.174, 0.039, 0.05), (0.022, 0.026, 0.046), (0.024, 0.018, 0.017)],
    [(0.016, 0.023, 0.05), None, (0.018, 0.014, 0.016)],
]


def fade(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def layer(obj, index, height, folder, kind):
    mesh = obj.data
    # Temporarily preserve vertex indices, leaving armature deformation on.
    mods = [
        m for m in obj.modifiers if m.type in ("MASK", "SUBSURF") and m.show_viewport
    ]
    for mod in mods:
        mod.show_viewport = False
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if len(ev.data.vertices) != len(mesh.vertices):
        raise ValueError("Fit the atlas before topology-changing modifiers")
    x, _y, z = np.array([ev.matrix_world @ v.co for v in ev.data.vertices]).T
    front = np.array(
        [
            -(ev.matrix_world.to_3x3().normalized() @ v.normal).y
            for v in ev.data.vertices
        ]
    )
    for mod in mods:
        mod.show_viewport = True
    face = kind in ("skin", "hair")
    if face:
        src, dst, cx, scale = LANDMARKS[index]
        v0 = 312 + (height - 0.137 - z) * 2048 / 1.44
        u = (cx + x * 2048 / 1.44 * scale) / 2172
        v = np.interp(v0, [0, *src, 624], [30, *dst, 694]) / 724
        alpha = (
            fade(front, -0.12, 0.46)
            * fade(v0, 518, src[-1])
            * fade(abs(x), 0.084, 0.062)
        )
        if kind == "skin":
            alpha *= fade(v0, src[0] - 8, src[0] + 19)
            # On the shorter neck the portrait otherwise projects dark
            # background onto the side of the neck after head rotation.
            if index == 2:
                alpha *= fade(v0, src[-1] + 16, src[-1] - 32)
        else:
            alpha *= fade(v0, src[0] + 24, src[0] - 10) * fade(v0, 109, 139)
    else:
        u = (index + 0.5 + x * 0.978 / 1.02) / 4
        v = 0.5 + (0.9 - z) * 1920 / 4.08 / 930
        alpha = 0.88 * fade(front, 0.1, 0.65)
        # The source photograph includes hands in front of the hip fabric.
        if kind == "top" and index == 2:
            # The long burgundy hem falls below both thumbs in the plate.
            alpha *= 1 - fade(abs(x), 0.085, 0.127) * fade(z, 0.90, 0.84)
        elif kind == "bottom" or (index == 3 and kind == "top"):
            alpha *= 1 - fade(abs(x), 0.105, 0.148) * fade(z, 0.62, 0.72) * fade(
                z, 0.99, 0.89
            )
        if kind == "bottom":
            alpha *= fade(
                z, [0.91, 0.93, 0.70, 0.85][index], [0.82, 0.83, 0.62, 0.75][index]
            )
        if kind == "top":
            alpha *= fade(z, height - 0.28, height - 0.39)
            if index == 3:
                alpha *= fade(z, 1.49, 1.19) * (
                    1 - 0.96 * fade(z, 0.73, 0.855) * fade(z, 1.02, 0.87)
                )
    name = "Portrait" if face else "Fabric"
    loop = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop)
    uv = mesh.uv_layers.new(name=name, do_init=False)
    uv.data.foreach_set("uv", np.stack([u, 1 - v], axis=1)[loop].astype("f").ravel())
    mask = mesh.attributes.new(name=name + " mix", type="FLOAT", domain="POINT")
    mask.data.foreach_set("value", alpha.astype("f"))
    if kind == "skin":
        obj.active_material_index = 0
        for slot in obj.material_slots:
            if slot.name.endswith(".lips"):
                slot.material = mesh.materials[0]
    tree = obj.active_material.node_tree
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    link = tree.links.new

    def node(kind):
        return tree.nodes.new("ShaderNode" + kind)

    coord = node("UVMap")
    coord.uv_map = name
    image = node("TexImage")
    image.image = bpy.data.images.load(
        str(folder / ("faces.png" if face else "fabric.png")), check_existing=True
    )
    image.extension = "EXTEND"
    link(coord.outputs[0], image.inputs["Vector"])
    factor = node("Attribute")
    factor.attribute_name = mask.name
    mix = node("MixRGB")
    link(factor.outputs["Fac"], mix.inputs[0])
    base = bs.inputs["Base Color"]
    if face:
        link(base.links[0].from_socket, mix.inputs[1])
        if kind == "skin":
            bs.inputs["Subsurface Weight"].default_value = 0.055
            bs.inputs["Subsurface Scale"].default_value = 0.003
    else:
        tint = CLOTH[index][{"top": 0, "bottom": 1, "shoe": 2}[kind]]
        mix.inputs[1].default_value = (*tint, 1)
        if kind == "shoe" or (kind == "top" and index == 3):
            original = node("MixRGB")
            original.inputs[0].default_value = 0.55 if index == 3 else 0.32
            original.inputs[1].default_value = (*tint, 1)
            link(base.links[0].from_socket, original.inputs[2])
            link(original.outputs[0], mix.inputs[1])
        noise = node("TexNoise")
        noise.inputs["Scale"].default_value = 280
        bump = node("Bump")
        bump.inputs["Strength"].default_value = 0.24
        bump.inputs["Distance"].default_value = 0.00065
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], bs.inputs["Normal"])
    link(image.outputs[0], mix.inputs[2])
    link(mix.outputs[0], base)
    if kind == "top" and index == 2:
        from traveller_sweater import fit_long_sweater

        fit_long_sweater(obj, tree, image.image, mix.inputs[1])
    for slot, value in [
        ("Roughness", 0.55 if face else 0.69),
        ("Specular IOR Level", 0.21 if face else 0.14),
    ]:
        for old in list(bs.inputs[slot].links):
            tree.links.remove(old)
        bs.inputs[slot].default_value = value
