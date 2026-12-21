"""Fit the exposed pinna to the single-piece head and hair surface."""

import bmesh
import bpy
from passenger_knit import smooth


def fit_ear(col, body, eyes, locks, donor):
    # The MPFB shape keys change the ear position with stature. Use its
    # unposed base topology, even when the donor rig is gripping the case.
    slot = next(
        i
        for i, mat in enumerate(donor.materials)
        if mat and mat.name.startswith("Human.ears")
    )
    bm = bmesh.new()
    bm.from_mesh(donor)
    bmesh.ops.delete(
        bm,
        geom=[
            f
            for f in bm.faces
            if f.material_index != slot or f.calc_center_median().x < 0
        ],
        context="FACES",
    )
    if not bm.faces:
        bm.free()
        raise ValueError(
            "Expected an exposed ear on the positive X side of the MPFB donor"
        )
    # Coordinates are in the fitted head rest frame, in metres. Recess
    # the open perimeter, especially where the lobe meets the jaw.
    for v in bm.verts:
        a, b, c = v.co
        x = 0.083 + 1.04 * (a - 0.074)
        y = -0.018 + 0.95 * (b + 0.052)
        z = 1.492 + 0.98 * (c - 1.525)
        x += (
            0.16 * (z - 1.49)
            - 0.009 * smooth(y, -0.023, -0.033)
            - 0.005 * smooth(z, 1.481, 1.468)
        )
        if v.is_boundary:
            x -= 0.012
        v.co = (x, y, z)
    for f in bm.faces:
        f.material_index = 0
    mesh = bpy.data.meshes.new("Ear")
    for layer in list(bm.verts.layers.shape.values()):
        bm.verts.layers.shape.remove(layer)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.shade_smooth()
    mesh.materials.append(donor.materials[slot].copy())
    e = bpy.data.objects.new("Traveller.ear", mesh)
    col.objects.link(e)
    e.parent = eyes.parent
    e.parent_type = "BONE"
    e.parent_bone = eyes.parent_bone
    e.matrix_parent_inverse = eyes.matrix_parent_inverse.copy()
    sub = e.modifiers.new("Ear contour", "SUBSURF")
    sub.levels = sub.render_levels = 2
    _tone(e)
    _recess(body)
    _lift_hair(locks.data)
    return e


def _recess(o):
    key = o.shape_key_add(name="Ear seat", from_mix=False)
    key.value = 1
    for v in key.data:
        x, y, z = v.co
        if x < 0.058 or x > 0.103 or y < -0.045 or y > 0.006 or z < 1.45 or z > 1.53:
            continue
        w = (
            smooth(y, -0.031, -0.021)
            * smooth(y, 0.005, -0.008)
            * smooth(z, 1.459, 1.475)
            * smooth(z, 1.526, 1.505)
            * smooth(x, 0.102, 0.091)
            * smooth(x, 0.061, 0.071)
        )
        v.co.x -= w * 0.009


def _tone(e):
    tree = e.data.materials[0].node_tree
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    socket = bs.inputs["Base Color"]
    mult = tree.nodes.new("ShaderNodeMixRGB")
    mult.blend_type = "MULTIPLY"
    mult.inputs[0].default_value = 1
    mult.inputs[2].default_value = (0.58, 0.58, 0.64, 1)
    tree.links.new(socket.links[0].from_socket, mult.inputs[1])
    tree.links.new(mult.outputs[0], socket)
    bs.inputs["Roughness"].default_value = 0.54
    bs.inputs["Subsurface Weight"].default_value = 0.08
    bs.inputs["Subsurface Scale"].default_value = 0.0015


def _lift_hair(mesh):
    for v in mesh.vertices:
        x, y, z = v.co
        if x < 0.070 or y < -0.044 or y > 0.025 or z < 1.446 or z > 1.55:
            continue
        w = (
            smooth(y, -0.041, -0.023)
            * smooth(y, 0.025, 0.003)
            * smooth(z, 1.446, 1.478)
            * smooth(z, 1.55, 1.52)
            * smooth(x, 0.070, 0.081)
        )
        v.co.x += w * max(0.104 - x, 0) * 0.88
