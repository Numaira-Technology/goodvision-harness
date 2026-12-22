"""Standing reader in F-phone. The fit is specific to HSR0028-Body-052
and the Mindfront trousers in the local Passenger A wardrobe. The captured
phone hand does not support regrasping or arbitrary arm gestures.
"""

from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from passenger_portrait import HEAD_PIECES
from passenger_scan import import_scan, reading_weights, smooth


def attach_posed(obj, rig, weights):
    """Recover rest positions from the current pose in rig-local space."""
    if (
        obj.parent
        or obj.vertex_groups
        or any(m.type == "ARMATURE" for m in obj.modifiers)
    ):
        raise ValueError(f"{obj.name} is already bound")
    mesh = obj.data
    count = len(mesh.vertices)
    bpy.context.view_layer.update()

    # Solve with float32 weights because that is the precision Blender stores.
    stored = {name: np.asarray(w, dtype=np.float32) for name, w in weights.items()}
    total = np.zeros(count)
    blend = np.zeros((count, 4, 4))
    for name, w in stored.items():
        if w.shape != (count,) or not np.all(np.isfinite(w) & (w >= 0)):
            raise ValueError(f"{name}: expected {count} finite non-negative weights")
        pose_bone = rig.pose.bones[name]
        bone = pose_bone.bone
        if (
            not bone.use_deform
            or bone.bbone_segments != 1
            or bone.use_envelope_multiply
        ):
            raise ValueError(f"{name}: bone must deform linearly by vertex group only")
        total += w
        blend += w[:, None, None] * np.array(
            pose_bone.matrix @ bone.matrix_local.inverted()
        )
    if not np.allclose(total, 1.0, rtol=0, atol=1e-4):
        raise ValueError("Weights must sum to one for every vertex")
    blend /= total[:, None, None]  # The Armature modifier normalizes the same way.

    linear = blend[:, :3, :3]
    singular = np.flatnonzero(~(np.linalg.cond(linear) < 1e4))
    if singular.size:
        raise ValueError(
            f"{singular.size} singular blend matrices, first vertex {singular[0]}"
        )
    target = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", target)
    offset = target.reshape(-1, 3) - blend[:, :3, 3]
    rest = np.linalg.solve(linear, offset[..., None])[..., 0]

    mesh.vertices.foreach_set("co", rest.astype(np.float32).ravel())
    mesh.update()
    for name, w in stored.items():
        group = obj.vertex_groups.new(name=name)
        for index in np.flatnonzero(w).tolist():
            group.add([index], float(w[index]), "REPLACE")
    obj.parent = rig
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = rig
    modifier.use_vertex_groups = True
    modifier.use_bone_envelopes = False
    modifier.use_deform_preserve_volume = False


def _trousers(path, rig):
    s = bpy.context.scene
    with bpy.data.libraries.load(str(path.resolve())) as (_, dst):
        dst.collections = ["Passenger A"]
    col = dst.collections[0]
    s.collection.children.link(col)
    try:
        graph = bpy.context.evaluated_depsgraph_get()
        o = next(o for o in col.objects if "female_trousers" in o.name)
        ev = o.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(
            ev, preserve_all_data_layers=True, depsgraph=graph
        )
        mesh.transform(ev.matrix_world)
    finally:
        s.collection.children.unlink(col)
    pants = bpy.data.objects.new("Traveller.trousers", mesh)
    s.collection.objects.link(pants)
    pants.vertex_groups.clear()
    # The cast material mixes in a front projection. Use the garment's own
    # UVs on both sides, independent of the cast pose and camera.
    images = {
        Path(n.image.filepath).name: n.image
        for n in mesh.materials[0].node_tree.nodes
        if n.type == "TEX_IMAGE"
    }
    mat = bpy.data.materials.new("F_Trousers_01")
    if not mat.node_tree:
        mat.use_nodes = True
    mat["credit"] = (
        "F_Trousers_01, Mindfront (Sweden), "
        "http://www.makehumancommunity.org, CC BY 4.0 "
        "https://creativecommons.org/licenses/by/4.0/. "
        "Reshaped, rebound and resurfaced."
    )
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    bs = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bs.inputs["Roughness"].default_value = 0.79
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"

    def texture(name):
        im = nodes.new("ShaderNodeTexImage")
        im.image = images[name]
        link(uv.outputs[0], im.inputs["Vector"])
        return im.outputs["Color"]

    wash = nodes.new("ShaderNodeMixRGB")
    wash.inputs[0].default_value = 0.78
    wash.inputs[2].default_value = (0.036, 0.056, 0.087, 1)
    desat = nodes.new("ShaderNodeRGBToBW")
    link(texture("F_Trousers_01.png"), desat.inputs[0])
    link(desat.outputs[0], wash.inputs[1])
    link(wash.outputs[0], bs.inputs["Base Color"])
    normal = nodes.new("ShaderNodeNormalMap")
    normal.uv_map = uv.uv_map
    normal.inputs["Strength"].default_value = 0.55
    link(texture("F_Trousers_01_NRM.png"), normal.inputs["Color"])
    link(normal.outputs[0], bs.inputs["Normal"])
    mesh.materials[0] = mat
    x, y, z = np.array([p.co[:] for p in mesh.vertices]).T
    left = x >= 0

    ankle = smooth(z, 0.09, 0.193)
    knee = smooth(z, 0.34, 0.57)
    hip = smooth(z, 0.68, 0.841)
    # Fit by horizontal section. Scaling the calves uniformly produces a
    # second bulge above the ankle instead of a straight trouser leg.
    levels = [0.085, 0.15, 0.23, 0.34, 0.42, 0.55, 0.71]
    radius = np.interp(z, levels, [0.03, 0.034, 0.052, 0.063, 0.066, 0.07, 0.09])
    radius_y = np.interp(z, levels, [0.043, 0.041, 0.057, 0.064, 0.07, 0.08, 0.10])
    center = np.interp(z, levels, [0.093, 0.098, 0.10, 0.101, 0.095, 0.085, 0.089])
    cy = np.interp(z, levels, [-0.035, -0.026, -0.02, -0.022, -0.044, -0.052, -0.037])
    drop = smooth(z, 0.722, 0.52)
    axis = np.where(left, 1, -1)
    hem = smooth(z, 0.47, 0.095)
    xt = np.where(left, 0.058 + 0.009 * hem, -0.128 + 0.011 * hem)
    yt = np.where(left, -0.099 + 0.003 * hem, -0.032 + 0.060 * hem)
    xx = (x - 0.052) * (1 - drop) + (
        xt + (x - axis * center) * (0.080 - 0.012 * hem) / radius
    ) * drop
    yy = (y + 0.012) * (1 - drop) + (
        yt + (y - cy) * (0.089 - 0.012 * hem) / radius_y
    ) * drop
    zz = z + 0.068 * smooth(z, 0.66, 0.93) - 0.019 * smooth(z, 0.23, 0.085)
    mesh.vertices.foreach_set("co", np.column_stack((xx, yy, zz)).astype("f").ravel())
    mesh.update()
    weights = {"pelvis": hip}
    for side, mask in [("l", left), ("r", ~left)]:
        weights["foot_" + side] = (1 - ankle) * mask
        weights["calf_" + side] = (ankle - knee) * mask
        weights["thigh_" + side] = (knee - hip) * mask
    attach_posed(pants, rig, weights)
    return pants


def _handset(rig):
    from mathutils import Vector

    # Glossy surfaces were lost during capture. The surviving rim gives
    # both axes of the phone in the mirrored reader's local frame.
    normal = Vector((-0.16, 0.34, 0.93)).normalized()
    width = Vector((0.87, 0.49, -0.03)).normalized()
    length = normal.cross(width).normalized()
    width = length.cross(normal)
    center = Vector((0.052, -0.28, 1.184)) + length * 0.064
    bpy.ops.mesh.primitive_cube_add(size=1)
    shell = bpy.context.object
    shell.name = "Traveller.handset"
    for v in shell.data.vertices:
        x, y, z = v.co
        v.co = (
            center + width * (0.073 * x) + length * (0.142 * y) + normal * (0.009 * z)
        )
    shell.data.update()
    m = bpy.data.materials.new("Graphite")
    if not m.node_tree:
        m.use_nodes = True
    bs = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bs.inputs["Base Color"].default_value = (0.048, 0.040, 0.033, 1)
    bs.inputs["Roughness"].default_value = 0.28
    shell.data.materials.append(m)
    attach_posed(shell, rig, {"lowerarm_l": np.ones(8)})
    bevel = shell.modifiers.new("Case edge", "BEVEL")
    bevel.width = 0.003
    bevel.segments = 3
    return shell


def fit_outfit(folder: Path, wardrobe: Path):
    if folder.name != "HSR0028-Body-052":
        raise ValueError("This fit requires HSR0028-Body-052")
    if not wardrobe.is_file():
        raise FileNotFoundError(wardrobe)
    s = bpy.context.scene
    rig = s.objects["Traveller"]
    _handset(rig)
    pants = _trousers(wardrobe, rig)
    for n in (
        "Traveller.surface",
        *HEAD_PIECES,
        "Traveller.lashes",
        "chinese-woman-in-casual-clothes strands",
        "Traveller.hem",
        "Traveller.collar",
        "Hand_l",
        "Phone",
    ):
        for ob in (s.objects[n], *s.objects[n].children_recursive):
            ob.hide_render = True
            ob.hide_set(True)
    a = import_scan(folder, rig.matrix_world.translation)
    a["credit"] += " Mirrored, trimmed at waist and cuff, fitted to Traveller."
    # The sleeve on the case side extends below the waist. Keep its
    # cuff over the existing hand and taper the shirt inside the new belt.
    bm = bmesh.new()
    bm.from_mesh(a.data)
    bmesh.ops.delete(
        bm,
        geom=[v for v in bm.verts if v.co.z < (0.828 if v.co.x > 0.17 else 0.981)],
        context="VERTS",
    )
    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.to_mesh(a.data)
    bm.free()
    v = np.array([p.co[:] for p in a.data.vertices])
    x, y, z = v.T
    w = reading_weights(v)
    t = smooth(z, 1.017, 0.980)
    arm = smooth(x, 0.133, 0.17) * smooth(z, 1.22, 0.86)
    target = np.column_stack(
        (
            -0.052 - x * (1 - 0.26 * t * (1 - arm)) - 0.010 * arm,
            y * (1 - 0.22 * t * (1 - arm)) - 0.019 * arm,
            z,
        )
    )
    a.data.vertices.foreach_set("co", target.astype("f").ravel())
    a.data.update()
    head = w["head"]
    phone = w["forearm"]
    hip = smooth(z, 1.06, 0.92) * (1 - phone)
    attach_posed(
        a,
        rig,
        {
            "head": head,
            "lowerarm_l": phone,
            "pelvis": hip,
            "spine_03": np.clip(1 - head - phone - hip, 0, 1),
        },
    )
    bpy.context.view_layer.update()
    return a, pants, rig
