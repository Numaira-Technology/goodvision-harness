"""Standing reader in F-phone. The fit is specific to HSR0028-Body-052
and the original F-phone rig. Optional trousers come from Passenger A. The captured
phone hand does not support regrasping or arbitrary arm gestures.
"""

from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from passenger_portrait import HEAD_PIECES
from passenger_scan import import_scan, reading_weights, smooth
from passenger_sleeve import add_sleeve, pose_reader, trim_grip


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


def _tint(body, gain):
    mat = body.data.materials[0]
    tree = mat.node_tree
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    sock = bs.inputs["Base Color"]
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    tree.links.new(sock.links[0].from_socket, mix.inputs[1])
    mix.inputs[2].default_value = (*gain, 1.0)
    tree.links.new(mix.outputs[0], sock)


def _jeans(body):
    # Cut in rest space to preserve the original denim and corrective keys.
    # Disconnected fingertips may also lie below the cut.
    mesh = body.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if mesh.shape_keys and len(bm.verts.layers.shape) != len(
            mesh.shape_keys.key_blocks
        ):
            raise ValueError("Incomplete shape keys")
        cut = bmesh.ops.bisect_plane(
            bm,
            geom=[*bm.verts, *bm.edges, *bm.faces],
            dist=1e-6,
            plane_co=(0, 0, 0.785),
            plane_no=(0, 0, 1),
            clear_outer=True,
        )["geom_cut"]
        stack = [min(bm.verts, key=lambda v: v.co.z)]
        keep = set(stack)
        while stack:
            vert = stack.pop()
            for edge in vert.link_edges:
                other = edge.other_vert(vert)
                if other not in keep:
                    keep.add(other)
                    stack.append(other)
        bmesh.ops.delete(bm, geom=list(set(bm.verts) - keep), context="VERTS")
        boundary = [
            e
            for e in cut
            if isinstance(e, bmesh.types.BMEdge) and e.is_valid and e.is_boundary
        ]
        faces = bmesh.ops.holes_fill(bm, edges=boundary)["faces"]
        if len(faces) != 1:
            raise ValueError("Expected a single continuous waist")
        bmesh.ops.triangulate(bm, faces=faces)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    _tint(body, (0.41, 0.46, 0.54))
    mesh = body.data
    pts = np.array([v.co[:] for v in mesh.vertices])
    h = pts[:, 2]
    t = np.clip((h - 0.647) / (0.785 - 0.647), 0, 1) ** 1.75
    delta = np.column_stack((-0.128 * pts[:, 0] * t, -0.131 * pts[:, 1] * t, 0.135 * t))
    for arr in [mesh.vertices] + (
        [k.data for k in mesh.shape_keys.key_blocks] if mesh.shape_keys else []
    ):
        a = np.empty(len(pts) * 3, "f")
        arr.foreach_get("co", a)
        arr.foreach_set("co", (a.reshape(-1, 3) + delta).astype("f").ravel())
    mesh.update()
    return body


def _lining(rig, extended=False):
    # Inner side at the original scan's fused elbow.
    vertices = []
    faces = []
    rows = 9
    span = 52
    for j in range(rows):
        u = j / (rows - 1)
        for i in range(span):
            theta = -1.34 + 2.68 * i / (span - 1)
            wave = 0.004 * np.sin(15 * theta + u * 1.2) + 0.002 * np.cos(theta * 32)
            if extended:
                wave -= 0.037 * max(0.0, (u - 0.78) / 0.22) ** 2
            vertices.append(
                (
                    -0.052 + (0.174 - 0.038 * u + wave) * np.cos(theta),
                    0.014 + (0.135 - 0.022 * u + wave) * np.sin(theta),
                    (0.864 + u * 0.288 if extended else 0.873 + u * 0.191)
                    - 0.006 * theta**2,
                )
            )
            k = len(vertices) - 1
            if i and j:
                faces.append((k - span - 1, k - span, k, k - 1))
    mesh = bpy.data.meshes.new("Shirt inset")
    mesh.from_pydata(vertices, [], faces)
    ob = bpy.data.objects.new("Traveller.inset", mesh)
    bpy.context.scene.collection.objects.link(ob)
    for color in [
        (0.69, 0.658, 0.634, 1),
        (0.031, 0.044, 0.079, 1),
        (0.50, 0.38, 0.35, 1),
    ]:
        m = bpy.data.materials.new("Shirting")
        if not m.node_tree:
            m.use_nodes = True
        bs = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bs.inputs["Base Color"].default_value = color
        bs.inputs["Roughness"].default_value = 0.76
        mesh.materials.append(m)
    for f in mesh.polygons:
        col = (f.index % (span - 1)) % 9
        f.material_index = 1 if col < 2 else 2 if col == 4 else 0
        f.use_smooth = True
    hip = smooth(np.array(vertices)[:, 2], 1.06, 0.92)
    attach_posed(ob, rig, {"pelvis": hip, "spine_03": 1 - hip})
    return mesh.materials


def _cut_shirt(bm):
    # Preserve the low cuff over the case hand. Bisect along a continuous
    # boundary so extending the hem does not reveal individual triangles.
    def gap(x):
        u = max(0, min(1, (x - 0.144) / 0.030))
        return 0.185 * u * u * (3 - 2 * u)

    for vert in bm.verts:
        vert.co.z += gap(vert.co.x)
    bmesh.ops.bisect_plane(
        bm,
        geom=[*bm.verts, *bm.edges, *bm.faces],
        plane_co=(0, 0, 1.013),
        plane_no=(0, 0, 1),
        clear_inner=True,
        dist=1e-6,
    )
    for vert in bm.verts:
        vert.co.z -= gap(vert.co.x)


def _untucked(x, y, z):
    arm = smooth(x, 0.144, 0.174) * smooth(z, 1.22, 0.88)
    sleeve = smooth(-x, 0.101, 0.152) * smooth(y, -0.150, -0.085)
    t = smooth(z, 1.151, 1.013) * (1 - arm) * (1 - sleeve)
    drop = (
        np.clip((1.117 - z) / 0.104, 0, 1)
        * (1 - arm)
        * (1 - smooth(-y, 0.094, 0.119))
        * (1 - sleeve)
    )
    radius = np.maximum(0.6, np.hypot(x / 0.190, (y - 0.017) / 0.159))
    spread = 1 + t * (0.80 / radius - 0.765)
    return np.column_stack(
        (
            -0.052 - x * spread - 0.019 * arm + 0.017 * sleeve * smooth(z, 1.23, 1.01),
            (y - 0.017) * spread + 0.017 - 0.022 * arm,
            z - (0.144 + 0.010 * np.cos(16 * x) + 0.044 * y) * drop,
        )
    )


def fit_outfit(
    folder: Path, wardrobe: Path | None = None, *, separate_phone: bool = False
):
    """Use F-phone jeans by default or an explicit Passenger A wardrobe."""
    if folder.name != "HSR0028-Body-052":
        raise ValueError("This fit requires HSR0028-Body-052")
    if wardrobe is not None and not wardrobe.is_file():
        raise FileNotFoundError(wardrobe)
    s = bpy.context.scene
    rig = s.objects["Traveller"]
    if separate_phone and wardrobe is not None:
        raise ValueError("Separate grip requires the untucked shirt")
    if not separate_phone:
        _handset(rig)
    if wardrobe is None:
        pants = _jeans(s.objects["Traveller.surface"])
        materials = _lining(rig, separate_phone)
        if separate_phone:
            pose_reader(rig)
            add_sleeve(rig, materials, attach_posed)
    else:
        pants = _trousers(wardrobe, rig)
        s.objects["Traveller.surface"].hide_render = True
        s.objects["Traveller.surface"].hide_set(True)
    for n in (
        *(ob.name for ob in s.objects["Traveller.surface"].children),
        *HEAD_PIECES,
        "Traveller.lashes",
        "chinese-woman-in-casual-clothes strands",
        "Traveller.hem",
        "Traveller.collar",
        *(() if separate_phone else ("Hand_l", "Phone")),
    ):
        for ob in (s.objects[n], *s.objects[n].children_recursive):
            ob.hide_render = True
            ob.hide_set(True)
    a = import_scan(folder, rig.matrix_world.translation)
    a["credit"] += " Mirrored, trimmed at waist and cuff, fitted to Traveller."
    bm = bmesh.new()
    bm.from_mesh(a.data)
    if wardrobe is None:
        _cut_shirt(bm)
    else:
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
    if wardrobe is None:
        target = _untucked(x, y, z)
    else:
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
    if separate_phone:
        trim_grip(a.data, target)
        v = np.array([p.co[:] for p in a.data.vertices])
        z = v[:, 2]
    w = reading_weights(v)
    head = w["head"]
    phone = np.zeros_like(head) if separate_phone else w["forearm"]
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
