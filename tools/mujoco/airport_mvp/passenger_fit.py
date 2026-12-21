"""Fit a one-piece passenger by separating contact seams before weight assignment."""

import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

NAME = "chinese-woman-in-casual-clothes"


def seam(z):
    return float(
        np.interp(
            z,
            [0.63, 0.80, 0.91, 1.04, 1.14, 1.24],
            [0.188, 0.188, 0.18, 0.153, 0.141, 0.136],
        )
    )


def cut(mesh, sign, low, high):
    # Flatten only in the temporary cutting coordinates. A straight plane in
    # object space slices into the hip at one end or the elbow at the other.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    if sign:
        for v in bm.verts:
            v.co.x -= sign * seam(v.co.z)
    zone = [
        f
        for f in bm.faces
        if low - 0.02 < f.calc_center_median().z < high + 0.02
        and abs(f.calc_center_median().x) < 0.065
    ]
    edges = {e for f in zone for e in f.edges}
    verts = {v for e in edges for v in e.verts}
    res = bmesh.ops.bisect_plane(
        bm,
        geom=[*verts, *edges, *zone],
        dist=0.000001,
        plane_co=(0, 0, 0),
        plane_no=(1, 0, 0),
    )
    split = [
        e
        for e in res["geom_cut"]
        if isinstance(e, bmesh.types.BMEdge)
        and low < (e.verts[0].co.z + e.verts[1].co.z) * 0.5 < high
    ]
    if not split:
        raise ValueError("No contact seam at the expected landmark")
    bmesh.ops.split_edges(bm, edges=split)
    bounds = [e for e in bm.edges if e.is_boundary]
    # The two ends shared at the armpit form a single perimeter. Filling
    # that perimeter directly would weld both sides of the cut together again.
    tag = bm.verts.layers.int.get("panel") or bm.verts.layers.int.new("panel")
    panels = []
    partitions = {
        s: {e for e in bounds if s * e.link_faces[0].calc_center_median().x > 0}
        for s in (-1, 1)
    }
    for side in (-1, 1):
        remaining = partitions[side]
        while remaining:
            edge = remaining.pop()
            ring = list(edge.verts)
            while True:
                for e in list(remaining):
                    if ring[-1] in e.verts:
                        ring.append(e.other_vert(ring[-1]))
                    elif ring[0] in e.verts:
                        ring.insert(0, e.other_vert(ring[0]))
                    else:
                        continue
                    remaining.remove(e)
                    break
                else:
                    break
            ring = list(dict.fromkeys(ring))
            for v in ring:
                v[tag] = side if sign else 2 * side
            if len(ring) >= 3 and not bm.faces.get(ring):
                panels.append(bm.faces.new(ring))
    for f in panels:
        f.material_index = 2 if sign else 1
        f.smooth = True
    for height in np.arange(low, high, 0.018):
        fs = [
            f
            for f in bm.faces
            if f.material_index
            and min(v.co.z for v in f.verts) < height < max(v.co.z for v in f.verts)
            and all(abs(v.co.x) < 0.00001 for v in f.verts)
        ]
        if not fs:
            continue
        es = {e for f in fs for e in f.edges}
        vs = {v for e in es for v in e.verts}
        bmesh.ops.bisect_plane(
            bm,
            geom=[*fs, *es, *vs],
            dist=0.00001,
            plane_co=(0, 0, height),
            plane_no=(0, 0, 1),
        )
    caps = [
        f
        for f in bm.faces
        if f.material_index and all(abs(v.co.x) < 0.00001 for v in f.verts)
    ]
    for f in caps:
        z = f.calc_center_median().z
        if sign and z < 0.806:
            t = next((v[tag] for v in f.verts if v[tag]), 0)
            f.material_index = 3 if sign * t > 0 else 1
    bmesh.ops.triangulate(bm, faces=caps, ngon_method="BEAUTY")
    for v in bm.verts:
        if abs(v.co.x) > 0.00001:
            continue
        far = [
            other
            for e in v.link_edges
            if abs((other := e.other_vert(v)).co.x) > 0.00001
        ]
        if far:
            v[tag] = (1 if sum(o.co.x for o in far) > 0 else -1) * (1 if sign else 2)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if sign:
        for v in bm.verts:
            v.co.x += sign * seam(v.co.z)
    if sign:
        region = [
            v
            for v in bm.verts
            if abs(v[tag]) == 1 and 0.68 < v.co.z < 1.177 and v.co.x * sign > 0
        ]
        for _ in range(4):
            bmesh.ops.smooth_vert(
                bm,
                verts=region,
                factor=0.46,
                use_axis_x=True,
                use_axis_y=True,
                use_axis_z=False,
            )
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def smooth(z, a, b):
    t = min(1, max(0, (z - a) / (b - a)))
    return t * t * (3 - 2 * t)


def make_rig(col):
    data = bpy.data.armatures.new("Traveller")
    rig = bpy.data.objects.new("Traveller", data)
    col.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")

    def add(name, a, b, parent=None):
        bone = data.edit_bones.new(name)
        bone.head = a
        bone.tail = b
        if parent:
            bone.parent = data.edit_bones[parent]

    add("Root", (0, 0, 0), (0, 0, 0.12))
    add("pelvis", (0, 0, 0.80), (0, 0, 0.91), "Root")
    add("spine_01", (0, 0, 0.91), (0, 0, 1.04), "pelvis")
    add("spine_02", (0, 0, 1.04), (0, 0, 1.18), "spine_01")
    add("spine_03", (0, 0, 1.18), (0, 0.02, 1.32), "spine_02")
    add("neck_01", (0, 0.02, 1.32), (0, 0.028, 1.43), "spine_03")
    add("head", (0, 0.028, 1.43), (0, 0.028, 1.60), "neck_01")
    for s, k in [(-1, "_r"), (1, "_l")]:
        shoulder = (s * 0.159, 0.027, 1.275)
        elbow = (s * 0.205, 0.008, 1.035)
        hand = (s * 0.223, -0.043, 0.805)
        hip = (s * 0.087, 0.01, 0.814)
        knee = (s * 0.086, 0.008, 0.475)
        ankle = (s * 0.075, 0.05, 0.091)
        toe = (s * 0.083, -0.088, 0.042)
        add("clavicle" + k, (0, 0.02, 1.28), shoulder, "spine_03")
        add("upperarm" + k, shoulder, elbow, "clavicle" + k)
        add("lowerarm" + k, elbow, hand, "upperarm" + k)
        add("hand" + k, hand, (s * 0.22, -0.065, 0.694), "lowerarm" + k)
        add("thigh" + k, hip, knee, "pelvis")
        add("calf" + k, knee, ankle, "thigh" + k)
        add("foot" + k, ankle, toe, "calf" + k)
        add("ball" + k, toe, (s * 0.088, -0.138, 0.035), "foot" + k)
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def bind(obj, rig):
    mesh = obj.data
    groups = {b.name: obj.vertex_groups.new(name=b.name) for b in rig.data.bones}
    for v in mesh.vertices:
        x, _, z = v.co
        side = 1 if x >= 0 else -1
        k = "_l" if side == 1 else "_r"
        # Adjacent triangles resolve the two vertices at a split edge.
        d = abs(x) - seam(z)
        panel = mesh.attributes["panel"].data[v.index].value
        if abs(panel) == 2:
            k = "_l" if panel > 0 else "_r"
        if abs(panel) == 1:
            d = side * panel * 0.001

        def blend(a, b, t, v=v):
            if t < 1:
                groups[a].add([v.index], 1 - t, "REPLACE")
            if t > 0:
                groups[b].add([v.index], t, "REPLACE")

        if d > 0 and 0.595 < z < 1.36:
            if z < 0.91:
                blend("hand" + k, "lowerarm" + k, smooth(z, 0.77, 0.837))
            elif z < 1.16:
                blend("lowerarm" + k, "upperarm" + k, smooth(z, 0.974, 1.096))
            else:
                blend(
                    "upperarm" + k,
                    "spine_03",
                    max(
                        (1 - smooth(abs(x), 0.133, 0.184)) * smooth(z, 1.16, 1.207),
                        smooth(z, 1.245, 1.36),
                    ),
                )
        elif z < 0.895:
            if z < 0.20:
                blend("foot" + k, "calf" + k, smooth(z, 0.073, 0.147))
            elif z < 0.63:
                blend("calf" + k, "thigh" + k, smooth(z, 0.396, 0.555))
            else:
                blend(
                    "thigh" + k,
                    "pelvis",
                    smooth(
                        z,
                        0.675 + 0.10 * smooth(abs(x), 0.01, 0.09),
                        0.755 + 0.105 * smooth(abs(x), 0.01, 0.09),
                    ),
                )
        elif z < 1.08:
            blend("pelvis", "spine_01", smooth(z, 0.895, 0.97))
        elif z < 1.285:
            blend("spine_01", "spine_03", smooth(z, 1.08, 1.22))
        else:
            blend("spine_03", "head", smooth(z, 1.309, 1.434))
    mod = obj.modifiers.new("Traveller", "ARMATURE")
    mod.object = rig
    mod.use_deform_preserve_volume = True
    obj.modifiers.move(len(obj.modifiers) - 1, 0)


def hands(rig, obj, col, donor):
    # The source has no separate fingers or inner palms. Pose the donor
    # against both props before baking the hands onto the wrist bones.
    with bpy.data.libraries.load(str(donor)) as (_, dst):
        dst.collections = ["Passenger A"]
    old = dst.collections[0]
    bpy.context.scene.collection.children.link(old)
    bpy.context.view_layer.update()
    sys.path.insert(0, str(Path(__file__).parent))
    from passenger_hands import pose_grip, release_folds
    from traveller_cast import point_bone

    skin = old.objects["A.skin"]
    bones = old.objects["A.rig"]
    pose_grip(bones)
    # Curl at the knuckles before baking the donor pose. Squeezing the
    # whole palm in world space flattened the fingers when viewed in profile.
    for i, finger in enumerate(("index", "middle", "ring", "pinky")):
        for joint, bend in enumerate((12, 38, 57), start=1):
            angle = math.radians(bend + i * 5)
            point_bone(
                bones,
                f"{finger}_0{joint}_l",
                (-math.sin(angle), 0.04 - 0.025 * i, -math.cos(angle)),
            )
    point_bone(bones, "thumb_01_l", (-0.58, -0.62, -0.52))
    point_bone(bones, "thumb_02_l", (-0.5, -0.34, -0.8))
    point_bone(bones, "thumb_03_l", (-0.33, 0.24, -0.94))
    for mod in skin.modifiers:
        if mod.type == "MASK" and "Hide helpers" != mod.name:
            mod.show_viewport = False
        if mod.type == "SUBSURF":
            mod.show_viewport = False
    ev = skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    tag = bm.verts.layers.int.get("panel")
    for s, side in [(-1, "_r"), (1, "_l")]:
        name = "hand" + side
        wrist = bones.matrix_world @ bones.pose.bones[name].head
        palm = bpy.data.meshes.new_from_object(ev)
        palm.transform(skin.matrix_world)
        hand = bmesh.new()
        hand.from_mesh(palm)

        def near(v, wrist=wrist):
            p = v.co - wrist
            return -0.24 < p.z < 0.045 and abs(p.x) < 0.10 and abs(p.y) < 0.12

        bmesh.ops.delete(
            hand, geom=[v for v in hand.verts if not near(v)], context="VERTS"
        )
        # Remove disconnected pants/hip fragments by connected component.
        seed = min(hand.verts, key=lambda v: (v.co - wrist).length)
        visited = {seed}
        pending = [seed]
        while pending:
            v = pending.pop()
            for edge in v.link_edges:
                t = edge.other_vert(v)
                if t not in visited:
                    visited.add(t)
                    pending.append(t)
        bmesh.ops.delete(hand, geom=list(set(hand.verts) - visited), context="VERTS")
        for v in hand.verts:
            if s == 1:
                local = v.co - wrist
                v.co.y -= 0.016 * smooth(local.z, -0.006, 0.035)
            v.co.x = wrist.x + (v.co.x - wrist.x) * (
                1 + 0.16 * smooth(v.co.z - wrist.z, -0.055, 0.018)
            )
        if s < 0:
            release_folds(hand)
        hand.to_mesh(palm)
        hand.free()
        palm.update()
        instance = bpy.data.objects.new("Hand" + side, palm)
        col.objects.link(instance)
        instance.modifiers.new("Hand contour", "SUBSURF").render_levels = 1
        instance.parent = rig
        instance.parent_type = "BONE"
        instance.parent_bone = name
        bpy.context.view_layer.update()
        anchor = rig.data.bones[name].head_local
        offset = anchor - wrist
        instance.matrix_world = Matrix.Translation(offset)
        if s < 0:
            # Keep the case under the fitted grip and change only the
            # telescoping length in Z, so the wheels stay on the floor.
            case_offset = offset + Vector((0.004, 0, 0.0014))
            for part in list(old.objects):
                if not part.parent or part.parent.name != "A.accessories":
                    continue
                if part.name.split(".")[0] in ("Tote", "Strap", "Hem", "Tag"):
                    continue
                prop = part.copy()
                prop.parent = None
                col.objects.link(prop)
                prop.location.x += case_offset.x
                prop.location.y += case_offset.y
                if part.name.startswith("Rail"):
                    prop.location.z += case_offset.z / 2
                    prop.scale.z *= (
                        prop.dimensions.z + case_offset.z
                    ) / prop.dimensions.z
                if part.name.startswith("Handle"):
                    prop.location.z += case_offset.z

        def on_arm(v, s=s):
            return s * v.co.x > 0.14 and (
                s * v[tag] == 1 or s * v.co.x > seam(v.co.z) + 0.000001
            )

        region = [
            f
            for f in bm.faces
            if 0.73 < f.calc_center_median().z < 0.86
            and all(on_arm(v) for v in f.verts)
        ]
        edges = {e for f in region for e in f.edges}
        verts = {v for e in edges for v in e.verts}
        bmesh.ops.bisect_plane(
            bm,
            geom=[*region, *edges, *verts],
            dist=0.000001,
            plane_co=(0, 0, 0.802),
            plane_no=(0, 0, 1),
        )
        bmesh.ops.delete(
            bm,
            geom=[v for v in bm.verts if 0.60 < v.co.z < 0.80199 and on_arm(v)],
            context="VERTS",
        )
        holes = bmesh.ops.holes_fill(
            bm, edges=[e for e in bm.edges if e.is_boundary], sides=0
        )
        for face in holes["faces"]:
            face.material_index = 2
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    bpy.context.scene.collection.children.unlink(old)
    return skin.data


def fade_seams(obj):
    mesh = obj.data
    # Sleeve overlaps and baked-in fingers survive the original side projection.
    # Reuse clean denim further down the same leg in the fitting coordinates.
    hip = mesh.attributes.new(name="Hip", type="FLOAT", domain="POINT")
    uv = mesh.uv_layers.new(name="Denim sample", do_init=False)
    for loop in mesh.loops:
        x, y, z = mesh.vertices[loop.vertex_index].co
        # The ankle used to sample below the atlas, and the knee picked
        # up the shoe. Use a continuous strip within the jeans instead.
        sample_z = z - 0.19 if z >= 0.52 else 0.33 + (0.52 - z) * 0.58
        uv.data[loop.index].uv = (
            (385 + (0.092 + (y + 0.01) * 0.54) * 1042) / 1520,
            1 - (1850 - sample_z * 1067) / 1920,
        )
    field = mesh.attributes.new(name="Seam fade", type="FLOAT", domain="POINT")
    for v in mesh.vertices:
        x, _, z = v.co
        distance = abs(abs(x) - seam(z))
        hip.data[v.index].value = (
            smooth(abs(x), 0.10, 0.15)
            * smooth(z, 0.575, 0.669)
            * (1 - smooth(z, 0.815, 0.827))
        )
        # The two closed panels run up to the crotch. The front UV
        # projection paints a solid blue wedge on them when legs part.
        inseam = (
            smooth(z, 0.076, 0.114)
            * smooth(z, 0.778, 0.704)
            * smooth(abs(x), 0.072, 0.033)
        )
        hip.data[v.index].value = max(hip.data[v.index].value, inseam)
        field.data[v.index].value = (
            (1 - smooth(distance, 0.007, 0.031))
            * smooth(z, 0.779, 0.832)
            * (1 - smooth(z, 1.16, 1.234))
        )
    mat = mesh.materials[0]
    tree = mat.node_tree
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    link = tree.links.new
    color = bs.inputs["Base Color"]
    amount = tree.nodes.new("ShaderNodeAttribute")
    amount.attribute_name = field.name
    mix = tree.nodes.new("ShaderNodeMixRGB")
    link(color.links[0].from_socket, mix.inputs[1])
    link(amount.outputs["Fac"], mix.inputs[0])
    mix.inputs[2].default_value = (0.49, 0.46, 0.41, 1)
    den = tree.nodes.new("ShaderNodeMixRGB")
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = next(
        n.image
        for n in tree.nodes
        if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("textile")
    )
    coord = tree.nodes.new("ShaderNodeUVMap")
    coord.uv_map = uv.name
    link(coord.outputs[0], tex.inputs[0])
    patch = tree.nodes.new("ShaderNodeAttribute")
    patch.attribute_name = hip.name
    link(patch.outputs["Fac"], den.inputs[0])
    link(mix.outputs[0], den.inputs[1])
    link(tex.outputs[0], den.inputs[2])
    link(den.outputs[0], color)
    mesh.uv_layers.active_index = 0
    mesh.uv_layers[0].active_render = True
    # Use a clean section of the sweater's actual ribbing over the side patches.
    hem = mesh.uv_layers.new(name="Side knit", do_init=False)

    def cuff(v):
        x, _, z = v.co
        tag = mesh.attributes["panel"].data[v.index].value
        return 0.8019 < z < 0.887 and (
            tag * x > 0 or (tag == 0 and abs(x) > seam(z) + 1e-6)
        )

    for loop in mesh.loops:
        vertex = mesh.vertices[loop.vertex_index]
        x, y, z = vertex.co
        if cuff(vertex):
            z += 0.045
        hem.data[loop.index].uv = (
            (385 + y * 845) / 1520,
            1 - (1850 - (z - 0.006) * 1067) / 1920,
        )
    uvnode = tree.nodes.new("ShaderNodeUVMap")
    uvnode.uv_map = hem.name
    sample = tree.nodes.new("ShaderNodeTexImage")
    sample.image = tex.image
    link(uvnode.outputs[0], sample.inputs[0])
    fac = mesh.attributes.new(name="Side hem", type="FLOAT", domain="POINT")
    for v in mesh.vertices:
        x, y, z = v.co
        fac.data[v.index].value = (
            smooth(abs(x), 0.124, 0.17)
            * (1 - smooth(z, 0.855, 0.92))
            * smooth(z, 0.815, 0.827)
            * (1 - smooth(abs(x), 0.19, 0.206))
        )
        # Both cuffs touched denim before cutting. Preserve the garment
        # boundary on the now independently moving arms.
        if cuff(v):
            hip.data[v.index].value = 0
            fac.data[v.index].value = 1 - smooth(z, 0.835, 0.887)
    amt = tree.nodes.new("ShaderNodeAttribute")
    amt.attribute_name = fac.name
    cloth = tree.nodes.new("ShaderNodeMixRGB")
    link(amt.outputs["Fac"], cloth.inputs[0])
    link(den.outputs[0], cloth.inputs[1])
    link(sample.outputs[0], cloth.inputs[2])
    link(cloth.outputs[0], color)
    mesh.uv_layers.active_index = 0
    mesh.uv_layers[0].active_render = True
    for poly in mesh.polygons:
        if poly.material_index:
            poly.material_index = (
                2
                if poly.center.z > 0.826
                or any(cuff(mesh.vertices[i]) for i in poly.vertices)
                else 1
            )
            if poly.material_index == 1:
                poly.material_index = 0
                for i in poly.vertices:
                    hip.data[i].value = 1
                    fac.data[i].value = 0
    # Keep the hip inside the occluded part of the sweater hem.
    for v in mesh.vertices:
        x, y, z = v.co
        if (
            0.65 < z < 0.80
            and abs(x) < 0.193
            and mesh.attributes["panel"].data[v.index].value * x <= 0
        ):
            w = (
                smooth(abs(x), 0.135, 0.183)
                * smooth(z, 0.65, 0.701)
                * (1 - smooth(z, 0.778, 0.809))
            )
            v.co.x *= 1 - 0.071 * w
    # Collapse the residual lip from the old hand into the fitted side seam.
    for v in mesh.vertices:
        x, y, z = v.co
        if 0.65 < z < 0.799 and abs(x) > 0.14:
            width = 0.18 - 0.025 * (y / 0.11) ** 2
            v.co.x = math.copysign(min(abs(x), max(0.148, width)), x)
    # The fused hand left a protruding flap. Relax only the cut and its
    # immediate neighbours, preserving the silhouette above the waistband.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    region = [
        v for v in bm.verts if 0.12 < abs(v.co.x) < 0.19 and 0.644 < v.co.z < 0.815
    ]
    for _ in range(16):
        bmesh.ops.smooth_vert(
            bm,
            verts=region,
            factor=0.45,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )
    mend_denim(bm)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def mend_denim(bm):
    # After the hands are separated, the old fingertips leave a folded
    # double layer in the jeans. Smoothing alone preserves the fold.
    bm.normal_update()

    def hip(v):
        return 0.12 < abs(v.co.x) < 0.19 and 0.65 < v.co.z < 0.80

    folds = {
        v
        for e in bm.edges
        if all(hip(a) for a in e.verts) and e.calc_face_angle(0) > math.radians(40)
        for v in e.verts
    }
    if not folds:
        return
    if any(not e.is_manifold for e in bm.edges):
        raise ValueError("Close existing boundaries before patching the jeans")
    bmesh.ops.delete(bm, geom=list(folds), context="VERTS")
    # A triangle attached only at a corner prevents a closed boundary loop.
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if e.is_wire], context="EDGES")
    bmesh.ops.delete(
        bm,
        geom=[f for f in bm.faces if all(e.is_boundary for e in f.edges)],
        context="FACES",
    )
    panels = bmesh.ops.holes_fill(
        bm, edges=[e for e in bm.edges if e.is_boundary], sides=0
    )["faces"]
    rim = {v for f in panels for v in f.verts}
    bmesh.ops.triangulate(bm, faces=panels, ngon_method="BEAUTY")
    for _ in range(6):
        bmesh.ops.smooth_vert(
            bm,
            verts=list(rim),
            factor=0.48,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )
    bm.normal_update()
    if any(not e.is_manifold for e in bm.edges):
        raise ValueError("Check the denim patch for open or overlapping edges")


def ease_joints(o):
    # Only the bind weights exist here. Knit classification needs the
    # original arm weights and modifier masks must not enter normalization.
    from passenger_weights import diffuse

    m = o.data
    co = np.array([v.co[:] for v in m.vertices])
    x, _, z = co.T
    edges = np.array([e.vertices[:] for e in m.edges])

    def fade(t):
        a = np.clip(t, 0, 1)
        return a * a * (3 - 2 * a)

    shoulder = (
        0.74
        * fade((0.077 - np.abs(np.abs(x) - 0.15)) / 0.046)
        * fade((0.114 - np.abs(z - 1.188)) / 0.058)
    )
    hip = (
        0.68
        * fade((0.15 - np.abs(x)) / 0.06)
        * fade((0.13 - np.abs(z - 0.748)) / 0.055)
    )
    gain = shoulder + hip
    # A fixed one-ring boundary keeps vertices outside both masks pinned.
    touch = (gain[edges] > 0).any(axis=1)
    vertices, local = np.unique(edges[touch], return_inverse=True)
    first = np.zeros((len(vertices), len(o.vertex_groups)))
    for row, v in enumerate(vertices):
        for g in m.vertices[v].groups:
            first[row, g.group] = g.weight
    w = diffuse(co[vertices], local.reshape(-1, 2), first, gain[vertices], 20)
    for row, v in enumerate(vertices):
        if gain[v] == 0:
            continue
        weights = w[row].copy()
        weights[weights < 0.0001] = 0
        weights /= weights.sum()
        for k in np.flatnonzero(first[row] + weights):
            group = o.vertex_groups[k]
            if weights[k]:
                group.add([int(v)], weights[k], "REPLACE")
            else:
                group.remove([int(v)])

    group = o.vertex_groups.new(name="Underarm seam")
    for v in o.data.vertices:
        x, _, z = v.co
        dist = ((abs(x) - 0.143) / 0.059) ** 2 + ((z - 1.154) / 0.097) ** 2
        if dist < 1:
            group.add([v.index], (1 - dist) ** 1.25, "REPLACE")
    mod = o.modifiers.new("Underarm", "CORRECTIVE_SMOOTH")
    mod.vertex_group = group.name
    mod.iterations = 48
    mod.factor = 0.66
    mod.smooth_type = "LENGTH_WEIGHTED"
    mod.use_only_smooth = True
    # The two cut panels pinch under load even with smooth bone weights.
    # Relax their edges after skinning and before subdivision.
    o.modifiers.move(len(o.modifiers) - 1, 1)


def round_seams(mesh):
    # Bind before smoothing. Otherwise a vertex near the armpit can move
    # across the cutting plane and inherit weights from the opposite panel.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    patch = [
        v
        for v in bm.verts
        if 1.052 < v.co.z < 1.255 and abs(abs(v.co.x) - seam(v.co.z)) < 0.029
    ]
    for _ in range(9):
        bmesh.ops.smooth_vert(
            bm,
            verts=patch,
            factor=0.47,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )

    patch = [v for v in bm.verts if 0.048 < v.co.z < 0.225 and abs(v.co.x) < 0.035]
    for _ in range(9):
        bmesh.ops.smooth_vert(
            bm,
            verts=patch,
            factor=0.4,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def hand_tone(col):
    # Both hands share the same donor skin.
    mat = col.objects["Hand_l"].data.materials[0]
    tree = mat.node_tree
    color = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs[0]
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    mix.inputs[2].default_value = (0.70, 0.63, 0.61, 1)
    tree.links.new(color.links[0].from_socket, mix.inputs[1])
    tree.links.new(mix.outputs[0], color)


def fit(source, donor):
    with bpy.data.libraries.load(str(source)) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith(NAME)]
    obj = next(o for o in dst.objects if o.type == "MESH")
    col = bpy.data.collections.new("F traveller")
    bpy.context.scene.collection.children.link(col)
    for o in dst.objects:
        col.objects.link(o)
    bpy.context.view_layer.update()
    transform = obj.matrix_world.copy()
    transform.translation = (0, 0, obj.location.z)
    obj.data.transform(transform)
    obj.matrix_world = Matrix.Identity(4)
    obj.name = "Traveller.surface"
    for name, color in [
        ("Inside denim", (0.097, 0.146, 0.20)),
        ("Inside knit", (0.54, 0.515, 0.455)),
        ("Inside palm", (0.49, 0.299, 0.21)),
    ]:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1.0)
        mat.use_nodes = True
        shader = mat.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (*color, 1.0)
        shader.inputs["Roughness"].default_value = 0.76
        obj.data.materials.append(mat)
    for sign in (-1, 1):
        cut(obj.data, sign, 0.595, 1.206)
    cut(obj.data, 0, -0.01, 0.753)
    rig = make_rig(col)
    donor_mesh = hands(rig, obj, col, donor)
    from passenger_shoes import blend_hem, fit_shoes
    from passenger_skin import fit_expression, fit_skin, shape_lips

    shape_lips(obj.data)
    fit_shoes(col, rig, obj)
    fade_seams(obj)
    bind(obj, rig)
    round_seams(obj.data)
    blend_hem(obj.data)
    from passenger_ear import fit_ear
    from passenger_eyes import add_glints
    from passenger_hair import add_locks
    from passenger_hands import detail_hands

    locks = add_locks(col, rig, obj)
    eyes = add_glints(col, rig, obj)
    hand_tone(col)
    from passenger_collar import add_collar
    from passenger_knit import fit_sweater
    from passenger_wait import fit_phone

    fit_phone(col, rig)
    detail_hands(col)
    fit_sweater(obj)
    ease_joints(obj)
    add_collar(obj, rig, col)
    fit_skin(obj.data)
    fit_expression(obj)
    fit_ear(col, obj, eyes, locks, donor_mesh)
    for o in dst.objects:
        if o.type == "CURVE":
            o.parent = rig
            o.parent_type = "BONE"
            o.parent_bone = "head"
            bpy.context.view_layer.update()
            o.matrix_world = transform
    bpy.context.view_layer.update()
    return rig, obj, col


def pose(rig, key):
    from passenger_eyes import aim_eyes, set_lids
    from passenger_wait import plant_foot, switch_phone, wait_pose

    switch_phone(rig, key == "phone")
    for b in rig.pose.bones:
        b.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

    def rotate(bone, axis, angle):
        b = rig.pose.bones[bone]
        t = Matrix.Translation(b.head)
        b.matrix = (
            t @ Matrix.Rotation(math.radians(angle), 4, axis) @ t.inverted() @ b.matrix
        )
        bpy.context.view_layer.update()

    rotate("upperarm_r", "Y", 8)
    rotate("lowerarm_r", "X", -9)
    if key in ("gesture", "flex"):
        rotate("head", "Z", -27)
        rotate("upperarm_l", "Y", -42)
        rotate("lowerarm_l", "X", -59)
        rotate("lowerarm_l", "Y", -72)
    if key == "flex":
        rotate("thigh_l", "X", -34)
        rotate("calf_l", "X", 68)
        rotate("foot_l", "X", -34)
    if key in ("stand", "sign", "glance", "phone"):
        rotate("upperarm_l", "Y", -1.5)
        rotate("lowerarm_l", "X", -18)
        rotate("lowerarm_l", "Y", 7)
        rotate("hand_l", "Y", -15)
        rotate("head", "X", 2)
        rotate("head", "Z", 18)
    if key in ("glance", "phone"):
        wait_pose(rig, key, rotate)
    if key == "stand":
        plant_foot(rig.pose.bones, "l", (0.100, 0.012, 0.091), 1)
        plant_foot(rig.pose.bones, "r", (-0.075, 0.05, 0.091), 2)
    if key == "sign":
        # Keep the right arm fixed to the luggage during a glance at signage.
        rotate("neck_01", "Z", 5)
        rotate("head", "Z", 20)
        rotate("neck_01", "X", -7)
        rotate("head", "X", -7)
        rotate("head", "Y", -6)
        plant_foot(rig.pose.bones, "l", (0.100, -0.033, 0.091), 13)
        plant_foot(rig.pose.bones, "r", (-0.075, 0.063, 0.091), -10)
        rotate("upperarm_l", "X", 9)
        rotate("lowerarm_l", "X", -5)
        rotate("upperarm_l", "Y", -2)
        rotate("lowerarm_l", "Y", 4)
        rotate("hand_l", "Z", 21)
        rotate("hand_l", "X", 12)
        rotate("hand_l", "Y", -10)

    children = {
        o.name.split(".")[0]: o for o in rig.children if o.parent_bone == "hand_l"
    }
    eyes = next(o for o in rig.children if o.name.startswith("Traveller.eyes"))
    target = None
    if key == "phone":
        target = children["Phone"].matrix_world.translation
    elif key in ("sign", "glance"):
        # A distant flight board, relative to the passenger's spot in the hall.
        target = rig.matrix_world @ Vector((5, -6, 3.22))
    aim_eyes(eyes, target)
    set_lids(rig, key == "phone")


if __name__ == "__main__":
    src, donor, out = sys.argv[sys.argv.index("--") + 1 :]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig, obj, col = fit(Path(src), Path(donor))
    print("HEIGHT", obj.dimensions[:], obj.matrix_world)
    pose(rig, "stand")
    shift = rig.pose.bones["hand_r"].head - rig.data.bones["hand_r"].head_local
    for part in col.objects:
        if part.parent or part in (rig, obj) or part.find_armature() is not None:
            continue
        part.location.x += shift.x
        part.location.y += shift.y
        if part.name.startswith("Rail"):
            part.location.z += shift.z / 2
            part.scale.z *= (part.dimensions.z + shift.z) / part.dimensions.z
        if part.name.startswith("Handle"):
            part.location.z += shift.z
    bpy.context.view_layer.update()
    from passenger_case import refine_case

    refine_case(col)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=out)
