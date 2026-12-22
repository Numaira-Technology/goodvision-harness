"""Experimental HSR0028-Body-052 portrait on the F phone rig.

Keep the donor in its captured reading pose. A mirrored fit puts the
gaze on the phone side. The shoulder and cropped hair remain visible
limitations from the rear. Do not substitute for the default traveller.
"""

import bpy

HEAD_PIECES = ("Traveller.locks", "Traveller.eyes", "Traveller.lids", "Traveller.ear")


def _require_mesh(obj, rig):
    if obj.type != "MESH" or rig.type != "ARMATURE":
        raise TypeError(f"Expected mesh and rig, received {obj.type} 和 {rig.type}")
    if obj.mode == "EDIT":
        raise RuntimeError(f"Exit Edit Mode on {obj.name} first")


def prepare_body(rig, clip_z=1.361):
    import bmesh

    objects = bpy.context.scene.objects
    body = objects["Traveller.surface"]
    pieces = [objects[name] for name in HEAD_PIECES]
    _require_mesh(body, rig)
    if not any(m.type == "ARMATURE" and m.object == rig for m in body.modifiers):
        raise ValueError(f"{body.name} needs an Armature modifier for {rig.name}")
    if "head_clip_z" in body:
        raise ValueError("Load a fresh F-phone scene before replacing a portrait")
    if body.data.users > 1:
        body.data = body.data.copy()
    bm = bmesh.new()
    try:
        bm.from_mesh(body.data)
        bmesh.ops.bisect_plane(
            bm,
            geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
            dist=1e-6,
            plane_co=(0, 0, clip_z),
            plane_no=(0, 0, 1),
            clear_outer=True,
        )
        rim = [
            e
            for e in bm.edges
            if e.is_boundary and all(abs(v.co.z - clip_z) < 1e-5 for v in e.verts)
        ]
        if not rim:
            raise RuntimeError(f"Adjust clip_z={clip_z} to intersect {body.name}")
        caps = bmesh.ops.holes_fill(bm, edges=rim, sides=0)["faces"]
        if any(e.is_boundary for e in rim):
            raise RuntimeError("Weld the neck loop or adjust clip_z")
        slot = len(body.data.materials)
        body.data.materials.append(objects["Traveller.collar"].data.materials[0])
        for face in caps:
            face.material_index, face.smooth = slot, False
            face.normal_update()
            if face.normal.z < 0:
                face.normal_flip()
        bm.to_mesh(body.data)
    finally:
        bm.free()
    body.data.update()
    body["head_clip_z"] = clip_z
    for piece in pieces:
        for obj in (piece, *piece.children_recursive):
            if obj not in (body, rig):
                obj.hide_viewport = obj.hide_render = True
    return body


def attach_head(head, rig):
    import numpy as np
    from mathutils import Matrix

    _require_mesh(head, rig)
    if head.get("head_rig") == rig.name:
        return head
    missing = [b for b in ("spine_03", "neck_01", "head") if b not in rig.data.bones]
    if missing:
        raise KeyError(f"{rig.name} is missing bones {missing}")
    if head.data.users > 1:
        head.data = head.data.copy()
    co = np.empty(len(head.data.vertices) * 3, dtype=np.float32)
    head.data.vertices.foreach_get("co", co)
    z = co[2::3].astype(np.float64)

    def smoothstep(lo, hi):
        t = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    up, skull = smoothstep(1.30, 1.36), smoothstep(1.33, 1.41)
    weights = {"spine_03": 1.0 - up, "neck_01": up * (1.0 - skull), "head": up * skull}
    for group in [g for g in head.vertex_groups if g.name in rig.data.bones]:
        head.vertex_groups.remove(group)
    for name, values in weights.items():
        group = head.vertex_groups.new(name=name)
        for i in np.flatnonzero(values > 0.0).tolist():
            group.add([i], float(values[i]), "REPLACE")
    head.parent, head.parent_type = rig, "OBJECT"
    head.matrix_parent_inverse = Matrix.Identity(4)
    head.matrix_basis = Matrix.Identity(4)
    for mod in [m for m in head.modifiers if m.type == "ARMATURE"]:
        head.modifiers.remove(mod)
    mod = head.modifiers.new("Armature", "ARMATURE")
    mod.object, mod.use_vertex_groups, mod.use_bone_envelopes = rig, True, False
    mod.use_deform_preserve_volume = True
    head.modifiers.move(len(head.modifiers) - 1, 0)
    head["head_rig"] = rig.name
    return head


def fit_portrait(folder):
    import bmesh
    from mathutils import Vector
    from passenger_knit import smooth
    from passenger_scan import import_scan

    if folder.name != "HSR0028-Body-052":
        raise ValueError("Use HSR0028-Body-052 with the original F-phone scene")
    s = bpy.context.scene
    rig = s.objects["Traveller"]
    body = prepare_body(rig, 1.361)
    for name in ["Traveller.lashes", "chinese-woman-in-casual-clothes strands"]:
        s.objects[name].hide_render = s.objects[name].hide_viewport = True

    # The base texture contains painted hair even without the hair curves.
    for v in body.data.vertices:
        z = v.co.z
        if z > 1.061:
            for name in ["Knit coverage", "Wool"]:
                mask = body.data.attributes[name].data[v.index]
                mask.value = max(mask.value, smooth(z, 1.061, 1.102))

    a = import_scan(folder, rig.matrix_world.translation)
    bm = bmesh.new()
    bm.from_mesh(a.data)
    bmesh.ops.bisect_plane(
        bm,
        geom=[*bm.verts, *bm.edges, *bm.faces],
        plane_no=(0, 0, 1),
        plane_co=(0, 0, 1.345),
        clear_inner=True,
        dist=1e-6,
    )
    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bind = rig.pose.bones["head"]
    inv = bind.bone.matrix_local @ bind.matrix.inverted()
    for v in bm.verts:
        x, y, z = v.co
        q = Vector((0.026 - x, y - 0.034, z - 0.003))
        p = inv @ Vector((-0.056 + q.x, q.y, q.z))
        t = max(0, min(1, (z - 1.344) / 0.035))
        p.x = p.x * t + (p.x * 0.50) * (1 - t)
        p.y = p.y * t + (0.014 + (y - 0.04) * 0.62) * (1 - t)
        p.z = p.z * t + (1.295 + z - 1.345) * (1 - t)
        v.co = p
    bm.normal_update()
    bm.to_mesh(a.data)
    bm.free()
    attach_head(a, rig)
    bpy.context.view_layer.update()
    return a, rig


def key_checks(scene, rig):
    """Key head, phone-arm and knee range checks on a posed rig."""
    from math import radians

    import bpy
    from mathutils import Matrix, Vector

    anim = rig.animation_data
    if anim and anim.action:
        raise RuntimeError(
            f"{rig.name} already has action {anim.action.name!r}; "
            "unassign it before calling key_checks"
        )

    axis_x = Vector((1.0, 0.0, 0.0))
    axis_z = Vector((0.0, 0.0, 1.0))

    def knee(side):
        # Parent first: each child pivots on its already moved head.
        return (
            (f"thigh_{side}", -19.0, axis_x),
            (f"calf_{side}", 31.0, axis_x),
            (f"foot_{side}", -12.0, axis_x),
        )

    checkpoints = (
        (1, ()),
        (10, (("head", 15.0, axis_z),)),
        (19, ()),
        (28, (("head", -15.0, axis_z),)),
        (37, ()),
        (49, (("lowerarm_l", 12.0, -axis_x),)),
        (61, ()),
        (73, knee("l")),
        (85, ()),
        (97, knee("r")),
        (109, ()),
    )

    names = list(
        dict.fromkeys(name for _, moves in checkpoints for name, _, _ in moves)
    )
    bones = {name: rig.pose.bones[name] for name in names}
    rest = {name: b.matrix_basis.copy() for name, b in bones.items()}
    last = {name: b.rotation_quaternion.copy() for name, b in bones.items()}

    def reset():
        for name, b in bones.items():
            b.matrix_basis = rest[name]
        bpy.context.view_layer.update()

    # Solve every pose before keying: once an action exists, a view layer
    # update may re-evaluate it and overwrite the pose being built.
    solved = []
    for frame, moves in checkpoints:
        reset()
        for name, degrees, axis in moves:
            b = bones[name]
            pivot = b.head.copy()
            b.matrix = (
                Matrix.Translation(pivot)
                @ Matrix.Rotation(radians(degrees), 4, axis)
                @ Matrix.Translation(-pivot)
                @ b.matrix
            )
            bpy.context.view_layer.update()

        pose = {}
        for name, b in bones.items():
            q = b.rotation_quaternion.copy()
            q.make_compatible(last[name])
            pose[name] = last[name] = q
        solved.append((frame, pose))
    reset()

    for frame, pose in solved:
        for name, q in pose.items():
            b = bones[name]
            b.rotation_quaternion = q
            b.keyframe_insert("rotation_quaternion", frame=frame, group=name)

    scene.render.fps = 24
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = 109
    scene.frame_set(1)
