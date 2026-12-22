"""Analytic two-bone IK for the fitted traveller, in armature space."""

import math

import bpy
from mathutils import Matrix, Vector
from passenger_phone import build_phone


def phone_frame():
    return (
        Matrix(
            (
                (-0.32924, -0.02215, -0.94396),
                (-0.11190, -0.99176, 0.06230),
                (-0.93757, 0.12615, 0.32405),
            )
        )
        .transposed()
        .to_quaternion()
        .to_matrix()
        .to_4x4()
    )


def fit_phone(collection, rig):
    surface = collection.objects["Traveller.surface"]
    surface.shape_key_add(name="Basis")
    surface.shape_key_add(name="Sleeve ease")
    hand = collection.objects["Hand_l"]
    anchor = (
        hand.matrix_world.inverted() @ rig.matrix_world @ rig.pose.bones["hand_l"].head
    )
    # The donor mesh extends beyond the wrist into the sleeve. Taper only the
    # hidden stump so rotating the wrist cannot expose it outside the knit.
    for v in hand.data.vertices:
        p = v.co - anchor
        a = min(1, max(0, (p.z - 0.009) / 0.030))
        if a > 0:
            v.co.x -= a * 0.55 * (p.x + 0.007)
            v.co.y -= a * 0.55 * (p.y + 0.004)
            v.co.z -= a * 0.009
    hand.shape_key_add(name="Basis")
    grasp = hand.shape_key_add(name="Phone grip")
    for v in hand.data.vertices:
        w = sum(
            g.weight
            for g in v.groups
            if hand.vertex_groups[g.group].name.startswith("thumb_")
        )
        grasp.data[v.index].co += 0.015 * w * Vector((-0.893, 0, 0.45))
    # Fitted against the palm and fingertip surfaces in the donor's rest frame.
    b = rig.pose.bones["hand_l"]
    f = phone_frame()
    f.translation = b.bone.head_local + Vector((-0.05786, -0.06303, -0.09578))
    phone = build_phone(
        collection,
        rig,
        "hand_l",
        rig.matrix_world @ b.matrix @ b.bone.matrix_local.inverted() @ f,
    )
    phone.hide_render = True
    phone.hide_viewport = True


def switch_phone(rig, enabled):
    children = {
        o.name.split(".")[0]: o for o in rig.children if o.parent_bone == "hand_l"
    }
    phone = children.get("Phone")
    if not phone:
        if enabled:
            raise ValueError(
                "Rebuild the traveller with passenger_fit.py to include the phone"
            )
        return
    surface = next(
        obj
        for col in rig.users_collection
        for obj in col.objects
        if obj.name.startswith("Traveller.surface") and obj.find_armature() == rig
    )
    keys = surface.data.shape_keys.key_blocks
    keys["Sleeve ease"].value = float(enabled)
    if "Lip corner depressor" in keys:
        keys["Lip corner depressor"].value = 0.96 if enabled else 0
    phone.hide_render = not enabled
    phone.hide_viewport = not enabled
    children["Hand_l"].data.shape_keys.key_blocks["Phone grip"].value = float(enabled)


def solve(b, name, nextname, tip, point, pole):
    update = bpy.context.view_layer.update
    a = b[name]
    f = b[nextname]
    origin = a.head.copy()
    delta = Vector(point) - origin
    length = delta.length
    direction = delta.normalized()
    along = (length**2 + a.length**2 - f.length**2) / (2 * length)
    reach = a.length**2 - along**2
    if reach < 0:
        raise ValueError(f"{tip} cannot reach its target on this skeleton")
    radial = Vector(pole) - direction * Vector(pole).dot(direction)
    intermediate = origin + direction * along + radial.normalized() * math.sqrt(reach)
    for bone, target in [(a, intermediate), (f, Vector(point))]:
        d = bone.vector.rotation_difference(target - bone.head)
        m = d.to_matrix().to_4x4() @ bone.matrix
        m.translation = bone.head
        bone.matrix = m
        update()


def plant_foot(b, side, pt, angle):
    update = bpy.context.view_layer.update
    solve(
        b,
        "thigh_" + side,
        "calf_" + side,
        "foot_" + side,
        pt,
        (0.15 if side == "l" else -0.16, -1, 0),
    )
    foot = b["foot_" + side]
    mat = Matrix.Rotation(math.radians(angle), 4, "Z") @ foot.bone.matrix_local
    mat.translation = foot.head
    foot.matrix = mat
    update()


def wait_pose(r, key, turn):
    b = r.pose.bones
    # Work from the standing grip. Solve the elbow after shifting the pelvis
    # and keep the entire wrist transform fixed, including the knuckle angle.
    wrist = b["hand_r"].matrix.copy()
    update = bpy.context.view_layer.update

    p = b["pelvis"].matrix.copy()
    p.translation += Vector((-0.054, -0.007, -0.011))
    b["pelvis"].matrix = p
    update()
    turn("pelvis", "Y", 5)
    turn("pelvis", "Z", 8)
    turn("spine_01", "Y", -9)
    turn("spine_02", "Z", -3)
    board = key == "sign"
    if board:
        turn("clavicle_l", "Y", 5)
    else:
        turn("spine_03", "X", 4)
    turn("clavicle_r", "Y", -3)
    turn("clavicle_l", "Z", -9)
    for side, pt, angle in [
        ("r", (-0.118, 0.028, 0.091), -9),
        ("l", (0.067, -0.096, 0.091), 19),
    ]:
        plant_foot(b, side, pt, angle)
    solve(b, "upperarm_r", "lowerarm_r", "hand_r", wrist.translation, (-0.35, 1, -0.5))
    b["hand_r"].matrix = wrist
    update()
    if board or key == "glance":
        turn("neck_01", "X", -6)
        turn("head", "Z", 16 if board else 11)
        turn("head", "X", -3)
        solve(
            b,
            "upperarm_l",
            "lowerarm_l",
            "hand_l",
            (0.195, -0.114, 0.817) if board else (0.195, -0.093, 0.827),
            (0.23 if board else 0.385, 1, -0.1),
        )
        mat = b["hand_l"].bone.matrix_local.copy()
        mat.translation = b["hand_l"].head
        b["hand_l"].matrix = mat
        update()
        turn("hand_l", "X", -9 if board else -11)
        if board:
            turn("hand_l", "Y", 1)
            turn("hand_l", "Z", 22)
    else:
        turn("neck_01", "X", 7)
        turn("head", "X", 11)
        turn("head", "Z", -4)
        turn("head", "Y", 8)
        solve(
            b,
            "upperarm_l",
            "lowerarm_l",
            "hand_l",
            (0.121, -0.329, 1.145),
            (0.44, 0, -1),
        )

        def orient(x, y, z):
            return Matrix((x, y, z)).transposed().to_4x4()

        frame = orient((-0.45, 0, -0.893), (0, -1, 0), (-0.893, 0, 0.45))
        # Keep the screen normal facing the eyes as the elbow comes in.
        c = 0.61
        s = math.sqrt(1 - c * c)
        world = Matrix.Rotation(0.46, 4, "Z") @ orient(
            (-1, 0, 0), (0, -c, s), (0, s, c)
        )
        basis = (world @ frame.inverted()).to_quaternion().to_matrix().to_4x4()
        # Roll in the plane of the display so the knuckles follow the
        # forearm without turning the screen away from the passenger.
        normal = (basis @ phone_frame()).col[2].xyz
        roll = Matrix.Rotation(0.28, 4, normal)
        m = roll @ basis @ b["hand_l"].bone.matrix_local
        m.translation = b["hand_l"].head
        b["hand_l"].matrix = m
        update()
