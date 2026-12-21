"""Bake one local, metric gait cycle per passenger with Blender's FBX importer.

The source rigs have different bind poses. Copy world joint rotations, not local
FBX keyframes. Preserve the avatar's limb lengths and sample its actual soles.
"""

import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_mesh import skin_visibility

ROOT = Path("outputs/mujoco/assets/rocketbox")
STUDY = "--motion-study" in sys.argv
OUT = Path(sys.argv[-1])
OUT.mkdir(exist_ok=True, parents=True)


def load(name):
    bpy.ops.import_scene.fbx(
        filepath=str((ROOT / (name + ".fbx")).resolve()),
        use_image_search=False,
        use_custom_normals=False,
    )
    return next(o for o in bpy.context.selected_objects if o.type == "ARMATURE")


def sample(actor, motion, pull=False, task=None, suffix=""):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    gender = actor[0]
    name = ("Female" if gender == "f" else "Male") + "_Adult_" + actor[1:]
    rig = load(name)
    obj = next(o for o in rig.children if o.type == "MESH")
    geo = obj.data
    geo.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in geo.loop_triangles])
    uv = np.array(
        [
            geo.uv_layers.active.data[i].uv[:]
            for t in geo.loop_triangles
            for i in t.loops
        ]
    )
    slots = np.array([t.material_index for t in geo.loop_triangles])
    materials = [m.name.split(".")[0].lower() for m in geo.materials]

    # Keep sparse facial controls in the bind-pose world frame (metres).
    # Blinks last only a few film frames, much shorter than the idle keys.
    # Use the actual skin weights and eye pivots to animate between those keys.
    def face_controls():
        weights = np.zeros((len(geo.vertices), 7), dtype=np.float32)
        for side in ("L", "R"):
            prefix = "Bip01 " + side
            eye = rig.pose.bones.get(prefix + "Eye")
            if eye is None:
                continue
            pivot = rig.matrix_world @ eye.head
            controls = (
                "EyeBlinkTop",
                "EyeBlinkBottom",
                "InnerEyebrow",
                "OuterEyebrow",
                "MouthCorner",
                "Eye",
            )
            groups = {
                obj.vertex_groups[prefix + label].index: k
                for k, label in enumerate(controls)
                if obj.vertex_groups.get(prefix + label)
            }
            for v in geo.vertices:
                for g in v.groups:
                    if g.group not in groups:
                        continue
                    channel = groups[g.group]
                    if channel < 5:
                        weights[v.index, channel] += g.weight
                    else:
                        # Linearised small gaze rotations about the eyeball.
                        # Only move the ocular surface; the rim shares a
                        # little of the eye weighting on some of the rigs.
                        r = obj.matrix_world @ v.co - pivot
                        if g.weight > 0.80:
                            weights[v.index, 5] = max(-r.y, 0) * g.weight
                            weights[v.index, 6] = r.x * g.weight
        return weights

    # The mandible and lower lip can relax between glances. Export
    # displacement per radian in head coordinates at the actual jaw
    # hinge. The tongue follows the jaw and cheeks take a smaller share.
    def jaw_controls():
        delta = np.zeros((len(geo.vertices), 3), dtype=np.float32)
        jaw = rig.pose.bones.get("Bip01 MJaw")
        if jaw is None:
            return delta
        pivot = rig.matrix_world @ jaw.head
        factors = {
            "MJaw": 1.0,
            "MBottomLip": 0.84,
            "MTongue": 1.0,
            "MouthBottom": 0.84,
            "MouthCorner": 0.36,
            "Masseter": 0.51,
            "Cheek": 0.08,
        }
        influence = np.zeros(len(obj.vertex_groups))
        for g in obj.vertex_groups:
            key = g.name.removeprefix("Bip01 ")
            influence[g.index] = factors.get(key.lstrip("LR"), 0.0)
        for v in geo.vertices:
            scale = sum(influence[g.group] * g.weight for g in v.groups)
            r = obj.matrix_world @ v.co - pivot
            delta[v.index] = (0, -scale * r.z, scale * r.y)
        return delta

    bind_xyz = np.array([(obj.matrix_world @ v.co)[:] for v in geo.vertices])
    visibility = skin_visibility(bind_xyz, tri, slots, materials)
    face_weights = face_controls()
    jaw_delta = jaw_controls()
    head = rig.pose.bones["Bip01 Head"]
    # Retain the articulated pivot and the influence of the head subtree.
    # A glance need not repeat on every loop of the walking cycle.
    head_joints = {head.name, *(bone.name for bone in head.children_recursive)}
    influence = np.array(
        [
            1.0
            if group.name in head_joints
            else 0.32
            if group.name == "Bip01 Neck"
            else 0.0
            for group in obj.vertex_groups
        ]
    )
    head_weights = np.zeros((len(geo.vertices), 1), dtype=np.float32)
    for v in geo.vertices:
        head_weights[v.index] = min(
            1.0, sum(influence[g.group] * g.weight for g in v.groups)
        )
    head_pivots = []
    bind = (rig.matrix_world @ head.matrix).to_quaternion().inverted()
    face_rotation = []
    source = load(gender + "_" + motion + ".max")
    length = round(source.animation_data.action.frame_range.y) - 1
    # FK descendants of Head must inherit the final gaze rotation. Copying
    # their world orientation from the gait would counter-rotate the eyes
    # and pull the lips through the cheeks when the head looks down.
    features = {bone.name for bone in head.children_recursive}
    for b in rig.pose.bones:
        if task == "service" or b.name in features or b.name not in source.pose.bones:
            continue
        c = b.constraints.new("COPY_ROTATION")
        c.target = source
        c.subtarget = b.name
        if b.name.endswith("Pelvis"):
            c = b.constraints.new("COPY_LOCATION")
            c.target = source
            c.subtarget = b.name
    # Handle centre in the same local frame as the passenger. Share it
    # with both renderers so a change in reach also extends the two rails.
    handle = (-0.419, -0.151, 0.929 if gender == "f" else 0.952)
    if pull:
        # Keep a spinner alongside the hip. These detents allow the wrist
        # to reach even at maximum shoulder height on each source gait.
        trail, height = {
            ("f", "walk_neutral_02"): (0.092, 0.845),
            ("m", "walk_neutral_01"): (0.145, 0.844),
            ("m", "walk_neutral_02"): (0.163, 0.827),
        }[gender, motion]
        handle = (-0.370, trail, height)
    if (pull or task) and task != "service":
        arm, fore, palm, finger = [
            rig.pose.bones["Bip01 R " + name]
            for name in ("UpperArm", "Forearm", "Hand", "Finger1")
        ]
        for bone in (arm, fore, palm):
            bone.constraints.remove(bone.constraints[0])

        def aim(bone, child, target):
            origin = bone.head.copy()
            # The terminal phalanges in this FBX point along local +X
            # in the skin. Blender's generated bone tails follow +Y.
            tip = child.head if child is not None else bone.matrix @ Vector((1, 0, 0))
            q = (tip - origin).rotation_difference(target - origin)
            bone.matrix = (
                Matrix.Translation(origin)
                @ q.to_matrix().to_4x4()
                @ Matrix.Translation(-origin)
                @ bone.matrix
            )
            bpy.context.view_layer.update()

        if task in ("hold", "phone", "tap") or pull:
            fingers = [
                [rig.pose.bones["Bip01 R Finger" + str(i) + j] for j in ("", "1", "2")]
                for i in range(5)
            ]
            for digit in fingers:
                for bone in digit:
                    bone.constraints.remove(bone.constraints[0])

        def orient_hand(inv, direction, width):
            # Transform the palm using both knuckle span and metacarpal
            # direction. Aiming only the index leaves the wrist rolled 90°.
            index, middle, pinkie = (fingers[i][0] for i in (1, 2, 4))
            along = (middle.head - palm.head).normalized()
            normal = along.cross(pinkie.head - index.head).normalized()
            across = normal.cross(along)
            src = Matrix((along, across, normal)).transposed()
            forward = (inv.to_3x3() @ Vector(direction)).normalized()
            span = (inv.to_3x3() @ Vector(width)).normalized()
            dst = Matrix((forward, span, forward.cross(span))).transposed()
            origin = palm.head.copy()
            palm.matrix = (
                Matrix.Translation(origin)
                @ (dst @ src.transposed()).to_4x4()
                @ Matrix.Translation(-origin)
                @ palm.matrix
            )
            bpy.context.view_layer.update()

        def bend(a, b, direction):
            aim(a, b, a.head + inverse_basis @ Vector(direction))

        inverse_basis = rig.matrix_world.inverted().to_3x3()

        def roll_forearm():
            # Supination belongs in the forearm. Find the neutral elbow
            # direction in the rotated hand frame, then swing it to the
            # actual elbow without twisting the skin at the wrist joint.
            hand = palm.matrix.copy()
            lower = hand @ palm.bone.matrix_local.inverted() @ fore.bone.matrix_local
            wrist = palm.head.copy()
            direction = wrist - lower.translation
            swing = direction.rotation_difference(wrist - fore.head)
            rotation = swing @ lower.to_quaternion()
            fore.matrix = Matrix.LocRotScale(fore.head, rotation, lower.to_scale())
            bpy.context.view_layer.update()
            palm.matrix = hand
            bpy.context.view_layer.update()

        def wrap_handle(inv):
            # Lead the four knuckles over the rail and curl the distal
            # joints back along its underside. The thumb opposes the index
            # on the near face, rather than hanging straight down.
            slope = 1.45 if pull else 0.67
            orient_hand(inv, (0, -1, -slope), (-1, 0, 0))
            roll_forearm()

            for j, (base, mid, end) in enumerate(fingers[1:]):
                bend(base, mid, (0, -0.37 if j == 3 else -0.045, -1))
                bend(mid, end, (0, 1, -(0.44, 0.28, 0.53, 1.14)[j]))
                bend(end, None, (0.04 * j, 1, -0.68 if j == 3 else 0.06))
            thumb, mid, end = fingers[0]
            bend(thumb, mid, (0.37, 0.27 if pull else -0.41, -1))
            bend(mid, end, (-0.34, -0.07, -1))
            bend(end, None, (-0.58, -0.12, -1) if pull else (-0.64, -0.27, -0.78))

        def tap_screen(inv, reach):
            # Lead with the index. Keep the other knuckles clear of the
            # tilted glass, folding the little finger furthest into the palm.
            incline = 0.15 + 0.17 * reach
            orient_hand(inv, (0, -1, incline), (-1, 0, 0))
            index, middle, ring, pinkie = fingers[1:]
            base, mid, end = index
            bend(base, mid, (0.08, -1, incline + 0.25))
            bend(mid, end, (0.04, -1, incline))
            for j, (base, mid, end) in enumerate((middle, ring, pinkie)):
                bend(base, mid, (-0.08, -0.56 + j * 0.19, -1))
                bend(mid, end, (0.08, 0.88, -0.55))
            thumb, mid, end = fingers[0]
            bend(thumb, mid, (0.12, -1, -0.38))
            bend(mid, end, (-0.39, -1, -0.26))

        def hold_phone(inv, tilt, scroll):
            # The thumb comes over the near edge. The four other fingers
            # spread across the back. Coordinates are in the handset frame.
            _, down, face = tilt.col
            orient_hand(inv, -0.72 * down - 0.694 * face, 0.694 * down - 0.72 * face)
            index, middle, ring, small = fingers[1:]
            centre = middle[0].head.copy()
            phone = rig.matrix_world @ centre + tilt @ Vector((0.045, -0.009, 0.020))
            for finger_index, (root, mid, end) in enumerate(
                (index, middle, ring, small)
            ):
                # The fingertips are on the back of the case, clear of the
                # display. The index curves around its upper corner.
                start = rig.matrix_world @ root.head
                local = tilt.transposed() @ (start - phone)
                lift = (-0.010, -0.004, 0.002, 0.012)[finger_index]
                dz = min(0.016, max(-0.028, -0.019 - local.z))
                bend(root, mid, tilt @ Vector((0.035, lift, dz)))
                depth = (tilt.transposed() @ (rig.matrix_world @ mid.head - phone)).z
                bend(mid, end, tilt @ Vector((0.025, lift * 0.5, -0.015 - depth)))
            thumb, mid, end = fingers[0]
            aim(thumb, mid, inv @ (phone + tilt @ Vector((-0.041, 0.028, 0.022))))
            aim(mid, end, inv @ (phone + tilt @ Vector((-0.014, scroll, 0.018))))
            return phone, tilt.to_quaternion()

        def grip(y):
            # A two-link arm. FBX joints aren't at the Blender bone tails.
            inv = rig.matrix_world.inverted()
            a = arm.head.copy()
            # Waiting travellers either lean a hand on the parked case
            # or turn a boarding slip up towards their line of sight.
            hx, hy, hz = handle
            wrist = (hx + 0.002, y + hy + 0.025, hz + 0.101)
            if task == "hold":
                wrist = (hx + 0.005, hy + 0.052, hz + 0.077)
            if task == "read":
                wrist = (-0.133, -0.345, 1.295 if gender == "m" else 1.255)
                tip = (-0.082, -0.435, wrist[2] + 0.026)
            if task == "phone":
                # Subtle wrist movement and intermittent scroll, with
                # slightly different timing and phone height per character.
                cycle = i / 120
                beat = math.sin(math.tau * cycle + int(actor[1:]))
                glance = math.exp(-(((cycle - 0.65) / 0.19) ** 2))
                scroll = 0.019 - 0.027 * math.exp(-(((cycle - 0.32) / 0.11) ** 2))
                height = (1.275 if gender == "m" else 1.226) - 0.043 * glance
                wrist = (-0.117 + 0.018 * beat, -0.308 + 0.016 * glance, height)
                tilt = Matrix.Rotation(-0.18 + 0.07 * beat, 3, "Z") @ Matrix.Rotation(
                    -0.91 + 0.13 * glance, 3, "X"
                )
            if task == "tap":
                # Withdraw, reach for one item on the display, withdraw again.
                reach = (0, 0.1, 0.75, 1, 0.87, 0.4, 0, 0, 0)[i // 6]
                wrist = (-0.156, -0.273 - 0.18 * reach, 1.105 + 0.171 * reach)
            b = inv @ Vector(wrist)
            ray = b - a
            upper = (fore.head - a).length
            lower = (palm.head - fore.head).length
            d = min(upper + lower - 0.001, ray.length)
            ray.normalize()
            bend_axis = (-0.50, 1, -0.05) if task == "hold" else (-0.3, 1, 0.1)
            if pull:
                # Let the elbow open to the outside as the shoulder falls.
                bend_axis = (-1.09, 0.48 if gender == "f" else 0.72, -0.34)
            pole = inv.to_3x3() @ Vector(bend_axis)
            side = (pole - ray * pole.dot(ray)).normalized()
            u = (upper * upper - lower * lower + d * d) / (2 * d)
            aim(arm, fore, a + ray * u + side * max(0, upper * upper - u * u) ** 0.5)
            aim(fore, palm, b)
            prop = None
            if task == "phone":
                prop = hold_phone(inv, tilt, scroll)
            elif task == "tap":
                tap_screen(inv, reach)
            elif pull or task == "hold":
                wrap_handle(inv)
            else:
                aim(palm, finger, inv @ Vector(tip))
            if task in ("read", "phone", "tap"):
                # Lower gaze by rotating in world space about the head joint.
                head = rig.pose.bones["Bip01 Head"]
                pivot = rig.matrix_world @ head.head
                world = rig.matrix_world @ head.matrix
                head.constraints[0].influence = 0
                pitch = 0.22 if task == "tap" else 0.48
                yaw = 0
                if prop:
                    pitch = 0.48 - 0.32 * glance + 0.031 * beat
                    yaw = -0.12 + 0.037 * beat + 0.27 * glance
                head.matrix = (
                    inv
                    @ Matrix.Translation(pivot)
                    @ Matrix.Rotation(yaw, 4, "Z")
                    @ Matrix.Rotation(pitch, 4, "X")
                    @ Matrix.Translation(-pivot)
                    @ world
                )
                bpy.context.view_layer.update()

            return prop

    def waiting_pose(frame: int):
        """Look up at the counter and back along the queue with an arm at rest.

        Apply rotations to the FK source before wrist IK. The shoulder girdle
        and neck turn at different times, while the pelvis and feet stay on
        the captured action. All offsets are in the terminal's world axes.
        """
        variant = int(actor[1:]) + (13 if gender == "f" else 0)
        t = frame / 12.0
        side = -1 if variant % 2 else 1
        centre = 2.25 + (variant * 1.61) % 5.1

        def glance(delay, width):
            return math.exp(-(((t - centre - delay) / width) ** 2))

        # A slow weight shift, then a more decisive change of gaze. Limit
        # the additive movement on a clip that already contains a head turn.
        turn = glance(0.16, 1.17)
        scan = glance(-0.08, 0.82)
        breath = math.sin(t * 1.86 + variant)
        amp = 0.46 if motion.startswith("idle_look") else 1.0

        def rotate(name, rx, ry, rz):
            joint = source.pose.bones["Bip01 " + name]
            matrix = source.matrix_world @ joint.matrix
            swivel = (
                Matrix.Rotation(rz, 4, "Z")
                @ Matrix.Rotation(ry, 4, "Y")
                @ Matrix.Rotation(rx, 4, "X")
            )
            pose = swivel @ matrix
            pose.translation = matrix.translation
            joint.matrix = source.matrix_world.inverted() @ pose
            bpy.context.view_layer.update()

        rotate(
            "Spine1",
            0.022 + 0.016 * breath - 0.044 * turn,
            -0.022 + 0.032 * math.sin(0.99 * t + variant),
            side * 0.12 * turn,
        )
        if task != "phone":
            rotate(
                "Neck",
                amp * (-0.04 - 0.135 * scan + 0.018 * breath),
                0.028 * breath,
                amp * side * (0.37 * scan - 0.095 * glance(2.1, 1.05)),
            )
        # The other hand relaxes by the hip. Stagger the gesture so the
        # forearm swings independently of the suitcase hand and head.
        ease = glance(1.11, 0.98)
        rotate(
            "L UpperArm",
            0.057 * math.sin(0.97 * t + variant) - 0.087 * ease,
            -0.04 * ease,
            0.046 * breath,
        )
        rotate("L Forearm", -0.083 - 0.25 * ease, 0, 0.05 * ease)

    def attachment(y, floor):
        # Torso coordinates follow the upper spine and shoulders, independent
        # of the swinging arm bones. +Y points out of the passenger's back.
        def joint(name):
            return rig.matrix_world @ rig.pose.bones["Bip01 " + name].head

        left, right = joint("L UpperArm"), joint("R UpperArm")
        top = joint("Neck")
        up = (top - joint("Spine1")).normalized()
        back = up.cross(left - right).normalized()
        rot = Matrix((back.cross(up), back, up)).transposed().to_quaternion()
        return [top.x, top.y - y, top.z - floor, rot.x, rot.y, rot.z, rot.w]

    def heel_swing(frame):
        # F08's heeled shoes pitch up on the second walk cycle. Ease the
        # knee into extension and lower the toe before heel strike. The
        # weight is zero through stance and across the loop boundary.
        if actor != "f08" or motion != "walk_neutral_02":
            return
        for side, peak in (("L", 6.5), ("R", 24.9)):
            phase = (frame - peak) / 3.9
            if abs(phase) >= 1:
                continue
            amount = (1 - phase * phase) ** 2
            axis = rig.matrix_world.inverted().to_3x3() @ Vector((1, 0, 0))
            for name, angle in (("Calf", 0.18), ("Foot", 0.378), ("Toe0", 0.378)):
                bone = rig.pose.bones[f"Bip01 {side} {name}"]
                # Each joint copies its world rotation independently.
                # Release only this joint after evaluating its parent.
                pose = bone.matrix.copy()
                center = pose.translation
                displaced = (
                    Matrix.Translation(center)
                    @ Matrix.Rotation(angle * amount, 4, axis)
                    @ Matrix.Translation(-center)
                    @ pose
                )
                bone.constraints[0].mute = True
                released.append(bone)
                bone.matrix = displaced
                bpy.context.view_layer.update()

    def seated(frame):
        """Solve the two legs and arms of a seated agent in the desk frame."""
        bones = rig.pose.bones
        world = rig.matrix_world
        inv = world.inverted()
        for bone in bones:
            bone.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        def joint(name):
            return bones["Bip01 " + name]

        def pos(name):
            return world @ joint(name).head

        def turn(name, rot):
            b = joint(name)
            matrix = world @ b.matrix
            rotated = rot.to_4x4() @ matrix
            rotated.translation = matrix.translation
            b.matrix = inv @ rotated
            bpy.context.view_layer.update()

        def point(a, b, target):
            turn(a, (pos(b) - pos(a)).rotation_difference(target - pos(a)).to_matrix())

        def reach(a, b, c, target, bend):
            start = pos(a)
            length_a = (pos(b) - start).length
            length_b = (pos(c) - pos(b)).length
            axis = target - start
            d = min(axis.length, length_a + length_b - 0.0001)
            axis.normalize()
            pole = (bend - axis * bend.dot(axis)).normalized()
            along = (length_a**2 - length_b**2 + d**2) / (2 * d)
            away = math.sqrt(max(0, length_a**2 - along**2))
            point(a, b, start + along * axis + away * pole)
            point(b, c, target)

        # The seat cushion is 47 cm above the floor. Fit the pelvis to
        # the seat, then solve towards the ankle with the shoe horizontal.
        pelvis = joint("Pelvis")
        p = world @ pelvis.matrix
        # The clothed distance from hip joint to seat varies by body.
        height = {"m11": 0.606, "m12": 0.598, "f02": 0.620, "f05": 0.616}
        p.translation = (0.0, 0.0, height[actor])
        pelvis.matrix = inv @ p
        bpy.context.view_layer.update()
        phase = frame / 12
        offset = int(actor[1:])
        breath = math.sin(1.64 * phase + offset)
        read = math.exp(-(((phase - 3.5 - offset % 4) / 1.3) ** 2))
        scan = math.sin(1.25 * phase + offset)
        lean = 0.158 + 0.058 * read + 0.015 * breath
        # On this rig both thighs descend from Spine. Flex at Spine1
        # so that reaching towards the monitor cannot tilt the shoes.
        turn("Spine1", Matrix.Rotation(lean, 3, "X"))
        turn("Neck", Matrix.Rotation(0.13 * read - 0.035, 3, "X"))
        turn(
            "Head",
            Matrix.Rotation(0.14 * scan, 3, "Z")
            @ Matrix.Rotation(0.306 * read - 0.137 + 0.04 * breath, 3, "X"),
        )
        for side, sign in (("L ", 1), ("R ", -1)):
            foot = joint(side + "Foot")
            shoe = foot.matrix.copy()
            reach(
                side + "Thigh",
                side + "Calf",
                side + "Foot",
                Vector((sign * 0.113, -0.368 - sign * 0.046, 0.10)),
                Vector((0, -1, 1)),
            )
            shoe.translation = foot.head
            foot.matrix = shoe
            bpy.context.view_layer.update()

            # The fingers come down over the keys on the lower return.
            wrist = Vector(
                (
                    sign * 0.109 + 0.012 * scan,
                    -0.312 - 0.025 * read,
                    0.839 + 0.006 * breath,
                )
            )
            reach(
                side + "UpperArm",
                side + "Forearm",
                side + "Hand",
                wrist,
                Vector((sign * 0.32, 0.5, -1.0)),
            )
            along = (pos(side + "Finger2") - pos(side + "Hand")).normalized()
            normal = along.cross(
                pos(side + "Finger4") - pos(side + "Finger1")
            ).normalized()
            old = Matrix((along, normal.cross(along), normal)).transposed()
            along = Vector((-sign * 0.11, -1.0, -0.202 + 0.04 * scan)).normalized()
            normal = along.cross(Vector((sign, 0, 0))).normalized()
            new = Matrix((along, normal.cross(along), normal)).transposed()
            turn(side + "Hand", new @ old.transposed())

    props, torso = [], []
    released = []
    skin = {}
    if STUDY:
        # Use the same capture as the vertex bake. World-space deltas keep
        # FBX pre-rotations out of the browser's two-link IK.
        names = [g.name for g in obj.vertex_groups]
        bones = [rig.pose.bones[name] for name in names]
        joints = np.zeros((len(geo.vertices), 4), dtype=np.uint16)
        weights = np.zeros_like(joints, dtype=np.float32)
        for vertex in geo.vertices:
            groups = sorted(vertex.groups, key=lambda g: -g.weight)[:4]
            for col, g in enumerate(groups):
                joints[vertex.index, col] = g.group
                weights[vertex.index, col] = g.weight
        weights /= weights.sum(axis=1, keepdims=True)
        rest = [rig.matrix_world @ b.bone.matrix_local for b in bones]
        skin = dict(
            bones=[name.removeprefix("Bip01 ") for name in names],
            parents=[names.index(b.parent.name) if b.parent else -1 for b in bones],
            rest=[list(m.translation) for m in rest],
            bind_xyz=bind_xyz,
            joints=joints,
            weights=weights,
            poses=[],
        )
    verts, travel, hands, floors = [], [], [], []
    walking = motion.startswith("walk")
    samples = range(0, 121, 30) if task else range(length + 1 if walking else 121)
    if task == "hold":
        samples = range(0, 121, 3)
    if task == "phone":
        samples = range(0, 121, 8)
    if task == "tap":
        samples = range(0, 49, 6)
    if task == "service":
        samples = range(0, 121, 6)
    for i in samples:
        # Idle samples at 12 Hz are interpolated during playback.
        k = i if walking else 2 * i
        for joint in released:
            joint.constraints[0].mute = False
        released.clear()
        scene.frame_set(1 + k)
        heel_swing(i)
        if not walking and task in (None, "hold", "phone"):
            waiting_pose(i)
        y = source.location.y if walking else 0
        if task in ("read", "phone", "tap"):
            rig.pose.bones["Bip01 Head"].constraints[0].influence = 1
            bpy.context.view_layer.update()
        if task == "service":
            seated(i)
        elif pull or task:
            prop = grip(y)
        head_rotation = (rig.matrix_world @ head.matrix).to_quaternion() @ bind
        face_rotation.append(
            (head_rotation.x, head_rotation.y, head_rotation.z, head_rotation.w)
        )
        deps = bpy.context.evaluated_depsgraph_get()
        model = obj.evaluated_get(deps)
        v = np.empty(len(geo.vertices) * 3, dtype=np.float32)
        model.data.vertices.foreach_get("co", v)
        mat = np.array(model.matrix_world, dtype=np.float32)
        xyz = v.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]
        xyz[:, 1] -= y
        floor = xyz[:, 2].min()
        floors.append(floor)
        if skin:
            frame = []
            for bone, bind_matrix in zip(bones, rest, strict=True):
                matrix = rig.matrix_world @ bone.matrix
                rotation = (
                    matrix.to_quaternion() @ bind_matrix.to_quaternion().inverted()
                )
                pt = matrix.translation
                frame.append(
                    [
                        pt.x,
                        pt.y - y,
                        pt.z - floor,
                        rotation.x,
                        rotation.y,
                        rotation.z,
                        rotation.w,
                    ]
                )
            skin["poses"].append(frame)
        pivot = rig.matrix_world @ head.head
        head_pivots.append((pivot.x, pivot.y - y, pivot.z - floor))
        torso.append(attachment(y, floor))
        if task == "phone":
            pos, quat = prop
            props.append(
                [pos.x, pos.y - y, pos.z - floor, quat.x, quat.y, quat.z, quat.w]
            )
        xyz[:, 2] -= floor
        if task == "service":
            # The skirt is skinned across both thighs. Rest loose folds
            # on the cushion with a rounded release at the front edge.
            edge = np.clip((xyz[:, 1] + 0.269) / 0.05, 0, 1)
            support = 0.470 - 0.153 * (1 - edge) ** 2
            fold = (xyz[:, 1] > -0.269) & (xyz[:, 2] > 0.31)
            xyz[fold, 2] = np.maximum(xyz[fold, 2], support[fold])
        verts.append(xyz)
        travel.append(-y)
        hand = rig.pose.bones["Bip01 R Hand"]
        p = rig.matrix_world @ hand.head
        hands.append([p.x, p.y - y, p.z - floor])
    print(
        actor,
        motion,
        materials,
        "sole",
        np.round([min(floors), max(floors)], 3),
        "hand",
        np.round(np.mean(hands, axis=0), 3),
        "height",
        round(xyz[:, 2].max(), 2),
        flush=True,
    )
    np.savez(
        OUT / (actor + "_" + task if task else actor + suffix),
        tri=tri,
        uv=uv,
        slots=slots,
        materials=materials,
        xyz=verts,
        distance=travel,
        hands=hands,
        phones=props,
        torso=torso,
        face_rotation=face_rotation,
        face_weights=face_weights,
        jaw_delta=jaw_delta,
        visibility=visibility,
        head_pivots=head_pivots,
        head_weights=head_weights,
        pull=pull,
        handle=handle,
        walking=walking,
        **skin,
    )


def sample_cast(gender):
    for n in range(1, 13):
        actor = gender + f"{n:02}"
        if actor in {"f06", "f10"}:
            continue
        walk = {"m07": 1, "f08": 2, "m05": 2, "f01": 1, "m09": 2, "f07": 1}
        motion = (
            "walk_neutral_0" + str(walk[actor])
            if actor in walk
            else "idle_neutral_0" + str(n % 2 + 1)
        )
        if actor in {"m08", "f03", "m04", "m10", "f09", "f12", "m12"}:
            motion = "idle_look_around_01"
        if "--service" in sys.argv:
            if actor in {"m11", "m12", "f02", "f05"}:
                sample(actor, "idle_neutral_01", task="service")
        elif "--phones" in sys.argv:
            if actor not in walk:
                sample(actor, "idle_neutral_0" + str(n % 2 + 1), task="phone")
        elif "--crossings" in sys.argv:
            # Preserve the original idle clips for the queue. Crossing a
            # different aisle should not repeatedly reveal the same walker.
            gait = {
                "f02": (2, True),
                "f03": (1, False),
                "f05": (1, False),
                "f09": (2, True),
                "f11": (1, False),
                "f12": (2, True),
                "m01": (2, True),
                "m02": (1, True),
                "m03": (2, False),
                "m06": (2, False),
                "m08": (2, True),
                "m10": (1, True),
                "m11": (2, False),
                "m12": (2, True),
            }
            if actor in gait:
                cycle, case = gait[actor]
                sample(actor, f"walk_neutral_0{cycle}", case, suffix="_walk")
        elif "--kiosk" in sys.argv:
            if actor in {"m11", "f05", "m08"}:
                sample(actor, "idle_neutral_01", task="tap")
        elif "--queue" in sys.argv and actor not in walk:
            for task in ("hold", "read"):
                sample(actor, "idle_neutral_0" + str(n % 2 + 1), task=task)
        elif "--queue" not in sys.argv:
            sample(actor, motion, actor in ("m07", "f08", "m05"))


if STUDY:
    sample("f05", "idle_neutral_02", task="hold")
    sample("m04", "idle_neutral_01", task="phone")
    sample("m05", "walk_neutral_02", pull=True)
    sample("f07", "walk_neutral_01")
    sample("m03", "idle_neutral_02")
    sample("f07", "idle_neutral_02", suffix="_idle")
    if "--patrol" in sys.argv:
        for code in ("m10", "m06", "f03", "f06", "m12", "f09"):
            sample(code, "idle_neutral_02")
        for code in ("m08", "f12"):
            sample(code, "idle_neutral_02", task="hold")
        sample("f02", "idle_neutral_01", task="phone")
else:
    for gender in "mf":
        sample_cast(gender)
