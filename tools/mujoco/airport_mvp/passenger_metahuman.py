"""Let a MetaHuman take over the F passenger's walk, camera and carry-on.

    export BLENDER_USER_RESOURCES=...   # has "MetaHuman for Blender" enabled
    blender -b F-phone.blend --python passenger_metahuman.py -- CLIP.json EXPORT \\
        --out FRAMES --drape SHIRT.npz

EXPORT is the folder metahuman_export.py wrote. The frames match those of
passenger_walk.py, so passenger_repaint.py takes them unchanged.

The F rig keeps walking, hidden. The MetaHuman copies its limb directions, not
its joint positions: her legs have their own length, so she also gets her own
foot-locked travel.
"""

import argparse
import functools
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import passenger_index

SPINE = tuple(f"spine_0{i}" for i in range(1, 6))
# limb: (bone, the joint it points at)
LIMBS = {
    "thigh": "calf",
    "calf": "foot",
    "upperarm": "lowerarm",
    "lowerarm": "hand",
}
FINGERS = ("index", "middle", "ring", "pinky")
RELAXED = (12, 22, 12)
ASIDE = 7  # degrees by which the free arm hangs further out than F's
# Each finger joint starts opened and closes until the finger touches the bar.
OPEN, SHUT = (-30, -20, -20), (90, 105, 80)
FINGER_M = 0.009
APART_M = 0.10  # Between passengers of a group, cases included.
# A pushing palm lies on the bar with the knuckles past its middle, or the short
# little finger cannot reach around. The palm is thicker than a finger.
KNUCKLES_PAST_M, PALM_M = 0.012, 0.008
SKEW = math.radians(5)  # Her wrist needs less help than the Rocketbox ones.
# The thumb goes down behind a pushed bar, turned about the hand and about its
THUMB_DOWN, THUMB_OUT = -40, 70
# How far the arm on the handle is stretched when standing. The stride moves the
# shoulder by a few centimetres more.
STRETCH = 0.92
ADDON = "bl_ext.user_default.mfb.blender"
# Face shells that only work with Unreal's own eye and mouth shaders.
UNREAL_ONLY = ("eyeshell", "eyeEdge", "saliva", "cartilage")


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def spin(axis, degrees):
    """Rotation matrix about a unit axis."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = math.radians(degrees)
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def turn(a, b):
    """Shortest rotation that brings direction a onto direction b."""
    a, b = unit(a), unit(b)
    axis = np.cross(a, b)
    size = np.linalg.norm(axis)
    if size < 1e-9:
        if a @ b < 0:
            raise ValueError("Opposite directions have no shortest rotation")
        return np.eye(3)
    return spin(axis / size, math.degrees(math.atan2(size, a @ b)))


def part_turn(rotation, share):
    """The same rotation, carried out only in part."""
    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    size = np.linalg.norm(axis)
    if size < 1e-9:
        return np.eye(3)
    angle = math.degrees(math.atan2(size / 2, (np.trace(rotation) - 1) / 2))
    return spin(axis / size, angle * share)


def fit_frame(source, target):
    """Similarity transform between matched points, and its worst miss.

    Unreal's FBX, Alembic and DNA files disagree about units and axes. The
    joints they share settle it without knowing either convention.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ flip @ vt
    scale = np.trace(np.diag(s) @ flip) / (a**2).sum()
    out = np.eye(4)
    out[:3, :3] = scale * rotation
    out[:3, 3] = target.mean(0) - scale * rotation @ source.mean(0)
    miss = source @ out[:3, :3].T + out[:3, 3] - target
    return out, float(np.linalg.norm(miss, axis=1).max())


def turned_about(v):
    """Body space, where she faces -Y, to (ahead, right, up), and also back."""
    return np.asarray(v, float)[..., [1, 0, 2]] * (-1, -1, 1)


def hand_frame(joints, s):
    """Columns: along the fingers, towards the index finger, out of the palm."""
    along = unit(joints[f"middle_01_{s}"] - joints[f"hand_{s}"])
    across = joints[f"index_01_{s}"] - joints[f"pinky_01_{s}"]
    across = unit(across - along * (across @ along))
    palm = np.cross(across, along) * (1 if s == "r" else -1)
    return np.column_stack([along, across, palm])


def curl(frame, angles):
    """Turns of a finger's three bones, closing towards the palm."""
    axis = np.cross(frame[:, 0], frame[:, 2])
    return [spin(axis, sum(angles[: i + 1])) for i in range(3)]


def clearance(points, bar):
    """Smallest gap between a line of points and the bar.

    The bar is an upright box (low, high), or a function of points.
    """
    steps = np.linspace(0, 1, 17)[:, None]
    line = np.concatenate([a + (b - a) * steps for a, b in itertools.pairwise(points)])
    if callable(bar):
        return float(bar(line).min())
    low, high = bar
    off = np.maximum(np.maximum(low - line, line - high), 0)
    return float(np.linalg.norm(off, axis=1).min())


def bend(finger, turns):
    """The finger's three joints and tip, once its bones have turned."""
    bones = np.diff(finger, axis=0)
    steps = [turn @ bone for turn, bone in zip(turns, bones, strict=True)]
    return finger[0] + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])


def wrap(finger, frame, bar):
    """Close a finger joint by joint, starting at the knuckle, onto the bar."""
    angles = list(OPEN)

    def touches():
        return clearance(bend(finger, curl(frame, angles)), bar) < FINGER_M

    if touches():
        raise ValueError("The open hand already overlaps the bar")
    for i, shut in enumerate(SHUT):
        while angles[i] < shut and not touches():
            angles[i] += 1
        if touches():
            angles[i] -= 1
    return angles


def chain(names, parents, joints, turns, shift):
    """Joint positions and turns once each bone has turned as asked.

    Turns are in body space, measured from the rest pose. A bone without one
    goes along with its parent. Names list parents first.
    """
    at, done = {}, {}
    for name in names:
        parent = parents[name]
        if parent is None:
            done[name] = turns.get(name, np.eye(3))
            at[name] = joints[name] + shift
        else:
            done[name] = turns.get(name, done[parent])
            at[name] = at[parent] + done[parent] @ (joints[name] - joints[parent])
    return at, done


def eye_line(marks):
    """Angle in degrees by which the eyes lie above the ears."""
    eyes, ears = (
        (np.array(marks[f"l_{part}"]) + np.array(marks[f"r_{part}"])) / 2
        for part in ("eye", "ear")
    )
    x, y, z = eyes - ears
    return math.degrees(math.atan2(z, math.hypot(x, y)))


def handle_rise(shoulder, wrist, arm):
    """How much higher the wrist must be for an arm of this length to reach it."""
    gap = shoulder - wrist
    height = (STRETCH * arm) ** 2 - gap[0] ** 2 - gap[1] ** 2
    if height <= 0:
        raise ValueError("The handle is too far to the side for this arm")
    return max(0.0, gap[2] - math.sqrt(height))


class Follow:
    """The MetaHuman's side of the walk. Mixed into passenger_walk.Walk below."""

    def __init__(self, rig, clip, *, body, lift, skin, case=None):
        self.body, self.lift, self.skin = body, lift, skin
        bones = [b for b in body.data.bones if not b.name.startswith("FACIAL_")]
        self.names = [b.name for b in bones]
        self.parents = {b.name: b.parent.name if b.parent else None for b in bones}
        self.frame = {b.name: np.array(b.matrix_local) for b in bones}
        self.joints = {n: m[:3, 3] for n, m in self.frame.items()}
        self.own = {
            f"{a}_{s}": self.joints[f"{b}_{s}"] - self.joints[f"{a}_{s}"]
            for a, b in LIMBS.items()
            for s in "lr"
        }
        # Epic's rest pose looks up. Bring her eyes and ears level with F's.
        self.nod = eye_line(self.marks()) - eye_line(self.face_of(rig))
        self.at = self.hold = None
        self.case, self.lead = case, None
        if case is None:
            self.bar = self.measure_bar(rig)
            self.fit_handle(rig)
        super().__init__(rig, clip)
        if case is not None:
            self.push()

    @staticmethod
    def measure_bar(rig):
        handle = next(
            o
            for o in rig.users_collection[0].objects
            if o.name.split(".")[0] == "Handle"
        )
        to_body = rig.matrix_world.inverted() @ handle.matrix_world
        corners = np.array([to_body @ v.co for v in handle.data.vertices])
        return corners.min(0), corners.max(0)

    def fit_handle(self, rig):
        """Pull the telescopic handle out further if her arm cannot reach it."""
        from passenger_walk import raise_handle

        arm = sum(np.linalg.norm(self.own[f"{b}_r"]) for b in ("upperarm", "lowerarm"))
        shoulder = self.joints["upperarm_r"] + (0, 0, self.lift)
        rise = handle_rise(shoulder, self.grip()[1], arm)
        raise_handle(rig.users_collection[0].objects, rise)
        self.update()
        self.bar = self.measure_bar(rig)
        self.hold = hand, wrist = self.grip()
        frame = hand @ hand_frame(self.joints, "r")
        self.wrapped, gaps = {}, {}
        for name, finger in self.fingers(hand, wrist).items():
            self.wrapped[name] = wrap(finger, frame, self.bar)
            held = bend(finger, curl(frame, self.wrapped[name]))
            gaps[name] = round(clearance(held, self.bar) * 1000, 1)
        print("GRIP_MM", gaps, "ANGLES", self.wrapped)
        print(f"HANDLE out by {rise * 1000:.0f} mm more")

    def glide(self, t):
        """How far an upright case has gone. It weighs more than the arm, so it
        does not follow the surge of every step."""
        return self.travel[-1] / self.period * t + self.lead

    def push(self):
        """Find the place for an upright case beside her legs and hold its bar."""
        import tow_motion as tow

        times = np.arange(48) * self.period / 48
        way = np.array([self.travelled(t) for t in times])
        self.lead = float(np.mean(way - self.travel[-1] / self.period * times))
        tracks = {n: [] for n in ("arm", *(f"{j}_{s}" for j in "kabt" for s in "lr"))}
        for t in times:
            self.pose(t)
            self.update()
            surge = np.array([self.travelled(t) - self.glide(t), 0, 0])
            seen = {"arm": self.at["upperarm_r"]}
            for s in "lr":
                seen |= {
                    f"k_{s}": self.at[f"calf_{s}"],
                    f"a_{s}": self.at[f"foot_{s}"],
                    f"b_{s}": self.at[f"ball_{s}"],
                    f"t_{s}": np.array(self.toe(s)),
                }
            for name, point in seen.items():
                tracks[name].append(turned_about(point) + surge)
        radius = dict(k=tow.KNEE_M, a=tow.ANKLE_M, b=tow.ANKLE_M, t=tow.TIP_M)
        legs = [(np.array(v), radius[n[0]]) for n, v in tracks.items() if n != "arm"]
        along, side, palm = (
            turned_about(v) for v in tow.askew(np.array(tow.PUSH_ROLL), SKEW)
        )
        wanted = np.column_stack([along, -side, palm])
        hand = wanted @ hand_frame(self.joints, "r").T
        knuckles = np.array(
            [self.joints[f"{f}_01_r"] - self.joints["hand_r"] for f in FINGERS]
        )
        knuckles = knuckles @ hand.T
        deep, high = self.case.bar[0] / 2, self.case.bar[1] / 2
        rest = FINGER_M + 0.001 + math.hypot(deep * palm[1], high * palm[2])
        to_wrist = (
            -along * ((knuckles @ along).mean() - KNUCKLES_PAST_M)
            - side * (knuckles @ side).mean()
            - palm * ((knuckles @ palm).max() + rest + PALM_M)
        )
        sizes = [np.linalg.norm(self.own[f"{b}_r"]) for b in ("upperarm", "lowerarm")]
        ahead, right, inward = tow.nook(
            np.array(tracks["arm"]), legs, sizes, self.case, turned_about(to_wrist)
        )
        self.beside = ahead, right
        grip = turned_about([ahead - self.case.ahead, right - inward, self.case.along])
        # The case's X points back at her, along the rig's +Y.
        frame = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
        foot = turned_about([ahead, right, 0])

        def bar(points):
            return tow.bar_gap(points, frame, foot, self.case)

        self.hold = hand, wrist = hand, grip + to_wrist
        frame_now = hand @ hand_frame(self.joints, "r")
        self.wrapped, gaps = {}, {}
        for name, finger in self.fingers(hand, wrist).items():
            self.wrapped[name] = wrap(finger, frame_now, bar)
            held = bend(finger, curl(frame_now, self.wrapped[name]))
            gaps[name] = round(clearance(held, bar) * 1000, 1)
        print("GRIP_MM", gaps, "ANGLES", self.wrapped)
        print(f"CASE {ahead:.2f} m ahead and {right:.2f} m to the right")

    def case_take(self, start, heading, count, fps):
        """Where the case is in each video frame, as a solved take."""
        import tow_motion as tow

        way = np.array([self.glide(i / fps) for i in range(count)])
        fore = tow.ahead_of(math.radians(heading))
        right = np.array([fore[1], -fore[0]])
        at = (
            start + way[:, None] * fore + self.beside[0] * fore + self.beside[1] * right
        )
        yaw = np.full(count, math.radians(heading))
        return dict(
            axle=np.column_stack([at, 0 * way]),
            case_yaw=yaw + math.pi,
            tilt=0 * yaw,
            castor=np.repeat(yaw[:, None], 4, 1),
            rolled=np.repeat((way - way[0])[:, None], 4, 1),
        )

    @staticmethod
    def face_of(rig):
        from passenger_walk import rig_marks

        parts = rig.users_collection[0].objects
        face = next(o for o in parts if o.name.startswith("Traveller.surface"))
        return rig_marks(rig, face)

    def toe(self, s):
        """Only F's bones end where the toes do."""
        from mathutils import Vector

        ball = self.body.pose.bones[f"ball_{s}"]
        turned = ball.matrix @ ball.bone.matrix_local.inverted()
        return turned @ (ball.bone.head_local + Vector((0, -0.05, -0.007)))

    def marks(self):
        from passenger_walk import rig_marks

        marks = rig_marks(self.body, self.skin)
        for s in "lr":
            marks[f"{s}_toe"] = self.body.matrix_world @ self.toe(s)
        return marks

    def pose(self, t):
        self.now = t
        super().pose(t)

    def ball(self, s):
        name = f"ball_{s}"
        at = self.at[name]
        return at[1], at[2] - self.joints[name][2] - self.lift

    def apply(self, target):
        super().apply(target)
        old = {n: np.array(m.to_3x3()) for n, m in self.rest.items()}
        new = {n: np.array(m.to_3x3()) for n, m in target.items()}
        turned = {n: new[n] @ old[n].T for n in new}
        # F's bones point along their limbs.
        ahead = {n: m[:, 1] for n, m in new.items()}
        turns = {"pelvis": turned["pelvis"]}
        for i, name in enumerate(SPINE):
            turns[name] = part_turn(turned["spine_03"], (i + 1) / len(SPINE))
        # She looks where she is going while her shoulders swing.
        turns["neck_01"] = part_turn(turned["spine_03"], 0.4)
        turns["head"] = spin((1, 0, 0), self.nod)
        for s in "lr":
            for limb in ("thigh", "calf"):
                name = f"{limb}_{s}"
                turns[name] = turn(self.own[name], ahead[name])
            # Both rigs rest with flat feet, but not with the same instep.
            turns[f"foot_{s}"] = turned[f"foot_{s}"]
            turns[f"ball_{s}"] = turned[f"ball_{s}"]
        for limb in ("upperarm", "lowerarm"):
            name = f"{limb}_l"
            # Her hips are wider than F's, and would be in the way of the arm.
            aside = spin((0, 1, 0), -ASIDE)
            turns[name] = turn(self.own[name], aside @ ahead[name])
        relaxed = dict.fromkeys(FINGERS, RELAXED)
        self.close(turns, "l", turns["lowerarm_l"], relaxed)
        pelvis = np.array(
            target["pelvis"].translation - self.rest["pelvis"].translation
        )
        shift = np.array([pelvis[0], 0, 0])
        at, _ = self.place(turns, shift)
        drop = min(
            at[f"{joint}_{s}"][2] - self.joints[f"{joint}_{s}"][2]
            for joint in ("foot", "ball")
            for s in "lr"
        )
        shift[2] = self.lift - drop
        at, _ = self.place(turns, shift)
        self.reach(turns, at["upperarm_r"])
        self.at, done = self.place(turns, shift)
        self.write(turns, done)

    def place(self, turns, shift):
        return chain(self.names, self.parents, self.joints, turns, shift)

    def close(self, turns, s, hand, angles):
        turns[f"hand_{s}"] = hand
        frame = hand @ hand_frame(self.joints, s)
        for finger in FINGERS:
            for i, bent in enumerate(curl(frame, angles[finger]), 1):
                turns[f"{finger}_0{i}_{s}"] = bent @ hand

    def grip(self):
        """The right hand's turn and wrist position for the bar in its fingers."""
        low, high = self.bar
        # The bar runs fore and aft beside her: knuckles along it, palm inwards.
        wanted = np.array([[0, 0, 1], [0, -1, 0], [-1, 0, 0]], float)
        hand = wanted @ hand_frame(self.joints, "r").T
        knuckles = np.array(
            [self.joints[f"{f}_01_r"] - self.joints["hand_r"] for f in FINGERS]
        )
        knuckles = knuckles @ hand.T
        # Just above the bar, with the innermost knuckle resting against it.
        wrist = (low + high) / 2 + np.array([0, 0, 0.012]) - knuckles.mean(0)
        wrist[0] = low[0] - FINGER_M - 0.001 - knuckles[:, 0].max()
        return hand, wrist

    def fingers(self, hand, wrist):
        """Each right finger's joints and tip on the hand in its place, still open."""
        out = {}
        for finger in FINGERS:
            at = [self.joints[f"{finger}_0{i}_r"] for i in (1, 2, 3)]
            # The skeleton ends at the last joint, the finger most of a bone later.
            at.append(at[2] + 0.8 * (at[2] - at[1]))
            out[finger] = wrist + (np.array(at) - self.joints["hand_r"]) @ hand.T
        return out

    def reach(self, turns, shoulder):
        """Put the right hand on the bar and bend the arm to fit."""
        from passenger_walk import two_bone

        if self.hold is None:
            return
        hand, wrist = self.hold
        if self.lead is not None:
            wrist = wrist - (0, self.glide(self.now) - self.travelled(self.now), 0)
        self.close(turns, "r", hand, self.wrapped)
        if self.case is not None:
            along, across = (hand @ hand_frame(self.joints, "r")).T[:2]
            down, aside = spin(along, THUMB_DOWN), spin(across, THUMB_OUT)
            turns["thumb_01_r"] = down @ aside @ hand
        upper, lower = self.own["upperarm_r"], self.own["lowerarm_r"]
        elbow = two_bone(
            shoulder,
            wrist,
            np.linalg.norm(upper),
            np.linalg.norm(lower),
            shoulder + np.array([-0.10, 0.16, -0.25]),
        )
        turns["upperarm_r"] = turn(upper, elbow - shoulder)
        turns["lowerarm_r"] = turn(lower, wrist - elbow)

    def miss(self):
        """Worst distance between a posed joint and where it was meant to be."""
        self.update()
        limbs = [f"{b}_{s}" for b in ("hand", "foot", "ball", "index_03") for s in "lr"]
        return max(
            np.linalg.norm(np.array(self.body.pose.bones[n].head) - self.at[n])
            for n in ["head", *limbs]
        )

    def write(self, turns, done):
        from mathutils import Matrix

        pose = {}
        for name in self.names:
            matrix = self.frame[name].copy()
            matrix[:3, :3] = done[name] @ matrix[:3, :3]
            matrix[:3, 3] = self.at[name]
            pose[name] = matrix
        for name in self.names:
            parent = self.parents[name]
            # The other bones belong to the character's own correctives.
            if parent and name not in turns:
                continue
            local = self.frame[name]
            if parent:
                local = pose[parent] @ np.linalg.inv(self.frame[parent]) @ local
            basis = np.linalg.inv(local) @ pose[name]
            self.body.pose.bones[name].matrix_basis = Matrix(basis.tolist())
        update_correctives(self.body)


def update_correctives(body):
    import importlib

    importlib.import_module(f"{ADDON}.rig").update_body(body, force=True)


def assemble(folder):
    """Build the bare character from its DNA files."""
    import importlib

    addon = importlib.import_module(f"{ADDON}.assemble")
    scan = addon.scan_folder(folder)
    if not scan.body:
        raise FileNotFoundError(f"No body DNA under {folder}")
    # The face board is a control panel made of curves, and would be rendered.
    built = addon.assemble(
        addon.AssembleOptions(
            head_dna=scan.head,
            body_dna=scan.body,
            textures=scan.textures,
            name="MetaHuman",
            face_board=False,
            materials=bool(scan.textures),
        )
    )
    for mesh in built["meshes"]:
        mesh.hide_render = any(part in mesh.name for part in UNREAL_ONLY)
    return built["armatures"]["body"], built["meshes"]


def wear(folder, body):
    """Bring in garments and hair, and hang them on the character's skeleton."""
    import bpy
    from mathutils import Matrix

    strands = {p.stem for p in folder.glob("*.abc")}
    heads = {b.name: np.array(b.head_local) for b in body.data.bones}
    frame, worn, hair = None, [], []

    def bring(operator, path):
        before = set(bpy.data.objects)
        operator(filepath=str(path))
        return [o for o in bpy.data.objects if o not in before]

    # Garments first: only they carry joints, and hair shares their axes.
    found = []
    for path in sorted(folder.glob("*.fbx")):
        if any(f"_LOD{i}" in path.stem for i in range(1, 8)):
            continue
        found.append((path, bring(bpy.ops.import_scene.fbx, path)))
    found.sort(key=lambda f: not any(o.type == "ARMATURE" for o in f[1]))
    for path, objects in found:
        skeleton = next((o for o in objects if o.type == "ARMATURE"), None)
        if skeleton:
            joints = {
                b.name: np.array(skeleton.matrix_world @ b.head_local)
                for b in skeleton.data.bones
                if b.name in heads
            }
            frame, miss = fit_frame(list(joints.values()), [heads[n] for n in joints])
            if miss > 0.005:
                raise ValueError(f"{path.name} fits another body: {miss * 1000:.0f} mm")
        elif frame is None:
            raise ValueError("Hair without a garment: nothing to align it with")
        elif strands:
            for obj in objects:
                bpy.data.objects.remove(obj)
            continue
        for mesh in (o for o in objects if o.type == "MESH"):
            mesh.data.transform(Matrix(frame.tolist()) @ mesh.matrix_world)
            mesh.parent = body
            mesh.matrix_parent_inverse = Matrix.Identity(4)
            mesh.matrix_basis = Matrix.Identity(4)
            if not skeleton:
                group = mesh.vertex_groups.new(name="head")
                group.add(range(len(mesh.data.vertices)), 1, "REPLACE")
                hair.append(mesh)
            for modifier in [m for m in mesh.modifiers if m.type == "ARMATURE"]:
                mesh.modifiers.remove(modifier)
            mesh.modifiers.new("Skeleton", "ARMATURE").object = body
            worn.append(mesh)
        if skeleton:
            bpy.data.objects.remove(skeleton)
    for name in sorted(strands):
        for obj in bring(bpy.ops.wm.alembic_import, folder / f"{name}.abc"):
            if obj.type == "CURVES":
                world = obj.matrix_world.copy()
                obj.parent, obj.parent_type, obj.parent_bone = body, "BONE", "head"
                obj.matrix_world = world
                hair.append(obj)
                worn.append(obj)
    return worn, hair


def hair_gap(hair, meshes):
    """Median distance from hair to skin, in metres. Grooms are shaped on
    Unreal's template head, so on another head they can float or sink."""
    from mathutils.bvhtree import BVHTree

    skin = next(m for m in meshes if m.name.startswith("head_lod0_mesh"))
    tree = BVHTree.FromPolygons(
        [v.co for v in skin.data.vertices], [p.vertices for p in skin.data.polygons]
    )
    near = []
    for obj in hair:
        data = obj.data
        points = data.vertices if obj.type == "MESH" else data.points
        step = max(1, len(points) // 2000)
        for i in range(0, len(points), step):
            p = points[i]
            co = p.co if obj.type == "MESH" else obj.matrix_world @ p.position
            near.append(tree.find_nearest(co)[3])
    return float(np.percentile(near, 5))


def bring_case(text, rig, body, lift):
    """Leave F's own case behind and load another, its handle set for her arm."""
    import bpy
    import passenger_luggage
    from passenger_walk import split

    for old in split(rig)[1]:
        bpy.data.objects.remove(old)
    at = {n: body.data.bones[f"{n}_r"].head_local for n in ("upperarm", "lowerarm")}
    name = passenger_luggage.parse(text)[0][0]
    if not passenger_luggage.SPECS[name].spinner:
        raise ValueError(f"Her arm can push a case, and {name} has to be towed")
    elbow = at["upperarm"].z + lift - (at["upperarm"] - at["lowerarm"]).length
    luggage = passenger_luggage.Rolling(text, passenger_luggage.handle_for(name, elbow))
    luggage.number(passenger_index.numbers(1)[1])
    return luggage


def skin_of(meshes):
    """World positions, faces, and which vertices belong to the holding hand and
    its forearm, of everything that is not hair."""
    import bpy

    graph = bpy.context.evaluated_depsgraph_get()
    points, faces, hands, arms, count = [], [], [], [], 0
    for obj in meshes:
        ready = obj.evaluated_get(graph)
        mesh = ready.to_mesh()
        at = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", at)
        world = np.array(ready.matrix_world)
        points.append(at.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3])
        names = [g.name for g in obj.vertex_groups]
        for v in mesh.vertices:
            best = max(v.groups, key=lambda g: g.weight, default=None)
            owner = names[best.group] if best and best.group < len(names) else ""
            held = owner.endswith("_r") and owner.startswith(
                ("hand", "thumb", *FINGERS)
            )
            hands.append(held)
            arms.append(held or (owner.endswith("_r") and "lowerarm" in owner))
        faces += [tuple(count + v for v in p.vertices) for p in mesh.polygons]
        count += len(at) // 3
        ready.to_mesh_clear()
    return np.concatenate(points), faces, np.array(hands), np.array(arms)


def check(walk, rig, luggage, meshes, start, frames, others=()):
    """Hold the drawn meshes to the limits of passenger_tow.py."""
    import bpy
    import passenger_tow as tow
    from passenger_walk import FPS, stand_at

    contacts, joints, gaps = tow.Contacts(luggage, walk.take), [], []
    for other in others:
        other.pose(0)
    theirs = [tow.Contacts(o.luggage, o.solved) for o in others]
    for i in frames:
        walk.pose(i / FPS)
        stand_at(rig, start, walk.travelled(i / FPS))
        points, faces, hand, arm = skin_of(meshes)
        limb = [f for f in faces if arm[list(f)].any()]
        rest = [f for f in faces if not arm[list(f)].any()]
        contacts.look(i, points[hand], points, rest, limb)
        names = ("upperarm_r", "lowerarm_r", "hand_r", "middle_01_r")
        joints.append([walk.at[n] for n in names])
        clouds = [np.concatenate([points[::4], contacts.cloud()])]
        for other, held in zip(others, theirs, strict=True):
            other.pose(i)
            bpy.context.view_layer.update()
            clouds.append(np.concatenate([other.actor.skin(), held.cloud()]))
        if others:
            gaps.append(tow.apart(clouds))
    strain, bends = tow.arm_strain(*np.array(joints).swapaxes(0, 1))
    print("ARM", {k: np.round(v, 0).tolist() for k, v in bends.items()})
    figures = contacts.figures() | {"arm_strain_deg": strain}
    figures = {k: round(float(v), 2) for k, v in figures.items()}
    print("CHECK", json.dumps(figures))
    bad = tow.verdict(figures, contacts.crossing, limits=tow.CASE_LIMITS)
    if others:
        print("APART", [round(float(g), 2) for g in gaps])
        if min(gaps) < APART_M:
            bad.append(f"passengers come within {min(gaps):.2f} m of each other")
    print("FAIL " + "; ".join(bad) if bad else "PASS")
    return not bad


def main():
    import bpy
    import passenger_walk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument(
        "--frames", type=int, nargs="*", default=range(passenger_walk.FRAMES)
    )
    parser.add_argument("--view", choices=passenger_walk.VIEWS, default="front")
    parser.add_argument("--joints-only", action="store_true")
    parser.add_argument(
        "--drape", type=Path, help="simulate the shirt, or reuse this .npz if it is"
    )
    parser.add_argument("--start", type=float, nargs=2, default=passenger_walk.START)
    parser.add_argument("--case", metavar="CASE", help="as in passenger_luggage.py")
    parser.add_argument(
        "--with", dest="company", nargs="*", metavar="ACTOR:TAKE[:CASE]", default=[]
    )
    parser.add_argument("--check", action="store_true", help="measure the contacts")
    parser.add_argument("--trace", type=Path, help="film from the Go1 as it meets them")
    parser.add_argument("--since", type=float, default=35.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if args.check and not args.case:
        parser.error("--check looks at the case from --case")
    if bool(args.trace) != bool(args.company):
        parser.error("--trace needs a passenger to meet, from --with, and vice versa")
    clip = json.loads(args.clip.read_text(encoding="utf-8"))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rig = bpy.context.scene.objects["Traveller"]
    for obj in rig.users_collection[0].objects:
        if obj.parent == rig or obj.find_armature() == rig:
            for part in [obj, *obj.children_recursive]:
                part.hide_render = True
    if (args.export / "local").is_dir():
        import metahuman_local

        person = metahuman_local.assemble(args.export / "local", rig)
        body, meshes, worn, hair, full = person
    else:
        body, meshes = assemble(args.export / "dcc")
        worn, hair = [], []
        if (args.export / "worn").is_dir():
            worn, hair = wear(args.export / "worn", body)
    if hair:
        gap = hair_gap(hair, meshes)
        print(f"HAIR within {gap * 1000:.1f} mm of the skin")
        if gap > 0.02:
            raise ValueError("The hair is not on the head; check its axes and units")
    # Unreal's footwear reaches below the ground its character stands on.
    soles = [v.co.z for m in worn if m.type == "MESH" for v in m.data.vertices]
    lift = max(0, -min(soles, default=0))
    print(f"METAHUMAN {len(meshes)} meshes, {len(worn)} worn, raised {lift:.3f} m")
    body.parent = rig
    skin = next(m for m in meshes if m.name.startswith("head_lod0_mesh"))
    made, hung, near = [], {}, []
    luggage = bring_case(args.case, rig, body, lift) if args.case else None

    class Walk(Follow, passenger_walk.Walk):
        def __init__(self, *given, **kwargs):
            super().__init__(*given, **kwargs)
            made.append(self)
            if luggage:
                count, fps = passenger_walk.FRAMES, passenger_walk.FPS
                heading = passenger_walk.HEADING
                self.take = self.case_take(np.array(args.start), heading, count, fps)
            print(f"HEAD down by {self.nod:.1f} degrees")
            if args.drape and (args.check or not args.joints_only):
                hung.update(self.dress())

        def dress(self):
            from metahuman_drape import drape, lift_off, solid

            shirt = next(m for m in worn if m.name.startswith("Shirt"))
            lift_off(shirt, full, body.data.bones["neck_01"].head_local)
            torso = solid(full, body, 0.70)
            path = args.drape.resolve()
            frames = [*args.frames]
            fps = passenger_walk.FPS
            done = drape(self, shirt, [torso], frames, fps, path)
            bpy.data.objects.remove(torso)
            for modifier in [*shirt.modifiers]:
                shirt.modifiers.remove(modifier)
            shirt.modifiers.new("Smooth", "SUBSURF").render_levels = 1
            self.shirt = shirt
            return done

        def pose(self, t):
            super().pose(t)
            if hasattr(self, "take"):
                luggage.pose(self.take, round(t * passenger_walk.FPS))
            at = hung.get(round(t * passenger_walk.FPS))
            if at is not None:
                self.shirt.data.vertices.foreach_set("co", at.ravel())
                self.shirt.data.update()

    def company():
        from passenger_tow import Towed, meet

        others = [
            Towed(actor, take, number, *case)
            for number, who in enumerate(args.company, start=2)
            for actor, take, *case in [who.split(":")]
        ]
        near.extend(others)
        return others, meet(args.trace, args.since, others[0])

    passenger_walk.perform(
        clip,
        out,
        args.samples,
        args.scale,
        args.frames,
        args.view,
        args.joints_only or args.check,
        walker=functools.partial(
            Walk, body=body, lift=lift, skin=skin, case=luggage and luggage.case
        ),
        start=args.start,
        company=company if args.company else None,
    )
    walk = made[0]
    print(f"JOINTS_MM {walk.miss() * 1000:.2f}")
    if args.check:
        drawn = [m for m in [*meshes, *worn] if m.type == "MESH" and not m.hide_render]
        if not check(walk, rig, luggage, drawn, args.start, args.frames, near):
            sys.exit(1)


if __name__ == "__main__":
    main()
