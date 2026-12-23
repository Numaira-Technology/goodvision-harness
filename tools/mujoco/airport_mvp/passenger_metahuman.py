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
    """Smallest gap between a line of points and an upright box (low, high)."""
    low, high = bar
    steps = np.linspace(0, 1, 17)[:, None]
    line = np.concatenate([a + (b - a) * steps for a, b in itertools.pairwise(points)])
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

    def __init__(self, rig, clip, *, body, lift, skin):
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
        self.at = None
        self.bar = self.measure_bar(rig)
        self.fit_handle(rig)
        super().__init__(rig, clip)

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

    @staticmethod
    def face_of(rig):
        from passenger_walk import rig_marks

        parts = rig.users_collection[0].objects
        face = next(o for o in parts if o.name.startswith("Traveller.surface"))
        return rig_marks(rig, face)

    def marks(self):
        from mathutils import Vector
        from passenger_walk import rig_marks

        marks = rig_marks(self.body, self.skin)
        for s in "lr":
            # Only F's bones end where the toes do.
            ball = self.body.pose.bones[f"ball_{s}"]
            turned = ball.matrix @ ball.bone.matrix_local.inverted()
            toe = turned @ (ball.bone.head_local + Vector((0, -0.05, -0.007)))
            marks[f"{s}_toe"] = self.body.matrix_world @ toe
        return marks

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

        hand, wrist = self.hold
        self.close(turns, "r", hand, self.wrapped)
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
    parser.add_argument(
        "--with", dest="company", nargs="*", metavar="ACTOR:TAKE", default=[]
    )
    parser.add_argument("--trace", type=Path, help="film from the Go1 as it meets them")
    parser.add_argument("--since", type=float, default=35.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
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
    made, hung = [], {}

    class Walk(Follow, passenger_walk.Walk):
        def __init__(self, *given, **kwargs):
            super().__init__(*given, **kwargs)
            made.append(self)
            print(f"HEAD down by {self.nod:.1f} degrees")
            if args.drape and not args.joints_only:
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
            at = hung.get(round(t * passenger_walk.FPS))
            if at is not None:
                self.shirt.data.vertices.foreach_set("co", at.ravel())
                self.shirt.data.update()

    def company():
        from passenger_tow import Towed, meet

        others = [
            Towed(*who.split(":"), number)
            for number, who in enumerate(args.company, start=2)
        ]
        return others, meet(args.trace, args.since, others[0])

    passenger_walk.perform(
        clip,
        out,
        args.samples,
        args.scale,
        args.frames,
        args.view,
        args.joints_only,
        walker=functools.partial(Walk, body=body, lift=lift, skin=skin),
        start=args.start,
        company=company if args.company else None,
    )
    walk = made[0]
    print(f"JOINTS_MM {walk.miss() * 1000:.2f}")


if __name__ == "__main__":
    main()
