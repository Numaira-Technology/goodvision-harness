"""Put Rocketbox travellers with a towed carry-on into the F hall.

    B="blender -b --factory-startup --python-exit-code 1"
    $B F-phone.blend --python passenger_tow.py -- kit KIT.blend
    $B --python passenger_tow.py -- clips ROCKETBOX CLIPS.npz
    $B --python passenger_tow.py -- check ACTOR TAKE [--case trunk28]
    $B F-phone.blend --python passenger_tow.py -- render ACTOR TAKE --out FRAMES \
        [--case hard20-ivory+backpack] [--view side | --trace CSV --since 35]

CASE is one of passenger_luggage.py's, or the F passenger's own case without it.

`check` needs no hall and takes seconds. Characters and motion are Microsoft
Rocketbox (MIT). A repaint replaces their looks, so they only have to move well.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import clip_camera
import passenger_index
import passenger_luggage
import tow_motion as tow
from camera_track import trace_poses
from passenger_queue import CARPET_Z
from passenger_walk import (
    FPS,
    FRAMES,
    HEADING,
    OPENPOSE,
    VIEWS,
    fixed_camera,
    head_marks,
    raise_handle,
    save_joints,
    set_camera,
    shoot,
    split,
)

ASSETS = Path(os.environ.get("ROCKETBOX", "outputs/mujoco/assets/rocketbox"))
WORK = Path(os.environ.get("F_TOW", "outputs/mujoco/assets/passenger-route/work"))
# Actor: model, texture prefix.
ACTORS = {
    "f01": ("Female_Adult_01", "f001"),
    "m01": ("Male_Adult_01", "m002"),
}
CLIPS = ("walk_start", "walk_neutral_01", "walk_stop")
# Only passenger_scene.py uses these.
MORE_CLIPS = (
    "walk_slow_01",
    "walk_neutral_02",
    "walk_neutral_03",
    "walk_fast_01",
    "idle_neutral_01",
    "idle_look_around_01",
    "idle_look_around_02",
    "idle_waiting_01",
    "cell_phone_textmessage",
)
LONGEST = 480  # Frames kept of a clip. Some idle for 47 seconds.
# Rails pulled fully out, as people do to tow. The grip then sits 1.0 m up.
LIFT_M = 0.27
# The wheel pair under the rails, in the parked passenger's frame.
AXLE = (-0.2918, -0.0816, tow.WHEEL_R)
BAR = tow.Case(ahead=0.029, along=0.7056 + LIFT_M)
HOLD_S = 1.0  # How long the case must stand at the end.
# Start point, heading in degrees, then turns (from s, to s, degrees). `meet` is
# where a passing robot has the passenger in its last frame: metres ahead and to
# the left. Any closer and the passenger has left the picture, but the repaint
# needs a body in every frame.
TAKES = {
    # People keep to the right, so the robot has this one on its left.
    "straight": dict(start=(-75.65, 48.0), heading=HEADING, turns=(), meet=(1.0, 1.0)),
    # Last of three behind the one above, a third of a metre nearer to the robot's
    # path: hidden in part, but never down to a sliver.
    # The slowest walker goes here, or the case of the one in front is in the way.
    "behind": dict(start=(-75.58, 50.62), heading=HEADING, turns=()),
    # The same place for someone who pushes a case. It rolls in front, where it
    # would come within two centimetres of the heels ahead.
    "behind-pushing": dict(start=(-75.617, 50.968), heading=HEADING, turns=()),
    # Down the F queue's outer lane. From the robot's side the belt crosses the
    # body until the post at its end does, after about three seconds. Behind the
    # kiosks the body was hidden while it was small, down to a sliver that no crop
    # can follow.
    "queue": dict(
        start=(-80.47, 60.7),
        heading=0.0,
        turns=(),
        meet=(2.2, 2.3),
        floor=CARPET_Z,
    ),
    # Turn away from the case. Turning towards it drags the rails into the leg.
    "turn": dict(start=(-75.9, 47.6), heading=HEADING, turns=((2.7, 5.1, 62.0),)),
}


def make_kit(dest):
    """Save the F passenger's case alone, standing on the origin's axle."""
    import bpy
    from mathutils import Matrix

    rig = bpy.context.scene.objects["Traveller"]
    _, case = split(rig)
    raise_handle(case, LIFT_M)
    bpy.context.view_layer.update()
    col = bpy.data.collections.new("Tow case")
    bpy.context.scene.collection.children.link(col)
    root, wheels = (
        bpy.data.objects.new(name, None) for name in ("Tow.case", "Tow.wheels")
    )
    for empty in (root, wheels):
        col.objects.link(empty)
    wheels.parent = root
    to_axle = (rig.matrix_world @ Matrix.Translation(AXLE)).inverted()
    spun = 0
    for obj in case:
        local = to_axle @ obj.matrix_world
        middle = local @ (
            sum((v.co for v in obj.data.vertices), start=obj.location * 0)
            / len(obj.data.vertices)
        )
        spins = obj.name.startswith(("Tyre", "Cylinder")) and abs(middle.x) < 0.02
        spun += spins
        for old in obj.users_collection:
            old.objects.unlink(obj)
        col.objects.link(obj)
        obj.parent = wheels if spins else root
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = local
    if spun != 8:
        raise ValueError(f"Expected 4 tyres and 4 hubs on the axle, found {spun}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    bpy.data.libraries.write(str(dest), {col}, fake_user=True)
    print("KIT", len(case), "parts")


def bone_table(rig):
    """World rotation and position of every Rocketbox bone as now posed."""
    out = {}
    for bone in rig.pose.bones:
        world = rig.matrix_world @ bone.matrix
        out[bone.name.removeprefix("Bip01 ")] = (
            np.array(world.to_3x3().normalized()),
            np.array(world.translation),
        )
    return out


def load_fbx(path):
    import bpy

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(path), use_image_search=False)
    new = set(bpy.data.objects) - before
    return next(o for o in new if o.type == "ARMATURE"), new


def make_clips(folder, dest):
    import bpy

    out = {}
    for gender in "fm":
        for clip in CLIPS + MORE_CLIPS:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            rig, _ = load_fbx(folder / f"{gender}_{clip}.max.fbx")
            first, last = map(int, rig.animation_data.action.frame_range)
            poses = []
            for frame in range(first, min(last, first + LONGEST - 1) + 1):
                bpy.context.scene.frame_set(frame)
                poses.append(bone_table(rig))
            names = sorted(poses[0])
            out[f"{gender}_names"] = names
            out[f"{gender}_{clip}"] = np.array(
                [[pose[n][0] for n in names] for pose in poses], np.float32
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **out)
    print("CLIPS", {k: v.shape for k, v in out.items() if "names" not in k})


def material(slot, prefix):
    import bpy

    part = slot.name.split(".")[0].removeprefix(prefix + "_")
    mat = bpy.data.materials.new(f"{prefix} {part}")
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")

    def image(kind, space):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(
            str((ASSETS / f"{prefix}_{part}_{kind}.tga").resolve()), check_existing=True
        )
        node.image.colorspace_settings.name = space
        return node

    colour = image("color", "sRGB")
    links.new(colour.outputs["Color"], shader.inputs["Base Color"])
    shader.inputs["Roughness"].default_value = {"head": 0.5, "body": 0.75}.get(
        part, 0.6
    )
    shader.inputs["Specular IOR Level"].default_value = 0.3
    if part == "opacity":
        links.new(colour.outputs["Alpha"], shader.inputs["Alpha"])
    elif (ASSETS / f"{prefix}_{part}_normal.tga").is_file():
        bump = nodes.new("ShaderNodeNormalMap")
        links.new(image("normal", "Non-Color").outputs["Color"], bump.inputs["Color"])
        links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat


class Actor:
    def __init__(self, name, model=None, prefix=None):
        import bpy

        if model is None:
            model, prefix = ACTORS[name]
        self.rig, new = load_fbx(ASSETS / f"{model}.fbx")
        self.rig.animation_data_clear()
        self.mesh = next(o for o in new if o.type == "MESH")
        self.mesh.pass_index = 1
        for slot in self.mesh.material_slots:
            slot.material = material(slot, prefix)
        for bone in self.rig.pose.bones:
            bone.matrix_basis.identity()
        bpy.context.view_layer.update()
        table = bone_table(self.rig)
        bones = self.rig.data.bones
        names = [b.name.removeprefix("Bip01 ") for b in bones]
        parents = [
            names.index(b.parent.name.removeprefix("Bip01 ")) if b.parent else -1
            for b in bones
        ]
        rest = np.array(
            [self.mesh.matrix_world @ v.co for v in self.mesh.data.vertices]
        )
        groups = {
            g.index: g.name.removeprefix("Bip01 ") for g in self.mesh.vertex_groups
        }
        self.owner = np.array(
            [
                groups[max(v.groups, key=lambda g: g.weight).group]
                for v in self.mesh.data.vertices
            ]
        )
        self.sole = {
            s: np.flatnonzero(np.isin(self.owner, [f"{s} Foot", f"{s} Toe0"]))
            for s in "LR"
        }
        floor = min(rest[i, 2].min() for i in self.sole.values())
        marks = {}
        for s, index in self.sole.items():
            low = rest[index]
            low = low[low[:, 2] < low[:, 2].min() + 0.008]
            marks[s] = {
                key: np.array([low[pick, 0].mean(), low[pick, 1].mean(), 0.0])
                for key, pick in (
                    ("heel", low[:, 1] > low[:, 1].max() - 0.012),
                    ("tip", low[:, 1] < low[:, 1].min() + 0.012),
                )
            }
            toes = rest[self.owner == f"{s} Toe0"] - (0, 0, floor)
            dips = np.radians(np.arange(0, 91, 15))
            down = np.outer(np.cos(dips), toes[:, 2]) + np.outer(
                np.sin(dips), toes[:, 1]
            )
            marks[s]["edge"] = toes[down.argmin(1)]
        lift = np.array([0, 0, -floor])
        self.body = tow.Body(
            names,
            parents,
            np.array([table[n][0] for n in names]),
            np.array([table[n][1] for n in names]) + lift,
            marks,
        )
        self.lift = lift
        head = self.body.head[names.index("Head")]
        skin = rest[self.owner == "Head"] + lift
        self.face = head_marks(skin, head)
        for s in "LR":
            eye = self.body.head[names.index(f"{s}Eye")] - head
            self.face[f"{s.lower()}_eye"] = eye

    def clip(self, clips, key):
        """The clip in this body's bone order. The face stays at rest."""
        gender = key[0]
        source = list(clips[f"{gender}_names"])
        turn = clips[key].astype(float)
        out = np.empty((len(turn), len(self.body.names), 3, 3))
        for i, name in enumerate(self.body.names):
            up = self.body.parents[i]
            j, face = up, False
            while j >= 0:
                face |= self.body.names[j] == "Head"
                j = self.body.parents[j]
            if name in source and not face:
                out[:, i] = turn[:, source.index(name)]
            else:
                out[:, i] = out[:, up] @ (self.body.turn[up].T @ self.body.turn[i])
        return out

    def pose(self, turn, head):
        """Set the armature to world rotations and joint positions."""
        from mathutils import Matrix, Vector

        world = self.rig.matrix_world
        back = world.inverted()
        spin = np.array(world.to_3x3().normalized()).T
        target = {}
        for name, r, p in zip(self.body.names, turn, head, strict=True):
            m = Matrix((spin @ r).tolist()).to_4x4()
            m.translation = back @ Vector(p)
            target["Bip01 " + name] = m
        for bone in self.rig.pose.bones:
            data, parent = bone.bone, bone.parent
            extra = (
                dict(
                    parent_matrix=target[parent.name],
                    parent_matrix_local=parent.bone.matrix_local,
                )
                if parent
                else {}
            )
            bone.matrix_basis = data.convert_local_to_pose(
                target[bone.name], data.matrix_local, invert=True, **extra
            )

    def skin(self):
        import bpy

        graph = bpy.context.evaluated_depsgraph_get()
        mesh = self.mesh.evaluated_get(graph).data
        out = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", out)
        world = np.array(self.mesh.matrix_world)
        return out.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]

    def keypoints(self, turn, head):
        at = {n: i for i, n in enumerate(self.body.names)}
        points = {"neck": head[at["Neck"]]}
        for s in "LR":
            k = s.lower()
            for joint, bone in (
                ("shoulder", "UpperArm"),
                ("elbow", "Forearm"),
                ("wrist", "Hand"),
                ("hip", "Thigh"),
                ("knee", "Calf"),
                ("ankle", "Foot"),
            ):
                points[f"{k}_{joint}"] = head[at[f"{s} {bone}"]]
            for mark, bone in (("heel", "Foot"), ("toe", "Toe0")):
                i = at[f"{s} {bone}"]
                rest = self.body.marks[s]["tip" if mark == "toe" else mark]
                points[f"{k}_{mark}"] = head[i] + turn[i] @ self.body.turn[i].T @ (
                    rest - self.body.head[i]
                )
        i = at["Head"]
        for key, offset in self.face.items():
            points[key] = head[i] + turn[i] @ self.body.turn[i].T @ offset
        return np.array([points[k] for k in OPENPOSE])


class Brought(NamedTuple):
    """The case a passenger brings, before anything is loaded."""

    text: str | None
    reach: float
    case: tow.Case

    def load(self):
        if self.text is None:
            return Tow(WORK / "tow-kit.blend")
        return passenger_luggage.Rolling(self.text, self.reach)


def bring(actor, text):
    """Pull the handle out to suit this passenger's arm."""
    if text is None:
        return Brought(None, 0.0, BAR)
    at = {n: actor.body.head[i] for i, n in enumerate(actor.body.names)}
    upper = np.linalg.norm(at["R Forearm"] - at["R UpperArm"])
    name = passenger_luggage.parse(text)[0][0]
    reach = passenger_luggage.handle_for(name, at["R UpperArm"][2] - upper)
    return Brought(text, reach, passenger_luggage.handling(name, reach))


def plan(actor, name, take, clips, case=BAR):
    """Solve one take. Film frames are every third step."""
    gender = name[0]
    start, walk, stop = (actor.clip(clips, f"{gender}_{c}") for c in CLIPS)
    spec, stops = TAKES[take], None
    if not spec["turns"]:
        turn = tow.looped(walk, (FRAMES - 1) / FPS, phase=0.1)
    else:
        stop = tow.slow_down(actor.body, walk, stop)
        turn, walks, stops = tow.join(start, walk, stop, loops=4, hold_s=6)
    heading = math.radians(spec["heading"]) + tow.headings(len(turn), spec["turns"])
    solved = tow.solve(
        actor.body, turn, heading, case, origin=spec["start"], stops=stops
    )
    if stops is None:
        return solved
    # Hold the end for a second, in the lengths video models take: 16 n + 1.
    films = math.ceil((solved["stood"] / tow.RATE + HOLD_S) * FPS / 16) * 16 + 1
    count = (films - 1) * tow.RATE // FPS + 1
    return cut(solved, count) | dict(walks=walks, stops=stops)


def cut(solved, count):
    """The first `count` steps of everything that has a value per step."""
    return {
        k: cut(v, count)
        if isinstance(v, dict)
        else v[:count]
        if isinstance(v, np.ndarray)
        else v
        for k, v in solved.items()
    }


class Tow:
    def __init__(self, kit):
        import bpy

        with bpy.data.libraries.load(str(kit.resolve())) as (_, dst):
            dst.collections = ["Tow case"]
        col = dst.collections[0]
        bpy.context.scene.collection.children.link(col)
        self.root = next(o for o in col.objects if o.name.startswith("Tow.case"))
        self.wheels = next(o for o in col.objects if o.name.startswith("Tow.wheels"))
        self.parts = [o for o in col.objects if o.type == "MESH"]
        for obj in self.parts:
            obj.pass_index = 2
        self.tyres = [o for o in self.parts if o.name.startswith("Tyre")]
        self.case, self.castors = BAR, []
        if len(self.tyres) != 8:
            raise ValueError(f"Expected 4 twin wheels, found {len(self.tyres)} tyres")

    def number(self, index):
        for part in self.parts:
            part.pass_index = index

    def pose(self, take, i):
        from mathutils import Matrix

        frame = tow.case_turn(take["case_yaw"][i], take["tilt"][i])
        world = Matrix(frame.tolist()).to_4x4()
        world.translation = take["axle"][i]
        self.root.matrix_world = world
        self.wheels.rotation_euler.y = take["rolled"][i] / self.case.wheel


class Solid:
    """The meshes of a case for contact tests.

    A tree of a 100,000 face shell takes a second to build, so parts that keep
    their place get one tree in the frame of the case and the body comes to them.
    """

    HELD = ("Handle", "Rail")

    def __init__(self, luggage):
        import bpy
        from mathutils.bvhtree import BVHTree

        bpy.context.view_layer.update()
        self.root = luggage.root
        moving = {luggage.wheels} if hasattr(luggage.wheels, "name") else set()
        moving = moving or {*luggage.wheels, *luggage.castors}
        back = self.root.matrix_world.inverted()
        graph = bpy.context.evaluated_depsgraph_get()
        self.fixed, self.moving, self.points = {}, [], {}
        for part in luggage.parts:
            mesh = part.evaluated_get(graph).to_mesh()
            points = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", points)
            points = points.reshape(-1, 3)
            faces = [tuple(p.vertices) for p in mesh.polygons]
            part.evaluated_get(graph).to_mesh_clear()
            self.points[part] = points
            if part.parent in moving:
                self.moving.append((part, faces))
            else:
                local = moved(points, back @ part.matrix_world)
                self.fixed[part] = BVHTree.FromPolygons(local.tolist(), faces)

    def lowest(self, parts):
        out = []
        for part in parts:
            row = np.array(part.matrix_world)[2]
            out.append(float((self.points[part] @ row[:3]).min() + row[3]))
        return out

    def hits(self, skin, faces, arm):
        """Names of the parts that a body cuts.

        The arm rests on the handle, so its faces are tried against the rest.
        """
        from mathutils.bvhtree import BVHTree

        local = moved(skin, self.root.matrix_world.inverted()).tolist()
        body = BVHTree.FromPolygons(local, faces)
        limb = BVHTree.FromPolygons(local, arm)
        out = []
        for part, tree in self.fixed.items():
            held = any(n.startswith(self.HELD) for n in part.name.split("."))
            if body.overlap(tree) or (not held and limb.overlap(tree)):
                out.append(part.name)
        for part, quads in self.moving:
            world = moved(self.points[part], part.matrix_world)
            low, high = world.min(0) - 0.005, world.max(0) + 0.005
            if ((skin > low) & (skin < high)).all(1).any():
                tree = BVHTree.FromPolygons(world.tolist(), quads)
                everything = BVHTree.FromPolygons(skin.tolist(), [*faces, *arm])
                if everything.overlap(tree):
                    out.append(part.name)
        return out


def moved(points, matrix):
    matrix = np.array(matrix)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def wheel_state(luggage, solid):
    """Per wheel axle: where it is, where it rolls to, its turn and its radius."""
    several = not hasattr(luggage.wheels, "name")
    out = []
    for wheel in luggage.wheels if several else [luggage.wheels]:
        tyre = next(t for t in luggage.tyres if t.parent == wheel)
        around = moved(solid.points[tyre], tyre.matrix_basis)
        radius = float(np.hypot(around[:, 0], around[:, 2]).max())
        ahead = np.array(wheel.parent.matrix_world)[:2, 0]
        ahead /= np.linalg.norm(ahead)
        place = np.array(wheel.matrix_world.translation)[:2]
        out.append((*place, *ahead, wheel.rotation_euler.y, radius))
    return out


def rolling(states):
    """Slip in mm per film frame, and how far wheels point off their course.

    states is (T, wheels, 6) from `wheel_state`. A wheel that turns too slowly or
    too fast for the way it goes slides, even if it slides straight ahead.
    """
    states = np.asarray(states, float)
    step = np.diff(states[..., :2], axis=0)
    way = states[1:, :, 2:4] + states[:-1, :, 2:4]
    way /= np.linalg.norm(way, axis=-1, keepdims=True)
    turned = np.diff(states[..., 4], axis=0) * states[1:, :, 5]
    slip = np.abs((step * way).sum(-1) - turned)
    speed = np.linalg.norm(step, axis=-1)
    cross = way[..., 0] * step[..., 1] - way[..., 1] * step[..., 0]
    off = np.degrees(np.abs(np.arctan2(cross, (step * way).sum(-1))))
    off = np.where(speed * FPS > 0.2, off, 0)
    return {"wheel_slip": 1000 * slip.max(), "wheel_off_deg": off.max()}


def arm_strain(shoulder, elbow, wrist, knuckle):
    """Degrees by which a pushing arm leaves the range it is comfortable in."""
    upper, fore = tow.unit(shoulder - elbow), tow.unit(wrist - elbow)
    bent = np.degrees(np.arccos(np.clip((upper * fore).sum(1), -1, 1)))
    along = tow.unit(knuckle - wrist)
    wrung = np.degrees(np.arccos(np.clip((along * fore).sum(1), -1, 1)))
    low, high, most = ARM_DEG
    strain = max(low - bent.min(), bent.max() - high, wrung.max() - most, 0)
    return strain, dict(elbow=(bent.min(), bent.max()), wrist=wrung.max())


class Contacts:
    """Collects how a body and its case touch, one video frame at a time."""

    def __init__(self, luggage, take):
        luggage.pose(take, 0)
        self.luggage, self.take, self.solid = luggage, take, Solid(luggage)
        self.others = [p for p in luggage.parts if p not in luggage.tyres]
        self.gaps, self.open, self.wheels, self.states = [], [], [], []
        self.under, self.crossing = [], []

    def look(self, i, hand, skin=None, faces=(), arm=()):
        """hand is the skin of the holding hand. Without skin only that is tried."""
        take, case = self.take, self.luggage.case
        frame = tow.case_turn(take["case_yaw"][i], take["tilt"][i])
        gap = tow.bar_gap(hand, frame, take["axle"][i], case)
        self.gaps.append(gap.min())
        self.open.append(tow.bar_open(hand, frame, take["axle"][i], case))
        self.wheels.append(self.solid.lowest(self.luggage.tyres))
        self.states.append(wheel_state(self.luggage, self.solid))
        if skin is not None:
            now = len(self.gaps) - 1
            self.crossing += [(now, h) for h in self.solid.hits(skin, faces, arm)]
            self.under.append(min(self.solid.lowest(self.others)))

    def cloud(self, step=12):
        """Some of the case's points, which lie millimetres apart."""
        parts = self.solid.points.items()
        return np.concatenate([moved(p[::step], o.matrix_world) for o, p in parts])

    def figures(self):
        wheels = rolls(self.luggage)
        down = [n for n, t in enumerate(self.luggage.tyres) if t.parent in wheels]
        return {
            "hand_to_bar": 1000 * max(*self.gaps, 0),
            "hand_in_bar": -1000 * min(*self.gaps, 0),
            "bar_open_deg": max(self.open),
            "wheel_skid_mm_s": 1000 * wheel_skid(self.take, self.luggage.case),
            "wheel_gap": 1000 * np.abs(np.array(self.wheels)[:, down]).max(),
            "case_in_floor": max(0.0, -1000 * min(self.under)),
            **rolling(self.states),
        }


def measure(actor, luggage, take, *, every=1):
    """Contact figures of the actual meshes, in millimetres.

    The case is looked at in every `every`-th film frame.
    """
    import bpy

    contacts = Contacts(luggage, take)
    steps, film = len(take["turn"]), tow.RATE // FPS
    soles = {s: [] for s in "LR"}
    lowest = []
    hand = np.flatnonzero([o.startswith(("R Hand", "R Finger")) for o in actor.owner])
    grip_side = np.array(
        [o.startswith(("R Hand", "R Finger", "R Forearm")) for o in actor.owner]
    )
    faces, arm = [], []
    for polygon in actor.mesh.data.polygons:
        corners = tuple(polygon.vertices)
        (arm if grip_side[list(corners)].any() else faces).append(corners)
    for i in range(steps):
        actor.pose(take["turn"][i], take["head"][i])
        now = i % film == 0
        if now:
            luggage.pose(take, i)
        bpy.context.view_layer.update()
        skin = actor.skin()
        for s, index in actor.sole.items():
            soles[s].append(skin[index])
        lowest.append(min(skin[j, 2].min() for j in actor.sole.values()))
        if now:
            whole = (skin, faces, arm) if i // film % every == 0 else ()
            contacts.look(i, skin[hand], *whole)
    strain, bends = 0.0, {}
    if luggage.case.upright:
        names = ("UpperArm", "Forearm", "Hand", "Finger2")
        at = [actor.body.names.index(f"R {n}") for n in names]
        strain, bends = arm_strain(*(take["head"][:, i] for i in at))
    out = {
        **tread(soles, lowest),
        **contacts.figures(),
        "arm_strain_deg": strain,
        "joint_drift": 1000
        * max(tow.drift(f["toe"][:, :2], flat_steps(f)) for f in take["feet"].values()),
    }
    if bends:
        print("ARM", {k: np.round(v, 0).tolist() for k, v in bends.items()})
    if take.get("stops") is not None:
        falls = tow.footfalls(take["feet"])
        out |= tow.braking(take["path"], falls, take["walks"], take["stops"])
        films = slice(-round(HOLD_S * FPS) - 1, None)
        each = slice(None, None, film)
        out |= tow.standing(
            take["tilt"][each][films],
            np.array(contacts.wheels)[films],
            take["axle"][each][films],
        )
    return {k: round(float(v), 2) for k, v in out.items()}, contacts.crossing


def tread(soles, lowest):
    """How the drawn soles meet the floor, in millimetres."""
    return {
        "foot_drift": 1000 * max(slide(np.array(t)) for t in soles.values()),
        "sole_above": 1000 * max(lowest),
        "sole_below": -1000 * min(lowest),
    }


def rolls(luggage):
    """The wheel empties. The first kit's hold only the pair it leans on."""
    several = not hasattr(luggage.wheels, "name")
    return luggage.wheels if several else [luggage.wheels]


def apart(clouds, near=0.5):
    """Smallest distance in metres between the points of different passengers.

    Beyond `near` it does not matter how far, so that much is returned at most.
    """
    from mathutils.kdtree import KDTree

    best = near
    for k, cloud in enumerate(clouds):
        others = np.concatenate([*clouds[:k], *clouds[k + 1 :]])
        low, high = cloud.min(0) - best, cloud.max(0) + best
        others = others[((others > low) & (others < high)).all(1)]
        if not len(others):
            continue
        tree = KDTree(len(cloud))
        for i, point in enumerate(cloud):
            tree.insert(point, i)
        tree.balance()
        best = min(best, *(tree.find(p)[2] for p in others))
    return best


def wheel_skid(take, case):
    """Largest sideways speed of any wheel in m/s, from the solver's own steps."""
    if not case.upright:
        return tow.skid(take["axle"], take["case_yaw"])
    frame = tow.case_turn(take["case_yaw"], take["tilt"])
    worst = 0.0
    for k, (x, y) in enumerate(case.upright.castors):
        pivot = (take["axle"] + frame @ np.array([x, y, 0]))[:, :2]
        yaw = take["castor"][:, k]
        contact = pivot - case.upright.trail * tow.ahead_of(yaw)
        worst = max(worst, tow.skid(contact, yaw))
    return worst


def flat_steps(foot):
    """Steps in which the toe joint itself is on the floor."""
    return foot["down"] & (foot["toe"][:, 2] < foot["toe"][:, 2].min() + 1e-4)


def slide(track, *, touch=0.004):
    """Farthest any sole vertex moves while it stays within `touch` of the floor.

    track is (T, V, 3). A foot that glides keeps its vertices down as it moves,
    so this catches sliding that joint positions would hide.
    """
    track = np.asarray(track, float)
    down = track[..., 2] < touch
    worst = 0.0
    since = track[0, :, :2].copy()
    for i in range(1, len(track)):
        kept = down[i] & down[i - 1]
        since[~kept] = track[i, ~kept, :2]
        if kept.any():
            gap = np.linalg.norm(track[i, kept, :2] - since[kept], axis=1)
            worst = max(worst, float(gap.max()))
    return worst


CASE_LIMITS = dict(
    hand_to_bar=10,
    hand_in_bar=8,
    bar_open_deg=180,
    wheel_skid_mm_s=5,
    wheel_gap=1,
    wheel_slip=1,
    wheel_off_deg=5,
    case_in_floor=0,
    arm_strain_deg=0,
)
LIMITS = dict(foot_drift=5, sole_above=5, sole_below=5) | CASE_LIMITS
# Elbow from and to, and the most the wrist may bend, for a pushing arm.
ARM_DEG = (75, 150, 45)


# For a take that ends in a stop. Percentages are of the walk before it.
STOP_LIMITS = dict(
    stop_faster_pct=5,
    stop_regain_pct=5,
    stop_stride_pct=5,
    stand_tilt_deg=0.5,
    stand_wheel_gap=1,
    stand_creep=1,
)


def verdict(figures, crossing, *, stops=False, limits=LIMITS):
    """Reasons to reject a take. An empty list means it passes."""
    limits = limits | STOP_LIMITS if stops else limits
    bad = [f"{k} {figures[k]} > {v}" for k, v in limits.items() if figures[k] > v]
    if crossing:
        parts = sorted({name for _, name in crossing})
        bad.append(f"body crosses the case in {len(crossing)} places: {parts}")
    return bad


def check(name, take, case=None):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    actor = Actor(name)
    brought = bring(actor, case)
    luggage = brought.load()
    solved = plan(actor, name, take, np.load(WORK / "clips.npz"), brought.case)
    figures, crossing = measure(actor, luggage, solved)
    print(
        "TAKE",
        name,
        take,
        case or "own case",
        f"handle {brought.reach or BAR.along + BAR.wheel:.2f} m",
        len(solved["turn"]) // 3 + 1,
        "frames",
        f"{solved['speed'].max():.2f} m/s",
        "tilt",
        np.degrees(solved["tilt"]).round(1)[[0, -1]],
    )
    print("CHECK", json.dumps(figures))
    bad = verdict(figures, crossing, stops=bool(TAKES[take]["turns"]))
    print("PASS" if not bad else f"FAIL {bad}")
    return actor, luggage, solved, bad


class Towed:
    """One passenger with a case, posed by film frame."""

    def __init__(self, name, take, number, case=None):
        self.actor = Actor(name)
        self.brought = bring(self.actor, case)
        clips = np.load(WORK / "clips.npz")
        self.solved = plan(self.actor, name, take, clips, self.brought.case)
        self.take = TAKES[take]
        for part in ("head", "axle"):
            self.solved[part][..., 2] += self.take.get("floor", 0)
        self.count = len(self.solved["turn"]) // (tow.RATE // FPS) + 1
        self.person, self.case = passenger_index.numbers(number)
        self.actor.mesh.pass_index = self.person
        self.luggage = None

    def at(self, i):
        step = i * tow.RATE // FPS
        return self.solved["turn"][step], self.solved["head"][step]

    def marks(self, i):
        return self.actor.keypoints(*self.at(i))

    def pose(self, i):
        if not self.luggage:
            self.luggage = self.brought.load()
            self.luggage.number(self.case)
        self.actor.pose(*self.at(i))
        self.luggage.pose(self.solved, i * tow.RATE // FPS)


def meet(trace, since, passenger):
    """The robot walks towards the passenger and is about to pass at the end."""
    last = (passenger.count - 1) * tow.RATE // FPS
    path = passenger.solved["path"][: last + 1, :2]
    way = tow.unit(path[0] - path[-1])
    ahead, left = passenger.take["meet"]
    end = path[-1] - ahead * way - left * np.array([-way[1], way[0]])
    course = math.degrees(math.atan2(way[1], way[0]))
    poses = trace_poses(trace)
    poses = clip_camera.ride(poses, since, passenger.count, FPS, end, course)
    lens = clip_camera.ROBOT_FOVY, clip_camera.ROBOT_SIZE
    return [clip_camera.mounted(*pose, *lens) for pose in zip(*poses, strict=True)]


def render(
    name, take, case, out, view, samples, scale, frames, joints_only, trace, since
):
    import bpy
    from passenger_queue import setup_gpu

    walker = Towed(name, take, 1, case)
    if trace:
        cameras = meet(trace, since, walker)
    else:
        cameras = [fixed_camera(view, scale)] * walker.count
    joints = {
        f"{i:04d}": camera.project(walker.marks(i)).round(3).tolist()
        for i, camera in enumerate(cameras)
    }
    out.mkdir(parents=True, exist_ok=True)
    save_joints(out, cameras[0].size, [joints])
    clip_camera.save(out, cameras, FPS)
    if joints_only:
        return
    scene = setup_gpu(samples)
    worn, case = split(scene.objects["Traveller"])
    for obj in [*worn, *case]:
        bpy.data.objects.remove(obj)
    for i in frames or range(walker.count):
        set_camera(scene, cameras[i])
        walker.pose(i)
        shoot(scene, out, i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("kit").add_argument("dest", type=Path)
    clips = commands.add_parser("clips")
    clips.add_argument("folder", type=Path)
    clips.add_argument("dest", type=Path)
    for name in ("check", "render"):
        command = commands.add_parser(name)
        command.add_argument("name", choices=ACTORS)
        command.add_argument("take", choices=TAKES)
        command.add_argument("--case", metavar="CASE", help="as in passenger_luggage")
        if name == "render":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--view", choices=VIEWS, default="front")
            command.add_argument("--samples", type=int, default=12)
            command.add_argument("--scale", type=float, default=1.5)
            command.add_argument("--frames", type=int, nargs="*")
            command.add_argument("--joints-only", action="store_true")
            command.add_argument("--trace", type=Path, help="Film from the Go1")
            command.add_argument("--since", type=float, default=35.0)
    args = vars(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
    command = args.pop("command")
    if command == "kit":
        make_kit(args["dest"].resolve())
    elif command == "clips":
        make_clips(args["folder"].resolve(), args["dest"].resolve())
    elif command == "check":
        if check(**args)[3]:
            raise SystemExit(1)
    else:
        args["out"] = args["out"].resolve()
        render(**args)


if __name__ == "__main__":
    main()
