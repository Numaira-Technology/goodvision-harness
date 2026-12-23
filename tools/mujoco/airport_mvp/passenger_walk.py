"""Walk the rigged F passenger past the robot with her carry-on.

This is the baseline any "moving passenger" candidate must beat, and the
control signal for repainting. It writes colour, plus depth and object index.

    blender -b --factory-startup --python passenger_walk.py -- CLIP.json --fbx WALK.fbx
    blender -b F-phone.blend --python passenger_walk.py -- CLIP.json --out FRAMES

The clip is f_walk_neutral_01 from Microsoft Rocketbox (MIT). Like the rig, it
faces -Y with the left side on +X, so limb directions transfer unchanged.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

FPS = 16
FRAMES = 65  # 4n + 1, as video diffusion models require.
SIZE = (480, 832)
# The standing arm is almost straight. Walking needs a bent elbow, so the
# telescopic handle comes out this much further.
HANDLE_M = 0.06
CLIP_FPS = 30
LIMBS = {
    "thigh": ("Thigh", "Calf"),
    "calf": ("Calf", "Foot"),
    "foot": ("Foot", "Toe0"),
    "upperarm": ("UpperArm", "Forearm"),
    "lowerarm": ("Forearm", "Hand"),
}
# The stone aisle east of the F queue, coming towards the robot.
START, HEADING = (-75.60, 47.2), 6.0
EYE, TARGET, FOVY = (-75.0, 40.4, 0.66), (-75.45, 44.6, 0.90), 40.0


def sample(clip, t):
    """Loop the clip at time t, blending neighbouring frames."""
    count = len(clip["pelvis_z"])
    f = (t * CLIP_FPS) % count
    i, u = int(f), f % 1
    j = (i + 1) % count
    return {
        key: (1 - u) * np.asarray(v[i], float) + u * np.asarray(v[j], float)
        for key, v in clip.items()
    }


def two_bone(shoulder, wrist, upper, lower, hint):
    """Elbow position for a fixed wrist, bent to the side of the hint."""
    axis = wrist - shoulder
    reach = np.linalg.norm(axis)
    if reach >= upper + lower or reach <= abs(upper - lower):
        raise ValueError(f"Wrist at {reach:.3f} m is outside the arm's reach")
    axis /= reach
    along = (upper**2 - lower**2 + reach**2) / (2 * reach)
    side = hint - shoulder
    side = side - axis * (side @ axis)
    side /= np.linalg.norm(side)
    return shoulder + along * axis + math.sqrt(upper**2 - along**2) * side


def extract(fbx, dest):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    first, last = map(int, rig.animation_data.action.frame_range)

    def at(name):
        return np.array(rig.matrix_world @ rig.pose.bones["Bip01 " + name].head)

    clip = {f"{limb}_{s}": [] for limb in LIMBS for s in "lr"}
    clip |= {"pelvis_x": [], "pelvis_z": []}
    # The last frame repeats the first one stride later.
    for frame in range(first, last):
        bpy.context.scene.frame_set(frame)
        hip = at("Pelvis")
        clip["pelvis_x"].append(float(hip[0]))
        clip["pelvis_z"].append(float(hip[2]))
        for limb, (a, b) in LIMBS.items():
            for s in "lr":
                d = at(f"{s.upper()} {b}") - at(f"{s.upper()} {a}")
                clip[f"{limb}_{s}"].append((d / np.linalg.norm(d)).tolist())
    dest.write_text(json.dumps(clip), encoding="utf-8")
    print("CLIP", len(clip["pelvis_z"]), "frames")


class Walk:
    def __init__(self, rig, clip):
        self.rig, self.clip = rig, clip
        self.stand = {b.name: b.matrix.copy() for b in rig.pose.bones}
        self.rest = {b.name: b.matrix_local.copy() for b in rig.data.bones}
        bones = rig.data.bones
        self.length = {
            b.name: float((b.tail_local - b.head_local).length) for b in bones
        }
        period = len(clip["pelvis_z"]) / CLIP_FPS
        self.period = period
        self.sole = {s: bones[f"ball_{s}"].head_local.z for s in "lr"}
        self.ankle = {s: bones[f"foot_{s}"].head_local.z for s in "lr"}
        self.travel = None
        feet = []
        for i in range(72):
            self.pose(period * i / 72)
            self.update()
            feet.append([self.ball(s) for s in "lr"])
        feet = np.array(feet)
        self.travel = planted_travel(feet[..., 0], feet[..., 1])

    def update(self):
        import bpy

        bpy.context.view_layer.update()

    def ball(self, s):
        head = self.rig.pose.bones[f"ball_{s}"].head
        return head.y, head.z - self.sole[s]

    def travelled(self, t):
        loops, part = divmod(t / self.period, 1)
        at = np.interp(part * 72, np.arange(73), self.travel)
        return float(loops * self.travel[-1] + at)

    def pose(self, t):
        from mathutils import Matrix, Vector

        now = sample(self.clip, t)
        phase = math.tau * t * CLIP_FPS / len(self.clip["pelvis_z"])
        out = {}

        def aim(name, head, direction):
            rest = self.rest[name]
            axis = rest.to_3x3() @ Vector((0, 1, 0))
            turn = axis.rotation_difference(Vector(direction)).to_matrix()
            out[name] = Matrix.Translation(head) @ (turn @ rest.to_3x3()).to_4x4()
            return Vector(head) + self.length[name] * Vector(direction).normalized()

        # Hang the legs from the hips, then lower the body onto its lowest foot.
        hips = Vector(((now["pelvis_x"] - np.mean(self.clip["pelvis_x"])), 0, 0))
        lowest = []
        for s in "lr":
            head = self.rest[f"thigh_{s}"].translation + hips
            for limb in ("thigh", "calf", "foot"):
                name = f"{limb}_{s}"
                head = aim(name, head, now[name])
                if limb == "calf":
                    lowest.append(head.z - self.ankle[s])
            lowest.append(head.z - self.sole[s])
            toe = now[f"foot_{s}"].copy()
            toe[2] = max(toe[2], -0.12) if lowest[-1] - min(lowest) < 0.02 else toe[2]
            aim(f"ball_{s}", head, toe)
        drop = Vector((0, 0, -min(lowest)))
        for name in out:
            out[name] = Matrix.Translation(drop) @ out[name]
        body = Matrix.Translation(hips + drop)
        pivot = self.rest["pelvis"].translation
        twist = (
            Matrix.Translation(pivot)
            @ Matrix.Rotation(math.radians(3.5) * math.sin(phase), 4, "Z")
            @ Matrix.Rotation(math.radians(2.5), 4, "X")
            @ Matrix.Translation(-pivot)
        )
        for name, matrix in self.stand.items():
            if name == "Root":
                out[name] = matrix
            elif name == "pelvis":
                out[name] = body @ matrix
            elif name not in out:
                out[name] = body @ twist @ matrix
        # Free arm swings. The other wrist stays on the handle, which rolls
        # beside her at a constant height.
        self.reaim(out, "l", now["upperarm_l"], now["lowerarm_l"])
        wrist = np.add(self.stand["hand_r"].translation, (0, 0, HANDLE_M))
        shoulder = np.array(out["upperarm_r"].translation)
        elbow = two_bone(
            shoulder,
            wrist,
            self.length["upperarm_r"],
            self.length["lowerarm_r"],
            np.add(self.stand["lowerarm_r"].translation, (-0.03, 0.12, 0)),
        )
        self.reaim(out, "r", elbow - shoulder, wrist - elbow, keep_hand=True)
        self.apply(out)

    def reaim(self, out, s, upper, lower, keep_hand=False):
        """Turn the posed arm bones, carrying the hand and its fingers along."""
        from mathutils import Matrix, Vector

        head = out[f"upperarm_{s}"].translation.copy()
        for limb, d in (("upperarm", upper), ("lowerarm", lower)):
            name = f"{limb}_{s}"
            old = out[name].to_3x3()
            turn = (old @ Vector((0, 1, 0))).rotation_difference(Vector(d)).to_matrix()
            out[name] = Matrix.Translation(head) @ (turn @ old).to_4x4()
            head = head + self.length[name] * Vector(d).normalized()
        hand = f"hand_{s}"
        move = (
            Matrix.Translation((0, 0, HANDLE_M))
            @ self.stand[hand]
            @ out[hand].inverted()
            if keep_hand
            else Matrix.Translation(head)
            @ turn.to_4x4()
            @ Matrix.Translation(-out[hand].translation)
        )
        for name in self.below(hand):
            out[name] = move @ out[name]

    def below(self, name):
        bone = self.rig.data.bones[name]
        return [name, *(b.name for b in bone.children_recursive)]

    def apply(self, target):
        for bone in self.rig.pose.bones:
            data, parent = bone.bone, bone.parent
            extra = (
                dict(
                    parent_matrix=target[parent.name],
                    parent_matrix_local=self.rest[parent.name],
                )
                if parent
                else {}
            )
            bone.matrix_basis = data.convert_local_to_pose(
                target[bone.name], self.rest[bone.name], invert=True, **extra
            )


def planted_travel(y, height, *, floor_m=0.002):
    """Forward travel that keeps the planted foot still on the floor.

    y and height hold one row per time and one column per foot, for one looped
    stride in body space. The clip's own speed fits its own leg proportions and
    makes this rig's feet slide by a tenth of its walking speed.
    """
    y, height = np.asarray(y, float), np.asarray(height, float)
    after, above = np.roll(y, -1, axis=0), np.roll(height, -1, axis=0)
    down = (height < floor_m) & (above < floor_m)
    foot = np.where(down[:, 0], 0, 1)
    if not down.any(axis=1).mean() > 0.8:
        raise ValueError("Neither foot is planted for most of the stride")
    rows = np.arange(len(y))
    step = after[rows, foot] - y[rows, foot]
    held = down[rows, foot]
    step = np.interp(rows, rows[held], step[held])
    return np.concatenate([[0], np.cumsum(step)])


def slip(walk, seconds=2.4, rate=60):
    """Fastest planted-foot speed over the ground, and how often one was planted."""
    speeds, last = [], None
    for i in range(round(seconds * rate)):
        walk.pose(i / rate)
        walk.update()
        now = [
            (walk.ball(s)[0] - walk.travelled(i / rate), walk.ball(s)[1]) for s in "lr"
        ]
        if last:
            speeds += [
                abs(a[0] - b[0]) * rate
                for a, b in zip(now, last, strict=True)
                if a[1] < 0.002 and b[1] < 0.002
            ]
        last = now
    if len(speeds) < seconds * rate * 0.5:
        raise ValueError(f"Only {len(speeds)} planted samples; the check saw no walk")
    return float(np.percentile(speeds, 95)), len(speeds)


def raise_handle(case, by=HANDLE_M):
    for obj in case:
        kind = obj.name.split(".")[0]
        if kind == "Rail":
            obj.location.z += by / 2
            obj.scale.z *= 1 + by / obj.dimensions.z
        elif kind in ("Handle", "RailFerrule"):
            obj.location.z += by
        elif kind == "RailStage":
            obj.location.z += by / 2


def perform(clip, out, samples, scale, frames, walker=Walk):
    import bpy
    from mathutils import Matrix, Vector
    from passenger_fit import pose
    from passenger_queue import setup_gpu

    scene = setup_gpu(samples)
    rig = scene.objects["Traveller"]
    pose(rig, "stand")
    bpy.context.view_layer.update()
    worn = {o for o in scene.objects if o.parent == rig or o.find_armature() == rig}
    worn |= {c for o in worn for c in o.children_recursive}
    # The case is a set of loose roots around the standing passenger.
    case = [o for o in rig.users_collection[0].objects if o not in worn and o != rig]
    case = [o for o in case if o.type == "MESH"]
    raise_handle(case)
    bpy.context.view_layer.update()
    # Skinned parts are not children of the rig either. Left behind, the body
    # would stay at its old place while the shoes walk off.
    for obj in [*case, *worn]:
        if obj.parent is None:
            world = obj.matrix_world.copy()
            obj.parent = rig
            obj.matrix_world = world
        obj.pass_index = 2 if obj in case else 1
    walk = walker(rig, clip)
    speed = walk.travel[-1] / walk.period
    worst, planted = slip(walk)
    print(f"SPEED {speed:.2f} m/s SLIP {worst:.3f} m/s over {planted} planted samples")
    yaw = math.radians(HEADING)
    ahead = Vector((math.sin(yaw), -math.cos(yaw), 0))
    camera = scene.camera
    camera.data.sensor_fit = "VERTICAL"
    camera.data.sensor_height = 24
    camera.data.lens = 12 / math.tan(math.radians(FOVY) / 2)
    camera.data.dof.use_dof = False
    camera.location = EYE
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = (Vector(TARGET) - Vector(EYE)).to_track_quat("-Z", "Y")
    layer = scene.view_layers[0]
    layer.use_pass_z = layer.use_pass_object_index = True
    settings = scene.render.image_settings
    scene.render.resolution_x, scene.render.resolution_y = (
        round(v * scale) for v in SIZE
    )
    for i in frames:
        t = i / FPS
        walk.pose(t)
        rig.matrix_world = Matrix.Translation(
            Vector((*START, 0)) + ahead * walk.travelled(t)
        ) @ Matrix.Rotation(yaw, 4, "Z")
        settings.media_type = "MULTI_LAYER_IMAGE"
        settings.file_format = "OPEN_EXR_MULTILAYER"
        scene.render.filepath = str(out / f"{i:04d}.exr")
        bpy.ops.render.render(write_still=True)
        settings.media_type = "IMAGE"
        settings.file_format = "PNG"
        bpy.data.images["Render Result"].save_render(
            str(out / f"{i:04d}.png"), scene=scene
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--fbx", type=Path, help="Extract the clip and stop")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--frames", type=int, nargs="*", default=range(FRAMES))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if args.fbx:
        extract(args.fbx.resolve(), args.clip.resolve())
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    perform(
        json.loads(args.clip.read_text(encoding="utf-8")),
        out,
        args.samples,
        args.scale,
        args.frames,
    )


if __name__ == "__main__":
    main()
