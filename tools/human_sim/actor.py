"""Put a CMU clip on a Rocketbox person: actor.py ASSETS CLIP START COUNT OUT.blend

16 frames a second, as the video model wants. The person starts at the origin,
travels towards -Y and stands on z = 0.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))  # Blender does not add it.
from avatar import AIM, FPS, NOD, PAIRS, bvh, load, pose

assets, clip, start, count, out = sys.argv[sys.argv.index("--") + 1 :]
assets, start, count = Path(assets).resolve(), float(start), int(count)
rig, body = load(assets)
scene = bpy.context.scene
*skeleton, rows, dt = bvh(assets / "cmu" / f"{clip}.bvh")
rest_turn, rest_at = pose(*skeleton, rows[0])
frames = [
    pose(*skeleton, rows[min(round((start + i / FPS) / dt), len(rows) - 1)])
    for i in range(count)
]

world = rig.matrix_world
flat = world.to_3x3().normalized()
bones = [b for b in rig.data.bones if b.name.removeprefix("Bip01 ") in PAIRS]
short = {b.name: b.name.removeprefix("Bip01 ") for b in rig.data.bones}
place = {short[b.name]: world @ b.head_local for b in rig.data.bones}
rest = {b.name: (flat @ b.matrix_local.to_3x3()).normalized() for b in rig.data.bones}
scale = (place["L Thigh"].z - place["L Foot"].z) / (
    rest_at["LeftUpLeg"].z - rest_at["LeftFoot"].z
)

fix = {}
for b in bones:
    name = short[b.name]
    side, _, kind = name.partition(" ")
    fix[name] = Matrix.Identity(3)
    if kind in AIM:
        child = f"{side} {AIM[kind]}"
        own = place[child] - place[name]
        aim = rest_at[PAIRS[child]] - rest_at[PAIRS[name]]
        fix[name] = own.rotation_difference(aim).to_matrix()
    elif kind == "Hand":
        fix[name] = fix[f"{side} Forearm"]

# Turn the clip so that the hips travel towards -Y.
hips = [at["Hips"] for _, at in frames]
way = hips[-1] - hips[0]
spin = Matrix.Rotation(-np.pi / 2 - np.arctan2(way.y, way.x), 3, "Z")


def eased(t, a, b):
    u = min(max((t - a) / (b - a), 0), 1)
    return u * u * (3 - 2 * u)


def lie_down(want, t):
    """The actor held both legs up until the recording ended. Let them sink."""
    # The raised legs also rolled the pelvis up, which left the back arched.
    w = eased(t, 3.62, 4.35)
    for name, share in ("Pelvis", 1), ("Spine", 1), ("Spine1", 0.6), ("Spine2", 0.3):
        up = want[name] @ rest[f"Bip01 {name}"].transposed() @ Vector((0, 0, 1))
        turn = up.rotation_difference(Vector((0, 1, 0.08)))
        none = Matrix.Identity(3).to_quaternion()
        want[name] = none.slerp(turn, w * share).to_matrix() @ want[name]
    for side, lag, thigh, calf in ("L", 0, 38, -34), ("R", 0.12, 16, -10):
        w = eased(t, 3.62 + lag, 4.35 + lag)
        for name, angle in (f"{side} Thigh", thigh), (f"{side} Calf", calf):
            child = f"{side} {AIM[name[2:]]}"
            axis = rest[f"Bip01 {name}"].transposed() @ (place[child] - place[name])
            now = want[name] @ axis
            a = np.radians(angle)
            goal = Vector((0.12 if side == "L" else -0.12, -np.cos(a), np.sin(a)))
            turn = now.rotation_difference(goal)
            step = Matrix.Identity(3).to_quaternion().slerp(turn, w).to_matrix()
            want[name] = step @ want[name]
            if name.endswith("Calf"):
                for end in "Foot", "Toe0":
                    want[f"{side} {end}"] = step @ want[f"{side} {end}"]


for i, (turn, at) in enumerate(frames):
    want = {}
    for b in bones:
        name = short[b.name]
        source = PAIRS[name]
        moved = spin @ turn[source] @ rest_turn[source].transposed()
        want[name] = moved @ fix[name] @ rest[b.name]
    # The avatar's neck leans further forward at rest than the actor's skeleton.
    for name, share in ("Neck", 0.5), ("Head", 1):
        frame = want[name] @ rest[f"Bip01 {name}"].transposed()
        nod = Matrix.Rotation(np.radians(NOD * share), 3, "X")
        want[name] = frame @ nod @ rest[f"Bip01 {name}"]
    lie_down(want, start + i / FPS)
    shift = spin @ (at["Hips"] - hips[0]) * scale
    root = Vector((shift.x, shift.y, 0))
    root.z = place["Pelvis"].z + (at["Hips"].z - rest_at["Hips"].z) * scale
    done = {}
    for b in rig.data.bones:
        parent = b.parent
        base = (
            done[parent.name] @ parent.matrix_local.inverted() @ b.matrix_local
            if parent
            else b.matrix_local
        )
        name = short[b.name]
        if name in want:
            m = (flat.transposed() @ want[name]).to_4x4()
            m.translation = base.translation if parent else world.inverted() @ root
        else:
            m = base
        done[b.name] = m
        bone = rig.pose.bones[b.name]
        if name in want:
            local = base.inverted() @ m
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = local.to_quaternion()
            bone.keyframe_insert("rotation_quaternion", frame=i)
            if not parent:
                bone.location = local.translation
                bone.keyframe_insert("location", frame=i)

# Stand on the floor: the skin, not the skeleton, decides.
low = []
for i in range(count):
    scene.frame_set(i)
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    xyz = np.empty(len(mesh.data.vertices) * 3, np.float32)
    mesh.data.vertices.foreach_get("co", xyz)
    m = np.array(mesh.matrix_world)
    low.append(float((xyz.reshape(-1, 3) @ m[2, :3] + m[2, 3]).min()))
print("LOW", [round(v, 2) for v in low])
# Only out of the floor, never down to it: he leaves the ground when he slips.
stand = float(np.median(low[:8]))
need = np.maximum(0, stand - np.array(low))
lift = np.convolve(np.pad(need, 2, mode="edge"), np.hanning(7)[1:-1] / 3, "valid")
lift = np.maximum(lift, need) - stand
holder = bpy.data.objects.new("walker", None)
scene.collection.objects.link(holder)
for o in (rig, *[o for o in bpy.data.objects if o.parent is None and o is not holder]):
    if o.parent is None:
        o.parent = holder
for i in range(count):
    holder.location.z = lift[i]
    holder.keyframe_insert("location", index=2, frame=i)
scene.frame_start, scene.frame_end = 0, count - 1
hip = [(spin @ (h - hips[0]) * scale).to_2d() for h in hips]
print("HIP", [tuple(round(v, 2) for v in h) for h in hip[::10]])
# Relative texture paths break when the file is copied.
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=out)
