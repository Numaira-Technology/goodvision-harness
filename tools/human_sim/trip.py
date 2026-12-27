"""A mocap walk that ends in a filmed fall.

trip.py ASSETS WALKS SOLVED.npz COUNT OUT.blend

WALKS are CMU clips, comma separated. The walk that comes closest to the first
filmed pose is chosen and faded into the fall. Same output as actor.py: 16
frames a second, starts at the origin, travels towards -Y, stands on z = 0.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).parent))  # Blender does not add it.
from avatar import AIM, FPS, NOD, PAIRS, bvh, load, pose

assets, walks, solved, count, out = sys.argv[sys.argv.index("--") + 1 :]
assets, count = Path(assets).resolve(), int(count)
FADE = 5
rig, body = load(assets)
scene = bpy.context.scene
world = rig.matrix_world
flat = world.to_3x3().normalized()
short = {b.name: b.name.removeprefix("Bip01 ") for b in rig.data.bones}
place = {short[b.name]: world @ b.head_local for b in rig.data.bones}
rest = {
    short[b.name]: (flat @ b.matrix_local.to_3x3()).normalized() for b in rig.data.bones
}
bones = [b for b in rig.data.bones if short[b.name] in PAIRS]


def frame(first, second):
    """Axes from a main direction and one that only has to be near."""
    a = Vector(first).normalized()
    b = (Vector(second) - a * a.dot(Vector(second))).normalized()
    return Matrix((a, b, a.cross(b))).transposed()


def between(a, b, w):
    return a.to_quaternion().slerp(b.to_quaternion(), w).to_matrix()


def middle(*names):
    return sum((place[n] for n in names), Vector()) / len(names)


# ---- The filmed fall
data = np.load(solved)
used = [int(j) for j in data["used"]]
t = data["t"] - data["t"][0]
fall_count = min(int(t[-1] * FPS) + 1, count)
now = np.arange(fall_count) / FPS
joints = np.stack(
    [
        [np.interp(now, t, data["joints"][:, j, k]) for k in range(3)]
        for j in range(len(used))
    ]
).transpose(2, 0, 1)
hips = joints[:, [used.index(23), used.index(24)]].mean(1)
way = hips[min(len(hips) - 1, 12)] - hips[0]
print("FILMED heading, deg from towards the camera to the right:", end=" ")
print(round(np.degrees(np.arctan2(way[0], -way[1]))))
a = -np.pi / 2 - np.arctan2(way[1], way[0])
spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
joints, hips = joints @ spin.T, hips @ spin.T


def gap(p, a, b):
    return np.linalg.norm(p[:, used.index(a)] - p[:, used.index(b)], axis=1).mean()


legs = (place["L Thigh"] - place["L Calf"]).length + (
    place["L Calf"] - place["L Foot"]
).length
scale = (
    2
    * legs
    / sum(gap(joints, a, b) for a, b in ((23, 25), (25, 27), (24, 26), (26, 28)))
)
print("SCALE", round(scale, 3))
UPWARD, LEFT = Vector((0, 0, 1)), Vector((1, 0, 0))
trunk0 = middle("L UpperArm", "R UpperArm") - middle("L Thigh", "R Thigh")
hub = place["Pelvis"] - middle("L Thigh", "R Thigh")


def limb(name, end, bent, body, first, second):
    """Turn one limb: aim both bones, and put the hinge where it bends."""
    turns, u, v = [], Vector(first), Vector(second)
    a0, b0 = place[bent] - place[name], place[end] - place[bent]
    flex = Vector((0, -1, 0)) if "Arm" in name else Vector((0, 1, 0))
    angle = np.degrees(u.angle(v))
    sure = min(max((angle - 10) / 25, 0), 1)
    for own, aim in ((a0, u), (b0, v)):
        loose = (body @ own).rotation_difference(aim).to_matrix() @ body
        hinge = frame(aim, u.cross(v)) @ frame(own, own.cross(flex)).transposed()
        turns.append(between(loose, hinge, sure))
    return turns


def fall_pose(p):
    at = lambda j: Vector(p[used.index(j)])  # noqa: E731
    want = {}
    trunk = (at(11) + at(12)) / 2 - (at(23) + at(24)) / 2
    base = frame(trunk0, LEFT).transposed()
    pelvis = frame(trunk, at(23) - at(24)) @ base
    chest = frame(trunk, at(11) - at(12)) @ base
    want["Pelvis"] = pelvis
    for name, w in ("Spine", 0.25), ("Spine1", 0.6), ("Spine2", 1):
        want[name] = between(pelvis, chest, w)
    want["L Clavicle"] = want["R Clavicle"] = chest
    ears = (at(7) + at(8)) / 2
    head = frame(at(0) - ears, at(7) - at(8))
    head = head @ frame((0, -1, -0.15), LEFT).transposed()
    # A neck turns 70 degrees at most; blurred faces ask for more.
    turn = (chest.transposed() @ head).to_quaternion()
    turn = turn if turn.w >= 0 else -turn
    limit = min(1, np.radians(65) / max(turn.angle, 1e-3))
    turn = Quaternion().slerp(turn, limit)
    want["Head"] = chest @ turn.to_matrix()
    want["Neck"] = between(chest, want["Head"], 0.5)
    for s, k in ("L", 0), ("R", 1):
        arm = [at(j + k) for j in (11, 13, 15)]
        up, low = limb(f"{s} UpperArm", f"{s} Hand", f"{s} Forearm", chest,
                       arm[1] - arm[0], arm[2] - arm[1])  # fmt: skip
        want[f"{s} UpperArm"], want[f"{s} Forearm"] = up, low
        knuckles = middle(f"{s} Finger1", f"{s} Finger4") - place[f"{s} Hand"]
        across = place[f"{s} Finger1"] - place[f"{s} Finger4"]
        hand = frame((at(17 + k) + at(19 + k)) / 2 - arm[2], at(19 + k) - at(17 + k))
        hand = hand @ frame(knuckles, across).transposed()
        turn = (low.transposed() @ hand).to_quaternion()
        turn = turn if turn.w >= 0 else -turn
        turn = Quaternion().slerp(turn, min(1, np.radians(80) / max(turn.angle, 1e-3)))
        want[f"{s} Hand"] = low @ turn.to_matrix()
        leg = [at(j + k) for j in (23, 25, 27)]
        up, low = limb(f"{s} Thigh", f"{s} Foot", f"{s} Calf", pelvis,
                       leg[1] - leg[0], leg[2] - leg[1])  # fmt: skip
        want[f"{s} Thigh"], want[f"{s} Calf"] = up, low
        sole = at(31 + k) - at(29 + k)
        foot = frame(sole, leg[2] - (at(31 + k) + at(29 + k)) / 2)
        want[f"{s} Foot"] = foot @ frame((0, -1, 0), UPWARD).transposed()
        want[f"{s} Toe0"] = want[f"{s} Foot"]
    root = (at(23) + at(24)) / 2 * scale + pelvis @ hub
    return want, root


fall = [fall_pose(p) for p in joints]


# ---- The walk before it
def walk_pose(turn, rest_turn, rest_at, turned):
    want = {}
    for b in bones:
        name = short[b.name]
        side, _, kind = name.partition(" ")
        fix = Matrix.Identity(3)
        kind = "Forearm" if kind == "Hand" else kind
        if kind in AIM:
            here, child = f"{side} {kind}", f"{side} {AIM[kind]}"
            aim = rest_at[PAIRS[child]] - rest_at[PAIRS[here]]
            fix = (place[child] - place[here]).rotation_difference(aim).to_matrix()
        joint = PAIRS[name]
        want[name] = turned @ turn[joint] @ rest_turn[joint].transposed() @ fix
    for name, share in ("Neck", 0.5), ("Head", 1):
        want[name] = want[name] @ Matrix.Rotation(np.radians(NOD * share), 3, "X")
    return want


CHECK = [f"{s} {k}" for s in "LR" for k in ("Thigh", "Calf", "UpperArm")] + ["Spine2"]
lead = count - fall_count + FADE
best = None
for clip in walks.split(","):
    *skeleton, rows, dt = bvh(assets / "cmu" / f"{clip}.bvh")
    rest_turn, rest_at = pose(*skeleton, rows[0])
    size = (place["L Thigh"].z - place["L Foot"].z) / (
        rest_at["LeftUpLeg"].z - rest_at["LeftFoot"].z
    )
    step = 1 / FPS / dt
    every = [pose(*skeleton, rows[int(k * step)]) for k in range(int(len(rows) / step))]
    hip = np.array([at["Hips"] for _, at in every]) * size
    speed = np.linalg.norm(np.diff(hip[:, :2], axis=0), axis=1) * FPS
    print("WALK", clip, "speed", speed[::4].round(1).tolist())
    stood = rest_at["Hips"].z * size
    for end in range(lead + 1, len(every)):  # Frame 0 is the T-pose.
        part = slice(end - lead, end)
        # Walking all along, upright all along.
        if speed[part].min() < 0.6 or hip[part, 2].min() < 0.9 * stood:
            continue
        go = hip[end - 1] - hip[end - lead]
        turned = Matrix.Rotation(-np.pi / 2 - np.arctan2(go[1], go[0]), 3, "Z")
        off = 0
        for k in range(FADE):
            want = walk_pose(every[end - FADE + k][0], rest_turn, rest_at, turned)
            off += sum(
                (want[n].transposed() @ fall[k][0][n]).to_quaternion().angle
                for n in CHECK
            )
        if best is None or off < best[0]:
            chosen = [
                (walk_pose(tu, rest_turn, rest_at, turned), turned @ at["Hips"] * size)
                for tu, at in every[part]
            ]
            best = off, clip, end / FPS, chosen
            lift0 = place["Pelvis"].z - stood
if best is None:
    sys.exit("no clip walks long enough")
off, clip, end, walk = best
print(
    "CHOSEN",
    clip,
    "until",
    end,
    "s, mean angle",
    round(np.degrees(off / FADE / len(CHECK))),
)

poses, roots = [], []
for i in range(count):
    k = i - (count - fall_count)  # Frame of the fall.
    if k < 0:
        want, root = walk[i]
        poses.append(want)
        continue
    w = min(1, (k + 1) / (FADE + 1))
    if k < FADE:
        old = walk[i][0]
        poses.append({n: between(old[n], fall[k][0][n], w) for n in old})
    else:
        poses.append(fall[k][0])
spot = Vector((0, 0, 0))
for i in range(count):
    k = i - (count - fall_count)
    w = 0 if k < 0 else min(1, (k + 1) / (FADE + 1))
    move, tall = Vector(), 0
    if w < 1 and i:
        move += (walk[i][1] - walk[i - 1][1]) * (1 - w)
    if w > 0 and k > 0:
        move += (fall[k][1] - fall[k - 1][1]) * w
    if w < 1:
        tall += (walk[i][1].z + lift0) * (1 - w)
    if w > 0:
        tall += fall[k][1].z * w
    spot += Vector((move.x, move.y, 0))
    roots.append(Vector((spot.x, spot.y, tall)))


def apply():
    last = {}
    for i, (want, root) in enumerate(zip(poses, roots, strict=True)):
        done = {}
        for b in rig.data.bones:
            parent, name = b.parent, short[b.name]
            base = (
                done[parent.name] @ parent.matrix_local.inverted() @ b.matrix_local
                if parent
                else b.matrix_local
            )
            m = base
            if name in want:
                m = (flat.transposed() @ want[name] @ rest[name]).to_4x4()
                m.translation = base.translation if parent else world.inverted() @ root
            done[b.name] = m
            if name in want:
                bone = rig.pose.bones[b.name]
                local = base.inverted() @ m
                turn = local.to_quaternion()
                if name in last and turn.dot(last[name]) < 0:
                    turn.negate()
                last[name] = turn.copy()
                bone.rotation_mode = "QUATERNION"
                bone.rotation_quaternion = turn
                bone.keyframe_insert("rotation_quaternion", frame=i)
                if not parent:
                    bone.location = local.translation
                    bone.keyframe_insert("location", frame=i)


def skin():
    xyz = []
    for i in range(count):
        scene.frame_set(i)
        mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        co = np.empty(len(mesh.data.vertices) * 3, np.float32)
        mesh.data.vertices.foreach_get("co", co)
        m = np.array(mesh.matrix_world)
        xyz.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
    return np.array(xyz)


apply()
# Lying down he rests on his arms as well as on his legs. The landmarks leave
# the arms a few centimetres up, so tip the whole body until they touch.
label = [g.name for g in body.vertex_groups]
main = [max(v.groups, key=lambda g: g.weight).group for v in body.data.vertices]
arms = np.array(
    [any(k in label[g] for k in ("Hand", "Finger", "Forearm")) for g in main]
)
legs = np.array([any(k in label[g] for k in ("Thigh", "Calf", "Pelvis")) for g in main])
shape = skin()
tip = np.zeros(count)
for i in range(count - fall_count + 14, count):
    a, b = shape[i][arms], shape[i][legs]
    a, b = a[a[:, 2].argmin()], b[b[:, 2].argmin()]
    if b[1] - a[1] > 0.25:
        tip[i] = np.clip(np.arctan2(a[2] - b[2], b[1] - a[1]), 0, np.radians(9))
tip = np.convolve(np.pad(tip, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid")
print("TIP, deg", np.degrees(tip).round().astype(int).tolist())
for want, angle in zip(poses, tip, strict=True):
    turn = Matrix.Rotation(angle, 3, "X")
    for name in want:
        want[name] = turn @ want[name]
apply()

# The skin decides where the floor is; in the fall something always touches it.
low = skin()[:, :, 2].min(1)
print("LOW, cm", (100 * low).round().astype(int).tolist())
lift = -low
lift = np.convolve(np.pad(lift, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
holder = bpy.data.objects.new("walker", None)
scene.collection.objects.link(holder)
for o in list(bpy.data.objects):
    if o.parent is None and o is not holder:
        o.parent = holder
for i in range(count):
    holder.location.z = lift[i]
    holder.keyframe_insert("location", index=2, frame=i)
scene.frame_start, scene.frame_end = 0, count - 1
print("ROOT", [tuple(round(v, 2) for v in r) for r in roots[::8]])
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=out)
