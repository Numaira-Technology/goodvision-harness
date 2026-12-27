"""Joint places of the avatar while it walks a CMU clip, for the physics person.

blender -b --python walk_export.py -- ASSETS CLIP,CLIP... OUT.npz

Axes: Z up, travels towards -Y, floor near 0. `rest` holds the joints of the
unposed avatar; every clip gives [frame, joint, xyz] at 60 frames a second.
"""

import sys
from pathlib import Path

import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).parent))  # Blender does not add it.
from avatar import AIM, NOD, PAIRS, bvh, load, pose

RATE = 60
assets, clips, out = sys.argv[sys.argv.index("--") + 1 :]
assets = Path(assets).resolve()
rig, body = load(assets)
world = rig.matrix_world
bones = [(b.name.removeprefix("Bip01 "), b) for b in rig.data.bones]
place = {n: world @ b.head_local for n, b in bones}
parent = {
    n: b.parent.name.removeprefix("Bip01 ") if b.parent else None for n, b in bones
}
KEEP = ["Pelvis", "Spine", "Spine1", "Spine2", "Neck", "Head", "HeadNub"]
for s in "LR":
    KEEP += [f"{s} {k}" for k in ("Clavicle", "UpperArm", "Forearm", "Hand", "Finger2")]
    KEEP += [f"{s} {k}" for k in ("Thigh", "Calf", "Foot", "Toe0", "Toe0Nub")]
missing = [k for k in KEEP if k not in place]
print("MISSING", missing, "HAVE", [n for n in place if "Nub" in n or "Toe" in n])
KEEP = [k for k in KEEP if k in place]


def turns(turn, rest_turn, rest_at, turned):
    """World rotation of every driven bone, from the unposed avatar."""
    want = {}
    for name, joint in PAIRS.items():
        side, _, kind = name.partition(" ")
        kind = "Forearm" if kind == "Hand" else kind
        fix = Matrix.Identity(3)
        if kind in AIM:
            here, child = f"{side} {kind}", f"{side} {AIM[kind]}"
            aim = rest_at[PAIRS[child]] - rest_at[PAIRS[here]]
            fix = (place[child] - place[here]).rotation_difference(aim).to_matrix()
        want[name] = turned @ turn[joint] @ rest_turn[joint].transposed() @ fix
    for name, share in ("Neck", 0.5), ("Head", 1):
        want[name] = want[name] @ Matrix.Rotation(np.radians(NOD * share), 3, "X")
    return want


def joints(want, root):
    at, turn = {}, {}
    for name, _ in bones:
        up = parent[name]
        turn[name] = want.get(name, turn[up] if up else Matrix.Identity(3))
        at[name] = at[up] + turn[up] @ (place[name] - place[up]) if up else root
    return [tuple(at[k]) for k in KEEP]


found = {}
for clip in clips.split(","):
    *skeleton, rows, dt = bvh(assets / "cmu" / f"{clip}.bvh")
    rest_turn, rest_at = pose(*skeleton, rows[0])
    size = (place["L Thigh"].z - place["L Foot"].z) / (
        rest_at["LeftUpLeg"].z - rest_at["LeftFoot"].z
    )
    # Row 0 is the T-pose.
    picks = np.arange(2, len(rows) - 1, 1 / RATE / dt).astype(int)
    every = [pose(*skeleton, rows[k]) for k in picks]
    way = every[-1][1]["Hips"] - every[0][1]["Hips"]
    turned = Matrix.Rotation(-np.pi / 2 - np.arctan2(way.y, way.x), 3, "Z")
    start = every[0][1]["Hips"].copy()
    start.z = rest_at["Hips"].z
    path = []
    for turn, at in every:
        root = turned @ (at["Hips"] - start) * size
        root.z += place["Pelvis"].z
        path.append(joints(turns(turn, rest_turn, rest_at, turned), root))
    found[clip] = np.array(path)
    speed = np.linalg.norm(np.diff(found[clip][:, 0, :2], axis=0), axis=1).mean() * RATE
    print("CLIP", clip, len(path), "frames", round(speed, 2), "m/s")
np.savez(out, names=KEEP, rest=np.array([tuple(place[k]) for k in KEEP]), **found)
for k in KEEP:
    print("REST", k, tuple(round(v, 3) for v in place[k]))
