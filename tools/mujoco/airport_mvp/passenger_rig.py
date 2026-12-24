"""Let the bodies of a register walk with the recorded clips.

    blender -b --python passenger_rig.py -- RIG.npz SHAPES.npz ROCKETBOX RIGS

The new bodies get the bone names of the recorded people (Biped), and a rest pose turned
so that the clips' world rotations hold for them as they are. So passenger_gait.py and
tow_motion.py drive them without knowing. Weights are MPFB's own for its 52-bone Mixamo
rig (CC0); clothes take theirs from the layer they were grown from.
"""

import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import passenger_body
import tow_motion as tow

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
SPINE = ("Pelvis", "Spine", "Spine1", "Spine2", "Neck", "Head")
MIXAMO = dict(zip(SPINE, ("Hips", *SPINE[1:]), strict=True))
UP = {b: a for a, b in pairwise(SPINE)}
for _s, _side in (("L", "Left"), ("R", "Right")):
    for _chain, _top, _names in (
        (
            ("Clavicle", "UpperArm", "Forearm", "Hand"),
            "Spine2",
            ("Shoulder", "Arm", "ForeArm", "Hand"),
        ),
        (
            ("Thigh", "Calf", "Foot", "Toe0"),
            "Pelvis",
            ("UpLeg", "Leg", "Foot", "ToeBase"),
        ),
    ):
        for _bone, _other in zip(_chain, _names, strict=True):
            MIXAMO[f"{_s} {_bone}"] = _side + _other
            UP[f"{_s} {_bone}"] = _top
            _top = f"{_s} {_bone}"
    for _f, _finger in enumerate(FINGERS):
        _top = f"{_s} Hand"
        for _n, _end in enumerate(("", "1", "2")):
            _bone = f"{_s} Finger{_f}{_end}"
            MIXAMO[_bone] = f"{_side}Hand{_finger}{_n + 1}"
            UP[_bone] = _top
            _top = _bone
NAMES = list(MIXAMO)
# What a bone points at. Fingertips follow the bone above them. The trunk is missing:
# both rest poses stand upright, and turning its bones alike would take away the curve
# of the back and add 3 cm to everybody.
AT = {}
for _s in "LR":
    for _a, _b in (
        *(("UpperArm", "Forearm"), ("Forearm", "Hand")),
        *(("Hand", "Finger2"), ("Thigh", "Calf"), ("Calf", "Foot"), ("Foot", "Toe0")),
        *((f"Finger{f}", f"Finger{f}1") for f in range(5)),
        *((f"Finger{f}1", f"Finger{f}2") for f in range(5)),
    ):
        AT[f"{_s} {_a}"] = f"{_s} {_b}"


class Rig:
    """Weights, joints and the recorded people's rest pose, for every body."""

    def __init__(self, path):
        with np.load(path) as data:
            self.weights, self.joints = data["weights"], data["joints"]
            self.rest = {s: (data[f"{s}_turn"], data[f"{s}_head"]) for s in "fm"}

    def body(self, points, sex):
        """A `tow.Body` for these vertices."""
        head = points[self.joints].mean(1)
        turn, from_head = self.rest[sex]
        out = turn.copy()
        for i, name in enumerate(NAMES):
            if name in AT:
                j = NAMES.index(AT[name])
                old, new = from_head[j] - from_head[i], head[j] - head[i]
                if name.endswith("Foot"):  # Both soles are flat, the joints are not.
                    old, new = old * (1, 1, 0), new * (1, 1, 0)
                swing = tow.between(old, new)
            elif UP.get(name) in (None, *SPINE):
                continue
            else:
                up = NAMES.index(UP[name])
                swing = out[up] @ turn[up].T
            out[i] = swing @ turn[i]
        parents = [NAMES.index(UP[n]) if n in UP else -1 for n in NAMES]
        return tow.Body(NAMES, parents, out, head, self.marks(points))

    def marks(self, points):
        """Where the soles touch the floor. Y points backwards."""
        marks = {}
        for s in "LR":
            foot = [NAMES.index(f"{s} {b}") for b in ("Foot", "Toe0")]
            mine = points[self.weights[:, foot].sum(1) > 0.6]
            low = mine[mine[:, 2] < mine[:, 2].min() + 0.012]
            heel, tip = low[:, 1].argmax(), low[:, 1].argmin()
            marks[s] = {
                "heel": np.array([*low[heel, :2], 0.0]),
                "tip": np.array([*low[tip, :2], 0.0]),
            }
        return marks


def clip(clips, key):
    """A recorded clip with the bones of NAMES, as world rotations."""
    source = [str(n) for n in clips[f"{key[0]}_names"]]
    return clips[key][:, [source.index(n) for n in NAMES]].astype(float)


def skin(body, points, weights, turn, hips):
    """The points in the pose `turn` with the pelvis at `hips`."""
    head = tow.forward(body, turn[None], np.asarray(hips, float))[0]
    move = turn @ np.swapaxes(body.turn, -1, -2)
    shift = head - np.einsum("bij,bj->bi", move, body.head)
    blended = np.tensordot(weights, move, 1)
    return np.einsum("nij,nj->ni", blended, points) + weights @ shift


def export(path, shapes, rocketbox, rigs):
    """Run in Blender: gather weights, joints and the rest pose of both sexes."""
    import bpy
    import passenger_tow

    out = {}
    for sex, model in (("f", "Female_Adult_01"), ("m", "Male_Adult_01")):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig, _ = passenger_tow.load_fbx(Path(rocketbox) / f"{model}.fbx")
        rig.animation_data_clear()
        for bone in rig.pose.bones:
            bone.matrix_basis.identity()
        bpy.context.view_layer.update()
        table = passenger_tow.bone_table(rig)
        out[f"{sex}_turn"] = np.array([table[n][0] for n in NAMES])
        out[f"{sex}_head"] = np.array([table[n][1] for n in NAMES])
    folder = Path(rigs)
    bones = json.loads((folder / "rig.mixamo.json").read_text())
    bones = bones.get("bones", bones)
    pairs = json.loads((folder / "weights.mixamo.json").read_text())["weights"]
    count = 1 + max(i for rows in pairs.values() for i, _ in rows)
    weights = np.zeros((count, len(NAMES)), np.float32)
    joints, cubes = [], passenger_body.Shapes(shapes).joints
    for b, name in enumerate(NAMES):
        key = f"mixamorig:{MIXAMO[name]}"
        rows = pairs[key]
        weights[[i for i, _ in rows], b] = [w for _, w in rows]
        at = bones[key]["head"]
        cube = at.get("cube_name", "").removeprefix("joint-")
        rows = cubes[cube] if cube else at["vertex_indices"]
        joints.append(np.resize(rows, 8))  # One length for all: 8 or 2 vertices.
    weights /= weights.sum(1, keepdims=True)
    np.savez_compressed(path, weights=weights, joints=np.array(joints), **out)
    print("RIGGED", weights.shape, {len(set(j)) for j in joints})


if __name__ == "__main__":
    export(*sys.argv[sys.argv.index("--") + 1 :])
