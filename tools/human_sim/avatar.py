"""The Rocketbox person and the CMU mocap reader that actor.py and trip.py share."""

import re

import bpy
import numpy as np
from mathutils import Matrix, Vector

FPS = 16
NOD = 14
PAIRS = {
    "Pelvis": "Hips",
    "Spine": "Hips",
    "Spine1": "Spine",
    "Spine2": "Spine1",
    "Neck": "Neck",
    "Head": "Head",
}
for s, side in ("L", "Left"), ("R", "Right"):
    PAIRS |= {
        f"{s} Clavicle": f"{side}Shoulder",
        f"{s} UpperArm": f"{side}Arm",
        f"{s} Forearm": f"{side}ForeArm",
        f"{s} Hand": f"{side}Hand",
        f"{s} Thigh": f"{side}UpLeg",
        f"{s} Calf": f"{side}Leg",
        f"{s} Foot": f"{side}Foot",
        f"{s} Toe0": f"{side}ToeBase",
    }
# Limbs whose rest direction differs between the T-pose and the avatar.
AIM = {"UpperArm": "Forearm", "Forearm": "Hand", "Thigh": "Calf", "Calf": "Foot"}
UP = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))  # Y up to Z up.


def bvh(path):
    head, motion = path.read_text().split("MOTION")
    names, parents, offsets, chans, stack = [], [], [], [], []
    for w in map(str.split, head.splitlines()):
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT", "End"):
            parents.append(stack[-1] if stack else -1)
            names.append(w[1] if w[0] != "End" else f"end{len(names)}")
            offsets.append(None)
            chans.append([])
        elif w[0] == "{":
            stack.append(len(names) - 1)
        elif w[0] == "}":
            stack.pop()
        elif w[0] == "OFFSET":
            offsets[-1] = Vector(map(float, w[1:4]))
        elif w[0] == "CHANNELS":
            chans[-1] = w[2:]
    dt = float(re.search(r"Frame Time:\s*([\d.]+)", motion).group(1))
    rows = [list(map(float, r.split())) for r in motion.split("\n")[3:] if r.strip()]
    return names, parents, offsets, chans, rows, dt


def pose(names, parents, offsets, chans, row):
    """Global rotation and place of every joint, Z up."""
    turn, at, k = [], [], 0
    for p, offset, ch in zip(parents, offsets, chans, strict=True):
        local, shift = Matrix.Identity(3), offset.copy()
        for c in ch:
            if c.endswith("position"):
                if p < 0:
                    shift["XYZ".index(c[0])] = row[k]
            else:
                local = local @ Matrix.Rotation(np.radians(row[k]), 3, c[0])
            k += 1
        turn.append(turn[p] @ local if p >= 0 else local)
        at.append(at[p] + turn[p] @ shift if p >= 0 else shift)
    back = UP.transposed()
    return (
        {n: UP @ t @ back for n, t in zip(names, turn, strict=True)},
        {n: UP @ a for n, a in zip(names, at, strict=True)},
    )


def load(assets):
    """A new scene with only the textured person: armature and mesh."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    model = assets / "rocketbox/Male_Adult_01"
    bpy.ops.import_scene.fbx(filepath=str(model / "Male_Adult_01.fbx"), use_anim=False)
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = next(o for o in bpy.data.objects if o.type == "MESH")
    bpy.context.scene.render.fps = FPS

    for mat in body.data.materials:
        part = mat.name.split("_")[-1]
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        end = nodes.new("ShaderNodeOutputMaterial")
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        links.new(bsdf.outputs[0], end.inputs[0])

        def image(kind, data, part=part, nodes=nodes):
            node = nodes.new("ShaderNodeTexImage")
            path = model / "Textures" / f"m002_{part}_{kind}.tga"
            node.image = bpy.data.images.load(str(path))
            if data:
                node.image.colorspace_settings.name = "Non-Color"
            return node

        colour = image("color", False)
        links.new(colour.outputs[0], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.55 if part == "head" else 0.8
        bsdf.inputs["Specular IOR Level"].default_value = 0.3
        if part == "opacity":
            links.new(colour.outputs[1], bsdf.inputs["Alpha"])
        else:
            bump = nodes.new("ShaderNodeNormalMap")
            links.new(image("normal", True).outputs[0], bump.inputs["Color"])
            links.new(bump.outputs[0], bsdf.inputs["Normal"])
    return rig, body
