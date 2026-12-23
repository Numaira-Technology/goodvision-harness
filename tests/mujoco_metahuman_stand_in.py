"""Write a made-up character in the files a MetaHuman export has.

    blender -b F-phone.blend --python mujoco_metahuman_stand_in.py -- OUT

It is boxes on a skeleton, not a MetaHuman. Epic publishes no DNA file that may
be used outside its own tools, so this is what the Blender side is tested on
until a real export exists. The skeleton has MetaHuman's joint names and A-pose,
and joint axes that do not follow the limbs, as in a real DNA file.
"""

import importlib
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ADDON = "bl_ext.user_default.mfb"
TALLER = 1.05
SOLE_M = 0.02
CUBE = np.array([(x, y, z) for x in (0, 1) for y in (-1, 1) for z in (-1, 1)], float)
FACES = [
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
]


def skeleton(rig):
    """name -> (parent, position), parents first."""
    at = {b.name: np.array(b.head_local) * TALLER for b in rig.data.bones}
    tail = {b.name: np.array(b.tail_local) * TALLER for b in rig.data.bones}
    out = {"root": (None, np.zeros(3)), "pelvis": ("root", at["pelvis"])}
    spine = np.array([at["spine_01"], at["spine_02"], at["spine_03"], at["neck_01"]])
    for i, u in enumerate(np.linspace(0, 2.6, 5), 1):
        place = [np.interp(u, range(4), spine[:, k]) for k in range(3)]
        out[f"spine_0{i}"] = (f"spine_0{i - 1}" if i > 1 else "pelvis", np.array(place))
    out["neck_01"] = ("spine_05", at["neck_01"])
    out["neck_02"] = ("neck_01", (at["neck_01"] + at["head"]) / 2)
    out["head"] = ("neck_02", at["head"])
    for s, side in (("l", 1), ("r", -1)):
        for name, parent in (("thigh", "pelvis"), ("calf", "thigh"), ("foot", "calf")):
            above = parent if parent == "pelvis" else f"{parent}_{s}"
            out[f"{name}_{s}"] = (above, at[f"{name}_{s}"])
        out[f"ball_{s}"] = (f"foot_{s}", at[f"ball_{s}"])
        out[f"clavicle_{s}"] = ("spine_05", at[f"clavicle_{s}"])
        shoulder = at[f"upperarm_{s}"]
        lift = np.array(Matrix.Rotation(math.radians(-45 * side), 3, "Y"))

        def raised(p, shoulder=shoulder, lift=lift):
            return shoulder + lift @ (p - shoulder)

        out[f"upperarm_{s}"] = (f"clavicle_{s}", shoulder)
        out[f"lowerarm_{s}"] = (f"upperarm_{s}", raised(at[f"lowerarm_{s}"]))
        hand = at[f"hand_{s}"]
        out[f"hand_{s}"] = (f"lowerarm_{s}", raised(hand))
        middle = (at[f"lowerarm_{s}"] + hand) / 2
        out[f"lowerarm_twist_01_{s}"] = (f"lowerarm_{s}", raised(middle))
        along = tail[f"hand_{s}"] - hand
        along /= np.linalg.norm(along)
        for finger, y in zip(
            ("index", "middle", "ring", "pinky"),
            (-0.03, -0.01, 0.01, 0.03),
            strict=True,
        ):
            parent = f"hand_{s}"
            for i, reach in enumerate((0.09, 0.13, 0.155), 1):
                name = f"{finger}_0{i}_{s}"
                out[name] = (parent, raised(hand + along * reach + (0, y, 0)))
                parent = name
    return out


def box(a, b, half):
    """Vertices of a bar from a to b."""
    along = Vector(b - a)
    turn = np.array(along.to_track_quat("X", "Z").to_matrix())
    return a + (CUBE * (along.length, half, half)) @ turn.T


def dna_mesh(dna, boxes, joints):
    """boxes: (joint, 8 vertices). Each box follows its joint."""
    points = np.concatenate([v for _, v in boxes])
    count = len(points)
    faces = [np.array(f) + 8 * i for i in range(len(boxes)) for f in FACES]
    return dna.Mesh(
        positions=to_dna(points),
        uvs=np.zeros((1, 2)),
        normals=np.zeros((0, 3)),
        layout_positions=np.arange(count),
        layout_uvs=np.zeros(count),
        layout_normals=np.zeros(count),
        faces=faces,
        max_influences=1,
        skin_weights=[np.ones(1)] * count,
        skin_joints=[np.array([joints.index(j)]) for j, _ in boxes for _ in range(8)],
        blend_shapes=[],
    )


def to_dna(points):
    """MetaHuman files count in centimetres with x left, y up, z front."""
    x, y, z = np.asarray(points, float).T
    return np.column_stack([x, z, -y]) * 100


def write_dna(path, bones, meshes, gui, twist):
    dna = importlib.import_module(f"{ADDON}.dna.reader")
    writer = importlib.import_module(f"{ADDON}.dna.writer")
    names = list(bones)
    rng = np.random.default_rng(3)
    turns = {n: Matrix(np.eye(3).tolist()) for n in names}
    for name in names[1:]:
        axis, angle = Vector(rng.normal(size=3)).normalized(), rng.uniform(0.5, 2.5)
        turns[name] = Matrix.Rotation(angle, 3, axis)
    world = dict(zip(names, to_dna([p for _, p in bones.values()]), strict=True))
    moves, angles = [], []
    for name, (parent, _) in bones.items():
        back = turns[parent].transposed() if parent else Matrix.Identity(3)
        origin = world[parent] if parent else np.zeros(3)
        moves.append(back @ Vector(world[name] - origin))
        angles.append([math.degrees(a) for a in (back @ turns[name]).to_euler("XYZ")])
    none, floats = np.zeros(0, np.uint16), np.zeros(0, np.float32)
    table = dna.ConditionalTable(none, none, floats, floats, floats, floats)
    empty = dna.LODMapping(np.zeros(1), [none])
    raw = [f"lowerarm_{s}.q{a}" for s in "lr" for a in "xyzw"] if twist else []
    twists = [
        dna.TwistSwing(
            np.array([0.5]),
            np.array([names.index(f"lowerarm_twist_01_{s}")]),
            np.arange(4) + 4 * i,
            0,
        )
        for i, s in enumerate("lr" if twist else "")
    ]
    made = dna.DNA(
        path=path,
        version=(2, 5),
        layers={},
        descriptor=dna.Descriptor(
            path.stem, 5, 2, 30, [], 0, 0, (0, 2, 4), 1, 0, "A", "stand-in"
        ),
        definition=dna.Definition(
            lod_joints=dna.LODMapping(np.zeros(1), [np.arange(len(names))]),
            lod_blend_shapes=empty,
            lod_animated_maps=empty,
            lod_meshes=dna.LODMapping(np.zeros(1), [np.arange(len(meshes))]),
            gui_control_names=gui,
            raw_control_names=raw,
            joint_names=names,
            blend_shape_channel_names=[],
            animated_map_names=[],
            mesh_names=list(meshes),
            mesh_blend_shape_from=none,
            mesh_blend_shape_to=none,
            joint_parents=[names.index(p or n) for n, (p, _) in bones.items()],
            neutral_translations=np.array(moves),
            neutral_rotations=np.array(angles),
        ),
        behavior=dna.Behavior(
            *(0, table, none, none, floats, 0, 0, []),
            *(np.zeros(1), none, none, np.zeros(1), table),
        ),
        meshes=[dna_mesh(dna, boxes, names) for boxes in meshes.values()],
        twist_swing=dna.TwistSwingBehavior(twists, []),
    )
    made.layer_order = [(k, writer.LAYER_VERSIONS[k]) for k in ("desc", "defn", "bhvr")]
    made.layer_order += [("geom", writer.LAYER_VERSIONS["geom"])]
    writer.write_dna(made, path, upgrade=True)


def write_fbx(path, boxes, bones=None):
    """As Unreal would: centimetres, and other axes than the DNA's."""
    foreign = Matrix.Rotation(math.radians(90), 4, "Z") @ Matrix.Scale(100, 4)
    data = bpy.data.meshes.new(path.stem)
    points = np.concatenate([v for _, v in boxes])
    faces = [tuple(8 * i + k for k in f) for i in range(len(boxes)) for f in FACES]
    data.from_pydata(points.tolist(), [], faces)
    data.transform(foreign)
    mesh = bpy.data.objects.new(path.stem, data)
    bpy.context.scene.collection.objects.link(mesh)
    made = [mesh]
    if bones:
        frame = bpy.data.objects.new("Frame", bpy.data.armatures.new("Frame"))
        bpy.context.scene.collection.objects.link(frame)
        bpy.context.view_layer.objects.active = frame
        bpy.ops.object.mode_set(mode="EDIT")
        for name, (parent, at) in bones.items():
            bone = frame.data.edit_bones.new(name)
            bone.head = foreign @ Vector(at)
            bone.tail = bone.head + Vector((0, 0, 3))
            bone.parent = frame.data.edit_bones.get(parent or "")
        bpy.ops.object.mode_set(mode="OBJECT")
        for i, (joint, _) in enumerate(boxes):
            group = mesh.vertex_groups.get(joint) or mesh.vertex_groups.new(name=joint)
            group.add(range(8 * i, 8 * i + 8), 1, "REPLACE")
        mesh.modifiers.new("Frame", "ARMATURE").object = frame
        mesh.parent = frame
        made.append(frame)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in made:
        obj.select_set(True)
    bpy.ops.export_scene.fbx(
        filepath=str(path), use_selection=True, add_leaf_bones=False, bake_anim=False
    )


def main(out):
    bones = skeleton(bpy.context.scene.objects["Traveller"])
    dcc, worn = out / "dcc", out / "worn"
    (dcc / "Maps").mkdir(parents=True, exist_ok=True)
    worn.mkdir(parents=True, exist_ok=True)
    limbs = []
    for name, (parent, at) in bones.items():
        start = bones[parent][1] if parent else at
        if parent in (None, "root") or np.linalg.norm(at - start) < 0.01:
            continue
        slim = 0.008 if name[:-5] in ("index", "middle", "ring", "pinky") else 0.03
        limbs.append((parent, box(start, at, slim)))
    for s in "lr":
        for finger in ("index", "middle", "ring", "pinky"):
            a, b = (bones[f"{finger}_0{i}_{s}"][1] for i in (2, 3))
            limbs.append((f"{finger}_03_{s}", box(b, b + 0.8 * (b - a), 0.008)))
    top = bones["head"][1]
    up = np.array([0, 0, 0.2])
    skull = [("head", box(top, top + up, 0.08))]
    # The pose marks look for a nose on the midline of the face.
    tip = top + np.array([0, -0.10, 0.06])
    skull.append(("head", box(top + np.array([0, -0.07, 0.06]), tip, 0.01)))
    write_dna(dcc / "body.dna", bones, {"body_lod0_mesh": limbs}, [], twist=True)
    neck = ("root", "neck_01", "neck_02", "head")
    face = {n: (neck[i - 1] if i else None, bones[n][1]) for i, n in enumerate(neck)}
    face["FACIAL_C_FacialRoot"] = ("head", top + np.array([0, -0.02, 0.05]))
    eye = top + np.array([0, -0.09, 0.1])
    shell = [("head", box(eye, eye + np.array([0, 0, 0.01]), 0.01))]
    heads = {"head_lod0_mesh": skull, "eyeshell_lod0_mesh": shell}
    write_dna(dcc / "head.dna", face, heads, ["CTRL_expressions.jaw"], twist=False)
    skin = bpy.data.images.new("head_color", 8, 8)
    skin.filepath_raw, skin.file_format = str(dcc / "Maps/head_color.png"), "PNG"
    skin.save()
    chest = box(bones["spine_01"][1], bones["neck_01"][1], 0.13)
    shoes = []
    for s in "lr":
        toe, ankle = bones[f"ball_{s}"][1].copy(), bones[f"foot_{s}"][1].copy()
        toe[2] = ankle[2] = 0.03 - SOLE_M
        shoes.append((f"foot_{s}", box(ankle, toe, 0.03)))
    write_fbx(worn / "Outfit.fbx", [("spine_03", chest), *shoes], bones)
    hair = [("head", box(top + up, top + up * 1.05, 0.09))]
    write_fbx(worn / "Hair_CardsMesh_Group0_LOD0.fbx", hair)
    write_fbx(worn / "Hair_CardsMesh_Group0_LOD1.fbx", hair)
    print("STAND_IN", len(bones), "joints")


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
