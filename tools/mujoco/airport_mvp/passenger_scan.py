"""Local Blender study of Digital Reality Lab HSRD-100, CC BY 4.0.

https://huggingface.co/datasets/digitalrealitylab/HSRD-100
https://creativecommons.org/licenses/by/4.0/
Changes: axis conversion, material reconstruction, placement and pose rig.
"""

import math
from pathlib import Path

import numpy as np


def import_scan(folder: Path, origin, yaw=math.pi):
    import bpy
    from mathutils import Matrix, Vector

    stem = folder.name + "_LOD1"
    texture = folder / (stem + "_u0_v0_diffuse.png")
    model = folder / (stem + ".obj")
    for path in (texture, model):
        if not path.is_file():
            raise FileNotFoundError(f"Unpack LOD1 OBJ and diffuse PNG into {folder}")
    # RealityCapture references an MTL that is absent from the sample ZIP.
    # Preserve the captured metric scale, including footwear and headwear.
    bpy.ops.wm.obj_import(filepath=str(model.resolve()), forward_axis="Y", up_axis="Z")
    (obj,) = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not obj.data.uv_layers:
        raise ValueError("Use the textured LOD1 scan with UVs")
    obj.data.transform(Matrix.Rotation(yaw, 4, "Z"))
    obj.matrix_world = Matrix.Translation(Vector(origin))
    mat = bpy.data.materials.new(folder.name)
    if not mat.node_tree:
        mat.use_nodes = True
    tree = mat.node_tree
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    bs.inputs["Roughness"].default_value = 0.64
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(texture.resolve()), check_existing=True)
    tree.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for polygon in obj.data.polygons:
        polygon.material_index = 0
        polygon.use_smooth = True
    obj["credit"] = __doc__
    obj["source_pose"] = folder.name
    obj["scan_yaw"] = yaw
    bpy.context.view_layer.update()
    return obj


def smooth(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def reading_weights(points):
    """Rest frame of HSR0028-Body-052 in metres, facing -Y."""
    x, y, z = points.T
    ankle = smooth(z, 0.075, 0.19)
    knee = smooth(z, 0.32, 0.525)
    hip = smooth(z, 0.68, 0.93)
    head = smooth(z, 1.315, 1.449)
    # The captured phone is continuous with the hand. Keep both rigid
    # beyond the wrist and blend only on the sleeve side of the gap.
    arm = (
        smooth(-y, 0.066, 0.176)
        * smooth(-x, -0.055, 0.013)
        * smooth(z, 0.935, 1.07)
        * smooth(z, 1.33, 1.21)
    )
    return {
        "feet": 1 - ankle,
        "shins": ankle - knee,
        "thighs": knee - hip,
        "torso": hip - head - arm,
        "head": head,
        "forearm": arm,
    }


def bind_reading(obj):
    import bpy

    if (
        obj.get("source_pose") != "HSR0028-Body-052"
        or not math.isclose(obj["scan_yaw"], math.pi, abs_tol=1e-6)
        or obj.find_armature()
    ):
        raise ValueError("Start with the unbound HSR0028-Body-052 facing -Y")
    # Both shoes touch in the scan. A planted chain permits a two-legged
    # bend without tearing the bridge between the feet. It cannot walk.
    data = bpy.data.armatures.new("Standing reader")
    rig = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(rig)
    rig.matrix_world = obj.matrix_world.copy()
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, start, end in [
        ("feet", None, (0, 0.03, 0.001), (0, 0.03, 0.095)),
        ("shins", "feet", (0, 0.03, 0.095), (0, 0.0, 0.431)),
        ("thighs", "shins", (0, 0.0, 0.431), (0, 0.012, 0.851)),
        ("torso", "thighs", (0, 0.012, 0.851), (0.016, 0.018, 1.39)),
        ("head", "torso", (0.016, 0.018, 1.39), (0.02, -0.02, 1.57)),
        ("forearm", "torso", (-0.156, 0.0, 1.02), (-0.095, -0.208, 1.14)),
    ]:
        b = data.edit_bones.new(name)
        b.head = start
        b.tail = end
        if parent:
            b.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    points = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", points)
    for name, values in reading_weights(points.reshape(-1, 3)).items():
        group = obj.vertex_groups.new(name=name)
        for idx in np.flatnonzero(values > 0):
            group.add([int(idx)], float(values[idx]), "REPLACE")
    obj.parent = rig
    obj.matrix_basis.identity()
    mod = obj.modifiers.new("Limited standing poses", "ARMATURE")
    mod.object = rig
    mod.use_deform_preserve_volume = True
    bpy.context.view_layer.update()
    return rig


def reading_pose(rig, *, turn=0, raise_arm=0, bend=0):

    if not (-22 <= turn <= 22 and 0 <= raise_arm <= 22 and 0 <= bend <= 36):
        raise ValueError(
            "Standing pose limits (degrees)  turn ±22, lift 0-22, knee 0-36"
        )
    import bpy
    from mathutils import Matrix

    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    update = bpy.context.view_layer.update
    update()
    for name, axis, degrees in [
        ("shins", "X", bend * 0.38),
        ("thighs", "X", -bend),
        ("torso", "X", bend * 0.79),
        ("head", "Z", turn),
        ("forearm", "X", -raise_arm),
    ]:
        b = rig.pose.bones[name]
        pivot = Matrix.Translation(b.head)
        b.matrix = (
            pivot
            @ Matrix.Rotation(math.radians(degrees), 4, axis)
            @ pivot.inverted()
            @ b.matrix
        )
        update()


def hide_reader(rig):
    # The surface, hair and knit follow the armature via modifiers.
    # They are independent roots, just like the pieces of the suitcase.
    members = list(rig.users_collection[0].objects)
    roots = [o for o in members if o.parent is None]
    for root in roots:
        if root == rig or root.find_armature() == rig:
            for part in (root, *root.children_recursive):
                part.hide_render = True
                part.hide_set(True)
    return [o for o in roots if not o.hide_render]


def replace_reader(folder, *, bind=False):
    import bpy
    from mathutils import Matrix, Vector

    scene = bpy.context.scene
    rig = scene.objects["Traveller"]
    if rig.hide_render:
        raise ValueError("Load a fresh F-phone scene for each comparison")
    origin = rig.matrix_world.translation.copy()
    parts = hide_reader(rig)
    obj = import_scan(folder, origin)
    offset = Vector((0, -0.18, 0))
    mirror = (
        Matrix.Translation(origin + offset)
        @ Matrix.Rotation(math.pi, 4, "Z")
        @ Matrix.Translation(-origin)
    )
    for part in parts:
        part.matrix_world = mirror @ part.matrix_world
    return obj, bind_reading(obj) if bind else None


def key_reading_checks(scene, rig):
    if rig.animation_data and rig.animation_data.action:
        raise ValueError("Use a new scan rig to avoid overwriting existing motion")
    for frame, (turn, lift, bend) in [
        (1, (0, 0, 0)),
        (22, (19, 0, 0)),
        (39, (0, 0, 0)),
        (62, (0, 15, 0)),
        (80, (0, 0, 0)),
        (105, (0, 0, 29)),
        (125, (0, 0, 0)),
    ]:
        reading_pose(rig, turn=turn, raise_arm=lift, bend=bend)
        for bone in rig.pose.bones:
            bone.keyframe_insert("rotation_quaternion", frame=frame)
            bone.keyframe_insert("location", frame=frame)
    scene.frame_start = 1
    scene.frame_end = 125
    scene.frame_set(1)


def place_carry_on(parts, grip, floor_z, *, yaw, tilt):
    """Match a captured grip in world space and ground the original F case.

    Angles in radians. Tilt around the travel axis perpendicular to the
    handle before yaw. Scale all components together to preserve proportions.
    """
    from mathutils import Matrix, Vector

    grip = Vector(grip)
    if (
        not all(math.isfinite(x) for x in (*grip, floor_z, yaw, tilt))
        or grip.z <= floor_z
    ):
        raise ValueError(
            "Provide a finite grip above the terminal floor and finite rotations"
        )
    parts = list(parts)
    handles = [o for o in parts if o.name.split(".")[0] == "Handle"]
    wheels = [o for o in parts if o.name.split(".")[0] == "Tyre"]
    if len(handles) != 1 or not wheels:
        raise ValueError("Use one F carry-on with its handle and wheels")
    anchor = handles[0].matrix_world.translation
    orient = (
        Matrix.Rotation(yaw, 4, "Z")
        @ Matrix.Rotation(tilt, 4, "X")
        @ Matrix.Translation(-anchor)
    )
    depth = -min(
        ((orient @ wheel.matrix_world) @ v.co).z
        for wheel in wheels
        for v in wheel.data.vertices
    )
    if depth <= 0:
        raise ValueError("Orient the wheels below the grip")
    scale = (grip.z - floor_z) / depth
    transform = Matrix.Translation(grip) @ Matrix.Scale(scale, 4) @ orient
    for part in parts:
        part.matrix_world = transform @ part.matrix_world
    return scale
