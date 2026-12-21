"""Build one clothed, rigged passenger per Blender process with MPFB 2.0.18."""

import sys
from pathlib import Path
from typing import NamedTuple


class Look(NamedTuple):
    height: float
    gender: float
    age: float
    weight: float
    muscle: float
    proportions: float
    skin: str
    hair: str
    costume: tuple[str, ...]


CAST = {
    "A": Look(
        1.62,
        0,
        0.49,
        0.49,
        0.37,
        0.46,
        "young_asian_female",
        "ponytail01",
        (
            "mindfront_female_trousers_1",
            "mindfront_knitted_sweater_02",
            "punkduck_comfortable_sneakers",
        ),
    ),
    "B": Look(
        1.75,
        1,
        0.65,
        0.68,
        0.49,
        0.39,
        "middleage_asian_male",
        "short01",
        (
            "mindfront_male_trousers_1",
            "namuhekam_male_polo_shirt",
            "mindfront_shoes_oxford_male",
        ),
    ),
    "C": Look(
        1.54,
        0,
        0.895,
        0.64,
        0.32,
        0.29,
        "old_asian_female",
        "short04",
        (
            "elvs_jeans_straight_leg",
            "janexx_old_female_sweater",
            "elvs_flatshoe_plain1",
        ),
    ),
    "D": Look(
        1.68,
        0,
        0.54,
        0.44,
        0.42,
        0.56,
        "young_asian_female",
        "ponytail01",
        ("toigo_female_suit", "elvs_flatshoe_plain1"),
    ),
}


def point_bone(rig, name, direction):
    import bpy
    from mathutils import Matrix, Vector

    bone = rig.pose.bones[name]
    pivot = Matrix.Translation(bone.head)
    rotate = (
        (bone.tail - bone.head)
        .rotation_difference(Vector(direction))
        .to_matrix()
        .to_4x4()
    )
    bone.matrix = pivot @ rotate @ pivot.inverted() @ bone.matrix
    bpy.context.view_layer.update()


def points(obj):
    import bpy

    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mat = evaluated.matrix_world
    return [mat @ v.co for v in evaluated.data.vertices]


def build(base, destination, role):
    import addon_utils
    import bpy

    if not addon_utils.enable(
        "bl_ext.user_default.mpfb", default_set=True, persistent=False
    ):
        raise RuntimeError("Enable the MPFB extension in user_default first")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService as H
    from bl_ext.user_default.mpfb.services.targetservice import TargetService as T

    bpy.ops.wm.read_factory_settings(use_empty=True)
    look = CAST[role]
    macro = T.get_default_macro_info_dict()
    macro.update(
        age=look.age,
        gender=look.gender,
        weight=look.weight,
        muscle=look.muscle,
        proportions=look.proportions,
        race=dict(asian=1.0, caucasian=0.0, african=0.0),
    )
    body = H.create_human(macro_detail_dict=macro)
    rig = H.add_builtin_rig(body, "game_engine")
    H.set_character_skin(
        str(base / "skins" / look.skin / (look.skin + ".mhmat")),
        body,
        skin_type="MAKESKIN",
    )

    def wear(kind, item):
        f = next((base / kind).rglob(item + ".mhclo"))
        obj = H.add_mhclo_asset(str(f), body, asset_type=kind, subdiv_levels=1)
        obj["asset"] = item
        print("WEAR", item, obj.name, obj.active_material, flush=True)
        return obj

    eyes = wear("eyes", "high-poly")
    wear("eyebrows", "eyebrow004")
    lashes = wear("eyelashes", "eyelashes01")
    hair = wear("hair", look.hair)
    if role == "D":
        # Gather the hanging section behind the head, keeping the fitted hairline.
        from mathutils import Vector

        center = Vector((0, 0.075, 1.345))
        for v in hair.data.vertices:
            if v.co.y > 0.028 and v.co.z < 1.364:
                t = min(1, max(0, (1.364 - v.co.z) * 20))
                v.co = v.co.lerp(
                    center
                    + Vector(
                        (v.co.x * 0.84, (v.co.y - 0.082) * 0.5, (v.co.z - 1.26) * 0.28)
                    ),
                    t,
                )
    garments = [wear("clothes", x) for x in look.costume]
    for image in bpy.data.images:
        if "blue_eye" in image.filepath:
            image.filepath = str(base / "eyes/materials/brown_eye.png")
    body.name = role + ".skin"
    rig.name = role + ".rig"
    eyes.name = role + ".eyes"
    # The stock eyelash card duplicates the lashes on the portrait plate.
    optics = next(
        n for n in eyes.active_material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"
    )
    optics.inputs["Roughness"].default_value = 0.175
    optics.inputs["IOR"].default_value = 1.36
    optics.inputs["Specular IOR Level"].default_value = 0.4
    tree = lashes.active_material.node_tree
    alpha = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"]
    adjust = tree.nodes.new("ShaderNodeMath")
    adjust.operation = "MULTIPLY"
    adjust.inputs[1].default_value = 0.24
    tree.links.new(alpha.links[0].from_socket, adjust.inputs[0])
    tree.links.new(adjust.outputs[0], alpha)
    hair.name = role + ".hair"
    for side, sign in [("l", 1), ("r", -1)]:
        reach = (side, role) in [("r", "A"), ("l", "C")]
        wide = role in "BC"
        point_bone(
            rig,
            "upperarm_" + side,
            (sign * (0.36 if reach else 0.254 if wide else 0.23), 0.09, -1),
        )
        point_bone(
            rig,
            "lowerarm_" + side,
            (sign * (0.14 if reach else -0.025), -0.28 if reach else -0.36, -1),
        )
        point_bone(rig, "hand_" + side, (sign * -0.06, -0.15, -1))
        thigh = rig.pose.bones["thigh_" + side]
        direction = thigh.tail - thigh.head
        direction.x *= 0.15 if role == "B" else -0.05
        foot = rig.pose.bones["foot_" + side]
        axis = foot.tail - foot.head
        point_bone(rig, "thigh_" + side, direction)
        point_bone(rig, "foot_" + side, axis)
    # MPFB's deletion mask removes body faces but cannot resolve overlapping clothes.
    if role == "B":
        # The Oxford mesh includes a tall sock that pokes through the ankle
        # folds. Keep its rim above the hem but below the narrowest fold.
        for vert in garments[-1].data.vertices:
            if vert.co.z > 0.08:
                vert.co.z = 0.08 + 0.18 * (vert.co.z - 0.08)
    if role in "AC":
        pants, top, _ = garments
        for vert in pants.data.vertices:
            z = vert.co.z
            factor = min(1, max(0, (z / (rig.pose.bones["pelvis"].head.z) - 0.94) * 12))
            vert.co.y *= 1 - 0.24 * factor
            vert.co.x *= 1 - 0.18 * factor
        for vert in top.data.vertices:
            vert.co.y *= 1.075
        if role == "C":
            group = body.vertex_groups.new(name="Under pullover")
            height = rig.pose.bones["neck_01"].head.z
            group.add(
                [
                    v.index
                    for v in body.data.vertices
                    if abs(v.co.x) < 0.14 and 0.7 * height < v.co.z < 0.92 * height
                ],
                1,
                "REPLACE",
            )
            mask = body.modifiers.new(name="Inside pullover", type="MASK")
            mask.vertex_group = group.name
            mask.invert_vertex_group = True
    if role in "AC":
        for side in ("l", "r"):
            group = body.vertex_groups.new(name="Under sleeve " + side)
            # Bind-space weights keep the cut inside the cuff when the arm bends.
            weights = body.vertex_groups["lowerarm_" + side].index
            group.add(
                [
                    v.index
                    for v in body.data.vertices
                    if any(g.group == weights and g.weight > 0.68 for g in v.groups)
                ],
                1,
                "REPLACE",
            )
            mask = body.modifiers.new(name="Inside sleeves", type="MASK")
            mask.vertex_group = group.name
            mask.invert_vertex_group = True
    for m in body.modifiers:
        if m.type == "ARMATURE":
            m.use_deform_preserve_volume = True
    body.modifiers.new("Contour", "SUBSURF").render_levels = 1
    root = bpy.data.objects.new(role + ".origin", None)
    bpy.context.collection.objects.link(root)
    for obj in list(bpy.context.scene.objects):
        if not obj.parent and obj != root:
            obj.parent = root
    bpy.context.view_layer.update()
    bottom = min(p.z for p in points(garments[-1]))
    top = max(p.z for p in points(body) + points(hair))
    print("HEIGHT", bottom, top, flush=True)
    scale = look.height / (top - bottom)
    root.scale = (scale,) * 3
    root.location.z = -bottom * scale
    bpy.context.view_layer.update()
    for obj in [hair, *garments]:
        mat = obj.active_material
        tree = mat.node_tree
        bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        col = bsdf.inputs[0]
        tint = None
        if obj == hair:
            tint = (0.12, 0.11, 0.115) if role != "C" else (0.56, 0.57, 0.59)
            bsdf.inputs["Roughness"].default_value = 0.48
        if obj == garments[-1] and role in "CD":
            tint = (0.025, 0.02, 0.021)
        if obj == garments[0] and role == "D":
            tint = (0.18, 0.32, 0.61)
        if tint and col.links:
            mix = tree.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 1.0
            mix.inputs[2].default_value = (*tint, 1)
            tree.links.new(col.links[0].from_socket, mix.inputs[1])
            tree.links.new(mix.outputs[0], col)
    sys.path.insert(0, str(Path(__file__).parent))
    from traveller_materials import layer

    for obj in list(bpy.context.scene.objects):
        if obj.get("asset", "").startswith("eyebrow"):
            obj.hide_render = True
    for obj, kind in [
        (body, "skin"),
        (hair, "hair"),
        (garments[0], "top" if role == "D" else "bottom"),
        (garments[-1], "shoe"),
    ]:
        layer(obj, "ABCD".index(role), look.height, base.parent, kind)
    if role != "D":
        layer(garments[1], "ABCD".index(role), look.height, base.parent, "top")
    for image in bpy.data.images:
        if image.source == "FILE" and not image.packed_file and image.users:
            image.pack()
    # Fit hands after registering the clothing plate, so they can move independently.
    for side, sign in [("l", 1), ("r", -1)]:
        grip = (side, role) in [("r", "A"), ("l", "C")]
        for digit in ("index", "middle", "ring", "pinky"):
            if grip:
                for j, (a, b) in enumerate(
                    [(0.58, -0.92), (1, 0.23), (0.12, 1)], start=1
                ):
                    point_bone(rig, f"{digit}_0{j}_{side}", (-sign * a, 0, b))
            else:
                point_bone(rig, digit + "_03_" + side, (-sign * 0.67, 0.04, -0.65))
        if grip:
            point_bone(rig, "thumb_02_" + side, (-sign * 0.58, 0.48, -0.84))
            point_bone(rig, "thumb_03_" + side, (sign * 0.34, 0.55, -0.82))
    if role == "B":
        # Grip the webbing at the chest. Higher than this, the fingertips
        # hover in front of the collar in profile.
        point_bone(rig, "upperarm_l", (0.41, -0.066, -1))
        point_bone(rig, "lowerarm_l", (-0.40, -0.68, 0.61))
        point_bone(rig, "hand_l", (-0.4, 0.30, 0.92))
        for digit in ("index", "middle", "ring", "pinky"):
            for j, direction in enumerate(
                [(-0.81, 0.46, 0.52), (-0.59, 0.78, -0.1), (-0.04, 0.35, -0.89)], 1
            ):
                point_bone(rig, f"{digit}_0{j}_l", direction)
        for j, direction in enumerate(
            [(0.47, 0.83, 0.12), (-0.22, 0.78, 0.34), (-0.15, 0.09, 0.79)], 1
        ):
            point_bone(rig, f"thumb_0{j}_l", direction)
    if role == "C":
        # Leave room for the flared hem when the right hand hangs loose.
        point_bone(rig, "lowerarm_r", (-0.14, -0.36, -1))
    if role == "D":
        point_bone(rig, "lowerarm_l", (0.03, -0.45, -1))
        point_bone(rig, "upperarm_r", (-0.20, -0.23, -1))
        point_bone(rig, "lowerarm_r", (-0.87, -0.87, 0.08))
        point_bone(rig, "hand_r", (-0.93, -0.53, 0.12))
    if role == "A":
        point_bone(rig, "lowerarm_l", (-0.22, -0.6, -0.83))
    from mathutils import Euler

    head = rig.pose.bones["head"]
    from mathutils import Matrix

    pivot = Matrix.Translation(head.head)
    head.matrix = (
        pivot
        @ Euler(
            {
                "A": (0.13, -0.06, 0.29),
                "B": (-0.095, 0.03, -0.19),
                "C": (0.06, 0.035, 0.27),
                "D": (0.025, 0.03, -0.15),
            }[role]
        )
        .to_matrix()
        .to_4x4()
        @ pivot.inverted()
        @ head.matrix
    )
    bpy.context.view_layer.update()
    from traveller_props import add_props

    add_props(role, rig)
    collection = bpy.data.collections.new("Passenger " + role)
    bpy.context.scene.collection.children.link(collection)
    for obj in list(bpy.context.scene.objects):
        for old in list(obj.users_collection):
            old.objects.unlink(obj)
        collection.objects.link(obj)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(destination))


if __name__ == "__main__":
    source, out, key = sys.argv[sys.argv.index("--") + 1 :]
    build(Path(source), Path(out), key)
