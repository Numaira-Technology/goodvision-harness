"""Negative control for transferring weights to a one-piece static passenger."""

from collections import defaultdict

import bpy
from mathutils.kdtree import KDTree


def transfer(reference, source):
    # Bake only a duplicate armature to the standing rest pose. The reference
    # keeps its MPFB rest pose for later retargeting.
    scene = bpy.context.scene
    scene.collection.children.link(reference)
    bpy.context.view_layer.update()
    rig = reference.objects["A.rig"]
    # Match the donor's relaxed arm to the one-piece sleeve before sampling.
    from traveller_cast import CAST, point_bone

    point_bone(rig, "upperarm_l", (0.215, 0.02, -1))
    point_bone(rig, "lowerarm_l", (0.09, -0.21, -1))
    point_bone(rig, "hand_l", (-0.05, -0.18, -1))
    samples = []
    deps = bpy.context.evaluated_depsgraph_get()
    for o in reference.objects:
        if o.type != "MESH" or o.parent != rig:
            continue
        ev = o.evaluated_get(deps)
        groups = {g.index: g.name for g in o.vertex_groups if g.name in rig.pose.bones}
        for v in ev.data.vertices:
            wt = [
                (groups[e.group], e.weight)
                for e in v.groups
                if e.group in groups and e.weight > 0.002
            ]
            if wt:
                samples.append((ev.matrix_world @ v.co, wt))
    tree = KDTree(len(samples))
    for i, (p, _) in enumerate(samples):
        tree.insert(p, i)
    tree.balance()
    target = rig.copy()
    target.data = rig.data.copy()
    target.parent = None
    target.matrix_world = rig.matrix_world.copy()
    scene.collection.objects.link(target)
    target.name = "Surface transfer"
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    scene.collection.children.unlink(reference)
    with bpy.data.libraries.load(str(source)) as (src, dst):
        dst.objects = [
            n for n in src.objects if n.startswith("chinese-woman-in-casual-clothes")
        ]
    obj = next(o for o in dst.objects if o.type == "MESH")
    col = bpy.data.collections.new("Transferred")
    for o in dst.objects:
        col.objects.link(o)
    col.objects.link(target)
    scene.collection.objects.unlink(target)
    scale = CAST["A"].height / 1.64
    obj.location = (0, 0, obj.location.z * scale)
    obj.scale *= scale
    obj.rotation_euler = (0, 0, 0)
    scene.collection.children.link(col)
    bpy.context.view_layer.update()
    groups = {b.name: obj.vertex_groups.new(name=b.name) for b in target.pose.bones}
    for v in obj.data.vertices:
        weights = defaultdict(float)
        for _, i, d in tree.find_n(obj.matrix_world @ v.co, 6):
            for name, w in samples[i][1]:
                weights[name] += w / (0.00001 + d * d)
        total = sum(weights.values())
        for name, w in weights.items():
            groups[name].add([v.index], w / total, "REPLACE")
    mod = obj.modifiers.new("Transferred weights", "ARMATURE")
    mod.object = target
    obj.modifiers.move(len(obj.modifiers) - 1, 0)
    scene.collection.children.unlink(col)
    return col, target
