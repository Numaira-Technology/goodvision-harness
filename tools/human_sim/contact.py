"""Lowest skin of each body part in cm above the floor.

blender -b ACTOR.blend --python contact.py
"""

import bpy
import numpy as np

PARTS = {
    "handL": ("L Hand", "L Finger"), "handR": ("R Hand", "R Finger"),
    "elbow": ("L Forearm", "R Forearm"), "chest": ("Spine1", "Spine2"),
    "belly": ("Pelvis", "Spine"), "thigh": ("Thigh",), "shin": ("Calf",),
    "footL": ("L Foot", "L Toe"), "footR": ("R Foot", "R Toe"), "head": ("Head",),
}  # fmt: skip
scene = bpy.context.scene
body = next(o for o in scene.objects if o.type == "MESH")
names = [g.name.removeprefix("Bip01 ") for g in body.vertex_groups]
main = np.array(
    [
        max(v.groups, key=lambda g: g.weight).group if v.groups else -1
        for v in body.data.vertices
    ]
)


def member(name, keys):
    exact = "Spine" in keys and name == "Spine"
    return exact or any(k in name for k in keys if k != "Spine")


masks = {
    p: np.isin(main, [i for i, n in enumerate(names) if member(n, k)])
    for p, k in PARTS.items()
}
print("FRAME", *(f"{p:>6}" for p in PARTS))
for i in range(0, scene.frame_end + 1, 3):
    scene.frame_set(i)
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    xyz = np.empty(len(mesh.data.vertices) * 3, np.float32)
    mesh.data.vertices.foreach_get("co", xyz)
    m = np.array(mesh.matrix_world)
    z = (xyz.reshape(-1, 3) @ m[2, :3] + m[2, 3]) * 100
    print("FRAME", *(f"{z[k].min():6.0f}" for k in masks.values()), i)
