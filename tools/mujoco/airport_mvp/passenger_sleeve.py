"""Left grip for the mirrored HSR0028-Body-052 reader in F-phone.
The captured forearm joins the shirt at the waist. Replace it before
skinning so a phone lift cannot pull the shirt away from the pelvis.
"""

import bmesh
import bpy
import numpy as np
from mathutils import Matrix


def pose_reader(rig):
    bone = rig.pose.bones["lowerarm_l"]
    bone.matrix = Matrix.Translation((-0.035, 0.089, -0.012)) @ bone.matrix
    bpy.context.view_layer.update()
    wrist = rig.pose.bones["hand_l"]
    pivot = wrist.head.copy()
    change = (
        Matrix.Translation(pivot)
        @ Matrix.Rotation(-0.23, 4, "Z")
        @ Matrix.Rotation(0.24, 4, "X")
        @ Matrix.Translation(-pivot)
    )
    wrist.matrix = change @ wrist.matrix
    bpy.context.view_layer.update()


def trim_grip(mesh, target):
    x, y, z = target.T
    cut = (y < -0.119) & (z > 1.026) & (z < 1.229) & (x > -0.068)
    cut |= (
        (x > 0.022) & (y < -0.034) & (z < 1.128) & (z > 1.002) & (x > 0.13 + y * 0.89)
    )
    cut |= (x > 0.046) & (y < 0.043) & (z < 1.064)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.delete(
            bm, geom=[v for v in bm.verts if cut[v.index]], context="VERTS"
        )
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()


def add_sleeve(rig, materials, attach_posed):
    segments, cuff_end = 56, -0.219

    # Rig-local metres (y, x, z, horizontal radius, vertical radius).
    # The last section sits inside the scanned upper arm.
    keys = np.array(
        [
            (-0.254, 0.0820, 1.1320, 0.034, 0.037),
            (-0.219, 0.0900, 1.1219, 0.034, 0.037),
            (-0.195, 0.0955, 1.1149, 0.043, 0.049),
            (-0.130, 0.1104, 1.0960, 0.044, 0.051),
            (-0.060, 0.1264, 1.0760, 0.046, 0.054),
            (-0.005, 0.1390, 1.0600, 0.049, 0.060),
            (0.030, 0.1340, 1.0660, 0.047, 0.056),
            (0.056, 0.1240, 1.0780, 0.040, 0.046),
        ]
    )
    key_y, key_values = keys[:, 0], keys[:, 1:]
    tangents = np.gradient(key_values, key_y, axis=0)

    def spline(y):
        i = np.clip(np.searchsorted(key_y, y, side="right") - 1, 0, len(key_y) - 2)
        h = (key_y[i + 1] - key_y[i])[:, None]
        t = (y - key_y[i])[:, None] / h
        return (
            (2 * t**3 - 3 * t**2 + 1) * key_values[i]
            + (t**3 - 2 * t**2 + t) * h * tangents[i]
            + (3 * t**2 - 2 * t**3) * key_values[i + 1]
            + (t**3 - t**2) * h * tangents[i + 1]
        )

    # Return inside the hand rim so a low camera cannot see through the cuff.
    lip = np.array(
        [
            (-0.2320, 0.0120, 0.0120),
            (-0.2360, 0.0240, 0.0260),
            (-0.2460, 0.0310, 0.0340),
            (-0.2535, 0.0322, 0.0352),
            (-0.2548, 0.0332, 0.0362),
        ]
    )
    cuff_y = np.linspace(-0.254, cuff_end, 15)
    sleeve_y = np.linspace(cuff_end, 0.056, 101)[1:]
    ring_y = np.concatenate([lip[:, 0], cuff_y, sleeve_y])

    center = spline(ring_y)[:, :2]
    radii = spline(np.maximum(ring_y, cuff_end))[:, 2:]
    radii[: len(lip)] = lip[:, 1:]

    y = ring_y[:, None]
    theta = np.arange(segments) * 2 * np.pi / segments
    angle = theta + 0.12 * np.sin(9 * (np.maximum(y, cuff_end) - cuff_end))

    # Repeat the same folds across exports and preserve the stripe layout.
    rng = np.random.default_rng(47)
    forearm_folds = rng.uniform(
        [0.0, -0.195, -0.022, 0.006, 0.5, 0.0020],
        [2 * np.pi, -0.030, 0.022, 0.012, 1.1, 0.0045],
        (18, 6),
    )
    elbow_folds = rng.uniform(
        [0.9, -0.055, -0.014, 0.006, 0.7, 0.0030],
        [2.3, 0.025, 0.014, 0.010, 1.2, 0.0060],
        (8, 6),
    )

    relief = 0.0025 * np.sin(2 * angle + 23 * y + 0.4) + 0.0018 * np.sin(
        3 * angle - 41 * y + 1.3
    )
    for a0, y0, slope, width, span, amplitude in np.vstack(
        [forearm_folds, elbow_folds]
    ):
        da = (angle - a0 + np.pi) % (2 * np.pi) - np.pi
        d = (y - y0 - slope * da) / width
        ridge = np.exp(-(d**2)) - 0.5 * np.exp(-((d - 1.6) ** 2))
        relief += amplitude * np.exp(-((da / span) ** 2)) * ridge

    relief += (
        0.0022
        * np.sin(9 * angle + 1.1 * np.sin(2 * angle))
        * (0.6 + 0.4 * np.sin(2 * angle + 0.7))
        * np.exp(-(((y + 0.205) / 0.022) ** 2))
    )

    looseness = np.interp(y, [cuff_end, -0.200, 0.025, 0.056], [0, 1, 1, 0.2])
    relief = 0.010 * np.tanh(relief / 0.006) * looseness
    seam = np.exp(-(((y - cuff_end) / 0.003) ** 2))
    seam[: len(lip)] = 0
    relief -= 0.0015 * seam

    wobble = 1 + 0.020 * np.sin(2 * angle + 0.6) + 0.015 * np.sin(3 * angle + 1.9)
    x = center[:, :1] + (radii[:, :1] * wobble + relief) * np.cos(angle)
    z = center[:, 1:] + (radii[:, 1:] * wobble + relief) * np.sin(angle)
    z -= 0.003 * looseness * (1 - np.sin(angle))
    vertices = np.stack(
        [x, y + 0.24 * (z - center[:, 1:]) - 0.16 * (x - center[:, :1]), z], axis=-1
    ).reshape(-1, 3)

    ring_count = len(ring_y)
    faces = [
        (
            i * segments + j,
            (i + 1) * segments + j,
            (i + 1) * segments + (j + 1) % segments,
            i * segments + (j + 1) % segments,
        )
        for i in range(ring_count - 1)
        for j in range(segments)
    ]

    white, navy, pink = range(3)
    sleeve_pattern = [navy, navy, white, white, white, pink, white, white]
    cuff_pattern = [white] * 2 + [navy] * 4 + [white] * 2 + [pink] * 2 + [white] * 4
    cuff_start = len(lip)
    sleeve_start = cuff_start + len(cuff_pattern)
    material_index = np.zeros((ring_count - 1, segments), dtype=np.int32)
    material_index[cuff_start:sleeve_start] = np.array(cuff_pattern)[:, None]
    material_index[sleeve_start:] = np.tile(
        sleeve_pattern, segments // len(sleeve_pattern)
    )

    mesh = bpy.data.meshes.new("Traveller.sleeve")
    mesh.from_pydata(vertices.tolist(), [], faces)
    for material in materials:
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", material_index.ravel())
    mesh.shade_smooth()
    mesh.update()

    obj = bpy.data.objects.new("Traveller.sleeve", mesh)
    rig.users_collection[0].objects.link(obj)

    w = np.interp(vertices[:, 1], [-0.145, -0.01], [1.0, 0.0])
    attach_posed(obj, rig, {"lowerarm_l": w, "spine_03": 1 - w})
    return obj
