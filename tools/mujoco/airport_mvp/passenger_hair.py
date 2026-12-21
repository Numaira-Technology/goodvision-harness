"""Surface-guided fibre bundles over the traveller's long hair."""

import math
import random

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def add_locks(col, rig, body):
    rng = random.Random(105)
    mesh = body.data
    bvh = BVHTree.FromPolygons(
        [v.co for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons]
    )
    vertices, faces, colors = [], [], []
    blends = {}

    def strand(points, width, tone):
        # Keep the same spine/head blend as the hair volume under the fibres.
        # Rigid parenting pulls the ends away from the shirt on head turns.
        for i, (point, normal) in enumerate(points):
            t = i / (len(points) - 1)
            rad = width * max(0.015, 1 - t**3.4)
            depth = min(rad, 0.00021)
            tangent = Vector((normal.y, -normal.x, 0))
            k = len(vertices)
            for angle in (0, math.tau / 3, 2 * math.tau / 3):
                vertices.append(
                    point
                    + (
                        depth * normal * math.cos(angle)
                        + rad * tangent * math.sin(angle)
                    )
                )
            a = min(1, max(0, (point.z - 1.309) / 0.125))
            blends.setdefault(round(100 * a * a * (3 - 2 * a)), []).extend(
                range(k, k + 3)
            )
            if i:
                for j in range(3):
                    m, n = k + j, k + (j + 1) % 3
                    faces.append((m - 3, n - 3, n, m))
                    colors.append(tone)

    # Angles are measured from the nape. The right lock falls forward, the
    # opposite one stays behind the ear. Their tips end at different heights.
    for section, groups in [("back", 116), ("front", 44)]:
        for g in range(groups):
            u = (g + rng.random()) / groups
            phase = rng.uniform(-math.pi, math.pi)
            end = (
                1.18 + abs(u - 0.5) * 0.099
                if section == "back"
                else 1.141 + abs(u - 0.5) * 0.12
            )
            end += (
                rng.uniform(-0.015, 0.016)
                + 0.019 * math.sin(31 * u)
                + 0.006 * math.cos(u * 77)
            )
            wave = rng.uniform(0.006, 0.015)
            for j in range(13):
                fly = j == 0 and g % 3 == 0
                lift = (
                    rng.uniform(0.002, 0.007) if not fly else rng.uniform(0.006, 0.013)
                )
                drift = rng.uniform(-0.008, 0.008)
                start = rng.uniform(1.52, 1.60)
                finish = end + rng.uniform(-0.016, 0.021)
                if j == 1:
                    finish += 0.012
                off = rng.gauss(0, 0.0024)
                pts = []
                for i in range(35):
                    t = i / 34
                    z = start + (finish - start) * t
                    wiggle = math.sin(phase + t * 7.3)
                    delta = (
                        off
                        + drift * t
                        + wave * wiggle * t
                        + 0.002 * math.cos(phase * 0.7 + t * 10)
                    )
                    if section == "back":
                        x = (u - 0.5) * (0.127 + 0.105 * t) + delta
                        normal = Vector((0, 1, 0))
                        origin = Vector((x, 0.32, z))
                    else:
                        x = (
                            -0.073
                            + (u - 0.5) * (0.031 + 0.047 * t)
                            + delta
                            - 0.006 * math.sin(2 * math.pi * t)
                        )
                        normal = Vector((0, -1, 0))
                        origin = Vector((x, -0.32, z))
                    hit = bvh.ray_cast(origin, -normal, 0.32)[0]
                    if hit is None or (pts and (hit - pts[-1][0]).length > 0.029):
                        break
                    offset = lift * math.sin(t * 2.23) ** 0.8 - 0.0008
                    pts.append((hit + normal * offset, normal))
                if len(pts) >= 12:
                    strand(
                        pts,
                        rng.uniform(0.00083, 0.0021)
                        if j == 1
                        else rng.uniform(0.000077, 0.000135),
                        rng.choices([0, 1, 2], weights=[5, 4, 1])[0],
                    )
    # Sweep around the skull. The projecting ear on the left stays exposed.
    # Below the shoulder, route strands to the nape or across the right clavicle.
    for group in range(312):
        azimuth = math.radians(-135 + (group + rng.random()) * 221 / 176)
        cross = group >= 176
        if cross:
            temple = group < 247
            azimuth = math.radians(
                rng.uniform(86, 143) if temple else rng.uniform(-122, -71)
            )
        front = azimuth < math.radians(-91)
        root = rng.uniform(1.607, 1.636)
        dest = (math.radians(-127) + 0.36 * (azimuth + 2)) if front else 0.53 * azimuth
        phase = rng.uniform(0, math.tau)
        volume = rng.uniform(0.0018, 0.0077)
        length = rng.uniform(1.265, 1.334) if not front else rng.uniform(1.243, 1.304)
        if cross:
            length = rng.uniform(1.344, 1.38)
            dest = rng.uniform(0.88, 1.42) if temple else rng.uniform(-2.17, -1.02)
        for thread in range(8):
            fly = thread == 0 and group % 4 == 0
            breadth = thread in (1, 2)
            lift = volume + rng.uniform(-0.002, 0.0015) if not fly else 0.012
            a = azimuth + rng.gauss(0, 0.024)
            drift = rng.gauss(0, 0.035 if not fly else 0.1)
            end = length + rng.uniform(-0.013, 0.013)
            pts = []
            for i in range(36):
                t = i / 35
                z = root + t * (end - root)
                bend = max(0, min(1, (1.495 - z) / 0.155))
                angle = a + (dest - azimuth) * (bend * bend * (3 - 2 * bend))
                angle += (
                    0.046 * math.sin(phase + 7 * t)
                    + drift * t
                    + 0.015 * math.sin(t * 14 + phase)
                )
                if cross:
                    mid = 1.515 if temple else -1.61
                    phase1 = min(1, t * 1.68) ** 1.1
                    phase2 = max(0, (t - 0.595) / 0.405)
                    angle = (
                        a
                        + (mid - azimuth) * phase1
                        + (dest - mid) * phase2
                        + drift * t
                        + 0.055 * math.sin(phase + 6 * t)
                    )
                normal = Vector((math.sin(angle), math.cos(angle), 0))
                origin = Vector((0, 0.012, z)) + normal * 0.32
                hit = bvh.ray_cast(origin, -normal, 0.32)[0]
                if hit is None or (pts and (hit - pts[-1][0]).length > 0.021):
                    break
                pad = (
                    math.sin(t * math.pi) ** 0.62
                    * (lift + 0.0018 * math.sin(phase + t * 11))
                    - 0.00065
                )
                pts.append((hit + normal * pad, normal))
            if len(pts) >= 14:
                strand(
                    pts,
                    rng.uniform(0.00032, 0.00103)
                    if breadth
                    else rng.uniform(0.000065, 0.00013),
                    rng.choices([0, 1, 2], weights=[4, 4, 2])[0],
                )
    # The part is a line on top of the scalp. Fan locks away from it
    # before they turn down into the longer temple and nape sections.
    pivot = Vector((0, -0.004, 1.526))
    for sign in (-1, 1):
        for g in range(100):
            phi0 = -1.032 + 1.51 * (g + rng.random()) / 100
            phase = rng.uniform(0, math.tau)
            lift = rng.uniform(0.001, 0.0037)
            sweep = rng.uniform(1.34, 1.74)
            for strand_id in range(7):
                phi = phi0 + rng.gauss(0, 0.018)
                start = rng.uniform(-0.057, 0.034)
                end = sweep + rng.gauss(0, 0.089)
                height = lift + rng.uniform(-0.00065, 0.00065)
                if strand_id == 0 and g % 3 == 0:
                    height *= 1.75
                pts = []
                for i in range(28):
                    t = i / 27
                    theta = start + (end - start) * t
                    p = phi + 0.47 * t * t + 0.027 * math.sin(phase + 7 * t)
                    n = Vector(
                        (
                            sign * math.sin(theta) * math.cos(p),
                            math.sin(p),
                            math.cos(theta) * math.cos(p),
                        )
                    )
                    hit = bvh.ray_cast(pivot + n * 0.24, -n, 0.22)[0]
                    if hit is None or hit.z < 1.48:
                        break
                    offset = height * math.sin(math.pi * t) ** 0.72 - 0.00013
                    pts.append((hit + offset * n, n))
                if len(pts) >= 12:
                    width = 0.00023 if strand_id == 1 else rng.uniform(0.00006, 0.00012)
                    strand(pts, width, rng.choices([0, 1, 2], weights=[5, 4, 1])[0])
    # The furthest edge of the lock shifts outwards as it crosses the
    # collarbone. Vertical rays from the temple miss the outer half.
    for group in range(76):
        u = (group + rng.random()) / 76
        phase = rng.uniform(0, math.tau)
        outer = -0.087 - 0.046 * u
        fall = 1.152 + 0.066 * u + 0.009 * math.sin(22 * u)
        for thread in range(9):
            pts = []
            offset = rng.gauss(0, 0.002)
            lift = rng.uniform(0.002, 0.006) if thread else rng.uniform(0.006, 0.009)
            start = rng.uniform(1.462, 1.514)
            end = fall + rng.uniform(-0.015, 0.014)
            for i in range(41):
                t = i / 40
                z = start + (end - start) * t
                a = max(0, min(1, (1.457 - z) / 0.23))
                x0 = -0.076 - 0.019 * u
                x = x0 + (outer - x0) * a * a * (3 - 2 * a)
                x += (
                    offset
                    + 0.003 * math.sin(phase + 6 * t)
                    + 0.002 * math.sin(12 * t + phase)
                )
                p, normal, _, _ = bvh.ray_cast((x, -0.32, z), (0, 1, 0), 0.31)
                if p is None or (pts and (p - pts[-1][0]).length > 0.026):
                    break
                n = Vector((min(0, normal.x) * 0.65, -1, 0)).normalized()
                pad = lift * math.sin(math.pi * t) ** 0.68 - 0.00045
                pts.append((p + n * pad, n))
            if len(pts) > 28:
                strand(
                    pts,
                    rng.uniform(0.00045, 0.00089)
                    if thread == 1
                    else rng.uniform(0.00007, 0.00014),
                    rng.choices([0, 1, 2], weights=[5, 4, 1])[0],
                )
    # Short sideburns follow the skin in front of the exposed ear.
    for _group in range(22):
        start = rng.uniform(-0.067, -0.049)
        stop = rng.uniform(-0.045, -0.032)
        length = rng.uniform(0.033, 0.058)
        for _thread in range(6):
            pts = []
            drift = rng.gauss(0, 0.0018)
            lift = rng.uniform(0.0003, 0.0015)
            for i in range(21):
                t = i / 20
                y = start + (stop - start) * t * (2 - t) + drift * t
                z = 1.549 - length * t
                p, normal, _, _ = bvh.ray_cast((0.2, y, z), (-1, 0, 0), 0.17)
                if p is None:
                    break
                pts.append(
                    (p + normal * (lift * math.sin(t * math.pi) - 0.0001), normal)
                )
            if len(pts) > 14:
                strand(pts, rng.uniform(0.000045, 0.000095), rng.choice((0, 0, 1)))
    data = bpy.data.meshes.new("Shoulder strands")
    data.from_pydata(vertices, [], faces)
    data.update()
    # Local U runs along each strand. Blender derives the anisotropy
    # tangent after skinning, including where the tips rest on the chest.
    flow = data.uv_layers.new(name="Strand direction")
    quads = np.tile(np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.float32), len(faces))
    flow.data.foreach_set("uv", quads)
    for idx, shade in enumerate([0.008, 0.016, 0.029]):
        material = bpy.data.materials.new(f"Hair fibre {idx}")
        material.use_nodes = True
        bs = material.node_tree.nodes["Principled BSDF"]
        bs.inputs[0].default_value = (shade, shade * 0.76, shade * 0.66, 1)
        bs.inputs["Roughness"].default_value = 0.425
        bs.inputs["Specular IOR Level"].default_value = 0.28
        bs.inputs["Anisotropic"].default_value = 0.62
        tangent = material.node_tree.nodes.new("ShaderNodeTangent")
        tangent.direction_type = "UV_MAP"
        tangent.uv_map = flow.name
        material.node_tree.links.new(tangent.outputs[0], bs.inputs["Tangent"])
        data.materials.append(material)
    data.polygons.foreach_set("material_index", colors)
    data.polygons.foreach_set("use_smooth", [True] * len(colors))
    hair = bpy.data.objects.new("Traveller.locks", data)
    col.objects.link(hair)
    head = hair.vertex_groups.new(name="head")
    spine = hair.vertex_groups.new(name="spine_03")
    for blend, ids in blends.items():
        if blend:
            head.add(ids, blend / 100, "REPLACE")
        if blend < 100:
            spine.add(ids, 1 - blend / 100, "REPLACE")
    mod = hair.modifiers.new("Traveller", "ARMATURE")
    mod.object = rig
    mod.use_deform_preserve_volume = True
    return hair
