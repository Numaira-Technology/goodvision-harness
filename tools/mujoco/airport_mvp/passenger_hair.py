"""Surface-guided fibre bundles over the traveller's long hair."""

import math
import random

import bpy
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
    for section, groups in [("back", 116), ("front", 44), ("side", 26)]:
        for g in range(groups):
            u = (g + rng.random()) / groups
            phase = rng.uniform(-math.pi, math.pi)
            end = (
                1.18 + abs(u - 0.5) * 0.099
                if section == "back"
                else 1.141 + abs(u - 0.5) * 0.12
            )
            if section == "side":
                end = 1.371 + rng.uniform(-0.013, 0.027)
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
                if j == 1 and section != "side":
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
                    elif section == "front":
                        x = (
                            -0.073
                            + (u - 0.5) * (0.031 + 0.047 * t)
                            + delta
                            - 0.006 * math.sin(2 * math.pi * t)
                        )
                        normal = Vector((0, -1, 0))
                        origin = Vector((x, -0.32, z))
                    else:
                        side = -1 if g % 2 else 1
                        y = 0.01 + 0.11 * (u - 0.5) + delta + 0.046 * t
                        if side > 0:
                            y += 0.034
                        normal = Vector((side, 0, 0))
                        origin = Vector((side * 0.32, y, z))
                    hit = bvh.ray_cast(origin, -normal, 0.32)[0]
                    if hit is None or (pts and (hit - pts[-1][0]).length > 0.029):
                        break
                    offset = lift * math.sin(t * 2.23) ** 0.8 - 0.0008
                    pts.append((hit + normal * offset, normal))
                if len(pts) >= 12:
                    strand(
                        pts,
                        rng.uniform(0.00083, 0.0021)
                        if j == 1 and section != "side"
                        else rng.uniform(0.000077, 0.000135),
                        rng.choices([0, 1, 2], weights=[5, 4, 1])[0],
                    )
    data = bpy.data.meshes.new("Shoulder strands")
    data.from_pydata(vertices, [], faces)
    data.update()
    for idx, shade in enumerate([0.006, 0.013, 0.023]):
        material = bpy.data.materials.new(f"Hair fibre {idx}")
        material.use_nodes = True
        bs = material.node_tree.nodes["Principled BSDF"]
        bs.inputs[0].default_value = (shade, shade * 0.76, shade * 0.66, 1)
        bs.inputs["Roughness"].default_value = 0.39
        bs.inputs["Specular IOR Level"].default_value = 0.32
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
