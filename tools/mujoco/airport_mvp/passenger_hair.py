"""Surface-guided fibre bundles over the traveller's long hair."""

import math
import random

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from passenger_knit import smooth


def drape_ends(bvh, strand):
    # Adjacent strands share a bend, but split unevenly at the sweater.
    from math import sin, tau

    rng = random.Random(225)
    for side, count in [(1, 39), (-1, 17)]:
        n = Vector((0, side, 0))
        for group in range(count):
            u = (group + rng.uniform(0.12, 0.88)) / count
            angle = rng.uniform(0, tau)
            if side > 0:
                x0 = (u - 0.5) * 0.186
                x1 = (u - 0.5) * 0.217
                end = 1.177 + 0.155 * (u - 0.5) ** 2 + 0.005 * sin(25 * u)
            else:
                x0 = -0.083 + (u - 0.5) * 0.051
                x1 = -0.08 + (u - 0.5) * 0.081
                end = 1.133 + 0.154 * (u - 0.5) ** 2 + 0.006 * sin(21 * u)
            end += rng.uniform(-0.010, 0.016)
            amp = rng.uniform(0.003, 0.009)
            depth = rng.uniform(0.003, 0.009)
            swing = rng.uniform(-0.009, 0.009)
            for _ in range(rng.randrange(26, 70)):
                spread = rng.gauss(0, 0.004)
                curl = rng.gauss(0, 0.0019)
                start = rng.uniform(1.375, 1.482)
                finish = end + rng.gauss(0, 0.012)
                rise = depth + rng.uniform(-0.002, 0.002)
                pts = []
                for i in range(35):
                    t = i / 34
                    z = start + t * (finish - start)
                    a = smooth(z, 1.39, 1.23)
                    x = x0 + (x1 - x0) * a + spread * (1 - 0.35 * t) + curl * t * t
                    x += (
                        amp * sin(angle + 22 * z) * t
                        + swing * t**3
                        + 0.007 * sin(31 * z + 4 * u) * t**2
                    )
                    p = bvh.ray_cast((x, side * 0.32, z), -n, 0.31)[0]
                    if p is None or (pts and abs(p.y - pts[-1][0].y) > 0.024):
                        break
                    lift = (
                        rise * (1 + 0.22 * sin(5 * t + angle)) * min(t * 5, 1) - 0.00065
                    )
                    pts.append((p + n * lift, n))
                if len(pts) == 35:
                    strand(pts, rng.uniform(0.000060, 0.000115))


def temple_locks(bvh, strand):
    # Guide positions in the fitted portrait frame, in millimetres.
    # A ray from the side hits the shoulder before reaching the hanging tips.
    rng = random.Random(822)
    routes = [
        (
            98,
            ((79, -47, 1555), (91, -43, 1522), (80, -47, 1485), (71, -42, 1463)),
            5.0,
            11,
        ),
        (
            21,
            ((75, -49, 1555), (92, -64, 1528), (68, -64, 1494), (62, -50, 1458)),
            6,
            10,
        ),
        (
            100,
            ((86, -21, 1551), (114, -14, 1526), (105, -3, 1503), (95, 11, 1455)),
            5,
            18,
        ),
        (
            181,
            ((82, -24, 1548), (117, -9, 1525), (107, 15, 1473), (97, -5, 1407)),
            7,
            14,
        ),
        (296, ((83, 5, 1533), (110, 17, 1496), (108, 16, 1458), (77, 7, 1385)), 9, 11),
        (470, ((85, 16, 1530), (125, 26, 1486), (96, 76, 1412), (124, 83, 1364)), 9, 8),
    ]
    for count, controls, width, fray in routes:
        root, c1, c2, tip = map(Vector, controls)
        for i in range(count):
            if i % 9 == 0:
                arc = Vector(
                    (rng.uniform(-2, 3), rng.gauss(0, width), rng.gauss(0, fray))
                )
                wave = rng.uniform(1, 5)
                phi = rng.uniform(0, math.tau)
            offset = arc + Vector(
                (rng.gauss(0, 1.5), rng.gauss(0, 1.4), rng.gauss(0, fray * 0.6))
            )
            start = root + Vector(
                (rng.gauss(-1, 1.3), rng.gauss(0, 5.0), rng.gauss(0, 3))
            )
            pts = []
            for j in range(24):
                t = j / 23
                u = 1 - t
                p = start * u**3 + 3 * c1 * t * u**2 + 3 * c2 * u * t**2 + tip * t**3
                p += (
                    offset * t**0.7
                    + Vector((0, 1, 0)) * wave * math.sin(phi + t * 8) * t
                )
                p *= 0.001
                # Below the lobe the head and sweater turn in different
                # directions. Keep the loose ends near the neck silhouette.
                if p.z < 1.462:
                    near, _, _, gap = bvh.find_nearest(p)
                    if gap > 0.011:
                        p = near.lerp(p, 0.011 / gap)
                pts.append((p, Vector((1, 0, 0))))
            strand(pts, rng.uniform(0.000034, 0.000070))


def shoulder_locks(bvh, strand):
    # Sweep bundles over the right clavicle. Following each triangle
    # directly leaves a kink where the underlying hair meets the sweater.
    rng = random.Random(9137)
    n = Vector((0, -1, 0))
    bundles = 11
    samples = 38
    for k in range(bundles):
        u = (k + rng.uniform(0.15, 0.85)) / bundles
        top = -0.091 + 0.031 * u
        end = -0.121 + 0.083 * u
        height = 1.132 + 0.19 * (u - 0.54) ** 2 + rng.uniform(-0.015, 0.021)
        phase = rng.uniform(0, math.tau)
        wave = rng.uniform(0.004, 0.010)
        half = rng.uniform(0.005, 0.011)
        crest = rng.uniform(0.009, 0.012)
        tone = 0.005 + 0.055 * math.sin(1.94 * k + 0.2) ** 6
        for _ in range(89):
            offset = rng.uniform(-1, 1)
            start = rng.uniform(1.428, 1.472)
            stop = max(1.125, height + 0.016 * offset**2 + rng.gauss(0, 0.009))
            drift = rng.gauss(0, 0.002)
            radius = crest * (1 - 0.22 * offset**2) + rng.gauss(0, 0.0006)
            hits = []
            for i in range(samples):
                t = i / (samples - 1)
                a = smooth(t, 0.08, 0.73)
                spread = half * (0.5 + 0.65 * math.sin(math.pi * t) - 0.28 * t)
                x = top + (end - top) * a + offset * spread
                x += wave * math.sin(phase + 7 * t) * min(1, 2 * t) + drift * t
                z = start + (stop - start) * t
                if x > -0.044 and z > 1.34:
                    break
                p = bvh.ray_cast((x, -0.32, z), -n, 0.31)[0]
                if p is None or (hits and abs(p.y - hits[-1].y) > 0.018):
                    break
                hits.append(p)
            if len(hits) < samples:
                continue
            points = []
            for i, p in enumerate(hits):
                a, b = hits[max(0, i - 1)], hits[min(samples - 1, i + 1)]
                lift = radius * smooth(i, 0, 10) - 0.0006
                q = p.copy()
                q.y = (
                    min(p.y, (a.y + 2 * p.y + b.y) / 4)
                    - lift
                    - 0.0025 * smooth(p.z, 1.17, 1.13)
                )
                points.append((q, n))
            strand(
                points, rng.uniform(0.000078, 0.000133), tone * (1 - 0.32 * offset**2)
            )


def add_locks(col, rig, body):
    rng = random.Random(105)
    mesh = body.data
    bvh = BVHTree.FromPolygons(
        [v.co for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons]
    )
    vertices, edges, radii, pigment = [], [], [], []
    blends = {}
    flyaways = random.Random(184)

    shade = random.Random(769)

    def strand(points, width, tone=None):
        pigment.extend(
            [tone if tone is not None else shade.uniform(0.0025, 0.013)] * len(points)
        )
        # Vary the spring and taper of shorter hairs independently of the
        # bundle layout so tuning them cannot shift the part or the sideburns.
        loose = len(points) > 24 and flyaways.random() < 0.075
        phase = flyaways.uniform(0, math.tau)
        arc = 0
        if loose and points[0][0].z > 1.5:
            arc = 0.0045 + 0.003 * math.cos(phase)
            width = max(width, 0.000105)
        for i, (point, normal) in enumerate(points):
            t = i / (len(points) - 1)
            if loose:
                lift = math.sin(math.pi * t) ** 0.8
                drift = Vector((normal.y, -normal.x, 0))
                point = point + lift * (
                    normal * (0.0045 + arc * (0.60 + 0.4 * math.sin(phase + 9 * t)))
                    + drift * (0.0035 + arc * 0.6) * math.sin(phase + 9 * t)
                )
            # A few thicker guide strands support coverage at patrol distance.
            radii.append(width * 0.56 * max(0.02, 1 - t**3.15))
            k = len(vertices)
            vertices.append(point)
            if i:
                edges.append((k - 1, k))
            a = min(1, max(0, (point.z - 1.309) / 0.125))
            blends.setdefault(round(100 * a * a * (3 - 2 * a)), []).append(k)

    # Angles are measured from the nape. The right lock falls forward, the
    # opposite one stays behind the ear. Their tips end at different heights.
    for section, groups in [("back", 116), ("front", 44)]:
        for g in range(groups):
            u = (g + rng.random()) / groups
            phase = rng.uniform(-math.pi, math.pi)
            end = (
                1.196 + abs(u - 0.5) * 0.081
                if section == "back"
                else 1.141 + abs(u - 0.5) * 0.12
            )
            end += (
                rng.uniform(-0.015, 0.016)
                + 0.012 * math.sin(31 * u)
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
                finish = end + rng.uniform(-0.020, 0.024)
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
                        rng.uniform(0.000105, 0.000175)
                        if j == 1
                        else rng.uniform(0.000049, 0.000105),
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
                    rng.uniform(0.000105, 0.000158)
                    if breadth
                    else rng.uniform(0.000046, 0.000098),
                )
    # The part is a line on top of the scalp. Fan locks away from it
    # before they turn down into the longer temple and nape sections.
    pivot = Vector((0, -0.004, 1.526))
    for sign in (-1, 1):
        for g in range(100):
            phi0 = -1.06 + 1.51 * (g + rng.random()) / 100
            phase = rng.uniform(0, math.tau)
            lift = rng.uniform(0.001, 0.0058)
            sweep = rng.uniform(1.34, 1.74)
            for strand_id in range(7):
                phi = phi0 + rng.gauss(0, 0.018)
                start = rng.uniform(-0.028, 0.038)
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
                    width = (
                        0.00012 if strand_id == 1 else rng.uniform(0.000042, 0.000084)
                    )
                    strand(pts, width)
    # The furthest edge of the lock shifts outwards as it crosses the
    # collarbone. Vertical rays from the temple miss the outer half.
    for group in range(76):
        u = (group + rng.random()) / 76
        phase = rng.uniform(0, math.tau)
        outer = -0.087 - 0.046 * u
        fall = 1.148 + 0.063 * u + 0.009 * math.sin(22 * u)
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
                    rng.uniform(0.000115, 0.000165)
                    if thread == 1
                    else rng.uniform(0.00005, 0.0001),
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
                strand(pts, rng.uniform(0.000034, 0.000067))
    drape_ends(bvh, strand)
    start_temple = len(vertices)
    temple_locks(bvh, strand)
    temple_ids = range(start_temple, len(vertices))
    start_shoulder = len(vertices)
    shoulder_locks(bvh, strand)
    data = bpy.data.meshes.new("Hair guides")
    data.from_pydata(vertices, edges, [])
    data.update()
    data.attributes.new("Fibre radius", "FLOAT", "POINT").data.foreach_set(
        "value", radii
    )
    data.attributes.new("Lock reflectance", "FLOAT", "POINT").data.foreach_set(
        "value", pigment
    )
    hair = bpy.data.objects.new("Traveller.locks", data)
    col.objects.link(hair)
    head = hair.vertex_groups.new(name="head")
    spine = hair.vertex_groups.new(name="spine_03")
    for blend, ids in blends.items():
        if blend:
            head.add(ids, blend / 100, "REPLACE")
        if blend < 100:
            spine.add(ids, 1 - blend / 100, "REPLACE")
    hair.vertex_groups.new(name="Temple locks").add(list(temple_ids), 1, "REPLACE")
    hair.vertex_groups.new(name="Shoulder locks").add(
        list(range(start_shoulder, len(vertices))), 1, "REPLACE"
    )
    mod = hair.modifiers.new("Traveller", "ARMATURE")
    mod.object = rig
    mod.use_deform_preserve_volume = True
    shade_locks(render_fibres(hair))
    return hair


def shade_locks(material):
    # Lower melanin alone turns backlit hair brown. Direct reflectance
    # keeps the colour variation subtle across the black bundles.
    tree = material.node_tree
    bs = next(n for n in tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    bs.parametrization = "COLOR"
    bs.inputs["Roughness"].default_value = 0.226
    bs.inputs["Radial Roughness"].default_value = 0.32
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Lock reflectance"
    tint = tree.nodes.new("ShaderNodeVectorMath")
    tint.operation = "MULTIPLY"
    tint.inputs[1].default_value = (1, 0.87, 0.8)
    tree.links.new(attr.outputs["Fac"], tint.inputs[0])
    tree.links.new(tint.outputs[0], bs.inputs["Color"])


def render_fibres(guides, name="Traveller.fibres"):
    mat = bpy.data.materials.new("Dark hair")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    bs = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    bs.model = "CHIANG"
    bs.parametrization = "MELANIN"
    for socket, value in [
        ("Melanin", 0.962),
        ("Melanin Redness", 0.04),
        ("Roughness", 0.285),
        ("Radial Roughness", 0.414),
        ("Random Color", 0.046),
        ("Random Roughness", 0.31),
    ]:
        bs.inputs[socket].default_value = value
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(bs.outputs[0], out.inputs[0])
    # Cycles ignores a curves-only result on the mesh object in Blender 5.1.
    # A Curves object reads the deformed wire guides in their local frame.
    hair = bpy.data.objects.new(name, bpy.data.hair_curves.new("Hair"))
    guides.users_collection[0].objects.link(hair)
    hair.parent = guides
    hair.data.materials.append(mat)
    m = hair.modifiers.new("Fibre curves", "NODES")
    g = bpy.data.node_groups.new("Fibre curves", "GeometryNodeTree")
    m.node_group = g
    for io in ("INPUT", "OUTPUT"):
        g.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    node = g.nodes.new
    link = g.links.new
    src = node("GeometryNodeObjectInfo")
    src.inputs["Object"].default_value = guides
    convert = node("GeometryNodeMeshToCurve")
    attr = node("GeometryNodeInputNamedAttribute")
    attr.data_type = "FLOAT"
    attr.inputs["Name"].default_value = "Fibre radius"
    radius = node("GeometryNodeSetCurveRadius")
    smooth = node("GeometryNodeCurveSplineType")
    smooth.spline_type = "CATMULL_ROM"
    res = node("GeometryNodeSetSplineResolution")
    res.inputs["Resolution"].default_value = 2
    assign = node("GeometryNodeSetMaterial")
    assign.inputs["Material"].default_value = mat
    end = node("NodeGroupOutput")
    pipeline = [src, convert, radius, smooth, res, assign, end]
    for i, n in enumerate(pipeline):
        n.location = (i * 200, 0)
        if i == 1:
            link(src.outputs["Geometry"], n.inputs[0])
        elif i:
            link(pipeline[i - 1].outputs[0], n.inputs[0])
    attr.location = (190, -220)
    link(attr.outputs["Attribute"], radius.inputs["Radius"])
    return mat
