"""Low-top trainers in the fitted passenger's foot frames."""

from itertools import pairwise
from math import atan2, cos, pi, sin, sqrt

import bmesh
import bpy
from mathutils import Matrix, Vector
from passenger_knit import smooth

# Last sections in mm: heelward coordinate, centreline, half width, upper height.
LAST = (
    (-160, 84, 3.8, 35),
    (-158, 84, 15, 40),
    (-153, 85, 26, 46),
    (-144, 85, 36, 52),
    (-128, 85, 46, 57),
    (-104, 85, 51, 60),
    (-80, 84, 52, 65),
    (-53, 84, 50, 76),
    (-25, 82, 46, 91),
    (3, 79, 43, 103),
    (34, 77, 44, 112),
    (66, 76, 45, 106),
    (88, 76, 40, 100),
    (102, 76, 29, 96),
    (109, 76, 15, 91),
    (111, 76, 3.8, 85),
)


def section(y):
    i = next((i for i in range(len(LAST) - 1) if y <= LAST[i + 1][0]), len(LAST) - 2)
    a, b = LAST[i : i + 2]
    t = (y - a[0]) / (b[0] - a[0])

    def cubic(k):
        p, q = LAST[max(0, i - 1)], LAST[min(i + 2, len(LAST) - 1)]
        da = (b[k] - p[k]) / (b[0] - p[0])
        db = (q[k] - a[k]) / (q[0] - a[0])
        return (
            a[k]
            + (b[k] - a[k]) * (3 - 2 * t) * t * t
            + (b[0] - a[0]) * t * (1 - t) * ((1 - t) * da - t * db)
        )

    return cubic(1), cubic(2), cubic(3)


def lift(y):
    return 10 * smooth(y, -96, -166) + 3 * smooth(y, 78, 112)


def upper(y, u, offset=0):
    x, w, h = section(y)
    base = 22 + lift(y)
    return Vector(
        (
            x + (w - 3 + offset) * u,
            y,
            base
            + (h - base) * max(0, 1 - abs(u) ** 2.5) ** 0.46
            + offset * (1 - abs(u) ** 3),
        )
    )


def material(name, rgb, scale, roughness):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*rgb, 1)
    node = m.node_tree.nodes.new
    link = m.node_tree.links.new
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Roughness"].default_value = roughness
    tex = node("ShaderNodeTexCoord").outputs["Object"]
    grain = node("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = scale
    grain.inputs["Detail"].default_value = 3
    link(tex, grain.inputs["Vector"])
    bump = node("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.3
    bump.inputs["Distance"].default_value = 0.00029
    link(grain.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], bs.inputs["Normal"])
    if name in {"Canvas", "Suede", "Cord"}:
        bs.inputs["Sheen Weight"].default_value = 0.15
    elif name == "Leather":
        bs.inputs["Coat Weight"].default_value = 0.06
    elif name == "Eyelet":
        bs.inputs["Metallic"].default_value = 0.65
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    if name in {"Tread", "Midsole", "Suede", "Canvas"}:
        # Keep the marks fixed to the foot when the heel lifts. Stretch
        # the rubber scuffs along the sole, not up onto the uppers.
        rubber = name in {"Tread", "Midsole"}
        stretch = node("ShaderNodeVectorMath")
        stretch.operation = "MULTIPLY"
        link(tex, stretch.inputs[0])
        stretch.inputs[1].default_value = (50, 50, 490) if rubber else (92, 92, 92)
        wear = node("ShaderNodeTexNoise")
        wear.inputs["Scale"].default_value = 1
        link(stretch.outputs[0], wear.inputs["Vector"])
        ramp = node("ShaderNodeValToRGB")
        lo, hi = ramp.color_ramp.elements
        lo.position, hi.position = (0.53, 0.74) if rubber else (0.26, 0.72)
        lo.color = (*(v * (1 if rubber else 1.07) for v in rgb), 1)
        hi.color = (*(v * (0.74 if rubber else 0.91) for v in rgb), 1)
        link(wear.outputs["Fac"], ramp.inputs[0])
        link(ramp.outputs["Color"], bs.inputs["Base Color"])
    return m


def build_mesh():
    vs = []
    faces = []
    ids = []
    mats = [
        material(*p)
        for p in [
            ("Tread", (0.074, 0.061, 0.055), 800, 0.79),
            ("Midsole", (0.60, 0.557, 0.485), 980, 0.57),
            ("Piping", (0.269, 0.25, 0.224), 1400, 0.68),
            ("Canvas", (0.405, 0.39, 0.358), 1750, 0.84),
            ("Leather", (0.662, 0.634, 0.578), 720, 0.44),
            ("Cord", (0.81, 0.78, 0.705), 2100, 0.79),
            ("Eyelet", (0.12, 0.10, 0.08), 1300, 0.36),
            ("Suede", (0.365, 0.337, 0.304), 1400, 0.9),
            ("Topstitch", (0.70, 0.664, 0.59), 2100, 0.8),
        ]
    ]

    def grid(rows, mat, wrap=False, cap=False):
        start = len(vs)
        n = len(rows[0])
        for i, row in enumerate(rows):
            vs.extend(row)
            if i:
                for j in range(n if wrap else n - 1):
                    a = start + (i - 1) * n + j
                    b = start + (i - 1) * n + (j + 1) % n
                    faces.append((a, b, b + n, a + n))
                    ids.append(mat)
        if cap:
            faces.extend(
                (
                    tuple(range(start + n - 1, start - 1, -1)),
                    tuple(range(len(vs) - n, len(vs))),
                )
            )
            ids.extend([mat, mat])

    def tube(points, radius, mat, wide=1):
        axis = Vector((0, 0, 1))
        rows = []
        for i, p in enumerate(points):
            tangent = (
                points[min(len(points) - 1, i + 1)] - points[max(0, i - 1)]
            ).normalized()
            a = axis.cross(tangent).normalized()
            b = tangent.cross(a).normalized()
            rows.append(
                [
                    p + radius * (a * wide * cos(j * pi / 5) + b * sin(j * pi / 5))
                    for j in range(10)
                ]
            )
        grid(rows, mat, True, True)

    ys = [y + (q[0] - y) * j / 6 for (y, *_), q in pairwise(LAST) for j in range(6)] + [
        111
    ]

    def sole(z0, z1, margin, mat):
        rows = []
        for y in ys:
            x, w, _ = section(y)
            w = max(0.8, w - margin)
            lo = lift(y) + z0
            hi = lift(y) + z1
            edge = min(1.4, 0.35 * (z1 - z0), w * 0.35)
            side = [
                (x + w - edge, lo),
                (x + w, lo + edge),
                (x + w, hi - edge),
                (x + w - edge, hi),
            ]
            rows.append(
                [(u, y, z) for u, z in side[::-1]]
                + [(2 * x - u, y, z) for u, z in side]
            )
        grid(rows, mat, True, True)

    sole(0, 4, 1.6, 0)
    sole(3.8, 21, 0, 1)
    sole(20.9, 22, 0.6, 2)
    sole(21.9, 25, 0.35, 1)
    rows = []
    for y in ys:
        pts = [upper(y, sin(i * pi / 48)) for i in range(-24, 25)]
        rows.append(pts)
    grid(rows, 3)
    for y in (-160, 111):
        rim = [upper(y, sin(i * pi / 48), 1.25) for i in range(-24, 25)]
        base = [Vector((p.x, y, 23 + lift(y))) for p in rim]
        grid([base, rim] if y < 0 else [rim, base], 7)
    grid(
        [
            [upper(y, sin(i * pi / 48), 1.25) for i in range(-24, 25)]
            for y in [y for y in ys if y < -143] + [-143]
        ],
        7,
    )
    for side in (-1, 1):
        for lo, hi, mat in [(-143, -103, 7), (-103, 67, 4), (67, 111, 7)]:
            rows = []
            for i in range(39):
                t = i / 38
                y = lo + (hi - lo) * (t * t if lo == -143 else t)
                u = 0.79 - 0.19 * smooth(y, -100, -58) + 0.16 * smooth(y, -20, 27)
                if mat == 7:
                    u = 0.39
                if lo == -143:
                    u *= sqrt(max(0, 1 - max(0, 1 - 2.6 * t * t) ** 2))
                rows.append(
                    [
                        upper(y, side * (u + (1 - u) * sin(i * pi / 32)), 1.25)
                        for i in range(17)
                    ]
                )
            grid(rows if side > 0 else rows[::-1], mat)
            tube([row[0] for row in rows], 0.53, 2)
            tube([row[1] for row in rows], 0.36, 8)
        tube(
            [
                Vector((x + side * (w + 0.1), y, 16 + lift(y)))
                for y in ys
                for x, w, _ in (section(y),)
            ],
            0.53,
            2,
        )
        for y in range(-143, 100, 5):
            tube(
                [
                    Vector((x + side * (w + 0.1), t, 14 + lift(t)))
                    for t in (y, y + 1.6, y + 3.2)
                    for x, w, _ in (section(t),)
                ],
                0.32,
                8,
            )
    for y in (-160, 111):
        x, w, _ = section(y)
        tube([Vector((x + i * w, y, 16 + lift(y))) for i in (-1, 0, 1)], 0.53, 2)
    for y, count in ((-122, 5), (-115, 6), (-108, 5)):
        for i in range(count):
            u = (i - (count - 1) / 2) * 0.145
            p = upper(y, u, 0.08)
            grid(
                [
                    [
                        p
                        + Vector((cos(a), sin(a), 0.18 * sin(a) - 0.5 * u * cos(a)))
                        * radius
                        for a in (j * pi / 5 for j in range(10))
                    ]
                    for radius in (1.16, 0.16)
                ],
                6,
                True,
            )
    # Lace stays and the recessed tongue.
    for side in (-1, 1):
        # Fold the leather back to the canvas so grazing views see a cut
        # edge instead of a floating sheet above the tongue.
        us = [side * (0.376 + 0.34 * i / 10) for i in range(11)]
        stays = [
            [upper(y, u, 2.25) for u in us] + [upper(y, u, -0.1) for u in reversed(us)]
            for y in range(-105, 6, 2)
        ]
        grid(stays if side > 0 else stays[::-1], 4, True, True)
        tube([upper(y, side * 0.376, 2.3) for y in range(-105, 6, 2)], 0.63, 2)
        tube([upper(y, side * 0.426, 2.55) for y in range(-104, 6, 2)], 0.34, 8)

    def hole(side, i):
        return upper(-96 + 11 * i, side * 0.51, 2.48)

    for side in (-1, 1):
        for i in range(6):
            base = hole(side, i)
            for radius, mat in [(2.45, 2), (1.2, 6)]:
                ring = [
                    base
                    + Vector(
                        (
                            radius * cos(a),
                            radius * sin(a),
                            radius * (0.34 * sin(a) - 0.37 * side * cos(a)),
                        )
                    )
                    for a in (j * pi / 10 for j in range(21))
                ]
                tube(ring, 0.76, mat)
    for i in range(5):
        for side in (-1, 1):
            if not i and side < 0:
                continue
            a, b = hole(side, i), hole(-side, i + (i != 0))
            pts = []
            for j in range(21):
                t = j / 20
                p = a.lerp(b, t)
                x, w, _ = section(p.y)
                u = (p.x - x) / (w - 3)
                bow = smooth(min(t, 1 - t), 0, 0.23)
                q = upper(p.y, u, 2.75 + bow * (1.4 + side * 1.18))
                q.z -= 1.35 * (1 - smooth(min(t, 1 - t), 0, 0.08))
                pts.append(q)
            tube(pts, 1.1, 5, 2.53)

    # Let the quarter run into the heel counter under the trouser cuff.
    def quarter(side, t, u):
        y = -103 + t * 176 + 14 * sin(pi * t) * (u - 0.5)
        inner = 0.966 - 0.143 * sin(pi * t) ** 1.3 - 0.048 * t
        return upper(y, side * (inner + (0.999 - inner) * u), 2.06)

    for side in (-1, 1):
        panel = [[quarter(side, i / 72, j / 12) for j in range(13)] for i in range(73)]
        grid(panel if side > 0 else panel[::-1], 7)
        tube([r[0] for r in panel], 0.46, 2)
        for k in range(44):
            tube([quarter(side, (k + a) / 44, 0.26) for a in (0.1, 0.45, 0.8)], 0.37, 8)

    # Catmull-Rom control points are relative to the last in millimetres.
    def lace(path, radius=1.05, wide=2.5):
        pts = []
        for x, y, h in path:
            _, w, _ = section(y)
            u = x / (w - 3)
            q = upper(y, u)
            q.z += h
            pts.append(q)
        curve = []
        for i, (a, b) in enumerate(pairwise(pts)):
            p = pts[max(0, i - 1)]
            q = pts[min(len(pts) - 1, i + 2)]
            for j in range(6):
                t = j / 6
                curve.append(
                    a
                    + (b - a) * (3 - 2 * t) * t * t
                    + (b - p) * (0.5 * t * (1 - t) ** 2)
                    - (q - a) * (0.5 * t * t * (1 - t))
                )
        tube([*curve, pts[-1]], radius, 5, wide)

    for sign in (-1, 1):
        lace([(21 * sign, -41, 2), (17 * sign, -41, 5), (2 * sign, -46, 8)])
        lace(
            [
                (sign, -46, 8),
                (11 * sign, -45, 10),
                (28 * sign, -43 + 3 * sign, 10),
                (34 * sign, -47, 9),
                (29 * sign, -53, 9),
                (16 * sign, -53, 10),
                (0, -47, 8),
            ]
        )
        lace(
            [
                (0, -47, 7),
                (7 * sign, -54, 9),
                (14 * sign, -63, 8),
                (28 * sign, -68 + 6 * sign, 5),
                (36 * sign, -66 + 6 * sign, 4),
            ]
        )
    lace(
        [(-4, -48, 6), (-4, -47, 10), (0, -47, 12), (4, -47, 10), (4, -47, 6)], 1.9, 1.9
    )

    mesh = bpy.data.meshes.new("Low top")
    mesh.from_pydata([Vector(p) * 0.001 for p in vs], [], faces)
    for m in mats:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", ids)
    mesh.shade_smooth()
    mesh.update()
    return mesh


def angle(x, y):
    return atan2((y - 0.05) / 0.09, (abs(x) - 0.075) / 0.067)


def drape(t, sign):
    return (
        0.029 * max(0, -sin(t)) ** 3
        - 0.017 * max(0, sin(t)) ** 1.5
        + 0.0035 * cos(4 * t + sign)
    )


def hem_uv(x, y, z):
    t = angle(x, y)
    h = z - drape(t, 1 if x > 0 else -1)
    # These are pixels in the 1116 x 1409 textile atlas, above the left shoe.
    u = 216 + 41 * cos(t - 0.42) + 5 * sin(4 * t + 0.4)
    v = min(
        1284 + 0.006 * (u - 222) ** 2,
        1220 - (h - 0.09) * 1150 + 38 * smooth(h, 0.081, 0.072),
    )
    return u / 1116, 1 - v / 1409


def blend_hem(mesh):
    tree = mesh.materials[0].node_tree
    color = tree.nodes["Principled BSDF"].inputs["Base Color"]
    image = next(
        n.image
        for n in tree.nodes
        if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("textile")
    )
    # Blend colours from two projections. Blending UVs sweeps the dark
    # gutter between atlas swatches across the inseam.
    if tuple(image.size) != (1116, 1409):
        raise ValueError("Register the hem to the 1116 x 1409 textile atlas")
    field = mesh.attributes.new(
        name="Rolled denim", type="FLOAT_VECTOR", domain="POINT"
    )
    for v in mesh.vertices:
        if v.co.z < 0.24:
            field.data[v.index].vector = (*hem_uv(*v.co), smooth(v.co.z, 0.19, 0.126))
    node, link = tree.nodes.new, tree.links.new
    attr = node("ShaderNodeAttribute")
    attr.attribute_name = field.name
    mask = node("ShaderNodeSeparateXYZ")
    sample = node("ShaderNodeTexImage")
    sample.image = image
    link(attr.outputs["Vector"], mask.inputs[0])
    link(attr.outputs["Vector"], sample.inputs[0])
    mix = node("ShaderNodeMixRGB")
    link(mask.outputs["Z"], mix.inputs[0])
    link(color.links[0].from_socket, mix.inputs[1])
    link(sample.outputs[0], mix.inputs[2])
    link(mix.outputs[0], color)


def split(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.bisect_plane(
        bm,
        geom=[*bm.verts, *bm.edges, *bm.faces],
        dist=0.000001,
        plane_co=(0, 0, 0.123),
        plane_no=(0, 0, 1),
        clear_inner=True,
    )
    edges = [
        e
        for e in bm.edges
        if e.is_boundary and all(abs(v.co.z - 0.123) < 0.0001 for v in e.verts)
    ]
    # The inseams have coincident vertices. Classify each connected loop
    # before extrusion so both sides keep their own skinning weights.
    tag = bm.verts.layers.int["panel"]
    remaining = set(edges)
    sides = set()
    while remaining:
        first = next(e for e in edges if e in remaining)
        remaining.remove(first)
        todo = [first]
        loop = set()
        while todo:
            for v in todo.pop().verts:
                loop.add(v)
                for edge in v.link_edges:
                    if edge in remaining:
                        remaining.remove(edge)
                        todo.append(edge)
        side = 1 if sum(v.co.x for v in loop) > 0 else -1
        if side in sides:
            raise ValueError("Unexpected extra boundary at the ankle")
        sides.add(side)
        for v in loop:
            v.co.x = side * max(0.001, abs(v.co.x))
            v[tag] = 0
        bmesh.ops.remove_doubles(
            bm, verts=[v for v in bm.verts if v in loop], dist=0.00024
        )
    edges = [e for e in bm.edges if e.is_boundary]
    if sides != {-1, 1}:
        raise ValueError("Expected two trouser cuffs at ankle height")
    # Ease into the baked folds above the ankle, then roll the edges inward.
    for h, radius in [
        (0.113, 1.02),
        (0.101, 0.96),
        (0.089, 1.01),
        (0.08, 0.997),
        (0.078, 1.02),
        (0.076, 1.014),
        (0.074, 1.025),
        (0.069, 1.03),
        (0.067, 1.02),
        (0.066, 0.98),
        (0.068, 0.957),
        (0.077, 0.957),
    ]:
        a = bmesh.ops.extrude_edge_only(bm, edges=edges)
        vertices = {v for v in a["geom"] if isinstance(v, bmesh.types.BMVert)}
        edges = [
            e
            for e in a["geom"]
            if isinstance(e, bmesh.types.BMEdge) and all(v in vertices for v in e.verts)
        ]
        for v in vertices:
            x, y, _ = v.co
            sign = 1 if x >= 0 else -1
            t = angle(x, y)
            fall = drape(t, sign)
            r = radius * (
                1
                + 0.025 * sin(5 * t + sign)
                + 0.038 * cos(3 * t + h * 86 + sign)
                + 0.019 * cos(7 * t - h * 52)
            )
            v.co = (
                sign * (0.075 + 0.066 * r * cos(t)),
                0.05 + 0.09 * r * sin(t),
                h + min(1, (0.123 - h) / 0.041) * fall,
            )
        for e in edges:
            for f in e.link_faces:
                f.smooth = True
                f.material_index = 0
    caps = bmesh.ops.holes_fill(bm, edges=edges)["faces"]
    if len(caps) != 2:
        raise ValueError("Close both trouser hems before binding")
    for f in caps:
        f.material_index = 0
        f.smooth = False
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()


def fit_shoes(col, rig, obj):
    split(obj)
    mesh = build_mesh()
    for sign in (-1, 1):
        side = "l" if sign > 0 else "r"
        shoe = bpy.data.objects.new("Traveller.shoe_" + side, mesh)
        col.objects.link(shoe)
        shoe.parent = rig
        shoe.parent_type = "BONE"
        shoe.parent_bone = "foot_" + side
        bone = rig.data.bones[shoe.parent_bone]
        shoe.matrix_parent_inverse = (
            bone.matrix_local @ Matrix.Translation((0, bone.length, 0))
        ).inverted()
        shoe.scale.x = sign
