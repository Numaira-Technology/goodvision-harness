"""Bias-cut scarf fitted to the standing MPFB uniform."""

from math import cos, exp, pi, sin

import bmesh
import bpy
from mathutils import Matrix, Vector

NECKLINE = [
    Vector(p)
    for p in (
        (-0.047, 0.010, 1.436),
        (-0.045, -0.072, 1.400),
        (0.028, -0.115, 1.370),
        (0.058, -0.070, 1.400),
        (0.050, 0.013, 1.438),
    )
]
KNOT = Vector((0.030, -0.133, 1.367))


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _pleat(t):
    return abs(sin(pi * t)) ** 0.7


def _mesh(name, rows, parent, red, closed=False, thickness=0.0):
    n = len(rows[0])
    faces = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(len(rows) - 1)
        for j in range(n if closed else n - 1)
    ]
    if closed:
        last = (len(rows) - 1) * n
        faces += [tuple(reversed(range(n))), tuple(range(last, last + n))]
    data = bpy.data.meshes.new(name)
    data.from_pydata([p for row in rows for p in row], [], faces)
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(data)
    bm.free()
    data.shade_smooth()
    data.materials.append(red)
    obj = bpy.data.objects.new(name, data)
    parent.users_collection[0].objects.link(obj)
    obj.parent = parent
    if thickness:
        cloth = obj.modifiers.new("Silk thickness", "SOLIDIFY")
        cloth.thickness = thickness
        cloth.offset = 0
    smooth = obj.modifiers.new("Smooth silk", "SUBSURF")
    smooth.levels = smooth.render_levels = 1
    return obj


def _neckline(steps=16):
    p = NECKLINE
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1 : i + 3]
        k1, k2, k3 = c - a, 2 * a - 5 * b + 4 * c - d, 3 * b - a - 3 * c + d
        for j in range(steps + (i == len(p) - 3)):
            t = j / steps
            pos = b + 0.5 * (k1 * t + k2 * t**2 + k3 * t**3)
            yield pos, (k1 + 2 * k2 * t + 3 * k3 * t**2).normalized()


def _band_rows(segments=48):
    path = list(_neckline())
    rows = []
    for i, (pos, tangent) in enumerate(path):
        s = i / (len(path) - 1)
        out = Vector((tangent.y, -tangent.x, 0)).normalized()
        up = out.cross(tangent).normalized()
        gather = exp(-(((pos - KNOT).length / 0.032) ** 2))
        ends = 0.65 + 0.35 * _smooth(min(s, 1 - s) / 0.15)
        height = 0.024 * ends * (1 - 0.28 * gather)
        row = []
        for j in range(segments):
            angle = 2 * pi * j / segments
            v = sin(angle)
            fold = (
                0.0038 * _pleat(1.2 * v + 0.6 + 0.6 * sin(11 * s)) * max(0, cos(angle))
            )
            depth = 0.011 + (0.010 * cos(angle) + fold) * ends
            row.append(pos + out * depth + up * height * v)
        rows.append(row)
    return rows


def _knot_rows(rings=20, segments=48):
    turn = Matrix.Rotation(-0.54, 3, "Y")
    rows = []
    for i in range(rings + 1):
        a = 2 * i / rings - 1
        radius = 0.44 + 0.56 * (1 - abs(a) ** 6)
        row = []
        for j in range(segments):
            angle = 2 * pi * j / segments
            r = radius * (0.89 + 0.11 * _pleat(1.5 * angle / pi + 0.75 * a))
            local = Vector((0.018 * a, 0.017 * r * cos(angle), 0.022 * r * sin(angle)))
            row.append(KNOT + turn @ local)
        rows.append(row)
    return rows


def _tail_rows(root, tip, width, point, lift, rows=36, columns=36):
    start = Vector((root[0], 0, root[1]))
    drop = Vector((tip[0], 0, tip[1])) - start
    across = Vector((-drop.z, 0, drop.x)).normalized()
    result = []
    for i in range(rows + 1):
        row = []
        for j in range(columns + 1):
            u = 2 * j / columns - 1
            s = i / rows * (1 - 0.3 * abs(u - point) / (1 + abs(point)))
            half = 0.009 + (width - 0.009) * _smooth(s / 0.7)
            p = start + drop * s + across * u * half
            chest = -0.155 - 0.335 * (1.313 - p.z)
            seat = _smooth(s / 0.4)
            fold = (0.0047 - 0.0033 * s) * _pleat(
                1.17 * u + 0.45 + 0.44 * s + 0.32 * sin(5 * s + u)
            )
            p.y = (
                -0.134 * (1 - seat)
                + chest * seat
                - lift * (1 + 0.97 * exp(-(((s - 0.19) / 0.16) ** 2)))
                - fold
                - 0.002 * s * s
            )
            p.x += 0.006 * sin(s * 6) * s
            p.z += 0.006 * u * s * s
            row.append(p)
        result.append(row)
    return result


def add_scarf(parent, red):
    under = _tail_rows((0.033, 1.362), (0.061, 1.255), 0.024, -1 / 3, 0.0)
    over = _tail_rows((0.027, 1.362), (-0.026, 1.239), 0.024, 1 / 3, 0.0055)
    shader = red.node_tree.nodes["Principled BSDF"]
    shader.inputs["Sheen Weight"].default_value = 0.22
    return [
        _mesh("Scarf band", _band_rows(), parent, red, closed=True),
        _mesh("Scarf under tail", under, parent, red, thickness=0.0012),
        _mesh("Scarf over tail", over, parent, red, thickness=0.0012),
        _mesh("Scarf knot", _knot_rows(), parent, red, closed=True),
    ]
