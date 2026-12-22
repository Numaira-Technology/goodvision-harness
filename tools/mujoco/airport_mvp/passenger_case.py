"""Detail the carry-on after fitting its handle to the palm."""

import math
from itertools import pairwise

import bpy
from mathutils import Matrix, Vector

Y = Vector((0.0, 1.0, 0.0))


def _mat(name, rgb, rough, metal=0.0, bump=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes.get("Principled BSDF")
    if p is None:
        nt.nodes.clear()
        p = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(p.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    p.inputs["Base Color"].default_value = (*rgb, 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    m.diffuse_color = (*rgb, 1.0)
    if bump:
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 90.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.0003
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    return m


def mould_shell():
    from passenger_shell import panels

    mesh = bpy.data.meshes.new("Carry-on shell")
    vertices, faces = panels()
    mesh.from_pydata(vertices, [], faces)
    mesh.shade_smooth()
    material = _mat("Case.Enamel", (0.157, 0.316, 0.37), 0.21, 0.29)
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Coat Weight"].default_value = 0.65
    shader.inputs["Coat Roughness"].default_value = 0.115
    mesh.materials.append(material)
    mesh.update()
    return mesh


def refine_case(col):
    def find(prefix):
        return [
            o
            for o in col.objects
            if o.type == "MESH"
            and (o.name == prefix or o.name.startswith(prefix + "."))
        ]

    def skin(name, rings, mats, band=None, closed=False, mw=None):
        n, k = len(rings[0]), len(rings)
        vs = [v for r in rings for v in r]
        fs, fm = [], []
        for i in range(k if closed else k - 1):
            a, b = i * n, (i + 1) % k * n
            for j in range(n):
                fs.append((a + j, a + (j + 1) % n, b + (j + 1) % n, b + j))
                fm.append(band[i] if band else 0)
        if not closed:
            fs += [tuple(reversed(range(n))), tuple(range(len(vs) - n, len(vs)))]
            fm += [fm[0], fm[-1]]
        me = bpy.data.meshes.new(name)
        me.from_pydata(vs, [], fs)
        for m in mats:
            me.materials.append(m)
        for poly, m in zip(me.polygons, fm, strict=True):
            poly.material_index = m
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(50))
        me.update()
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        if mw is not None:
            ob.matrix_world = mw
        return ob

    def rbox(name, c, d, m, e=0.3, nu=32, nv=12):
        def sp(t):
            return math.copysign(abs(t) ** e, t)

        rings = []
        for i in range(nv):
            v = math.pi * ((i + 0.5) / nv - 0.5)
            rings.append(
                [
                    Vector(
                        (
                            c[0] + d[0] / 2 * sp(math.cos(v)) * sp(math.cos(u)),
                            c[1] + d[1] / 2 * sp(math.cos(v)) * sp(math.sin(u)),
                            c[2] + d[2] / 2 * sp(math.sin(v)),
                        )
                    )
                    for u in (math.tau * j / nu for j in range(nu))
                ]
            )
        return skin(name, rings, [m])

    def lathe(name, prof, mats, mw, seg=48):
        rings = [
            [
                Vector((r * math.cos(a), r * math.sin(a), z))
                for a in (math.tau * j / seg for j in range(seg))
            ]
            for r, z, _ in prof
        ]
        band = [p[2] if p[0] <= q[0] else q[2] for p, q in pairwise(prof)]
        return skin(name, rings, mats, band, mw=mw)

    def sweep(name, path, prof, m, closed=False):
        k, rings = len(path), []
        for i, p in enumerate(path):
            nxt = path[(i + 1) % k] if closed or i < k - 1 else p
            prv = path[i - 1] if closed or i > 0 else p
            nrm = (nxt - prv).normalized().cross(Y)
            rings.append([p + Y * a + nrm * b for a, b in prof])
        return skin(name, rings, [m], closed=closed)

    rubber = _mat("Case.Rubber", (0.012, 0.012, 0.013), 0.82, bump=0.2)
    rim = _mat("Case.Graphite", (0.035, 0.038, 0.043), 0.45)
    blue = _mat("Case.MutedBlue", (0.105, 0.15, 0.21), 0.42)
    steel = _mat("Case.SatinSteel", (0.62, 0.63, 0.64), 0.28, 1.0)
    navy = _mat("Case.Piping", (0.03, 0.045, 0.07), 0.6)
    dark = _mat("Case.Keyway", (0.005, 0.005, 0.005), 0.5)

    body, zip_, handle = find("Carry-on")[0], find("Zip")[0], find("Handle")[0]
    # Older donor files still supply a bevelled cube and separate strips.
    if len(body.data.vertices) == 8:
        body.modifiers.clear()
        body.data = mould_shell()
        bpy.context.view_layer.update()
    c, d = body.matrix_world.translation.copy(), body.dimensions.copy()
    from passenger_shell import RADIUS

    hx, hz, rr = d.x / 2, d.z / 2, RADIUS
    top = c.z + hz

    hp = [
        (0.0006, 0.0114, 3),
        (0.0024, 0.0111, 3),
        (0.0030, 0.0104, 3),
        (0.0036, 0.0103, 2),
        (0.0070, 0.0106, 2),
        (0.0098, 0.0103, 2),
        (0.0104, 0.0097, 1),
        (0.0128, 0.0097, 1),
        (0.0132, 0.0101, 1),
        (0.0150, 0.0101, 1),
        (0.0154, 0.0096, 1),
        (0.0176, 0.0096, 1),
        (0.0180, 0.0101, 1),
        (0.0196, 0.0101, 1),
        (0.0202, 0.0099, 0),
        (0.0255, 0.0103, 0),
        (0.0295, 0.0099, 0),
        (0.0315, 0.0084, 0),
    ]
    for w in find("Cylinder"):
        loc = w.matrix_world.translation.copy()
        half = [*hp, (loc.z, 0.0058, 0)]
        prof = [(r, -z, m) for r, z, m in half] + [
            (r, z, m) for r, z, m in reversed(half)
        ]
        mw = Matrix.Translation(loc) @ w.matrix_world.to_3x3().normalized().to_4x4()
        lathe("Tyre", prof, [rubber, rim, blue, steel], mw)
        w.scale = (0.88, 0.88, 0.84)  # Avoid z-fighting with the original tyre.

    loop = []
    for qx, qz, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for i in range(9):
            a = math.radians(a0 + 90 * i / 8)
            loop.append(
                Vector(
                    (
                        c.x + qx * (hx - rr) + rr * math.cos(a),
                        0.0,
                        c.z + qz * (hz - rr) + rr * math.sin(a),
                    )
                )
            )
    loop.reverse()
    tube = [
        (0.0021 * math.cos(a), 0.0009 + 0.0021 * math.sin(a))
        for a in (math.tau * j / 10 for j in range(10))
    ]

    sweep(
        "Gusset",
        [p + Y * c.y for p in loop],
        [(-0.010, -0.002), (0.010, -0.002), (0.010, 0.002), (-0.010, 0.002)],
        rim,
        closed=True,
    )
    zip_.hide_render = True
    zip_.hide_set(True)
    for s in (-1, 1):
        y = c.y + s * (zip_.dimensions.y / 2 + 0.0033)
        sweep("Piping", [p + Y * y for p in loop], tube, navy, closed=True)

    gy, gx, span = c.y - 0.045, c.x - 0.03, 0.12
    arch = [
        Vector(
            (
                gx + (i / 20 - 0.5) * span,
                gy,
                top + 0.003 + 0.013 * (1 - abs(i / 10 - 1) ** 5),
            )
        )
        for i in range(21)
    ]

    def se(t):
        return math.copysign(abs(t) ** 0.4, t)

    grip = [
        (0.013 * se(math.cos(a)), 0.005 * se(math.sin(a)))
        for a in (math.tau * j / 24 for j in range(24))
    ]
    sweep("TopGrip", arch, grip, blue)
    for s in (-1, 1):
        rbox(
            "GripMount",
            (gx + s * (span / 2 - 0.007), gy, top + 0.004),
            (0.028, 0.034, 0.012),
            rim,
        )

    def surf(x):
        ex = max(abs(x - c.x) - (hx - rr), 0.0)
        return top - rr + math.sqrt(max(rr * rr - ex * ex, 0.0))

    hb = handle.matrix_world.translation.z - handle.dimensions.z / 2
    for r in find("Rail"):
        p, rd = r.matrix_world.translation, r.dimensions
        rbox(
            "RailCollar",
            (p.x, p.y, surf(p.x) - 0.004),
            (rd.x + 0.012, rd.y + 0.012, 0.020),
            rim,
            e=0.25,
        )
        rbox(
            "RailStage",
            (p.x, p.y, (surf(p.x) + hb) / 2),
            (rd.x + 0.005, rd.y + 0.005, 0.007),
            steel,
            e=0.2,
        )
        rbox(
            "RailFerrule",
            (p.x, p.y, hb - 0.003),
            (rd.x + 0.008, rd.y + 0.008, 0.010),
            rim,
            e=0.25,
        )

    lx, zc = c.x - hx, c.z + 0.08
    zx = zip_.matrix_world.translation.x - zip_.dimensions.x / 2
    rbox("Lock", (lx - 0.0035, c.y - 0.036, zc), (0.009, 0.036, 0.044), blue, e=0.22)
    key = [
        (0.0006, -0.001, 0),
        (0.0046, -0.001, 0),
        (0.0046, 0.0006, 0),
        (0.0040, 0.0012, 0),
        (0.0016, 0.0012, 0),
        (0.0006, 0.0009, 1),
    ]
    lathe(
        "LockCylinder",
        key,
        [steel, dark],
        Matrix.Translation((lx - 0.0078, c.y - 0.040, zc + 0.008))
        @ Matrix.Rotation(-math.pi / 2, 4, "Y"),
        seg=32,
    )
    rbox(
        "LockRelease",
        (lx - 0.0085, c.y - 0.046, zc - 0.012),
        (0.003, 0.012, 0.006),
        steel,
    )
    for dz in (-0.013, 0.013):
        rbox("ZipSlider", (zx - 0.0025, c.y, zc + dz), (0.006, 0.011, 0.014), steel)
        rbox(
            "ZipPull",
            (zx - 0.0062, c.y - 0.017, zc + dz),
            (0.0024, 0.030, 0.0075),
            steel,
            e=0.35,
        )
    for s in (-1, 1):
        rbox(
            "SideFoot",
            (lx - 0.002, c.y + s * 0.05, c.z - hz + 0.06),
            (0.006, 0.020, 0.012),
            rubber,
        )
