"""Rest-space folds and knit stitches for the fitted pullover."""

from math import atan2, cos, exp, pi, sin

import bmesh
from mathutils import Vector
from traveller_fabric import fabric_strip

WALE = 0.0025  # stitch width in metres


def smooth(x, lo, hi):
    t = min(1, max(0, (x - lo) / (hi - lo)))
    return t * t * (3 - 2 * t)


def ridge(d, w):
    return exp(-((d / w) ** 2)) - 0.65 * exp(-(((d - w * 1.32) / (0.78 * w)) ** 2))


def fall(x, y, z):
    # Tension at the side seams breaks the ribbing into diagonal folds.
    a = x + 0.014
    hem = (
        z
        - 0.906
        - 0.03 * sin(15 * a + 0.2)
        - 0.012 * cos(22 * a + 0.7)
        - 0.012 * sin(y * 14)
    )
    r = 0.012 * ridge(hem, 0.018) * exp(-(((a - 0.038) / 0.18) ** 2))
    r += (
        0.007 * ridge(hem - 0.05 + 0.28 * x, 0.018) * exp(-(((x + 0.092) / 0.112) ** 2))
    )
    r += (
        0.006
        * ridge(z - 0.988 + 0.52 * x + 0.4 * x * x, 0.017)
        * exp(-(((x - 0.12) / 0.073) ** 2))
    )
    r += 0.006 * ridge(z - 1.007 + 0.61 * x, 0.019) * exp(-(((x + 0.123) / 0.053) ** 2))
    for px, tilt, hi, strength in [
        (-0.087, 0.16, 1.12, 0.011),
        (0.074, -0.25, 1.08, 0.009),
        (-0.024, -0.05, 1, 0.005),
        (0.121, -0.09, 1.118, 0.008),
    ]:
        d = x - px + tilt * (z - 1) - 0.009 * sin(21 * z + px * 10)
        r += strength * ridge(d, 0.021) * exp(-(((z - hi) / 0.13) ** 2))
    r += (
        0.012
        * ridge(z - 1.089 - 0.39 * x - 0.82 * x * x, 0.021)
        * exp(-(((x + 0.085) / 0.068) ** 2))
    )
    r += 0.012 * ridge(z - 1.067 + 0.55 * x, 0.022) * exp(-(((x - 0.077) / 0.069) ** 2))
    return (
        r
        * smooth(z, 0.848, 0.907)
        * smooth(z, 1.22, 1.12)
        * smooth(abs(y), 0.015, 0.101)
    )


def add_cuff(bm, tag, side, wrist):
    height = wrist.z + 0.048
    # The seam curves inward across the hip. Follow connectivity on
    # the split sleeve instead of classifying the cut by X alone.
    sleeve = set()
    stack = [min(bm.verts, key=lambda v: (v.co - wrist).length)]
    while stack:
        v = stack.pop()
        if v in sleeve or not 0.59 < v.co.z < 1.0:
            continue
        sleeve.add(v)
        stack.extend(e.other_vert(v) for e in v.link_edges)
    edges = {e for v in sleeve for e in v.link_edges}
    faces = {f for e in edges for f in e.link_faces}
    bmesh.ops.bisect_plane(
        bm,
        geom=[*sleeve, *edges, *faces],
        dist=0.000001,
        plane_co=(0, 0, height),
        plane_no=(0, 0, 1),
    )
    bmesh.ops.delete(
        bm, geom=[v for v in sleeve if v.co.z < height - 0.00001], context="VERTS"
    )
    # A flat cap meets the wrist along a jagged line. Turn the band back
    # inside the sleeve and hide the end of the donor forearm in the recess.
    cut = [e for e in bm.edges if e.is_boundary]
    if not cut or any(abs(v.co.z - height) > 0.0001 for e in cut for v in e.verts):
        raise ValueError("Separate the sleeve at the wrist before adding ribbing")
    # Axial offset and ellipse radii in millimetres, from sleeve to lining.
    rings = [
        (40, 42, 52),
        (36, 39, 46),
        (33, 35, 41),
        (31, 33, 39),
        (28, 34, 40),
        (16, 34, 39),
        (6, 33, 38),
        (1, 32, 37),
        (-1, 31, 36),
        (-2, 29, 34),
        (-1, 27, 32),
        (2, 26, 31),
        (6, 25, 30),
        (8, 23, 27),
        (9, 18, 21),
        (9, 10, 12),
    ]
    patch = []
    last = []
    for h, rx, ry in rings:
        ring = []
        for j in range(64):
            a = 2 * pi * j / 64
            fold = (
                sin(3 * a + side) + 0.57 * cos(5 * a + 0.14 * h) + 0.39 * sin(8 * a)
            ) * (1 + smooth(h, 29, 40))
            shift = sin(2 * a + side) * 1.1 + sin(a + 0.4) * 1.4
            p = Vector(
                (
                    (rx + fold) * sin(a) - side * 0.06 * h,
                    -(ry + fold) * cos(a) + 0.27 * h,
                    h + shift,
                )
            )
            v = bm.verts.new(wrist + 0.001 * p)
            v[tag] = side
            ring.append(v)
        if not last:
            edges = [
                bm.edges.new((a, b))
                for a, b in zip(ring, ring[1:] + ring[:1], strict=True)
            ]
            patch.extend(bmesh.ops.bridge_loops(bm, edges=cut + edges)["faces"])
        else:
            for j in range(len(ring)):
                patch.append(bm.faces.new((last[j - 1], last[j], ring[j], ring[j - 1])))
        last = ring
    patch.append(bm.faces.new(last))
    for f in patch:
        f.material_index = 2
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))


def fit_sweater(o):
    m = o.data

    shape = o.shape_key_add(name="Knit drape", from_mix=False)
    mask = []
    ribbing = []
    xy = []
    rings = []
    cover = []
    panels = set()
    for face in m.polygons:
        if face.material_index == 2:
            panels.update(face.vertices)
            face.material_index = 0
    seam_fade = m.attributes["Seam fade"].data
    occlusion = []
    for v in m.vertices:
        x, y, z = v.co
        arm = any(
            "arm_" in o.vertex_groups[g.group].name
            or "hand_" in o.vertex_groups[g.group].name
            for g in v.groups
        )
        dx = x
        dy = y
        if arm:
            dx = x - (1 if x > 0 else -1) * (0.205 - 0.10 * (z - 1.035))
            dy = y - 0.009 - 0.18 * min(z - 1.06, 0)
            amp = smooth(z, 0.836, 0.892) * smooth(z, 1.216, 1.141)
            theta = atan2(dx, -dy)
            com = z - 0.882 + 0.22 * dx + 0.011 * cos(theta + 0.35)
            a = (
                amp
                * 0.75
                * (
                    0.007 * ridge(com, 0.014)
                    + 0.007 * ridge(com - 0.056 - 0.48 * dx, 0.021)
                    + 0.006 * ridge(z - 1.012 + 0.48 * dx - 0.15 * dy, 0.017)
                    + 0.004 * ridge(z - 1.075 - 0.37 * dx, 0.017)
                )
            )
            if x > 0:
                crease = 0.012 * ridge(z - 1.043 - 0.6 * dx, 0.016) + 0.008 * ridge(
                    z - 0.992 + 0.22 * dx, 0.013
                )
                o.data.shape_keys.key_blocks["Sleeve ease"].data[v.index].co += (
                    v.normal * crease * smooth(-dy, -0.04, 0.036)
                )
            amount = smooth(z, 0.791, 0.802) * smooth(z, 1.292, 1.215)
        else:
            a = 1.35 * fall(x if y < 0 else -x, y, z)
            amount = smooth(z, 0.838, 0.871) * smooth(z, 1.295, 1.206)
        shape.data[v.index].co += Vector((dx, dy, 0)).normalized() * a
        shadow = 0.95 + 0.26 * min(0, a / 0.007) + 0.08 * min(1, max(0, a / 0.009))
        occlusion.append(1 + (max(0.70, shadow) - 1) * amount)
        mask.append(amount)
        rib = smooth(z, 0.837, 0.832) if arm else 0.0
        ribbing.append(rib)
        angle = atan2(dx, -dy)
        xy.append(
            (
                angle,
                (0.059 * (1 - rib) + rib * 96 * WALE / (2 * pi)) if arm else 0.149,
                z,
            )
        )
        # The sleeve cuff sits lower than the ribbed waistband in the plate.
        row = 1357 - (z - 0.006) * 783 - (34 * smooth(z, 1.02, 0.84) if arm else 0)
        rings.append((angle, 1 - min(701, max(360, row)) / 1409, 1 if arm else 3))
        side = max(smooth(abs(sin(angle)), 0.52, 0.94), seam_fade[v.index].value)
        rear = 0.87 * smooth(dy, 0.005, 0.055 if arm else 0.07)
        bottom = smooth(z, 0.798, 0.825) if arm else smooth(z, 0.829, 0.862)
        blend = max(side, rear) * bottom * smooth(z, 1.238, 1.17)
        if not arm:
            # The front projection paints denim on the underside of the
            # knit. Extending this around the back obscures both pockets.
            hem = (
                smooth(-y, 0.01, 0.074)
                * smooth(z, 0.821, 0.838)
                * smooth(z, 0.898, 0.87)
            )
            blend = max(blend, hem)
        # Both projections have dark hair painted on the sweater. Expose
        # the cloth between the free tips without erasing the roots.
        if y > 0:
            ends = (
                smooth(y, 0.071, 0.101)
                * smooth(z, 1.286, 1.237)
                * smooth(z, 1.124, 1.17)
            )
        else:
            ends = (
                smooth(-y, 0.065, 0.095)
                * smooth(z, 1.246, 1.183)
                * smooth(z, 1.09, 1.125)
                * smooth(-x, 0.005, 0.038)
            )
        blend = max(blend, ends)
        cover.append(1.0 if v.index in panels else blend)
    shape.value = 1
    active = m.uv_layers.active_index
    uv = m.uv_layers.new(name="Stitches", do_init=False)
    m.uv_layers.active_index = active
    for p in m.polygons:
        seam = (
            max(xy[i][0] for i in p.vertices) - min(xy[i][0] for i in p.vertices) > pi
        )
        for k in p.loop_indices:
            angle, r, z = xy[m.loops[k].vertex_index]
            if seam and angle < 0:
                angle += 2 * pi
            uv.data[k].uv = (angle * r, z)
    m.attributes.new(name="Wool", type="FLOAT", domain="POINT").data.foreach_set(
        "value", mask
    )
    t = m.materials[0].node_tree
    n = t.nodes.new("ShaderNodeAttribute")
    n.attribute_name = "Wool"
    tex = t.nodes.new("ShaderNodeUVMap")
    tex.uv_map = "Stitches"
    bs = t.nodes.get("Principled BSDF")
    atlas = next(
        node.image
        for node in t.nodes
        if node.type == "TEX_IMAGE"
        and node.image
        and node.image.name.startswith("textile")
    )
    # Columns 265..371 avoid both the hair and the adjacent sleeve.
    strip = fabric_strip(m, t, atlas, rings, 265 / 1116, 371 / 1116)
    m.attributes.new(
        name="Knit coverage", type="FLOAT", domain="POINT"
    ).data.foreach_set("value", cover)
    attr = t.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Knit coverage"
    blend = t.nodes.new("ShaderNodeMixRGB")
    color = bs.inputs["Base Color"]
    t.links.new(attr.outputs["Fac"], blend.inputs[0])
    t.links.new(color.links[0].from_socket, blend.inputs[1])
    t.links.new(strip, blend.inputs[2])
    t.links.new(blend.outputs[0], color)
    m.attributes.new(name="Ribbing", type="FLOAT", domain="POINT").data.foreach_set(
        "value", ribbing
    )
    add_knit(t, bs, n.outputs["Fac"], tex.outputs[0])
    m.attributes.new(name="Creases", type="FLOAT", domain="POINT").data.foreach_set(
        "value", occlusion
    )
    shade = t.nodes.new("ShaderNodeAttribute")
    shade.attribute_name = "Creases"
    layer = t.nodes.new("ShaderNodeMixRGB")
    layer.blend_type = "MULTIPLY"
    layer.inputs[0].default_value = 1
    t.links.new(bs.inputs[0].links[0].from_socket, layer.inputs[1])
    t.links.new(shade.outputs["Fac"], layer.inputs[2])
    t.links.new(layer.outputs[0], bs.inputs[0])
    m.update()


def add_knit(tree, bs, mask, coords):
    """Layer stockinette over the existing normal, in rest-space metres."""
    nodes, link = tree.nodes, tree.links.new
    COURSE = 0.0019
    SLOPE = 1.1  # rise of each V leg, in courses
    WARP = 0.0009  # yarn wander (m)
    DEPTH, STRENGTH = 0.00052, 0.67  # relief height (m) / bump strength

    def put(sock, v):
        if hasattr(v, "links"):
            link(v, sock)
        else:
            sock.default_value = v

    def math(op, *args):
        n = nodes.new("ShaderNodeMath")
        n.operation = op
        for sock, v in zip(n.inputs, args, strict=False):
            put(sock, v)
        return n.outputs[0]

    def vec(op, a, b):
        n = nodes.new("ShaderNodeVectorMath")
        n.operation = op
        put(n.inputs[0], a)
        put(n.inputs[1], b)
        return n.outputs[0]

    def combine(x, y):
        n = nodes.new("ShaderNodeCombineXYZ")
        put(n.inputs[0], x)
        put(n.inputs[1], y)
        return n.outputs[0]

    def noise(v, scale, detail):
        n = nodes.new("ShaderNodeTexNoise")
        put(n.inputs["Vector"], v)
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        return n

    def hump(t):  # 0 -> 1 -> 0 parabola over t in [0, 1]
        return math("MULTIPLY", math("MULTIPLY", t, 4.0), math("SUBTRACT", 1.0, t))

    # Low-frequency warp breaks up perfectly straight rows and columns.
    drift = vec("SUBTRACT", noise(coords, 140.0, 2.0).outputs["Color"], (0.5, 0.5, 0.5))
    warped = vec("ADD", coords, vec("MULTIPLY", drift, (WARP, WARP, 0.0)))
    sep = nodes.new("ShaderNodeSeparateXYZ")
    link(warped, sep.inputs[0])

    # a: 0 at the wale centre, 1 at its edge; shifting v by a bends each row into a V.
    u = math("DIVIDE", sep.outputs[0], WALE)
    a = math("ABSOLUTE", math("MULTIPLY_ADD", math("FRACT", u), 2.0, -1.0))
    # Two recessed purl columns alternate with two knit columns on the band.
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Ribbing"
    rib = attr.outputs["Fac"]
    lane = math("FRACT", math("DIVIDE", u, 4.0))
    purl = math("MAXIMUM", math("MULTIPLY_ADD", lane, 2.0, -1.0), 0.0)
    groove = math("MULTIPLY", rib, hump(purl))
    reverse = math("MULTIPLY", rib, math("GREATER_THAN", purl, 0.0))
    slope = math("MULTIPLY_ADD", reverse, -2.0 * SLOPE, SLOPE)
    v = math(
        "SUBTRACT", math("DIVIDE", sep.outputs[1], COURSE), math("MULTIPLY", a, slope)
    )

    # Rounded yarn legs with grooves between courses, legs and wales.
    yarn = math("POWER", math("MULTIPLY", hump(math("FRACT", v)), hump(a)), 0.6)

    # Per-stitch height variation; cell borders sit in grooves, so no visible steps.
    rnd = nodes.new("ShaderNodeTexWhiteNoise")
    rnd.noise_dimensions = "2D"
    link(combine(math("FLOOR", u), math("FLOOR", v)), rnd.inputs["Vector"])
    gain = math("MULTIPLY_ADD", rnd.outputs["Value"], 0.3, 0.7)

    # Fine fibres stretched along the yarn direction.
    fibre = noise(combine(math("MULTIPLY", u, 3.0), math("MULTIPLY", v, 9.0)), 1.0, 3.0)
    fuzz = math("MULTIPLY_ADD", fibre.outputs[0], 0.35, 0.8)
    height = math("MULTIPLY", math("MULTIPLY", yarn, gain), fuzz)

    # Mask drives Strength, not Height: 0 passes the incoming normal through
    # and the mask edge does not create a ridge.
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = DEPTH
    link(math("MULTIPLY", mask, STRENGTH), bump.inputs["Strength"])
    link(math("MULTIPLY_ADD", groove, -0.58, height), bump.inputs["Height"])

    normal = bs.inputs["Normal"]
    if normal.is_linked:
        link(normal.links[0].from_socket, bump.inputs["Normal"])
    link(bump.outputs["Normal"], normal)
    color = bs.inputs["Base Color"]
    layer = nodes.new("ShaderNodeMixRGB")
    layer.blend_type = "MULTIPLY"
    link(mask, layer.inputs[0])
    if color.is_linked:
        link(color.links[0].from_socket, layer.inputs[1])
    else:
        layer.inputs[1].default_value = color.default_value
    shade = math("MULTIPLY_ADD", height, 0.41, 0.86)
    link(math("MULTIPLY_ADD", groove, -0.146, shade), layer.inputs[2])
    link(layer.outputs[0], color)
    return bump


def add_waistband(body, rig, col):
    # The fused waist has no edge between the sweater and denim on
    # the sides. Sample the sweater above it and turn the ribbing under.
    import bpy
    from mathutils.bvhtree import BVHTree

    m = body.data
    torso = {
        v.index
        for v in m.vertices
        if 0.74 < v.co.z < 0.96
        and not any(
            "arm_" in body.vertex_groups[g.group].name
            or "hand_" in body.vertex_groups[g.group].name
            for g in v.groups
        )
    }
    shell = BVHTree.FromPolygons(
        [v.co[:] for v in m.vertices],
        [p.vertices[:] for p in m.polygons if torso.issuperset(p.vertices)],
    )
    profile = [
        (0, -0.006),
        (0.08, 0.0005),
        (0.16, 0.003),
        (0.24, 0.0025),
        (0.6, 0.0045),
        (0.91, 0.004),
        (0.98, 0.003),
        (1, 0.001),
        (0.99, -0.002),
        (0.91, -0.004),
        (0.65, -0.005),
        (0.3, -0.006),
    ]
    rows = len(profile)
    points, faces, coords = [], [], []
    count = 288
    circumference = 384 * WALE
    for i in range(count):
        angle = 2 * pi * i / count
        ray = Vector((sin(angle), -cos(angle), 0))

        def radius(h, ray=ray):
            p = shell.ray_cast(Vector((0, 0, h)) + 0.3 * ray, -ray)[0]
            if p is None:
                raise ValueError("Keep the sweater continuous around the hips")
            return p.dot(ray)

        top = radius(0.883)
        middle = max(radius(h) for h in [0.842, 0.848, 0.854, 0.860, 0.866, 0.872])
        bottom = max(
            middle - 0.005, max(radius(h) for h in [0.818, 0.824, 0.830, 0.836])
        )
        lift = (
            0.004 * sin(3 * angle + 0.5) + 0.002 * cos(5 * angle) + 0.004 * sin(angle)
        )
        for j, (t, offset) in enumerate(profile):
            r = (
                top
                + (middle - top) * smooth(t, 0, 0.44)
                + (bottom - middle) * smooth(t, 0.65, 1)
            )
            r += (
                offset
                + 0.0022
                + 0.00065 * sin(11 * angle + t * 2)
                + 0.0009 * cos(6 * angle + 1)
            )
            z = (
                0.893
                - 0.070 * t
                + lift * (0.3 + 0.7 * t)
                + 0.013 * smooth(ray.y, -0.4, 0.8) * (1 - t)
            )
            points.append((r * ray.x, r * ray.y, z))
            coords.append((circumference * i / count, z))
            n = i * rows
            b = (i + 1) % count * rows
            k = (j + 1) % rows
            faces.append((n + j, n + k, b + k, b + j))
    mesh = bpy.data.meshes.new("Turned hem")
    mesh.from_pydata(points, [], faces)
    mesh.update()
    mesh.shade_smooth()
    uv = mesh.uv_layers.new(name="Rib")
    for f in mesh.polygons:
        for j in f.loop_indices:
            u, v = coords[mesh.loops[j].vertex_index]
            if f.index >= (count - 1) * rows and u == 0:
                u = circumference
            uv.data[j].uv = (u, v)
    mesh.attributes.new(name="Ribbing", type="FLOAT", domain="POINT").data.foreach_set(
        "value", [1.0] * len(points)
    )
    mat = bpy.data.materials.new("Ribbed hem")
    mat.use_nodes = True
    mesh.materials.append(mat)
    t = mat.node_tree
    bs = t.nodes["Principled BSDF"]
    bs.inputs["Roughness"].default_value = 0.78
    bs.inputs["Sheen Weight"].default_value = 0.14
    bs.inputs["Base Color"].default_value = (0.47, 0.437, 0.395, 1)
    tex = t.nodes.new("ShaderNodeUVMap")
    tex.uv_map = "Rib"
    strength = t.nodes.new("ShaderNodeValue")
    strength.outputs[0].default_value = 0.92
    add_knit(t, bs, strength.outputs[0], tex.outputs[0])
    obj = bpy.data.objects.new("Traveller.hem", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="pelvis").add(list(range(len(points))), 1.0, "REPLACE")
    obj.modifiers.new("Waist", "ARMATURE").object = rig
    mod = obj.modifiers.new("Fold", "SUBSURF")
    mod.levels = mod.render_levels = 1
