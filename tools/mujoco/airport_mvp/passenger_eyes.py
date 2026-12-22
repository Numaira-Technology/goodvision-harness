"""Fit shallow tear-film surfaces to the registered portrait in bind space."""

import random
from math import exp, pi, sin, sqrt

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from passenger_knit import smooth


def orbital_offset(x):
    # The paired portrait patches have a shared centre 1.1 mm left of
    # the rig origin. Keep the corners registered when casting onto the face.
    return abs(x + 0.0011) - 0.0313


def _socket_height(x):
    return -0.105 * orbital_offset(x)


def _fit_orbits(mesh):
    # The flat portrait projection left the lower rim 4-5 mm behind the
    # upper rim. Head flexion then hides most of the iris from eye level.
    for vertex in mesh.vertices:
        x, y, z = vertex.co
        if y >= -0.056 or not 1.47 < z < 1.584 or abs(x) >= 0.07:
            continue
        u = orbital_offset(x)
        height = z - 1.515
        side = smooth(y, -0.056, -0.077) * smooth(abs(u), 0.030, 0.014)
        socket = smooth(abs(height), 0.025, 0.006)
        brow = smooth(height, 0.006, 0.016) * smooth(height, 0.042, 0.022)
        vertex.co.y += side * 0.37 * height * socket
        vertex.co.z += side * (
            _socket_height(x) * socket + brow * 0.0026 * (0.35 - u / 0.022)
        )
    # Only a handful of triangles span each socket. Densify the eye
    # region before turning the portrait toward the sides of the globe.
    bm = bmesh.new()
    bm.from_mesh(mesh)

    def near(v):
        x, y, z = v.co
        return y < -0.055 and abs(orbital_offset(x)) < 0.022 and abs(z - 1.515) < 0.019

    edges = [e for e in bm.edges if any(near(v) for v in e.verts)]
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=4, use_grid_fill=True)
    for v in bm.verts:
        if not near(v):
            continue
        x, y, z = v.co
        u = orbital_offset(x)
        h = z - 1.515
        weight = smooth(abs(h), 0.016, 0.005) * smooth(abs(u), 0.020, 0.010)
        # A rounded centre with a soft falloff around the canthi.
        target = -0.0954 + 0.0059 * (1 - exp(-((u / 0.011) ** 2))) + 0.0006 * u / 0.012
        v.co.y += (target - y) * weight
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def add_glints(col, rig, body):
    _fit_orbits(body.data)

    rest = rig.data.pose_position
    try:
        rig.data.pose_position = "REST"
        bpy.context.view_layer.update()
        bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
    finally:
        rig.data.pose_position = rest
        bpy.context.view_layer.update()

    def surface(u, v):
        # Inverse of the female Portrait UV projection near the eye line.
        x = ((u - 420) / 2.8 - 1) * 0.00164 / 1.75
        z = (
            (1850 - 233 - (v - 424) * (45 / 122 if v >= 424 else 73 / 217))
            * 0.00164
            / 1.75
        )
        z += _socket_height(x)
        point = bvh.ray_cast((x, -0.3, z), (0, 1, 0))[0]
        if point is None:
            raise ValueError("Register the portrait UVs before fitting the eye surface")
        return point

    mat = bpy.data.materials.new("Tear film")
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    photo = tree.nodes.new("ShaderNodeTexImage")
    photo.image = next(
        n.image
        for n in body.data.materials[0].node_tree.nodes
        if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("portrait")
    )
    tree.links.new(photo.outputs[0], bs.inputs[0])
    bs.inputs["IOR"].default_value = 1.376

    pts, faces, coords = [], [], []
    # Inner and outer corners are asymmetrical in the source portrait.
    for sign, center in CENTERS:
        for i in range(41):
            t = (i - 20) / 20
            u = center + sign * t * 38
            curve = max(0, 1 - t * t)
            for j in range(17):
                a = j / 16
                v = 428 - 5 * t + ((a - 0.5) * 23 - 3) * curve**0.76
                p = surface(u, v)
                p.y -= 0.00117 * (4 * a * (1 - a) * curve) ** 0.84 - 0.00011
                k = len(pts)
                pts.append(p)
                coords.append((u / 1536, 1 - v / 1024))
                if i and j:
                    f = (k - 18, k - 17, k, k - 1)
                    faces.append(f if sign > 0 else f[::-1])
    mesh = bpy.data.meshes.new("Corneal reflections")
    mesh.from_pydata(pts, [], faces)
    mesh.materials.append(mat)
    uv = mesh.uv_layers.new(name="Portrait")
    for loop in mesh.loops:
        uv.data[loop.index].uv = coords[loop.vertex_index]
    mesh.shade_smooth()
    mesh.update()
    o = bpy.data.objects.new("Traveller.eyes", mesh)
    col.objects.link(o)
    o.parent = rig
    o.parent_type = "BONE"
    o.parent_bone = "head"
    o.matrix_parent_inverse = (
        rig.data.bones["head"].matrix_local
        @ Matrix.Translation((0, rig.data.bones["head"].length, 0))
    ).inverted()
    # Short fibres follow the upper lid. The crown guides use the same
    # bind-space head transform, so there is no camera-specific placement.
    rng = random.Random(65)
    hair = bpy.data.curves.new("Lid fibres", "CURVE")
    hair.dimensions = "3D"
    hair.bevel_depth = 5e-05
    hair.bevel_resolution = 0
    pigment = bpy.data.materials.new("Eyelash")
    pigment.use_nodes = True
    shader = pigment.node_tree.nodes["Principled BSDF"]
    shader.inputs[0].default_value = (0.014, 0.008, 0.006, 1)
    shader.inputs["Roughness"].default_value = 0.64
    hair.materials.append(pigment)
    for sign, center in CENTERS:
        for _ in range(89):
            t = rng.uniform(-0.76, 1)
            u = center + sign * t * 38
            v = 428 - 5 * t - 15.5 * (1 - t * t) ** 0.76 + rng.uniform(-1.3, 0.5)
            start = surface(u, v)
            curve = hair.splines.new("POLY")
            curve.points.add(6)
            size = rng.uniform(0.0037, 0.0066) * (1 - 0.45 * abs(t - 0.32))
            sweep = rng.uniform(0.09, 0.38) + 0.48 * t
            drop = rng.uniform(0.25, 0.48)
            for i, p in enumerate(curve.points):
                a = i / 6
                p.co = (
                    start.x + size * sign * sweep * a,
                    start.y + 0.0001 - size * a * 0.84,
                    start.z + size * (a * a * 0.55 - a * drop),
                    1.0,
                )
                p.radius = 1 - a * 0.93
    lashes = bpy.data.objects.new("Traveller.lashes", hair)
    col.objects.link(lashes)
    lashes.parent = rig
    lashes.parent_type = "BONE"
    lashes.parent_bone = "head"
    lashes.matrix_parent_inverse = o.matrix_parent_inverse.copy()
    shade_iris(o)
    make_lids(o, lashes, bvh)
    return o


# Iris texture coordinates follow the projected 12 mm eyeball. The tear
# film stays with the eyelids, so the catchlight depends on the environment.
CENTERS = ((-1, 326), (1, 513))
PATCH = 41 * 17
MIDPOINT = PATCH // 2


def shade_iris(o):
    m = o.data
    t = m.materials[0].node_tree
    bs = t.nodes["Principled BSDF"]
    orig = bs.inputs[0].links[0].from_socket
    portrait = t.nodes.new("ShaderNodeUVMap")
    portrait.uv_map = "Portrait"
    t.links.new(portrait.outputs[0], orig.node.inputs["Vector"])
    m.uv_layers.new(name="Gaze", do_init=False)

    def attr(name, values):
        a = m.attributes.new(name=name, type="FLOAT", domain="POINT")
        a.data.foreach_set("value", values)
        n = t.nodes.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs["Fac"]

    def mix(a, b, fac=1, mode="MIX"):
        n = t.nodes.new("ShaderNodeMixRGB")
        n.blend_type = mode
        for socket, val in zip(n.inputs, [fac, a, b], strict=True):
            if isinstance(val, bpy.types.NodeSocket):
                t.links.new(val, socket)
            else:
                socket.default_value = val
        return n.outputs[0]

    u = t.nodes.new("ShaderNodeUVMap")
    u.uv_map = "Gaze"
    photo = t.nodes.new("ShaderNodeTexImage")
    photo.image = next(i for i in bpy.data.images if i.name.startswith("brown_eye"))
    t.links.new(u.outputs[0], photo.inputs["Vector"])
    tone = t.nodes.new("ShaderNodeHueSaturation")
    tone.inputs["Saturation"].default_value = 0.37
    t.links.new(photo.outputs[0], tone.inputs["Color"])
    weight = []
    shadow = []
    for v in m.vertices:
        i, j = divmod(v.index % PATCH, 17)
        x = abs((i - 20) / 20)
        a = j / 16
        weight.append(min(1, max(0, (0.92 - x) * 3.25), a * 6, (1 - a) * 8))
        shadow.append((0.39 + 0.53 * min(1, a * 1.7)) * (1 - 0.37 * x * x))
    iris = mix(tone.outputs[0], attr("Lid occlusion", shadow), mode="MULTIPLY")
    iris = mix(iris, (1, 0.815, 0.8, 1), mode="MULTIPLY")
    iris = mix(iris, (0.004, 0.002, 0.0014, 1), mode="ADD")
    cornea = m.attributes.new(name="Cornea normal", type="FLOAT_VECTOR", domain="POINT")
    n = t.nodes.new("ShaderNodeAttribute")
    n.attribute_name = cornea.name
    trans = t.nodes.new("ShaderNodeVectorTransform")
    trans.vector_type = "NORMAL"
    trans.convert_from = "OBJECT"
    trans.convert_to = "WORLD"
    t.links.new(n.outputs["Vector"], trans.inputs[0])
    t.links.new(trans.outputs[0], bs.inputs["Coat Normal"])
    bs.inputs["Coat Weight"].default_value = 1
    # Art-directed for the shallow eye shell. At preview sample counts
    # the anatomical IOR lost the terminal reflections against the iris.
    bs.inputs["Coat IOR"].default_value = 1.56
    bs.inputs["Coat Roughness"].default_value = 0.033
    t.links.new(mix(orig, iris, attr("Aperture", weight)), bs.inputs[0])
    bs.inputs["Specular IOR Level"].default_value = 0.0
    bs.inputs["Roughness"].default_value = 0.5
    aim_eyes(o)


def aim_eyes(o, target=None):
    m = o.data
    gaze = m.uv_layers.get("Gaze")
    if gaze is None:
        return
    local = o.matrix_world.inverted() @ Vector(target) if target is not None else None
    uv = []
    normals = []
    for side in range(2):
        k = side * PATCH
        center = m.vertices[k + MIDPOINT].co.copy()
        center.z += 0.0012
        origin = center + Vector((0, 0.012, 0))
        forward = (
            (local - origin).normalized() if local is not None else Vector((0, -1, 0))
        )
        rot = forward.rotation_difference(Vector((0, -1, 0)))
        # MPFB brown_eye.png has a 240 px iris around (724, 305).
        for v in m.vertices[k : k + PATCH]:
            radius = v.co - origin
            x, _, z = rot @ radius
            # Rotate the corneal bulge with the iris. A fixed normal
            # field leaves the reflection behind when the gaze drops.
            radial = radius - forward * radius.dot(forward)
            falloff = exp(-radial.length_squared / 0.0073**2)
            normals.extend((radius + 0.52 * falloff * radial).normalized())
            uv.append(((724 + x * 20500) / 1024, 1 - (305 - z * 20500) / 1024))
    m.attributes["Cornea normal"].data.foreach_set("vector", normals)
    for loop in m.loops:
        gaze.data[loop.index].uv = uv[loop.vertex_index]
    m.update()


def lid_grid(eye, side, center, sign, bvh):
    vs, mm, fwd = eye.data.vertices, 0.001, Vector((0, -1, 0))

    def at(i, j):
        i, j = max(0, min(40, i)), max(0.0, min(16.0, j))
        k = min(15, int(j))
        base = side * PATCH + i * 17 + k
        return vs[base].co.lerp(vs[base + 1].co, j - k)

    def socket(x, z):
        p = bvh.ray_cast((x, -0.2, z), (0, 1, 0))[0]
        if p is None:
            raise ValueError(
                "Register both upper eyelids to the portrait before fitting"
            )
        return p

    # The corner columns collapse to a single point in the portrait.
    # Blend their unreliable normals toward the front of the face.
    def normal(i, j, edge):
        n = (at(i + 1, j) - at(i - 1, j)).cross(at(i, j - 0.5) - at(i, j + 0.5))
        n = n.normalized() if n.length > 1e-10 else fwd.copy()
        if n.y > 0:
            n.negate()
        return n.lerp(fwd, 1 - edge).normalized()

    points, coords = [], []
    for i in range(41):
        t = (i - 20) / 20
        edge = max(0.0, 1 - t * t) ** 0.76
        # Follow the socket up from the lash line. Extruding the lid
        # vertically leaves a second dark outline at shallow angles.
        first = at(i, 0) + normal(i, 0, edge) * (max(0.06, 0.51 * edge) * mm)
        clearance = socket(first.x, first.z).y - first.y
        for row in range(19):
            a = row / 18
            if row < 8:
                b = 1 - row / 8
                p = socket(first.x, first.z + (0.2 + 5.6 * edge) * b * mm)
                p.y -= (clearance + 0.27 * mm * edge * b) * (
                    1 - smooth(b, 0.04, 1)
                ) + mm * (0.015 - 0.10 * smooth(b, 0.8, 1))
            else:
                s = (row - 8) / 10
                q = sin(s * pi / 2)
                r = min(1.0, (1 - q) / 0.3)
                lift = max(0.06, (0.21 + 0.3 * sqrt(1 - (1 - r) ** 2)) * edge)
                # With the higher phone the pupil clears the bottom lid,
                # but the old lash line still hid much of the iris.
                j = 3.35 * q
                direction = normal(i, j, edge)
                p = at(i, j) - Vector((0, 0, 0.15 * s * (1 - edge) * mm))
                p += direction * (lift * mm)
            points.append(p)
            u = center + sign * t * 38
            # Avoid repeating the baked lash shadow on the lowered lid.
            v = 428 - 5 * t - ((1 - a) * 17.2 + 15.7) * edge
            coords.append((u / 1536, 1 - v / 1024))
    return points, coords


def make_lids(o, lashes, bvh):
    """Fit a second upper lid for the downward-looking phone pose."""
    # The extra eight rows cover the fixed lash line in the portrait.
    m = o.data
    src = m.materials[0].node_tree
    mat = bpy.data.materials.new("Upper eyelid")
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = 0.57
    pic = tree.nodes.new("ShaderNodeTexImage")
    pic.image = next(
        n.image
        for n in src.nodes
        if n.type == "TEX_IMAGE" and n.image.name.startswith("portrait")
    )
    tint = tree.nodes.new("ShaderNodeMixRGB")
    margin = tree.nodes.new("ShaderNodeAttribute")
    margin.attribute_name = "Lash margin"
    tree.links.new(margin.outputs["Fac"], tint.inputs[0])
    tree.links.new(pic.outputs[0], tint.inputs[1])
    tint.inputs[2].default_value = (0.02, 0.008, 0.006, 1)
    tree.links.new(tint.outputs[0], bs.inputs[0])
    points = []
    faces = []
    coords = []
    for side, (sign, center) in enumerate(CENTERS):
        pts, uvs = lid_grid(o, side, center, sign, bvh)
        base = len(points)
        points.extend(pts)
        coords.extend(uvs)
        for i in range(1, 41):
            for j in range(1, 19):
                idx = base + i * 19 + j
                face = (idx - 20, idx - 19, idx, idx - 1)
                faces.append(face if sign > 0 else face[::-1])
    mesh = bpy.data.meshes.new("Upper lids")
    mesh.from_pydata(points, [], faces)
    mesh.materials.append(mat)
    mesh.attributes.new(name=margin.attribute_name, type="FLOAT", domain="POINT")
    mask = mesh.attributes.new(name="Lid blend", type="FLOAT", domain="POINT")
    rim = mesh.attributes[margin.attribute_name].data
    for vertex in mesh.vertices:
        column, row = divmod(vertex.index, 19)
        u = abs(column % 41 - 20) / 20
        mask.data[vertex.index].value = smooth(row, 0, 5) * smooth(u, 1, 0.65)
        # The projected portrait ends above the original lash shadow.
        rim[vertex.index].value = 0.82 * smooth(row, 12, 17) * smooth(u, 1, 0.68)
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = mask.name
    tree.links.new(attr.outputs["Fac"], bs.inputs["Alpha"])
    uv = mesh.uv_layers.new(name="Portrait")
    for loop in mesh.loops:
        uv.data[loop.index].uv = coords[loop.vertex_index]
    mesh.shade_smooth()
    mesh.update()
    obj = bpy.data.objects.new("Traveller.lids", mesh)
    o.users_collection[0].objects.link(obj)
    obj.parent = o.parent
    obj.parent_type = "BONE"
    obj.parent_bone = "head"
    obj.matrix_parent_inverse = o.matrix_parent_inverse.copy()
    lashes.shape_key_add(name="Basis")
    droop = lashes.shape_key_add(name="Downward gaze")
    idx = 0
    for sp in lashes.data.splines:
        p = sp.points[0].co
        i = min(range(82), key=lambda i: abs(points[i * 19].x - p.x))
        # Anchor each lash at the moving lid instead of translating the
        # small random offset from the source portrait through the eyeball.
        d = points[i * 19 + 18] - p.xyz
        d.x = 0
        # The pitched head already rotates the lashes down. Applying
        # another full lid rotation obscures the pupil at eye level.
        for j in range(len(sp.points)):
            a = j / (len(sp.points) - 1)
            droop.data[idx].co += d + Vector(
                (0, 0.00007 * a * a - 0.00003, -0.00012 * a)
            )
            idx += 1
    obj.hide_render = obj.hide_viewport = True


def set_lids(rig, lowered):
    for child in rig.children:
        if child.name.startswith("Traveller.lids"):
            child.hide_render = child.hide_viewport = not lowered
        elif child.name.startswith("Traveller.lashes") and child.data.shape_keys:
            child.data.shape_keys.key_blocks["Downward gaze"].value = float(lowered)
