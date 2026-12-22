"""Rest-space folds and knit stitches for the fitted pullover."""

from math import atan2, cos, exp, pi, sin

from mathutils import Vector
from traveller_fabric import fabric_strip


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


def fit_sweater(o):
    m = o.data

    shape = o.shape_key_add(name="Knit drape", from_mix=False)
    mask = []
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
        angle = atan2(dx, -dy)
        xy.append((angle, 0.059 if arm else 0.149, z))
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
    WALE, COURSE = 0.0025, 0.0019  # stitch width / height (m)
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
    v = math(
        "SUBTRACT", math("DIVIDE", sep.outputs[1], COURSE), math("MULTIPLY", a, SLOPE)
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
    link(height, bump.inputs["Height"])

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
    link(math("MULTIPLY_ADD", height, 0.41, 0.86), layer.inputs[2])
    link(layer.outputs[0], color)
    return bump
