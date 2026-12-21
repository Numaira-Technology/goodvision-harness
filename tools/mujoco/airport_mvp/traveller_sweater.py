"""Bind-space relief on the long MPFB sweater. Distances in metres."""

from math import atan2, exp, sin

from mathutils.kdtree import KDTree
from passenger_knit import add_knit, ridge, smooth
from traveller_fabric import fabric_strip


def edge_tree(mesh):
    edges = {}
    for loop in mesh.loops:
        edges[loop.edge_index] = edges.get(loop.edge_index, 0) + 1
    border = {i for e in mesh.edges if edges.get(e.index) == 1 for i in e.vertices}
    tree_border = KDTree(len(border))
    for i in border:
        tree_border.insert(mesh.vertices[i].co, i)
    tree_border.balance()
    return tree_border


def fit_long_sweater(top, tree, image, base):
    mesh = top.data
    tree_border = edge_tree(mesh)
    trim = []
    rings = []
    tones = []
    if not mesh.shape_keys:
        top.shape_key_add(name="Basis")
    shape = top.shape_key_add(name="Pullover folds", from_mix=False)
    for vertex in mesh.vertices:
        x, y, z = top.matrix_world @ vertex.co
        arm = sum(
            g.weight
            for g in vertex.groups
            if "arm_" in top.vertex_groups[g.group].name
            or "hand_" in top.vertex_groups[g.group].name
        )
        dist = tree_border.find(vertex.co)[2]
        scale = 0.046 if arm > 0.45 else 0.023 if z > 1.18 else 0.044
        band = dist / scale
        trim.append(min(band, 4))
        if arm > 0.45:
            # project off the sleeve centreline in the MPFB A-pose
            a = abs(x)
            theta = atan2(
                (a - 0.29) * 0.72 - (1.14 - z) * 0.69,
                -(y + 0.066 + max(0.0, 1.136 - z) * 0.85),
            )
            s = 0.54 * (a - 0.17) + 0.73 * (1.25 - z) + 0.42 * (-y - 0.055)
            phase = s + 0.014 * sin(theta + 0.6) + 0.021 * sin(theta * 2 + 0.9)
            lift = (
                0.011 * ridge(phase - 0.29, 0.026)
                + 0.009 * ridge(phase - 0.39, 0.023)
                + 0.007 * ridge(phase - 0.46, 0.022)
            )
            lift *= smooth(s, 0.10, 0.20) * smooth(s, 0.55, 0.47)
            v = 0.67 - 0.40 * s
            count = 1
            amount = 0.18 * smooth(s, 0.14, 0.20)
            lift *= 0.85
        else:
            theta = atan2(x, -(y + 0.045))
            v = 0.426 + 0.374 * (z - 0.71)
            count = 2
            amount = 0.19 * smooth(z, 1.26, 1.13)
            lift = 0.0
            for centre, tilt, amplitude in [
                (-0.118, 0.18, 0.013),
                (0.081, -0.2, 0.016),
                (-0.037, 0.04, 0.008),
                (0.139, -0.18, 0.008),
            ]:
                p = x - centre + tilt * (z - 0.93) + 0.012 * sin(z * 14 + theta * 0.5)
                lift += amplitude * ridge(p, 0.032) * exp(-(((z - 0.916) / 0.193) ** 2))
            lift += (
                0.016
                * ridge(z - 0.879 - 0.35 * x - 0.016 * sin(17 * x), 0.026)
                * exp(-(((x + 0.04) / 0.134) ** 2))
            )
            lift += (
                0.011
                * ridge(z - 0.989 + 0.46 * x, 0.032)
                * exp(-(((x - 0.082) / 0.087) ** 2))
            )
            lift *= (
                smooth(abs(y + 0.045), 0.02, 0.113)
                * smooth(z, 0.735, 0.859)
                * smooth(z, 1.25, 1.173)
            )
            lift *= 1.48
        if arm > 0.45:
            lift += 0.007 * ridge(dist - 0.068, 0.018) - 0.003 * smooth(band, 1.1, 0.3)
        lift += 0.0038 * ridge(band - 0.79, 0.31)
        tones.append(amount)
        shape.data[vertex.index].co += vertex.normal * lift
        rings.append((theta, max(0.425, min(0.671, v)), count))
    shape.value = 1.0
    rim = top.modifiers.new("Bound edges", "SOLIDIFY")
    rim.thickness = 0.0034
    rim.offset = 0.15
    top.modifiers.move(len(top.modifiers) - 1, 1)
    # Use only the centre of the plate, between the two hands and below the neck.
    sample = fabric_strip(mesh, tree, image, rings, 1087 / 1802, 1179 / 1802)
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mask = mesh.attributes.new(name="Drape", type="FLOAT", domain="POINT")
    mask.data.foreach_set("value", tones)
    factor = tree.nodes.new("ShaderNodeAttribute")
    factor.attribute_name = mask.name
    tree.links.new(factor.outputs["Fac"], mix.inputs[0])
    mix.inputs[1].default_value = base.default_value
    tree.links.new(sample, mix.inputs[2])
    tree.links.new(mix.outputs[0], base)

    coords = tree.nodes.new("ShaderNodeUVMap")
    coords.uv_map = "Fabric strip"
    scale = tree.nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = (0.23, 2.48, 0)
    tree.links.new(coords.outputs[0], scale.inputs[0])
    local = tree.nodes.new("ShaderNodeMath")
    local.operation = "MULTIPLY"
    local.inputs[1].default_value = 3.5
    tree.links.new(factor.outputs["Fac"], local.inputs[0])
    add_knit(
        tree, tree.nodes.get("Principled BSDF"), local.outputs[0], scale.outputs[0]
    )

    binding(tree, mesh, trim)


def binding(tree, mesh, trim):
    mesh.attributes.new(name="Binding", type="FLOAT", domain="POINT").data.foreach_set(
        "value", trim
    )
    edge = tree.nodes.new("ShaderNodeAttribute")
    edge.attribute_name = "Binding"
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    gradient = ramp.color_ramp
    gradient.interpolation = "EASE"
    gradient.elements[0].color = (0.89, 0.85, 0.85, 1)
    gradient.elements[1].color = (1, 1, 1, 1)
    for point, value in [(0.64, 0.89), (0.78, 1.035), (0.89, 0.77)]:
        gradient.elements.new(point).color = (value, value, value, 1)
    tree.links.new(edge.outputs["Fac"], ramp.inputs[0])
    seam = tree.nodes.new("ShaderNodeMixRGB")
    seam.blend_type = "MULTIPLY"
    seam.inputs[0].default_value = 1
    color = tree.nodes.get("Principled BSDF").inputs[0]
    tree.links.new(color.links[0].from_socket, seam.inputs[1])
    tree.links.new(ramp.outputs[0], seam.inputs[2])
    tree.links.new(seam.outputs[0], color)
