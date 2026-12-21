"""Supplement the frontal portrait on the registered passenger's jaw and cheek."""

from passenger_eyes import orbital_offset
from passenger_knit import smooth


def jaw(x, y, z):
    # Approximately 5 cm of underside share a few rows of the frontal
    # portrait. Include depth in V to avoid repeating its baked jaw shadow.
    height = z - 1.415 - 8.25 * x * x
    depth = y + 0.09 - 11 * x * x
    front = smooth(height, 0.018, -0.002) * smooth(z, 1.362, 1.395)
    underside = (
        smooth(depth, -0.010, 0.007)
        * smooth(z, 1.372, 1.402)
        * smooth(height, 0.026, 0.011)
    )
    weight = (
        max(front, underside)
        * smooth(abs(x), 0.06, 0.04)
        * smooth(y, 0.001, -0.015)
        * smooth(z, 1.46, 1.451)
    )
    if x < 0:
        # The long lock on this side belongs to the same mesh as the skin.
        weight *= smooth(x, -0.044, -0.027) * smooth(depth, -0.019, -0.008)
    u = 453 + min(93, max(-93, 1740 * x))
    v = 778 + min(82, max(-15, 1110 * (y + 0.086 - 3.5 * x * x - height)))
    return u, v, weight


def cheek(x, y, z):
    # The exposed cheek loses detail where the side projection fades in.
    weight = (
        0.55
        * smooth(x, 0.026, 0.055)
        * smooth(x, 0.079, 0.069)
        * smooth(y, -0.003, -0.026)
        * smooth(y, -0.102, -0.068)
        * smooth(z, 1.42, 1.447)
        * smooth(z, 1.535, 1.50)
    )
    u = 553 + min(42, max(-41, (y + 0.049 + 0.44 * (x - 0.054)) * 1200))
    v = 541 + min(55, max(-59, (1.478 - z) * 1230))
    return u, v, weight


def fit_skin(mesh):
    tree = mesh.materials[0].node_tree
    base = tree.nodes["Principled BSDF"].inputs["Base Color"]
    image = next(
        n.image
        for n in tree.nodes
        if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("portrait")
    )
    if tuple(image.size) != (1536, 1024):
        raise ValueError("Register the jaw and cheek to the 1536 x 1024 portrait first")
    node, link = tree.nodes.new, tree.links.new
    # The registered portrait already has light falloff under the eyes.
    # Reduce that baked shadow before the overhead lights add a second one.
    shadow = mesh.attributes.new(name="Orbital blend", type="FLOAT", domain="POINT")
    for v in mesh.vertices:
        x, y, z = v.co
        if y < -0.055 and 1.485 < z < 1.52:
            u = orbital_offset(x)
            shadow.data[v.index].value = (
                smooth(y, -0.055, -0.08)
                * smooth(abs(u), 0.03, 0.015)
                * smooth(z, 1.485, 1.504)
                * smooth(z, 1.52, 1.509)
            )
    mask = node("ShaderNodeAttribute")
    mask.attribute_name = shadow.name
    light = node("ShaderNodeMixRGB")
    light.blend_type = "MULTIPLY"
    light.inputs[2].default_value = (1.18, 1.22, 1.22, 1)
    link(mask.outputs["Fac"], light.inputs[0])
    link(base.links[0].from_socket, light.inputs[1])
    link(light.outputs[0], base)
    for name, project in (("Under jaw", jaw), ("Cheek tone", cheek)):
        # Like the Ortho layers, store U, V and coverage together in bind
        # space. Two more UV layers exceed this mesh's UV map limit.
        field = mesh.attributes.new(name=name, type="FLOAT_VECTOR", domain="POINT")
        for vertex in mesh.vertices:
            u, v, weight = project(*vertex.co)
            field.data[vertex.index].vector = (u / 1536, 1 - v / 1024, weight)
        attr = node("ShaderNodeAttribute")
        attr.attribute_name = field.name
        mask = node("ShaderNodeSeparateXYZ")
        link(attr.outputs["Vector"], mask.inputs[0])
        sample = node("ShaderNodeTexImage")
        sample.image = image
        link(attr.outputs["Vector"], sample.inputs["Vector"])
        patch = sample.outputs[0]
        if project is jaw:
            # Match the lighter neck swatch to the surrounding diffuse colour.
            shade = node("ShaderNodeMixRGB")
            shade.blend_type = "MULTIPLY"
            shade.inputs[0].default_value = 1
            shade.inputs[2].default_value = (0.842, 0.805, 0.81, 1)
            link(patch, shade.inputs[1])
            patch = shade.outputs[0]
        blend = node("ShaderNodeMixRGB")
        link(mask.outputs["Z"], blend.inputs[0])
        link(base.links[0].from_socket, blend.inputs[1])
        link(patch, blend.inputs[2])
        link(blend.outputs[0], base)
    mesh.update()
