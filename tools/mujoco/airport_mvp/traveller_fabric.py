"""Cylindrical cloth sampling in the fitting pose."""

from math import pi, sin


def strip_uv(mesh, name, rings):
    # Store the unfolded distance per face corner. Folding at the
    # vertices smears across every triangle straddling a turnaround.
    active = mesh.uv_layers.active_index
    layer = mesh.uv_layers.new(name=name, do_init=False)
    mesh.uv_layers.active_index = active
    for face in mesh.polygons:
        angles = [rings[i][0] for i in face.vertices]
        seam = max(angles) - min(angles) > pi
        for j in face.loop_indices:
            theta, v, n = rings[mesh.loops[j].vertex_index]
            if seam and theta < 0:
                theta += 2 * pi
            warp = 0.04 * (sin(theta + 14 * v) + 0.5 * sin(2 * theta - 23 * v + 1.3))
            layer.data[j].uv = (0.37 + n * (theta + warp) / pi, v)


def fabric_strip(mesh, tree, image, rings, low, high):
    """Mirror a clean swatch around integer turns of each garment panel."""
    name = "Fabric strip"
    strip_uv(mesh, name, rings)
    new = tree.nodes.new
    link = tree.links.new
    uv = new("ShaderNodeUVMap")
    uv.uv_map = name
    split = new("ShaderNodeSeparateXYZ")
    link(uv.outputs[0], split.inputs[0])
    fold = new("ShaderNodeMath")
    fold.operation = "PINGPONG"
    link(split.outputs[0], fold.inputs[0])
    fold.inputs[1].default_value = 1.0
    scale = new("ShaderNodeMath")
    scale.operation = "MULTIPLY_ADD"
    link(fold.outputs[0], scale.inputs[0])
    scale.inputs[1].default_value = high - low
    scale.inputs[2].default_value = low
    combine = new("ShaderNodeCombineXYZ")
    link(scale.outputs[0], combine.inputs[0])
    link(split.outputs[1], combine.inputs[1])
    tex = new("ShaderNodeTexImage")
    tex.image = image
    link(combine.outputs[0], tex.inputs[0])
    return tex.outputs[0]
