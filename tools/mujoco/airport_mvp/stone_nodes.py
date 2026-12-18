"""Use the linear atlas once, in hall coordinates, on the entire stone floor."""

from pathlib import Path


def bind_finish(tree, image, period):
    if not 0 < period < float("inf"):
        raise ValueError("Invalid stone texture period")
    nodes = tree.nodes
    link = tree.links.new
    textures = [n for n in nodes if n.type == "TEX_IMAGE" and n.image]
    roughness = [
        n
        for n in textures
        if Path(n.image.filepath).name.startswith(("floor_roughness", "stone-"))
    ]
    if len(roughness) != 1:
        raise ValueError(f"Expected a single stone finish, got {len(roughness)}")
    tex = roughness[0]
    tex.image = image
    image.colorspace_settings.name = "Non-Color"
    scale = nodes.get("Stone XY")
    if scale is None:
        world = nodes.new("ShaderNodeNewGeometry")
        scale = nodes.new("ShaderNodeVectorMath")
        scale.name = "Stone XY"
        scale.operation = "SCALE"
        link(world.outputs["Position"], scale.inputs[0])
    scale.inputs["Scale"].default_value = 1 / period
    for node in textures:
        node.extension = "REPEAT"
        link(scale.outputs[0], node.inputs["Vector"])
    link(tex.outputs["Color"], nodes["Principled BSDF"].inputs["Roughness"])
