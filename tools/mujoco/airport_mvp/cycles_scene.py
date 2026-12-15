"""Blender worker for render_stills.py. Geometry, light and looks come from USD."""

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

job = Path(sys.argv[-1])
data = json.loads(job.read_text())
parts = {p["name"]: p for p in data["parts"]}
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
if not data["cpu"]:
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.refresh_devices()
        if any(d.type == backend for d in prefs.devices):
            for device in prefs.devices:
                device.use = device.type == backend
            scene.cycles.device = "GPU"
            break
scene.cycles.samples = data["samples"]
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 5
scene.cycles.glossy_bounces = 4
scene.cycles.sample_clamp_indirect = 5
scene.cycles.adaptive_threshold = 0.009
scene.render.resolution_x = data["width"]
scene.render.resolution_y = round(data["width"] * 9 / 16)
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - High Contrast"
scene.view_settings.exposure = 0.50
scene.render.use_persistent_data = True
# A relative exposure scale shared by sky, directional and local sources.
unit = 0.001
cache = {}


def material(key):
    if key in cache:
        return cache[key]
    look = data["materials"][key]
    mat = bpy.data.materials.new(key)
    cache[key] = mat
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    surface = nodes["Principled BSDF"]
    output = nodes["Material Output"].inputs["Surface"]
    inputs = surface.inputs
    color = look["rgb"]
    inputs["Base Color"].default_value = (*color, 1)
    inputs["Roughness"].default_value = look["roughness"]
    inputs["Metallic"].default_value = look["metallic"]
    if look["opacity"] < 1:
        # Thin glazing, two interfaces. Use straight transmission for daylight.
        glass = nodes.new("ShaderNodeBsdfTransparent")
        alpha = math.sqrt(0.5) if key.startswith("skylight") else 1 - look["opacity"]
        glass.inputs["Color"].default_value = (alpha * 0.985, alpha, alpha, 1)
        glossy = nodes.new("ShaderNodeBsdfAnisotropic")
        glossy.inputs["Roughness"].default_value = 0.04
        # Thin panes have no refracted exit ray. Use equal grazing falloff
        # on both faces so the second face cannot turn the skylight black.
        fres = nodes.new("ShaderNodeLayerWeight")
        fres.inputs["Blend"].default_value = 0.18
        mix = nodes.new("ShaderNodeMixShader")
        link(fres.outputs["Facing"], mix.inputs[0])
        link(glass.outputs[0], mix.inputs[1])
        link(glossy.outputs[0], mix.inputs[2])
        link(mix.outputs[0], output)
        return mat

    def image(role):
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(
            data["images"][look["maps"][role]], check_existing=True
        )
        if role in ("roughness", "normal"):
            tex.image.colorspace_settings.name = "Non-Color"
        return tex.outputs[0]

    if "emissiveColor" in look["maps"]:
        link(image("emissiveColor"), inputs["Emission Color"])
        inputs["Emission Strength"].default_value = look["screen_nits"] * unit
    elif max(look["glow"]) > 0:
        inputs["Emission Color"].default_value = (
            *[c / max(look["glow"]) for c in look["glow"]],
            1,
        )
        inputs["Emission Strength"].default_value = max(look["glow"]) * unit
    if "diffuseColor" in look["maps"]:
        link(image("diffuseColor"), inputs["Base Color"])
        link(image("roughness"), inputs["Roughness"])
        normal = nodes.new("ShaderNodeNormalMap")
        normal.inputs["Strength"].default_value = 0.55
        link(image("normal"), normal.inputs["Color"])
        link(normal.outputs["Normal"], inputs["Normal"])
    elif key.startswith(
        (
            "wood_slat",
            "oak",
            "steel",
            "granite_wall",
            "laminate",
            "plaster",
            "shutter",
            "ceiling",
        )
    ):
        wood = key.startswith(("wood_slat", "oak"))
        metal = look["metallic"] > 0.5
        tex = nodes.new("ShaderNodeTexNoise")
        coord = nodes.new("ShaderNodeTexCoord")
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = (
            (35, 38, 1.3) if wood else ((2, 2, 430) if metal else (55, 55, 55))
        )
        link(coord.outputs["Object"], scale.inputs[0])
        link(scale.outputs[0], tex.inputs["Vector"])
        tex.inputs["Scale"].default_value = 1.7
        tex.inputs["Detail"].default_value = 4
        mix = nodes.new("ShaderNodeMixRGB")
        strength = 0.44 if wood else 0.10
        mix.inputs[1].default_value = (*[c * (1 - strength) for c in color], 1)
        mix.inputs[2].default_value = (*[c * (1 + strength) for c in color], 1)
        link(tex.outputs["Fac"], mix.inputs[0])
        link(mix.outputs[0], inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00012 if metal else 0.0003
        bump.inputs["Strength"].default_value = 0.19
        link(tex.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], inputs["Normal"])
    if key == "ceiling":
        # A perforated panel ceiling with narrow joints across adjacent strips.
        point = nodes.new("ShaderNodeNewGeometry")
        separate = nodes.new("ShaderNodeSeparateXYZ")
        link(point.outputs["Position"], separate.inputs[0])

        def calc(op, x, y):
            node = nodes.new("ShaderNodeMath")
            node.operation = op
            link(x, node.inputs[0])
            if isinstance(y, float):
                node.inputs[1].default_value = y
            else:
                link(y, node.inputs[1])
            return node.outputs[0]

        lines = []
        for axis, pitch in enumerate((1.5, 3.0)):
            phase = calc("FRACT", calc("DIVIDE", separate.outputs[axis], pitch), 0.0)
            lines.append(calc("LESS_THAN", phase, 0.007 / pitch))
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = (*color, 1)
        mix.inputs[2].default_value = (0.18, 0.17, 0.16, 1)
        link(calc("MAXIMUM", *lines), mix.inputs[0])
        link(mix.outputs[0], inputs["Base Color"])
    return mat


meshes = {}


def geometry(p):
    shape = p["shape"]
    dims = p["size"]
    look = data["materials"][p["material"]]
    is_panel = "u" in p
    radius = 0
    if (
        shape == "box"
        and not is_panel
        and p["class"]
        in {
            "checkin_counter",
            "kiosk",
            "information_desk",
            "baggage_belt",
            "baggage_scale",
            "monitor",
            "partition",
            "sign",
            "pillar",
            "display",
            "bulkhead",
            "luggage",
        }
    ):
        radius = min(0.007, min(dims) * 0.23)
        if p["class"] == "information_desk":
            radius = min(radius, 0.0014)
    if p["class"] == "luggage":
        radius = min(0.045, min(dims) * 0.54)
    key = (shape, *dims, p["material"], tuple(p.get("u", [])), radius)
    if key in meshes:
        return meshes[key]
    bm = bmesh.new()
    if shape == "box":
        bmesh.ops.create_cube(bm, size=2)
        bmesh.ops.scale(bm, vec=Vector(dims), verts=list(bm.verts))
        if radius:
            bmesh.ops.bevel(
                bm,
                geom=list(bm.edges),
                offset=radius,
                segments=3,
                affect="EDGES",
                clamp_overlap=True,
            )
    elif shape == "cylinder":
        r, h = dims
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=128 if r > 0.3 else 28,
            radius1=r,
            radius2=r,
            depth=h * 2,
        )
        for f in bm.faces:
            f.smooth = len(f.verts) == 4
    elif shape in ("sphere", "ellipsoid"):
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1)
        bmesh.ops.scale(
            bm,
            vec=Vector(dims * 3 if shape == "sphere" else dims),
            verts=list(bm.verts),
        )
        for f in bm.faces:
            f.smooth = True
    else:
        raise ValueError(shape)
    if is_panel or "diffuseColor" in look["maps"]:
        uv = bm.loops.layers.uv.new()
        for face in bm.faces:
            for loop in face.loops:
                x, y, z = loop.vert.co
                if is_panel:
                    left, right = p["u"]
                    loop[uv].uv = (
                        left + (right - left) * (0.5 + 0.5 * x / dims[0]),
                        0.5 + 0.5 * z / dims[2],
                    )
                else:
                    tx, ty = look["tiling"]
                    loop[uv].uv = (x * tx, y * ty)
    mesh = bpy.data.meshes.new(p["name"])
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material(p["material"]))
    meshes[key] = mesh
    return mesh


def place(name, block, pos):
    obj = bpy.data.objects.new(name, block)
    scene.collection.objects.link(obj)
    obj.location = pos
    obj.rotation_mode = "QUATERNION"
    return obj


for name, p in parts.items():
    obj = place(name, geometry(p), p["pos"])
    obj.rotation_quaternion = p["quat"]
    obj["instance_id"] = p["id"]

sun, direction, sky = data["daylight"]
scene.world = bpy.data.worlds.new("Daylight")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.76, 0.87, 1.0, 1.0)
bg.inputs["Strength"].default_value = sky * unit / math.pi
light = bpy.data.lights.new("Sun", "SUN")
light.energy = sun * unit
light.color = (1, 0.88, 0.74)
light.angle = math.radians(1.8)
place("Sun", light, (0, 0, 0)).rotation_quaternion = (-Vector(direction)).to_track_quat(
    "-Z", "Y"
)
for i, s in enumerate(data["spots"]):
    light = bpy.data.lights.new("Spot", "SPOT")
    light.energy = s["cd"] * 4 * math.pi * unit
    light.spot_size = math.radians(2 * s["half"])
    light.spot_blend = 0.45
    warm = max(0, min(1, (6500 - s["temp"]) / 3000))
    light.color = (1, 1 - 0.19 * warm, 1 - 0.38 * warm)
    light.shadow_soft_size = 0.055
    place(
        str(i), light, Vector(s["pos"]) + Vector(s["aim"]) * 0.08
    ).rotation_quaternion = Vector(s["aim"]).to_track_quat("-Z", "Y")

cam = bpy.data.cameras.new("Architectural camera")
scene.camera = place("Camera", cam, (0, 0, 0))
cam.clip_end = 500
print(
    "Cycles",
    len(parts),
    "instances",
    len(meshes),
    "meshes",
    len(data["spots"]),
    "spots",
    scene.cycles.device,
    flush=True,
)
for name in data["views"]:
    pose = data["cameras"][name]
    eye, target, cam.lens = Vector(pose["eye"]), Vector(pose["target"]), pose["lens"]
    scene.view_settings.exposure = {
        "counter": 1.5,
        "column": -0.39,
        "atrium": -0.82,
        "hall": 0.05,
        "gallery": -0.43,
    }.get(name, 0.54)
    scene.camera.location = eye
    scene.camera.rotation_quaternion = (target - eye).to_track_quat("-Z", "Y")
    scene.render.filepath = str(job.parent / (name + ".png"))
    bpy.ops.render.render(write_still=True)
