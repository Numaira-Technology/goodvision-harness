"""Blender worker for render_stills.py. Geometry, light and looks come from USD."""

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

# Blender's background Python starts outside the scene generator.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lighting import Daylight
from materials import FLOOR_TILE_M

job = Path(sys.argv[-1])
data = json.loads(job.read_text(encoding="utf-8"))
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
scene.cycles.sample_clamp_indirect = 12
scene.cycles.adaptive_threshold = 0.009
scene.render.resolution_x = data["width"]
scene.render.resolution_y = round(data["width"] * 9 / 16)
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = 0.50
scene.render.use_persistent_data = True
# A relative exposure scale shared by sky, directional and local sources.
unit = 0.001
cache = {}


spill = data.get("ceiling_spill")
if spill:
    wash = bpy.data.images.new(
        "LED bounce", width=spill["width"], height=spill["height"], float_buffer=True
    )
    wash.colorspace_settings.name = "Non-Color"
    wash.pixels.foreach_set([v / 255 for v in spill["rgba"]])


def ceiling_bounce(nodes, link, position, inputs):
    # A view-only correction to indirect colour. Do not make the ceiling
    # illuminate other surfaces or contribute a second time to diffuse rays.
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Location"].default_value = (
        *[-a / b for a, b in zip(spill["origin"], spill["span"], strict=True)],
        0,
    )
    mapping.inputs["Scale"].default_value = (*[1 / s for s in spill["span"]], 1)
    link(position, mapping.inputs["Vector"])
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = wash
    tex.extension = "CLIP"
    link(mapping.outputs["Vector"], tex.inputs["Vector"])
    path = nodes.new("ShaderNodeLightPath")
    visible = nodes.new("ShaderNodeMath")
    visible.operation = "MAXIMUM"
    link(path.outputs["Is Camera Ray"], visible.inputs[0])
    link(path.outputs["Is Glossy Ray"], visible.inputs[1])
    power = nodes.new("ShaderNodeMath")
    power.operation = "MULTIPLY"
    power.inputs[1].default_value = 0.12
    link(visible.outputs[0], power.inputs[0])
    link(tex.outputs["Color"], inputs["Emission Color"])
    link(power.outputs[0], inputs["Emission Strength"])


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
    if key == "solid_surface":
        # Satin cast counter. Keep the soft grazing highlight clear of the
        # much rougher, high-contrast stipple used for painted partitions.
        inputs["IOR"].default_value = 1.48
        inputs["Coat Weight"].default_value = 0.12
        inputs["Coat Roughness"].default_value = 0.22
    elif key.startswith("fabric"):
        # S08: woven webbing with a satin sheen along the warp.
        inputs["Sheen Weight"].default_value = 0.23
        inputs["Sheen Roughness"].default_value = 0.42
        thread = nodes.new("ShaderNodeTexNoise")
        thread.inputs["Scale"].default_value = 680
        thread.inputs["Detail"].default_value = 1
        link(nodes.new("ShaderNodeNewGeometry").outputs["Position"], thread.inputs[0])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00018
        bump.inputs["Strength"].default_value = 0.26
        link(thread.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], inputs["Normal"])
    elif key == "champagne":
        inputs["Anisotropic"].default_value = 0.32
    elif key == "island_carpet":
        # One planar weave across the straight run and both curved returns.
        inputs["Specular IOR Level"].default_value = 0.16
        inputs["Sheen Weight"].default_value = 0.18
        inputs["Sheen Roughness"].default_value = 0.85
        if "diffuseColor" in look["maps"]:
            point = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
            scale = nodes.new("ShaderNodeVectorMath")
            scale.operation = "MULTIPLY"
            scale.inputs[1].default_value = (*look["tiling"], 0)
            link(point, scale.inputs[0])
            weave = image("diffuseColor")
            link(scale.outputs[0], weave.node.inputs["Vector"])
            link(weave, inputs["Base Color"])
            fibres = nodes.new("ShaderNodeTexNoise")
            fibres.inputs["Scale"].default_value = 320
            fibres.inputs["Detail"].default_value = 2
            link(point, fibres.inputs["Vector"])
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Distance"].default_value = 0.0006
            bump.inputs["Strength"].default_value = 0.25
            link(fibres.outputs["Fac"], bump.inputs["Height"])
            link(bump.outputs[0], inputs["Normal"])
    elif "diffuseColor" in look["maps"]:
        link(image("diffuseColor"), inputs["Base Color"])
        link(image("roughness"), inputs["Roughness"])
        normal = nodes.new("ShaderNodeNormalMap")
        normal.inputs["Strength"].default_value = 0.028
        link(image("normal"), normal.inputs["Color"])
        link(normal.outputs["Normal"], inputs["Normal"])
    elif key.startswith(("boulder", "granite_wall", "shrub")):
        # S03: larger broken surfaces below the finely dressed wall blocks.
        # World coordinates keep the grain continuous across overlapping lobes.
        rock = key.startswith("boulder")
        shrub = key.startswith("shrub")
        point = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 2.7 if rock else (17 if shrub else 9)
        tex.inputs["Detail"].default_value = 6.0
        tex.inputs["Roughness"].default_value = 0.68
        link(point, tex.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        low, high = ramp.color_ramp.elements
        low.position = 0.34
        high.position = 0.66
        contrast = 0.48 if rock else (0.63 if shrub else 0.23)
        low.color = (*[c * (1 - contrast) for c in color], 1)
        high.color = (*[c * (1 + contrast) for c in color], 1)
        link(tex.outputs["Fac"], ramp.inputs[0])
        link(ramp.outputs[0], inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.092 if rock else 0.015
        bump.inputs["Strength"].default_value = 0.75 if rock else 0.42
        link(tex.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], inputs["Normal"])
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
    if key.startswith("ceiling") or (
        key == "stone_floor" and "diffuseColor" in look["maps"]
    ):
        # The stone map has submillimetre grout lines which disappear in
        # texture mipmaps. Preserve the slab boundaries in world space.
        point = nodes.new("ShaderNodeNewGeometry")
        if spill and key.startswith("ceiling"):
            ceiling_bounce(nodes, link, point.outputs["Position"], inputs)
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

        stone = key == "stone_floor"
        pitch_xy = (FLOOR_TILE_M, FLOOR_TILE_M) if stone else (1.5, 3.0)
        lines = []
        for axis, pitch in enumerate(pitch_xy):
            phase = calc("FRACT", calc("DIVIDE", separate.outputs[axis], pitch), 0.0)
            lines.append(calc("LESS_THAN", phase, (0.003 if stone else 0.007) / pitch))
        mix = nodes.new("ShaderNodeMixRGB")
        if stone:
            # Break up the 20 cm repeats of the source scan. Use its measured
            # mean and the scan itself, plus fine irregular mineral flecks.
            granite = nodes.new("ShaderNodeMixRGB")
            granite.inputs[0].default_value = 0.50
            granite.inputs[1].default_value = (*[v * 0.72 for v in color], 1)
            link(inputs["Base Color"].links[0].from_socket, granite.inputs[2])
            fleck = nodes.new("ShaderNodeTexNoise")
            fleck.inputs["Scale"].default_value = 106
            fleck.inputs["Detail"].default_value = 2
            link(point.outputs["Position"], fleck.inputs[0])
            speckle = nodes.new("ShaderNodeMixRGB")
            speckle.blend_type = "MULTIPLY"
            speckle.inputs[0].default_value = 1
            link(granite.outputs[0], speckle.inputs[1])
            link(
                calc("ADD", calc("MULTIPLY", fleck.outputs["Fac"], 1.76), 0.09),
                speckle.inputs[2],
            )
            link(speckle.outputs[0], mix.inputs[1])
            # The polished face varies locally, even within a single slab.
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 1.1
            noise.inputs["Detail"].default_value = 5
            link(point.outputs["Position"], noise.inputs[0])
            polish = calc("MULTIPLY", noise.outputs["Fac"], 0.017)
            rough = inputs["Roughness"].links[0].from_socket
            link(
                calc("ADD", calc("MULTIPLY", rough, 0.32), polish), inputs["Roughness"]
            )
        else:
            mix.inputs[1].default_value = (*color, 1)
        mix.inputs[2].default_value = (0.18, 0.17, 0.16, 1)
        link(calc("MAXIMUM", *lines), mix.inputs[0])
        link(mix.outputs[0], inputs["Base Color"])
    if key == "stone_floor" and "roughness" in look["maps"]:
        path = Path(data["images"][look["maps"]["roughness"]])
        if path.name.startswith("stone-"):
            from stone_nodes import bind_finish

            bind_finish(
                mat.node_tree,
                bpy.data.images.load(str(path), check_existing=True),
                1 / look["tiling"][0],
            )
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
    join = tuple(p.get("join_z", ()))
    key = (shape, *dims, p["material"], tuple(p.get("u", [])), radius, join)
    if key in meshes:
        return meshes[key]
    bm = bmesh.new()
    if shape == "box":
        bmesh.ops.create_cube(bm, size=2)
        bmesh.ops.scale(bm, vec=Vector(dims), verts=list(bm.verts))
        if join:
            face, left, right = join
            for vertex in bm.verts:
                if vertex.co.z * face > 0:
                    vertex.co.z += left if vertex.co.x < 0 else right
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


collections = {}


def department(name, block):
    if isinstance(block, bpy.types.Camera):
        return "01 · Cameras"
    if isinstance(block, bpy.types.Light):
        return "02 · Daylight" if block.type != "SPOT" else "03 · Fittings"
    if name.startswith("island_5_"):
        detail = name[9:]
        if detail.startswith(
            ("ring", "soffit", "trim", "task", "edge", "lamp", "letter")
        ):
            return "F · Canopy"
        if detail.startswith(("pod", "carpet")) or "_pod_" in detail:
            return "F · Service desk"
        if detail.startswith(("kiosk", "totem")):
            return "F · Kiosks"
        if parts[name]["class"] in ("stanchion", "queue_belt"):
            return "F · Queue"
        return "F · Counters"
    if name.startswith("island_"):
        return "Hall · Island " + "ABCDEF"[int(name.split("_")[1])]
    if name in parts:
        return "Hall · " + name.split("_")[0].capitalize()
    return "Studio · Details"


def place(name, block, pos, *, section=None):
    obj = bpy.data.objects.new(name, block)
    group = scene.collection
    if data.get("studio"):
        key = section or department(name, block)
        if key not in collections:
            collections[key] = bpy.data.collections.new(key)
            scene.collection.children.link(collections[key])
        group = collections[key]
    group.objects.link(obj)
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
# Sample the recorded CIE sky rather than filling the lower hemisphere
# with zenith light. Blender equirectangular maps begin at the nadir.
day = Daylight(sun, direction, sky)
rows = 128
dome = bpy.data.images.new(
    "Exterior luminance", width=8, height=rows, float_buffer=True
)
pixels = []
for j in range(rows):
    elevation = math.sin(math.pi * ((j + 0.5) / rows - 0.5))
    if elevation > 0:
        level = day.sky_nits(elevation)
        tint = (0.78, 0.94, 1.20)
    else:
        level = day.ground_nits()
        tint = (1.04, 1.0, 0.94)
    pixels.extend([*(level * unit * c for c in tint), 1.0] * 8)
dome.pixels.foreach_set(pixels)
env = scene.world.node_tree.nodes.new("ShaderNodeTexEnvironment")
env.image = dome
scene.world.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 1
light = bpy.data.lights.new("Sun", "SUN")
light.energy = sun * unit
light.color = (1, 0.94, 0.87)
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


def render_view(name):
    pose = data["cameras"][name]
    eye, target, cam.lens = Vector(pose["eye"]), Vector(pose["target"]), pose["lens"]
    scene.view_settings.exposure = {
        "counter": 1.5,
        "column": -0.39,
        "atrium": -0.82,
        "hall": 0.05,
        "gallery": -0.43,
        "island": 0.84,
        "west": 0.60,
        # These views meter on the shaded work area under the low canopy.
        "belt": 1.20,
        "arcade": -0.24,
        "queue": 1.20,
        "bank": 1.20,
        "close": 0.94,
        "weave": 0.94,
        "apron": 0.78,
    }.get(name, 0.54)
    if data.get("baseline"):
        cam.sensor_fit = "HORIZONTAL"
        cam.sensor_width = 36
        cam.shift_y = pose["shift_y"]
        cam.clip_start = 0.05
        scene.render.resolution_y = round(data["width"] * pose["aspect"])
        scene.view_settings.exposure = 0.60
    scene.camera.location = eye
    scene.camera.rotation_quaternion = (target - eye).to_track_quat("-Z", "Y")
    scene.render.filepath = str(job.parent / (name + ".png"))
    bpy.ops.render.render(write_still=True)


if not data.get("passengers") and not data.get("studio"):
    for name in data["views"]:
        render_view(name)
