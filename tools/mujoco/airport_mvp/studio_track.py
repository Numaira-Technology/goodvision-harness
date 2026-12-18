"""Render the packed F-island camera track in Blender, without a browser.

Use the same file, samples and resolution for every frame in an output directory.
The output numbers are zero-based and the native Blender timeline starts at one.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

CAMERA = "Walk · 24 fps"


def configure(scene, width, samples, device="AUTO"):
    if device == "AUTO":
        device = "METAL" if sys.platform == "darwin" else "CPU"
    if device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.refresh_devices()
        for adapter in prefs.devices:
            adapter.use = adapter.type == device
        scene.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
        if device == "OPTIX":
            if scene.cycles.device != "GPU":
                raise RuntimeError("No OptiX device available")
            scene.cycles.denoiser = "OPTIX"
            scene.cycles.use_denoising = True
    else:
        scene.cycles.device = "CPU"
    scene.render.use_persistent_data = True
    scene.cycles.use_animated_seed = False
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = width
    scene.render.resolution_y = width * 9 // 16
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 12


def dark_ribbons(scene):
    """Reproduce the powered-down check-in friezes in the lateral shot."""
    panel = bpy.data.materials.new("Idle LED matrix")
    if panel.node_tree is None:
        panel.use_nodes = True
    shader = panel.node_tree.nodes["Principled BSDF"].inputs
    shader["Base Color"].default_value = (0.034, 0.051, 0.053, 1)
    shader["Roughness"].default_value = 0.463
    shader["Metallic"].default_value = 0.19
    counts = [0] * 6
    for ob in scene.objects:
        if ob.name == "Wing" or ob.name.startswith(
            (
                "Fascia bounce",
                "Long face bounce",
                "Ticker",
                "Wing.",
                "厦 门 航 空",
                "XIAMENAIR",
                "请提前准备好",
            )
        ):
            ob.hide_render = True
        if not ob.name.startswith("island_") or "_ring_" not in ob.name:
            continue
        _, island, _, part = ob.name.split("_", 3)
        if not part.isdecimal():
            continue
        slot = ob.material_slots[0]
        slot.link = "OBJECT"
        slot.material = panel
        counts[int(island)] += 1
    if not all(counts):
        raise RuntimeError(f"Missing ribbon faces in packed scene: {counts}")


def fit_out(scene):
    """V10-V13. Most movable units and queue lines are not installed yet."""
    units = bpy.data.collections.get("Studio · Spring equipment")
    if units is None:
        raise ValueError("Build the studio with spring equipment first")
    units.hide_render = False
    units.hide_viewport = False
    for name in ("F · Queue", "F · Portable luggage chart", "F · Return planting"):
        collection = bpy.data.collections.get(name)
        if collection:
            collection.hide_render = True
    # Retain tactile pavement. Freestanding machines were installed later.
    aisle = bpy.data.collections.get("Studio · Cross aisle")
    if aisle:
        for ob in aisle.objects:
            if not ob.name.startswith("Guide rib"):
                ob.hide_render = True
    queue = {"foot", "post", "shoe", "collar", "cassette", "cap", "tape"}
    for ob in scene.objects:
        if not ob.name.startswith("island_"):
            continue
        fields = ob.name.split("_")
        if len(fields) < 3:
            continue
        if (
            (len(fields) > 3 and fields[2] in queue and fields[3] in ("e", "w"))
            or fields[2] in ("kiosk", "flowers", "planter", "case")
            or ob.name.endswith(("_letter_face", "_letter_back"))
        ):
            ob.hide_render = True


def bare_stone(scene):
    """Test the exposed paving in the backlit construction footage only."""
    # Every fitted carpet has a separate narrow metal edging. The floor
    # slabs and the tactile guides are shared with the furnished scene.
    surfaces = [
        ob
        for ob in scene.objects
        if ob.type == "MESH"
        and ob.data.name.startswith(
            ("Island · Seamless fitted carpet", "Island · Carpet edging")
        )
    ]
    floors = sum(
        ob.data.name.startswith("Island · Seamless fitted carpet") for ob in surfaces
    )
    if floors != 6 or len(surfaces) != 12:
        raise ValueError("Expected six fitted carpets and their six edge trims")
    for ob in surfaces:
        ob.hide_render = True


def press_setup(scene):
    """Match movable fixtures in the early CNS camera pass."""
    trolley = bpy.data.collections.get("F · Portable luggage chart")
    if trolley is None:
        raise RuntimeError("Build the studio with its portable chart collection first")
    trolley.hide_render = True
    # No stored queue posts in the gap immediately left of the F desk.
    bpy.data.collections["F · Queue"].hide_render = True
    for ob in scene.objects:
        if ob.name.startswith(("island_5_pod_screen_", "island_5_pod_bezel_")):
            ob.hide_render = True


def covered_kiosks(scene):
    # F06. Keep the cases in place. The shipping sleeves are only for
    # this particular inactive-screen reference, before check-in opened.
    press_setup(scene)
    # The F06 panels and task lighting both appear off. Preserve general
    # daylight and the emissive wayfinding signs along the aisle.
    for light in scene.objects:
        if light.type == "LIGHT" and light.name.startswith(
            ("Work light", "Counter floor return", "Desk spread")
        ):
            light.hide_render = True
    shells = [
        ob
        for ob in scene.objects
        if ob.name.startswith("Self check-in")
        and ob.location.x < scene.objects["island_5_pod_wall"].location.x - 14
    ]
    if len(shells) != 4:
        raise RuntimeError(f"Expected four F kiosks, found {len(shells)}")
    plastic = bpy.data.materials.new("Crinkled translucent protective sheeting")
    if plastic.node_tree is None:
        plastic.use_nodes = True
    tree = plastic.node_tree
    bs = tree.nodes["Principled BSDF"].inputs
    bs["Base Color"].default_value = (0.85, 0.894, 0.94, 1.0)
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 27.0
    noise.inputs["Detail"].default_value = 2.3
    point = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    tree.links.new(point, noise.inputs[0])
    bump = tree.nodes.new("ShaderNodeBump")
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bs["Normal"])
    # Thin, loose protective film. Double-sided transparent mix avoids
    # the solid-glass refraction of a sealed dielectric enclosure.
    bs["Roughness"].default_value = 0.195
    bs["Coat Weight"].default_value = 0.71
    bs["Transmission Weight"].default_value = 0.12
    bs["Coat Roughness"].default_value = 0.116
    bump.inputs["Strength"].default_value = 0.719
    bump.inputs["Distance"].default_value = 0.008
    tree.links.new(bump.outputs[0], bs["Coat Normal"])
    output = tree.nodes.get("Material Output")
    opaque = output.inputs[0].links[0].from_socket
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    mixed = tree.nodes.new("ShaderNodeMixShader")
    mixed.inputs[0].default_value = 0.573
    tree.links.new(opaque, mixed.inputs[1])
    tree.links.new(transparent.outputs[0], mixed.inputs[2])
    tree.links.new(mixed.outputs[0], output.inputs[0])
    for k, case in enumerate(shells):
        faces = []
        pts = []
        n = 80
        for j, (z, w, y, r) in enumerate(
            (
                (0.001, 0.327, 0.031, 0.389),
                (0.12, 0.32, 0.032, 0.368),
                (0.46, 0.309, 0.015, 0.34),
                (0.813, 0.299, -0.028, 0.335),
                (0.957, 0.291, -0.032, 0.321),
                (1.146, 0.289, 0.048, 0.283),
                (1.385, 0.287, 0.113, 0.241),
                (1.536, 0.284, 0.145, 0.218),
                (1.61, 0.268, 0.181, 0.167),
                (1.658, 0.233, 0.184, 0.116),
                (1.671, 0.165, 0.184, 0.068),
            )
        ):
            for i in range(n):
                t = i * math.tau / n
                a, b = math.cos(t), math.sin(t)
                wrinkle = (
                    math.sin(13 * t + 2 * z + k)
                    + 0.51 * math.sin(31 * t - 5 * z + 7 * k)
                    + 0.382 * math.sin(19 * t + 4 * z + 8 * k)
                )
                u = (abs(a) ** 6 + abs(b) ** 6) ** (-1 / 6) * (1 + 0.033 * wrinkle)
                free = max(0.0, min(1.0, (z - 1.367) / 0.255))
                bunch = max(0.0, 1.0 - z / 0.62)
                ripple = (
                    1.0 + 0.044 * math.sin(j * 4.513 + 7 * t + 0.33 * k) + 0.053 * bunch
                )
                crest = free * (
                    0.04 + 0.033 * math.cos(t * 3 + k) + 0.023 * math.sin(4 * k + j)
                )
                slack = free * max(0.0, math.sin(2 * t + k * 4)) ** 4
                pts.append(
                    (
                        w * a * u * ripple + 0.013 * math.sin(z * 4 + k),
                        y + r * b * u * ripple - 0.063 * slack,
                        z + min(1, z) * 0.015 * wrinkle + crest,
                    )
                )
                if j:
                    prev = (j - 1) * n + i
                    h = (j - 1) * n + (i + 1) % n
                    faces.append((prev, h, h + n, prev + n))
        faces.append(tuple(range(len(pts) - n, len(pts))))
        mesh = bpy.data.meshes.new("Protective sleeve")
        mesh.from_pydata(pts, [], faces)
        mesh.update()
        mesh.materials.append(plastic)
        for f in mesh.polygons:
            f.use_smooth = True
        ob = bpy.data.objects.new("Delivery film", mesh)
        scene.collection.objects.link(ob)
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = case.rotation_quaternion
        ob.location = case.location


def landscape_ribbon(scene):
    """Show the recorded landscape art along the F head, as in the low take."""
    # The early pan shows full-height scenery without the later crawl.
    # Use the packed UV strip on its own material instance; the later
    # version remains available in the same blend.
    material = bpy.data.objects["island_5_ring_48"].material_slots[0].material.copy()
    tree = material.node_tree
    nodes = tree.nodes
    shader = nodes["Principled BSDF"]
    texture = shader.inputs["Emission Color"].links[0].from_node
    coords = nodes.new("ShaderNodeTexCoord")
    window = nodes.new("ShaderNodeVectorMath")
    window.operation = "MULTIPLY_ADD"
    window.inputs[1].default_value = (1, 0.875, 1)
    window.inputs[2].default_value = (0, 0.119, 0)
    tree.links.new(coords.outputs["UV"], window.inputs[0])
    tree.links.new(window.outputs[0], texture.inputs["Vector"])
    # Approximate the higher brightness of the display in CNS 14.5 s.
    colour = nodes.new("ShaderNodeVectorMath")
    colour.operation = "POWER"
    colour.inputs[1].default_value = (0.99, 0.68, 0.66)
    tree.links.new(texture.outputs["Color"], colour.inputs[0])
    tree.links.new(colour.outputs[0], shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 1.37
    for ob in scene.objects:
        if ob.name == "Wing" or ob.name.startswith(
            ("Ticker", "Wing.", "厦 门 航 空", "XIAMENAIR", "请提前准备好")
        ):
            ob.hide_render = True
        elif (
            ob.name.startswith("island_5_ring_")
            and ob.name.removeprefix("island_5_ring_").isdecimal()
        ):
            slot = ob.material_slots[0]
            slot.link = "OBJECT"
            slot.material = material
        elif ob.name.startswith(("island_5_pod_screen_", "island_5_pod_bezel_")):
            ob.hide_render = True


def clear_day(scene):
    """Approximate a clearer day using the same sun azimuth and sky map."""
    sky = scene.world.node_tree.nodes["Background"]
    env = sky.inputs["Color"].links[0].from_node.image
    width, height = env.size
    pixels = list(env.pixels[:])
    # Keep the horizon hazy. A clear sky becomes bluer and less luminous
    # towards the zenith. This changes the illumination of all rays.
    for row in range(height // 2, height):
        altitude = math.sin(math.pi * ((row + 0.5) / height - 0.5))
        blue = 1 - math.exp(-3.7 * altitude)
        gain = (1 - 0.85 * blue, 1 - 0.66 * blue, 1 - 0.30 * blue)
        for column in range(width):
            start = (row * width + column) * 4
            for channel, factor in enumerate(gain):
                pixels[start + channel] *= factor
    env.pixels.foreach_set(pixels)
    env.update()
    sky.inputs["Strength"].default_value = 0.71
    sun = scene.objects["Sun"].data
    sun.energy = 14.2
    sun.angle = 0.034


def soft_day(scene):
    """Diffuse daylight trial for the CNS pan, held fixed through the take."""
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 2.46
    scene.objects["Sun"].data.energy = 3.76
    for name in ("Sky return", "Sun return"):
        nodes = bpy.data.materials[name].node_tree.nodes
        nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 24.74
    # The shopfront and arcade below the west mezzanine are in shade
    # throughout the press pan. Keep their return below the roof fill.
    for lamp in bpy.data.lights:
        if lamp.type in {"SPOT", "POINT"}:
            lamp.energy *= 0.54
            continue
        if lamp.type != "AREA":
            continue
        family = lamp.name.split(".")[0]
        if family in {"Overcast well", "Oar daylight", "Oar diffuser"}:
            lamp.energy *= 1.73
        # The shaded foreground in the CNS take includes the outer
        # gallery pier. Keep the arcade lights low under the overhang.
        elif family in {"Arcade light", "Shop window", "West light", "Arcade opening"}:
            lamp.energy *= 0.488
            lamp.color = (0.948, 0.975, 1.0)
        elif family == "Reflected daylight":
            lamp.energy *= 0.578
        elif family in {"West clerestory", "Window return", "Mezzanine daylight"}:
            lamp.energy *= 0.984
        elif family in {"Spine daylight", "Glazing bounce", "Gallery sky"}:
            lamp.energy *= 1.04
        elif family in {
            "High window",
            "Check-in window",
            "Apron window",
            "Glazed entrance",
        }:
            lamp.energy *= 1.23
        elif family != "Indirect retail":
            lamp.energy *= 1.15


def oblique_sun(scene):
    """TVBS trial. Project shadows from the timber and purlins onto the fork."""
    clear_day(scene)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.76
    sun = scene.objects["Sun"]
    sun.data.angle = 0.03
    sun.data.color = (1.0, 0.864, 0.596)
    sun.data.energy = 21.4
    sun.rotation_quaternion = (-Vector((-0.415, -0.451, 1))).to_track_quat("-Z", "Y")
    # Sun direction inferred from the diagonal bands across the first fork.
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.79
    for lamp in bpy.data.lights:
        if lamp.type == "AREA":
            lamp.energy *= 0.638
            lamp.color = (1, 0.942, 0.868)
    for name in ("Sky return", "Sun return", "Gallery daylight"):
        surface = bpy.data.materials[name].node_tree.nodes["Principled BSDF"]
        surface.inputs["Emission Strength"].default_value *= 0.614
    pane = bpy.data.materials["skylight_glass"].node_tree
    glass = next(node for node in pane.nodes if node.type == "BSDF_TRANSPARENT")
    glass.inputs[0].default_value = (0.701, 0.755, 0.803, 1.0)


def low_sun(scene):
    """V10-V13. Align diffuse sunlight with the single reflected sky disc."""
    tree = scene.world.node_tree
    sky = tree.nodes["Background"]
    atm = tree.nodes.new("ShaderNodeTexSky")
    atm.sky_type = "MULTIPLE_SCATTERING"
    atm.sun_disc = True
    atm.air_density = 1.875
    atm.aerosol_density = 1.187
    atm.sun_size = 0.0105
    atm.sun_intensity = 4.45
    atm.sun_rotation = math.pi + 0.119
    atm.sun_elevation = 0.089
    # The analytic sunset alone leaves a brown sky and black ground
    # outside the glazing. Approximate cool sky and ground return at
    # the horizon. Use the same environment for diffuse and glossy rays.
    ambient = tree.nodes.new("ShaderNodeMixRGB")
    ambient.blend_type = "ADD"
    tree.links.new(atm.outputs[0], ambient.inputs[1])
    ambient.inputs[0].default_value = 1.0
    ambient.inputs[2].default_value = (17.76, 27.25, 42.1, 1.0)
    tree.links.new(ambient.outputs[0], sky.inputs["Color"])
    sky.inputs["Strength"].default_value = 0.034
    # V11 / V13. Keep one solar reflection. The Sun lamp adds diffuse
    # fill on the same bearing as the sky texture, measured from +Y.
    toward_disc = Vector(
        (
            math.sin(atm.sun_rotation),
            math.cos(atm.sun_rotation),
            math.tan(atm.sun_elevation),
        )
    )
    sun = scene.objects["Sun"]
    sun.rotation_quaternion = (-toward_disc).to_track_quat("-Z", "Y")
    sun.data.color = (1.0, 0.517, 0.223)
    sun.data.angle = 0.011
    sun.data.energy = 9.0
    sun.visible_glossy = False
    scene.view_settings.exposure = 0.92
    # Thresholded glow from HDR highlights. Use the same response for
    # every frame. This affects the lens result, not light transport.
    lens = bpy.data.node_groups.new("Bright lens", "CompositorNodeTree")
    scene.compositing_node_group = lens
    lens.interface.new_socket(
        name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"
    )
    source = lens.nodes.new("CompositorNodeRLayers")
    glow = lens.nodes.new("CompositorNodeGlare")
    glow.inputs["Type"].default_value = "Fog Glow"
    glow.inputs["Threshold"].default_value = 3.3
    glow.inputs["Strength"].default_value = 0.681
    glow.inputs["Size"].default_value = 0.315
    sink = lens.nodes.new("NodeGroupOutput")
    lens.links.new(source.outputs["Image"], glow.inputs["Image"])
    lens.links.new(glow.outputs["Image"], sink.inputs["Image"])
    # The high well supplied most of the diffuse light on the rear of
    # the enclosure in the daytime setup. V10 shows that face in shadow.
    # In the low-sun source the fins read in silhouette. Increase the
    # scattered fraction at the cover and retain a faint line at the lip.
    lip = bpy.data.materials["Cove enamel"].node_tree.nodes["Principled BSDF"]
    lip.inputs["Emission Color"].default_value = (0.983, 0.827, 0.572, 1.0)
    lip.inputs["Emission Strength"].default_value = 0.060
    for name in ("Sky return", "Sun return"):
        nodes = bpy.data.materials[name].node_tree.nodes
        nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 2.126
        mix = next(n for n in nodes if n.type == "MIX_SHADER")
        mix.inputs[0].default_value = 0.85
    gallery = bpy.data.materials["Gallery daylight"].node_tree.nodes["Principled BSDF"]
    gallery.inputs["Emission Strength"].default_value *= 0.47
    for light in bpy.data.lights:
        if light.type != "AREA":
            continue
        family = light.name.split(".")[0]
        if family == "Indirect retail":
            continue
        if family == "Overcast well":
            light.energy *= 0.055
        else:
            light.energy *= 0.068
            if family in {
                "Oar daylight",
                "Oar diffuser",
                "Glazed entrance",
                "Window return",
                "Apron window",
                "Reflected daylight",
                "Shift",
                "Mezzanine daylight",
                "Glazing bounce",
                "Spine daylight",
                "West light",
                "High window",
                "Check-in window",
                "West clerestory",
                "Gallery sky",
                "Arcade skylight",
                "Arcade opening",
            }:
                light.energy *= 0.208


def wake_monitors(scene):
    """Enable only the passenger monitors, independently of the fascia."""
    count = 0
    for ob in scene.objects:
        if not ob.name.startswith(("island_5_welcome_w_", "island_5_welcome_e_")):
            continue
        key = ob.get("live_material")
        if not key or key not in bpy.data.materials:
            raise RuntimeError("Rebuild the studio scene with packed counter displays")
        slot = ob.material_slots[0]
        slot.link = "OBJECT"
        slot.material = bpy.data.materials[key]
        count += 1
    if not count:
        raise RuntimeError("No F passenger displays in this scene")


def roof_filter(mat):
    # Trial inner reveal over each well. V02 has a brighter lane behind
    # the baffles, interrupted by the opaque crossbars. Hold the pattern
    # in the roof frame as the camera tilts. Width and opacity unmeasured.
    tree = mat.node_tree
    new = tree.nodes.new
    link = tree.links.new
    point = new("ShaderNodeNewGeometry").outputs["Position"]
    axis = new("ShaderNodeSeparateXYZ")
    link(point, axis.inputs[0])

    def band(socket, period, core, edge):
        n = new("ShaderNodeMath")
        n.operation = "PINGPONG"
        n.inputs[1].default_value = period / 2
        link(socket, n.inputs[0])
        remap = new("ShaderNodeMapRange")
        remap.interpolation_type = "SMOOTHERSTEP"
        remap.inputs["From Min"].default_value = core
        remap.inputs["From Max"].default_value = edge
        link(n.outputs[0], remap.inputs[0])
        return remap.outputs[0]

    along = band(axis.outputs["X"], 18, 0.526, 1.984)
    across = band(axis.outputs["Y"], 4.17, 0.08, 0.595)
    transom = new("ShaderNodeMath")
    transom.operation = "MULTIPLY_ADD"
    transom.inputs[1].default_value = -0.728
    transom.inputs[2].default_value = 0.774
    link(across, transom.inputs[0])
    mask = new("ShaderNodeMath")
    mask.operation = "MAXIMUM"
    link(along, mask.inputs[0])
    link(transom.outputs[0], mask.inputs[1])
    op = new("ShaderNodeMath")
    op.operation = "MULTIPLY"
    op.inputs[1].default_value = 0.94
    link(mask.outputs[0], op.inputs[0])
    cover = new("ShaderNodeBsdfDiffuse")
    cover.inputs["Color"].default_value = (0.415, 0.404, 0.388, 1)
    mix = new("ShaderNodeMixShader")
    surface = tree.nodes["Material Output"].inputs["Surface"]
    link(surface.links[0].from_socket, mix.inputs[1])
    link(cover.outputs[0], mix.inputs[2])
    link(op.outputs[0], mix.inputs[0])
    link(mix.outputs[0], surface)


def shaded_wells(scene):
    """Test partial upper shading and a warmer, diffuse sky in the V02 cut."""
    for name in ("Sky return", "Sun return"):
        glass = bpy.data.materials[name]
        roof_filter(glass)
        surface = glass.node_tree.nodes["Principled BSDF"].inputs
        surface["Emission Color"].default_value = (1.0, 0.868, 0.682, 1)
        surface["Emission Strength"].default_value = 6.3
    # The cold return from the entrance made a hard break at the
    # first roof fold. Keep more light in the three visible wells.
    for lamp in bpy.data.lights:
        if lamp.type != "AREA":
            continue
        family = lamp.name.split(".")[0]
        if family in {
            "Glazed entrance",
            "Check-in window",
            "Apron window",
            "Reflected daylight",
            "Window return",
            "Glazing bounce",
        }:
            lamp.energy *= 0.23
        elif family in {"West clerestory", "High window", "West light"}:
            lamp.energy *= 0.29
        elif family == "Spine daylight":
            lamp.energy *= 4.47
        elif family in {"Oar daylight", "Oar diffuser", "Overcast well"}:
            lamp.energy *= 1.386
    ceiling = bpy.data.materials["ceiling"].node_tree
    finish = ceiling.nodes["Principled BSDF"].inputs
    finish["Roughness"].default_value = 0.69
    surface = finish["Base Color"]
    tint = ceiling.nodes.new("ShaderNodeMixRGB")
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1
    tint.inputs[2].default_value = (1.21, 1.159, 1.032, 1)
    ceiling.links.new(surface.links[0].from_socket, tint.inputs[1])
    ceiling.links.new(tint.outputs[0], surface)
    fins = bpy.data.materials["Aluminium aerofoil"].node_tree.nodes["Principled BSDF"]
    fins.inputs["Base Color"].default_value = (0.603, 0.557, 0.482, 1)
    scene.view_settings.exposure = 0.71
    scene.view_settings.look = "AgX - Medium High Contrast"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument(
        "--device", choices=["AUTO", "METAL", "OPTIX", "CPU"], default="AUTO"
    )
    parser.add_argument(
        "--wake-monitors",
        action="store_true",
        help="Bring up the packed welcome texture on the F baggage displays.",
    )
    weather = parser.add_mutually_exclusive_group()
    weather.add_argument(
        "--sun-from-entrance",
        action="store_true",
        help="Clear sky and warm light from the entrance, based on truss shadows.",
    )
    weather.add_argument(
        "--shaded-wells",
        action="store_true",
        help="V02 lighting study with a partial screen above the grille.",
    )
    weather.add_argument(
        "--soft-day",
        action="store_true",
        help="Diffuse daylight with a weaker solar disc, as in the early pan.",
    )
    weather.add_argument(
        "--oblique-sun",
        action="store_true",
        help="Test the raking sunlight in the TVBS island turn.",
    )
    weather.add_argument(
        "--low-sun",
        action="store_true",
        help="Use the low atmospheric sun over the entrance for backlit shots.",
    )
    weather.add_argument(
        "--clear-day",
        action="store_true",
        help="Try a clearer blue sky and smaller solar disc for the whole shot.",
    )
    panel_state = parser.add_mutually_exclusive_group()
    panel_state.add_argument(
        "--landscape-ribbon",
        action="store_true",
        help="Use the earlier landscape ribbon and leave the F information board dark.",
    )
    panel_state.add_argument(
        "--dark-ribbons",
        action="store_true",
        help="Match the continuous check-in ribbons to the unlit footage.",
    )
    parser.add_argument(
        "--lens-focus",
        nargs=2,
        type=float,
        metavar=("F_STOP", "METRES"),
        help="Enable thin-lens focus for a measured or estimated camera setup.",
    )
    parser.add_argument(
        "--covered-kiosks",
        action="store_true",
        help="F06 installation study with the near kiosks wrapped and task lights off.",
    )
    parser.add_argument(
        "--bare-stone",
        action="store_true",
        help="Test the V13 construction stage before the carpets were fitted.",
    )
    parser.add_argument(
        "--press-setup",
        action="store_true",
        help="Park the trolley and turn off the F schedule for the CNS pan.",
    )
    parser.add_argument(
        "--spring-equipment",
        action="store_true",
        help="Use spring fit-out equipment without queue lines and kiosks.",
    )
    parser.add_argument(
        "--press-camera",
        action="store_true",
        help="Use the estimated exposure and tone curve of the CNS interior pan.",
    )
    parser.add_argument("--frames", nargs="+", type=int)
    parser.add_argument(
        "--inspection",
        type=Path,
        help="Alternate list of eye, target and vertical field of view",
    )
    parser.add_argument(
        "--court-strip",
        action="store_true",
        help="Show the temporary segmented strip visible in the elevated CNS shot.",
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if args.width <= 0 or args.width % 32 or args.samples < 1:
        parser.error(
            "Width must be a positive multiple of 32. Samples must be positive."
        )
    inspection = None
    count = 720
    if args.inspection:
        route = args.inspection.read_bytes()
        inspection = json.loads(route)
        count = len(inspection["poses"])
        if "rolls" in inspection:
            rolls = inspection["rolls"]
            if (
                not isinstance(rolls, list)
                or len(rolls) != count
                or not all(
                    isinstance(v, (int, float)) and math.isfinite(v) for v in rolls
                )
            ):
                parser.error("Expected one finite roll angle per inspection frame")
        if (
            not isinstance(inspection["fps"], int)
            or inspection["fps"] <= 0
            or count == 0
        ):
            parser.error("Inspection needs non-empty poses and a positive integer fps")
    if args.frames is None:
        args.frames = list(range(count))
    if not all(0 <= i < count for i in args.frames):
        parser.error(f"Frame indices are 0 to {count - 1}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    configure(scene, args.width, args.samples, args.device)
    if inspection:
        track_id = hashlib.sha256(route).hexdigest()
        # Use a static camera so the native action cannot override this pose.
        scene.camera = bpy.data.objects["F04"]
        aspect_y = inspection.get("aspect_y", 9 / 16)
        shift_y = inspection.get("shift_y", 0)
        if not (
            isinstance(aspect_y, (int, float))
            and 0 < aspect_y <= 1
            and isinstance(shift_y, (int, float))
            and math.isfinite(shift_y)
        ):
            parser.error("Expected a landscape aspect ratio and finite shift")
        scene.render.resolution_y = max(2, 2 * round(args.width * aspect_y / 2))
        scene.camera.data.shift_y = shift_y
        scene.render.fps = inspection["fps"]
    else:
        if CAMERA not in bpy.data.objects or "track_sha256" not in scene:
            parser.error("Pass --inspection or build the scene with --studio-track")
        scene.camera = bpy.data.objects[CAMERA]
        track_id = scene["track_sha256"]
    manifest = out / "render.json"
    settings = dict(
        blend=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),
        track=track_id,
        blender=bpy.app.version_string,
        width=args.width,
        samples=args.samples,
        fps=scene.render.fps,
        device=scene.cycles.device,
        backend=args.device,
        denoiser=scene.cycles.denoiser,
    )
    if args.court_strip:
        strip = bpy.data.collections.get("Studio · Court strip")
        if strip is None:
            parser.error("Build the studio with the temporary court strip first")
        strip.hide_render = strip.hide_viewport = False
        settings["court_strip"] = True
    if args.covered_kiosks:
        if args.spring_equipment or args.landscape_ribbon:
            parser.error(
                "Covered kiosks require the kiosks in place and the ribbon off"
            )
        args.dark_ribbons = True
        covered_kiosks(scene)
        settings["covered_kiosks"] = True
    if args.press_setup:
        press_setup(scene)
        settings["press_setup"] = True
    if args.spring_equipment:
        fit_out(scene)
        settings["spring_equipment"] = True
    if args.bare_stone:
        bare_stone(scene)
        settings["bare_stone"] = True
    if args.press_camera:
        # Keep the same scene and lighting across the entire take.
        scene.view_settings.look = (
            "AgX - Base Contrast" if args.soft_day else "AgX - Medium Low Contrast"
        )
        scene.view_settings.exposure = 1.13 if args.soft_day else 1.48
        settings["camera_look"] = scene.view_settings.look
        settings["exposure"] = scene.view_settings.exposure
    if args.lens_focus:
        fstop, distance = args.lens_focus
        if not (
            math.isfinite(fstop)
            and math.isfinite(distance)
            and fstop > 0
            and distance > 0
        ):
            parser.error("Aperture and focus distance must be positive finite values.")
        lens = scene.camera.data.dof
        lens.use_dof = True
        lens.aperture_fstop = fstop
        lens.focus_distance = distance
        settings["lens_focus"] = args.lens_focus
    if args.shaded_wells:
        shaded_wells(scene)
        settings["shaded_wells"] = True
        settings["exposure"] = scene.view_settings.exposure
        settings["camera_look"] = scene.view_settings.look
        settings["weather_script_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
    if args.soft_day:
        soft_day(scene)
        settings["soft_day"] = True
        settings["weather_script_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
    if args.oblique_sun:
        oblique_sun(scene)
        settings["oblique_sun"] = True
        settings["exposure"] = scene.view_settings.exposure
        settings["weather_script_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
    if args.low_sun:
        low_sun(scene)
        settings["low_sun"] = True
        settings["exposure"] = scene.view_settings.exposure
        settings["weather_script_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
    if args.clear_day or args.sun_from_entrance:
        clear_day(scene)
        settings["clear_day"] = True
    if args.sun_from_entrance:
        sun = scene.objects["Sun"]
        sun.data.color = (1.0, 0.88, 0.69)
        sun.rotation_quaternion = (-Vector((-0.233, -0.534, 0.813))).to_track_quat(
            "-Z", "Y"
        )
        settings["sun_from_entrance"] = True
    if args.wake_monitors:
        wake_monitors(scene)
        settings["wake_monitors"] = True
    if args.dark_ribbons:
        dark_ribbons(scene)
        settings["dark_ribbons"] = True
    if args.landscape_ribbon:
        landscape_ribbon(scene)
        settings["landscape_ribbon"] = True
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            parser.error("Existing frames use different settings or a different scene")
    elif any(out.glob("*.png")):
        parser.error("The output folder already contains unrelated images")
    else:
        manifest.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for index in args.frames:
        final = out / f"{index:04}.png"
        if final.exists():
            continue
        start = time.monotonic()
        if inspection:
            eye, target, fov = inspection["poses"][index]
            forward = Vector(target) - Vector(eye)
            if not 0 < fov < 180 or not forward.length > 0:
                parser.error(f"Invalid inspection camera {index}")
            scene.camera.location = eye
            scene.camera.rotation_quaternion = forward.to_track_quat("-Z", "Y")
            if "rolls" in inspection:
                scene.camera.rotation_quaternion @= Quaternion(
                    (0, 0, 1), inspection["rolls"][index]
                )
            scene.camera.data.lens = 18 * aspect_y / math.tan(math.radians(fov) * 0.5)
        else:
            scene.frame_set(index + 1)
        path = final.with_suffix(".part.png")
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        path.replace(final)
        print(
            "TRACK",
            index,
            round(time.monotonic() - start, 3),
            time.asctime(),
            flush=True,
        )


if __name__ == "__main__":
    main()
