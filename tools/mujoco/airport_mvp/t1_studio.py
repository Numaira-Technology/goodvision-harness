# Synthetic operating states. Use a fresh, packed architectural build each time.
import json
import re
from pathlib import Path


def balance(bpy, s, incoming, stone=True, skylight_diffuse=1.0):
    from mathutils import Vector

    gains = {
        "Reflected daylight": 0.22,
        "Glazing bounce": 0.51,
        "Oar daylight": 0.42,
        "Oar diffuser": 0.3,
        "Glazed entrance": 0.55,
        "Fascia bounce": 0.42,
        "Long face bounce": 0.53,
        "Spine daylight": 0.76,
        "Overcast well": 0.69,
        "Island rear fill": 0.58,
        "Window return": 0.48,
        "Apron window": 0.75,
        "Arcade opening": 0.56,
        "Arcade light": 0.47,
        "Shop window": 0.56,
        "High window": 0.58,
        "West light": 0.57,
        "Mezzanine daylight": 0.69,
        "Quay return": 0.85,
    }
    for a in bpy.data.lights:
        if a.type != "AREA":
            continue
        name = a.name.split(".")[0]
        if name in gains:
            a.energy *= gains[name]
        # L01 and L03. Preserve hard shadows beneath the timber roof.
        if name in {
            "Spine daylight",
            "Overcast well",
            "Quay return",
            "Gallery sky",
            "Reflected lower light",
            "Arcade skylight",
            "Arcade opening",
            "Mezzanine daylight",
        }:
            a.energy *= 0.37
        elif name in {
            "Oar daylight",
            "Glazed entrance",
            "Apron window",
            "Reflected daylight",
            "Check-in window",
        }:
            a.energy *= 0.84
        if name == "Reflected daylight":
            a.color = (0.86, 0.951, 1.0)
    sun = s.objects["Sun"]
    sun.data.energy = 14.0
    sun.data.color = (1, 0.936, 0.846)
    sun.data.angle = 0.016
    sun.rotation_quaternion = Vector(incoming).to_track_quat("-Z", "Y")
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.855
    for m in ["Sky return", "Sun return"]:
        ns = bpy.data.materials[m].node_tree.nodes
        next(n for n in ns if n.type == "MIX_SHADER").inputs[0].default_value = 0.22
        b = ns["Principled BSDF"].inputs
        # A unit setting supplies the unresolved sky contribution through
        # the fins. The same pane transmits the sun via the transparent BSDF.
        b["Emission Strength"].default_value = 9.5 * skylight_diffuse
        b["Emission Color"].default_value = (
            (0.74, 0.91, 1, 1) if m.startswith("Sky") else (0.935, 0.976, 1, 1)
        )
    glass = next(
        n
        for n in bpy.data.materials["skylight_glass"].node_tree.nodes
        if n.type == "BSDF_TRANSPARENT"
    )
    glass.inputs[0].default_value = (0.759, 0.855, 0.927, 1.0)
    for m in ["ceiling", "ceiling_2", "ceiling_13"]:
        bs = bpy.data.materials[m].node_tree.nodes["Principled BSDF"].inputs
        bs["Roughness"].default_value = 0.285
        bs["Coat Weight"].default_value = 0.14
        bs["Metallic"].default_value = 0.068
    if stone:
        mat = bpy.data.materials["stone_floor"]
        bs = mat.node_tree.nodes["Principled BSDF"].inputs
        bs["IOR"].default_value = 1.345
        bs["Coat Weight"].default_value = 0.03
        bs["Coat Roughness"].default_value = 0.15
        nodes = mat.node_tree.nodes
        if bs["Roughness"].links[0].from_node.type != "TEX_IMAGE":
            amt = bs["Roughness"].links[0].from_node.inputs[0].links[0].from_node
            assert amt.operation == "MULTIPLY"
            amt.inputs[1].default_value = 0.091
            # F03, L02. Keep the reflected baffles distinct over a mottled matrix.
            haze = (
                bs["Roughness"].links[0].from_node.inputs[1].links[0].from_node.inputs
            )
            haze["To Min"].default_value = 0.003
            haze["To Max"].default_value = 0.032
        grain = next(
            n
            for n in nodes
            if n.type == "TEX_NOISE" and n.inputs["Scale"].default_value == 80
        )
        grain.inputs["Scale"].default_value = 67
        colours = next(
            n.color_ramp.elements
            for n in nodes
            if n.type == "VALTORGB"
            and n.inputs[0].is_linked
            and n.inputs[0].links[0].from_node == grain
        )
        colours[0].color = (0.092, 0.084, 0.077, 1)
        colours[1].color = (1.72, 1.68, 1.64, 1)
        mix = mat.node_tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        mix.inputs[2].default_value = (1.022, 0.984, 0.967, 1)
        mat.node_tree.links.new(bs["Base Color"].links[0].from_socket, mix.inputs[1])
        mat.node_tree.links.new(mix.outputs[0], bs["Base Color"])


def exterior_gain(sine, fill):
    """Broad low-angle sky and paving, in addition to the existing dome."""
    if sine < 0:
        return 1 + 1.9 * fill
    return 1 + fill * (0.13 + 2.37 * (1 - sine) ** 2)


def exterior(bpy, scene, controls):
    """Appearance study. No changes to the solar vector, fixtures or exposure."""
    import math

    fill = controls.get("horizon_fill", 0)
    if fill and controls["daylight"]:
        nodes = scene.world.node_tree.nodes
        env = next(n for n in nodes if n.type == "TEX_ENVIRONMENT")
        image = env.image
        if image.name.split(".")[0] != "Exterior luminance" or not image.is_float:
            raise ValueError("Expected linear exterior luminance from cycles_scene")
        w, h = image.size
        pixels = list(image.pixels)
        for row in range(h):
            sine = math.sin(math.pi * ((row + 0.5) / h - 0.5))
            gain = exterior_gain(sine, fill)
            for i in range(4 * row * w, 4 * (row + 1) * w, 4):
                for j in range(3):
                    pixels[i + j] *= gain
        # Store a fresh float texture so a packed base image cannot revert on reload.
        dome = bpy.data.images.new(
            "Exterior study", width=w, height=h, float_buffer=True
        )
        dome.pixels.foreach_set(pixels)
        dome.file_format = "OPEN_EXR"
        dome.update()
        dome.pack()
        env.image = dome
    if "pane_transmission" in controls:
        value = controls["pane_transmission"]
        nodes = bpy.data.materials["Landside pane"].node_tree.nodes
        pane = next(n for n in nodes if n.type == "BSDF_TRANSPARENT")
        pane.inputs[0].default_value = (value * 0.985, value, value, 1)
    tone = controls.get("stone_tone", 0)
    if tone:
        bs = bpy.data.materials["stone_floor"].node_tree.nodes["Principled BSDF"].inputs
        tint = bs["Base Color"].links[0].from_node.inputs[2]
        tint.default_value = tuple(
            a + tone * (b - a)
            for a, b in zip(tint.default_value, (1.10, 1.135, 1.142, 1), strict=True)
        )
        bs["Coat Weight"].default_value = 0.03 - 0.013 * tone


def hall_surfaces(bpy, controls):
    """View-independent material controls for the T1 architectural finish.

    The two layers over the boat are in series. Leave the blue sky in the
    environment and vary only the glass tint, including its diffuse path.
    """
    tone = controls.get("roof_neutrality", 0.0)
    if tone:
        for name, neutral in (
            ("skylight_glass", (0.89, 0.868, 0.838)),
            ("Ceramic frit", (0.65, 0.686, 0.735)),
        ):
            mat = bpy.data.materials.get(name)
            if mat is None:
                continue
            for node in mat.node_tree.nodes:
                if node.type in ("BSDF_TRANSPARENT", "BSDF_TRANSLUCENT"):
                    node.inputs[0].default_value = tuple(
                        a + tone * (b - a)
                        for a, b in zip(
                            node.inputs[0].default_value, (*neutral, 1), strict=True
                        )
                    )

    paint = controls.get("soffit_paint", 0.0)
    if paint:
        for name in ("ceiling", "ceiling_2", "ceiling_13"):
            bs = bpy.data.materials[name].node_tree.nodes["Principled BSDF"].inputs
            colour = bs["Base Color"].links[0].from_node.inputs[2]
            colour.default_value = tuple(
                a + paint * (b - a)
                for a, b in zip(
                    colour.default_value, (0.91, 0.847, 0.80, 1), strict=True
                )
            )
            bs["Roughness"].default_value += 0.305 * paint
            for key in ("Metallic", "Coat Weight"):
                bs[key].default_value *= 1 - paint

    # Attenuate aggregate contrast around the body colour. Keep the atlas,
    # seams and normal map registered in world space when the camera moves.
    stone = bpy.data.materials["stone_floor"].node_tree.nodes
    contrast = controls.get("stone_contrast", 1.0)
    if contrast != 1:
        for node in stone:
            if node.type != "VALTORGB" or not node.inputs[0].is_linked:
                continue
            source = node.inputs[0].links[0].from_node
            if (
                source.type == "TEX_NOISE"
                and source.inputs["Scale"].default_value == 67
            ):
                for stop in node.color_ramp.elements:
                    stop.color = (
                        *tuple(0.94 + (v - 0.94) * contrast for v in stop.color[:3]),
                        1,
                    )
    relief = controls.get("stone_relief", 1.0)
    if relief != 1:
        for node in stone:
            if node.type == "BUMP":
                node.inputs["Strength"].default_value *= relief
            elif node.type == "NORMAL_MAP":
                node.inputs["Strength"].default_value *= relief**2


# Relative response of existing daylight proxies, from the floor return
# to the facade. These are artistic gains, not measured illuminance.
RETURN_WEIGHTS = {
    "Reflected daylight": 1.0,
    "Glazing bounce": 0.38,
    "Spine daylight": 0.44,
    "Overcast well": 0.52,
    "Oar daylight": 0.50,
    "Mezzanine daylight": 0.34,
    "High window": 0.18,
    "Glazed entrance": 0.18,
    "Apron window": 0.18,
    "Check-in window": 0.18,
}


def daylight_gain(family, amount):
    return 1 + 10 * amount * RETURN_WEIGHTS.get(family, 0.0)


def court_finish(bpy, controls):
    """T1 material trial based on H03, H04, G09 and T05.

    Diffuse stone return and Fresnel response are independent of polish.
    Preserve the recorded world-space roughness and the fixed illumination.
    Glass haze is a per-face mixture. A sightline through a shaft typically
    meets four faces, so even small diffuse fractions accumulate.
    """
    stone = bpy.data.materials["stone_floor"]
    inputs = stone.node_tree.nodes["Principled BSDF"].inputs
    body = controls.get("stone_body", 1.0)
    if body != 1.0:
        tint = inputs["Base Color"].links[0].from_node.inputs[2]
        rgb = tint.default_value[:3]
        # Undo part of the cool bias from the earlier horizon study.
        warmth = max(0, 1 - body)
        tint.default_value = (
            rgb[0] * body,
            rgb[1] * body * (1 - 0.21 * warmth),
            rgb[2] * body * (1 - 0.27 * warmth),
            1,
        )
    ior = controls.get("stone_ior", 1.345)
    if ior != 1.345:
        inputs["IOR"].default_value = ior
        inputs["Coat Weight"].default_value += (ior - 1.345) * 0.64
        inputs["Coat Roughness"].default_value = 0.071
    haze = controls.get("shaft_haze", 0.154)
    if haze == 0.154:
        return
    shaft = bpy.data.materials["Shaft laminate"].node_tree
    output = next(n for n in shaft.nodes if n.type == "OUTPUT_MATERIAL")
    mix = output.inputs["Surface"].links[0].from_node
    if (
        mix.type != "MIX_SHADER"
        or mix.inputs[2].links[0].from_node.type != "BSDF_DIFFUSE"
    ):
        raise ValueError("Unexpected shaft surface")
    mix.inputs[0].default_value = haze
    clarity = max(0, 1 - haze / 0.154)
    for node in shaft.nodes:
        if node.type == "BSDF_GLOSSY":
            node.inputs["Roughness"].default_value = 0.079 - clarity * 0.052
        elif node.type == "BSDF_TRANSPARENT":
            node.inputs[0].default_value = (0.925 - 0.052 * clarity, 0.993, 0.976, 1)
    # Do not recolour the facade or the entrance lift. The clear guard
    # panels and inclined flights in this court use a separate laminate.
    base_guard = bpy.data.materials["Blue green laminated glass"]
    guard = base_guard.copy()
    guard.name = "Court rail laminate"
    for node in guard.node_tree.nodes:
        if node.type == "BSDF_TRANSPARENT":
            node.inputs[0].default_value = (
                0.888 + 0.075 * clarity,
                0.974 + 0.017 * clarity,
                0.978 + 0.014 * clarity,
                1,
            )
        elif node.type == "LAYER_WEIGHT":
            node.inputs["Blend"].default_value = 0.249 - 0.097 * clarity
        elif node.type == "BSDF_GLOSSY":
            node.inputs["Roughness"].default_value = 0.04 - 0.017 * clarity
    for obj in bpy.context.scene.objects:
        if (
            obj.name.startswith(("Glazed guard", "Clear balustrade", "Inclined guard"))
            and obj.active_material in (base_guard, bpy.data.materials["glass"])
            and obj.location.z < 1.4
        ):
            obj.material_slots[0].link = "OBJECT"
            obj.active_material = guard


def seat_luminaires(s, night):
    # The base project lights were fitted to the structure above the suspended liner.
    # Project downlight positions onto actual underside meshes. Leave openings clear.
    from mathutils.bvhtree import BVHTree

    v = []
    f = []
    for o in s.objects:
        if (
            o.hide_render
            or o.type != "MESH"
            or not o.name.startswith(
                (
                    "Apron liner",
                    "Rear soffit",
                    "Check-in side",
                    "Check-in bridge",
                    "Liner return",
                )
            )
        ):
            continue
        base = len(v)
        m = o.matrix_world
        v.extend(m @ p.co for p in o.data.vertices)
        f.extend(tuple(base + i for i in p.vertices) for p in o.data.polygons)
    tree = BVHTree.FromPolygons(v, f)
    count = 0
    for ob in s.objects:
        if ob.type != "LIGHT" or ob.data.type != "SPOT" or ob.location.z < 14:
            continue
        hit = tree.ray_cast((*ob.location[:2], 6.0), (0, 0, 1), 24)[0]
        if hit and hit.z < ob.location.z:
            ob.location.z = hit.z - 0.12
            ob.data.energy *= 0.25 + night * 15
            ob.data.shadow_soft_size = 0.16
            count += 1
    print("Fixture seats", count, flush=True)


def bind_kiosks(bpy, s, spec):
    """Move complete studio assemblies using recorded base poses."""
    import math

    from mathutils import Quaternion, Vector

    if not spec.get("kiosks"):
        return
    col = bpy.data.collections["Studio · Cross aisle"]
    anchors = {
        key: (s.objects[key].location.copy(), s.objects[key].rotation_quaternion.copy())
        for key in spec["kiosks"]
    }
    group = {key: [] for key in anchors}
    labels = {
        "Self check-in",
        "Rear door",
        "Louvre",
        "Printer slit",
        "Boarding card slot",
        "Reader",
        "ID surround",
        "ID glass",
        "Screen housing",
        "Scanner eye",
    }

    def nearest(o):
        return min(anchors, key=lambda k: (anchors[k][0].xy - o.location.xy).length)

    for o in col.objects:
        kind = o.name.split(".")[0]
        if kind in labels:
            key = nearest(o)
            if (anchors[key][0].xy - o.location.xy).length > 0.41:
                raise ValueError("Orphaned kiosk detail " + o.name)
            group[key].append(o)
        elif (
            kind in {"Planter", "Planter lip", "Flower pot"}
            and -81 < o.location.x < -69
        ):
            # Removable planters belonged to the studio's original eight-unit row.
            if "EF" in spec["controls"].get("kiosk_rows", {}):
                o.hide_render = True
                o.hide_viewport = True
    for key, items in group.items():
        if (
            len(items) != 13
            or sum(o.name.startswith("Self check-in") for o in items) != 1
        ):
            raise ValueError(f"Invalid kiosk {key} {len(items)}")
    for o in s.objects:
        match = re.fullmatch(r"(island_\d+)_kiosk_.*?(\d+)", o.name)
        if match:
            key = f"{match[1]}_kiosk_base_{match[2]}"
            group[key].append(o)
    for key, items in group.items():
        old, rotation = anchors[key]
        (x, y), angle = spec["kiosks"][key]
        new = Vector((x, y, old.z))
        q = Quaternion((0, 0, 1), math.radians(angle)) @ rotation.inverted()
        for o in items:
            o.location = new + q @ (o.location - old)
            o.rotation_quaternion = q @ o.rotation_quaternion
            o["t1_station"] = key
        if not (s.objects[key].location - new).length < 1e-4:
            raise ValueError("Kiosk alignment failed")
    pillars = [o for o in s.objects if o.name.split(".")[0] == "Bay support"]
    for key, xyz in spec.get("supports", {}).items():
        ob = min(pillars, key=lambda o: (Vector(xyz) - o.location).length)
        if (Vector(xyz) - ob.location).length > 0.002:
            raise ValueError(f"Unexpected bay support {key}")
        ob["t1_support"] = key


def shade_wells(bpy, scene, roof):
    """Keep one glass layer. Its shaded margins receive less diffuse sky."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from roof_liner import split_pane

    mats = bpy.data.materials
    bs = mats["Aluminium aerofoil"].node_tree.nodes["Principled BSDF"].inputs
    bs["Base Color"].default_value = (*roof["aluminium"], 1)
    bs["Metallic"].default_value = 0.26
    bs["Roughness"].default_value = 0.32
    for obj in list(scene.objects):
        if not obj.name.startswith("Clerestory glass"):
            continue
        m = obj.active_material
        shaded = "Side frit " + m.name
        if shaded not in mats:
            edge = m.copy()
            edge.name = shaded
            nodes = edge.node_tree.nodes
            values = nodes["Principled BSDF"].inputs
            values["Base Color"].default_value = (0.17, 0.19, 0.20, 1)
            # Applied after daylight and skylight_diffuse multipliers.
            values["Emission Strength"].default_value *= 0.42 / 9.5
            next(n for n in nodes if n.type == "MIX_SHADER").inputs[
                0
            ].default_value = 0.76
        # The pane already follows the sloped roof. Subdivide its faces at
        # the coating boundary in place, preserving all world-space folds.
        import bmesh
        from mathutils import Vector

        spans = list(
            split_pane(obj.location.x, obj.dimensions.x, roof["wells"], roof["centre"])
        )
        if len(spans) == 1:
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = mats[shaded]
            continue
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj.data.materials.append(mats[shaded])
        axis = spans[0][0]
        sign = 1 if spans[1][0] > axis else -1
        boundary = axis + sign * spans[0][1] * 0.5
        matrix = obj.matrix_world
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.bisect_plane(
            bm,
            geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            plane_co=matrix.inverted() @ Vector((boundary, 0, 0)),
            plane_no=matrix.to_3x3().transposed() @ Vector((1, 0, 0)),
            dist=1e-6,
        )
        for face in bm.faces:
            side = (matrix @ face.calc_center_median()).x - boundary
            face.material_index = int(side * sign > 0)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()


def bind(bpy, path):
    s = bpy.context.scene
    if "t1_controls" in s:
        raise ValueError("Start from an unmodified studio file")
    spec = json.loads(path.read_text(encoding="utf-8"))
    bind_kiosks(bpy, s, spec)
    controls = spec["controls"]
    islands = controls["islands"]
    day = controls["daylight"]
    electric = controls["electric"]
    # Legacy manifests predate the shared solar vector.
    balance(
        bpy,
        s,
        spec.get("sun_direction", (-0.12, -0.135, -1)),
        # Earlier manifests were made with four times the diffuse contribution.
        skylight_diffuse=controls.get("skylight_diffuse", 4.0),
    )
    s.objects["Sun"].data.energy *= controls.get("direct", 1)
    exterior(bpy, s, controls)
    court_finish(bpy, controls)
    hall_surfaces(bpy, controls)
    finish = spec.get("stone_finish")
    if finish:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from stone_nodes import bind_finish

        bind_finish(
            bpy.data.materials["stone_floor"].node_tree,
            bpy.data.images.load(
                str(path.parent / finish["roughness"]), check_existing=True
            ),
            finish["period_m"],
        )
    else:
        floor = (
            bpy.data.materials["stone_floor"].node_tree.nodes["Principled BSDF"].inputs
        )
        amount = floor["Roughness"].links[0].from_node.inputs[0].links[0].from_node
        amount.inputs[1].default_value /= controls["polish"]
    # Compatibility with early studies whose front panel had extruded titles.
    for obj in bpy.data.collections["F · Canopy"].objects:
        if obj.name.startswith(
            ("Ticker", "XIAMENAIR", "厦 门 航 空", "请提前准备好有效证件")
        ) or (obj.active_material and obj.active_material.name == "Kingfisher"):
            obj.hide_render = True
            obj.hide_viewport = True
    ring = s.objects["island_5_ring_48"].active_material
    moved = 0
    for ob in s.objects:
        if re.fullmatch(r"island_5_ring_\d+", ob.name):
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = ring
        if "live_material" in ob:
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = bpy.data.materials[ob["live_material"]]
        if ob.name in spec["queue"]:
            position, size = spec["queue"][ob.name]
            ob.location = position
            if ob.hide_render:
                ob.hide_render = False
            if ob.hide_viewport:
                ob.hide_viewport = False
            if "_tape_" in ob.name:
                ob.dimensions.y = 2 * size[1]
            moved += 1
    if moved != len(spec["queue"]):
        raise ValueError("Mismatched layout and Blender queue")
    # Reuse the recording's complete rows, replacing the parked demonstration.
    for ob in bpy.data.collections["F · Queue"].objects:
        if ob.name.startswith(
            ("Retainer", "Release tab", "Webbing", "Rubber lip", "Parked ")
        ):
            ob.hide_render = True
            ob.hide_viewport = True
    changed = set()
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        for n in mat.node_tree.nodes:
            if n.type != "TEX_IMAGE" or not n.image:
                continue
            match = re.search(r"-(ring-[A-F]|counter-[A-F]\d+)-", n.image.name)
            if not match:
                continue
            key = match[1]
            f = (path.parent / spec["textures"][key]).resolve()
            n.image = bpy.data.images.load(str(f), check_existing=True)
            changed.add(key)
            family, letter = key.split("-")
            program = islands[letter[0]]["program"]
            inputs = mat.node_tree.nodes["Principled BSDF"].inputs
            power = inputs["Emission Strength"]
            for link in list(power.links):
                mat.node_tree.links.remove(link)
            power.default_value = (
                0
                if program == "off"
                else (
                    (1.76 if program == "shandong" else 1.31)
                    if family == "ring"
                    else 0.53
                )
            )
            mat["t1_media"] = key
            mat["t1_program"] = program
    if spec.get("enquiry"):
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        from enquiry_studio import decorate

        keys = {
            "led": "enquiry-" + controls["enquiry_program"],
            "access": "access-access",
            "emblem": "inquiry_mark-mark",
        }
        decorate(
            spec["enquiry"],
            {k: (path.parent / spec["textures"][v]).resolve() for k, v in keys.items()},
        )
        # A black image alone leaves a live emitter if its texture is swapped.
        led = bpy.data.materials["Inquiry led"]
        strength = led.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
        strength.default_value = 0 if controls["enquiry_program"] == "off" else 1.13
        changed.update(keys.values())
    if changed != set(spec["textures"]):
        raise ValueError(sorted(set(spec["textures"]) - changed))
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value *= day
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        shader = mat.node_tree.nodes.get("Principled BSDF")
        if shader is None:
            continue
        if mat.name in {
            "Sky return",
            "Sun return",
            "Gallery daylight",
            "Clerestory return",
            "Court horizon",
            "Diffuse gallery glass",
            "Distant pane",
        }:
            shader.inputs["Emission Strength"].default_value *= day
        elif mat.name.startswith("linear_led"):
            shader.inputs["Emission Strength"].default_value *= electric
    natural = {
        "Reflected daylight",
        "Oar daylight",
        "Overcast well",
        "Glazing bounce",
        "Glazed entrance",
        "Gallery sky",
        "Spine daylight",
        "Apron window",
        "High window",
        "West clerestory",
        "Check-in window",
        "Mezzanine daylight",
        "Oar diffuser",
        "West light",
        "Window return",
        "Quay return",
        "Reflected lower light",
        "Arcade skylight",
    }
    program = islands["F"]["program"]
    for a in bpy.data.lights:
        k = a.name.split(".")[0]
        if a.type == "SUN" or k in natural:
            a.energy *= day * daylight_gain(k, controls.get("daylight_return", 0))
        elif k in ("Long face bounce", "Fascia bounce"):
            if program == "off":
                a.energy = 0
            elif program == "shandong":
                a.energy *= 0.47
                a.color = (0.14, 0.42, 1.0)
        elif a.type in ("SPOT", "POINT"):
            a.energy *= electric * (1 + 5 * max(0, 1 - day))
        else:
            a.energy *= electric
    if day < 1:
        seat_luminaires(s, max(0, 1 - day))
        # Approximate reflected electric light in the occupied hall.
        for lamp in bpy.data.lights:
            family = lamp.name.split(".")[0]
            if family in {
                "Oar daylight",
                "Reflected daylight",
                "Quay return",
                "Overcast well",
                "Glazing bounce",
                "Spine daylight",
                "Gallery sky",
            }:
                gain = {
                    "Reflected daylight": 430,
                    "Glazing bounce": 65,
                    "Quay return": 440,
                    "Spine daylight": 325,
                    "Overcast well": 460,
                    "Gallery sky": 20,
                }.get(family, 185)
                lamp.energy += gain * electric * (1 - day)
                tint = (1, 0.819, 0.625)
                lamp.color = [
                    day * v + (1 - day) * t
                    for v, t in zip(lamp.color, tint, strict=True)
                ]
    # A cross-aisle inspection view through the shade of the timber ribs.
    from mathutils import Vector

    view = s.objects["atrium"].copy()
    view.data = view.data.copy()
    view.name = "court"
    s.collection.objects.link(view)
    view.location = (-94, 95, 1.48)
    view.rotation_quaternion = Vector((27, 1, 4.32)).to_track_quat("-Z", "Y")
    view.data.lens = 17
    view.data.shift_y = 0
    if spec.get("enquiry"):
        view = view.copy()
        view.data = view.data.copy()
        view.name = "inquiry"
        s.collection.objects.link(view)
        view.location = (0, 36.8, 1.6)
        view.rotation_quaternion = Vector((0, 13.6, 0.85)).to_track_quat("-Z", "Y")
        view.data.lens = 22
        view["height_over_width"] = 9 / 16
    if spec.get("apron_liner"):
        shade_wells(bpy, s, spec["apron_liner"])
    s["t1_controls"] = json.dumps(controls, sort_keys=True)
    print("T1", len(changed), "screens", moved, "queue parts", flush=True)


if __name__ == "__main__":
    import sys

    import bpy

    args = sys.argv[sys.argv.index("--") + 1 :]
    file = Path(args[0]).resolve()
    bind(bpy, file)
    s = bpy.context.scene
    if "save" in args:
        s.camera = s.objects[args[3]] if args[3] != "save" else s.camera
        s.render.resolution_x = int(args[1])
        s.render.resolution_y = round(int(args[1]) * s.camera["height_over_width"])
        s.render.filepath = "//preview-" + s.camera.name + ".png"
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(
            filepath=str(file.with_name("T1.blend")), compress=True
        )
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "METAL" if sys.platform == "darwin" else "OPTIX"
    pref.get_devices()
    for d in pref.devices:
        d.use = d.type == pref.compute_device_type
    s.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
    s.render.use_persistent_data = True
    s.cycles.samples = int(args[2])
    for key in args[3:]:
        if key == "save":
            continue
        s.camera = s.objects[key]
        s.render.resolution_x = int(args[1])
        s.render.resolution_y = round(int(args[1]) * s.camera["height_over_width"])
        s.render.filepath = str(file.with_name(key + ".png"))
        bpy.ops.render.render(write_still=True)
