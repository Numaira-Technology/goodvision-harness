"""Xiang'an F-island architectural study. Run via render_stills.py --studio.

Build editable native meshes from the recorded layout and the survey
observations. This is a visual hypothesis. The altered clearances must
be reviewed before any change to the canonical simulation colliders.
"""

import json
import runpy
import sys
from functools import cache as memoize
from itertools import pairwise
from math import asin, atan2, cos, hypot, pi, radians, sin, tan
from pathlib import Path

import bmesh
import bpy
from mathutils import Quaternion, Vector

root = Path(__file__).resolve().parent
job = Path(sys.argv[-1])
sys.path.insert(0, str(root))
import court_portal  # noqa: E402
import gallery_court  # noqa: E402
import roof_liner  # noqa: E402
import timber_court  # noqa: E402

ctx = runpy.run_path(str(root / "cycles_scene.py"))
data = ctx["data"]
parts = ctx["parts"]
recorded_court = "court_lower" in parts
cambered_bridge = "floor_apron_bridge_00" in parts
recorded_ridge = "boat_crosshead_0" in parts
# A new T1 layout supplies shared case_* geometry around each throat.
recorded_cases = any(name.startswith("island_5_intake_case_") for name in parts)
# USD material suffixes depend on creation order. Read the actual bindings.
rail_finish = parts["island_0_rail_w_0_w"]["material"]
slot_finish = parts["island_0_operator_stand_w_0"]["material"]
reader_finish = parts["island_0_reader_w_0"]["material"]
cassette_finish = parts["island_0_cassette_w_0_0"]["material"]
diffuser_finish = parts["island_0_desk_diffuser_w_0"]["material"]
lamp_finish = parts["island_0_lamp_0"]["material"]
scene = ctx["scene"]
cache = ctx["cache"]
material = ctx["material"]
geometry = ctx["geometry"]
section = None


def place(name, block, pos):
    target = section if isinstance(block, (bpy.types.Mesh, bpy.types.Curve)) else None
    return ctx["place"](name, block, pos, section=target)


bg = ctx["bg"]
core = parts["island_5_pod_wall"]["pos"]
core_x, core_y = core[:2]  # the white core only; it may sit off the island origin
# The ceiling and hall follow the column grid. Only front fittings follow the ring.
anchor = parts.get("island_5_carpet_head", parts["island_5_pod_wall"])["pos"]
fx, ring_y = anchor[:2]
fy = parts["column_0_2"]["pos"][1]
Z = (0, 0, 1)
rib_lines = (90.6, 98.7, 109.3, 117.4)


def simple(name, color, rough=0.45, metal=0.0, emit=0):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    s = mat.node_tree.nodes["Principled BSDF"].inputs
    s["Base Color"].default_value = (*color, 1)
    s["Roughness"].default_value = rough
    s["Metallic"].default_value = metal
    s["Emission Color"].default_value = (*color, 1)
    s["Emission Strength"].default_value = emit
    cache[name] = mat
    return mat


def block(label, xyz, dims, key, roll=0):
    if key not in data["materials"]:
        data["materials"][key] = {"maps": {}}
    g = geometry(
        dict(
            shape="box",
            name=label,
            size=tuple(v * 0.5 for v in dims),
            material=key,
            **{"class": "partition"},
        )
    )
    ob = place(label, g, xyz)
    if roll:
        ob.rotation_quaternion = Quaternion(Z, roll)
    return ob


def sweep(label, origin, section, start, end, key, n=96):
    coords = []
    faces = []
    s = len(section)
    for i in range(n + 1):
        angle = start + (end - start) * i / n
        coords.extend(
            (
                r * sin(angle),
                -r * cos(angle),
                z,
            )
            for r, z in section
        )
        if not i:
            continue
        for j in range(s):
            h = (i - 1) * s
            a, b = h + j, h + (j + 1) % s
            faces.append((a, a + s, b + s, b))
    if end - start < 2 * pi - 0.001:
        faces.extend([tuple(range(s)), tuple(reversed(range(s * n, s * n + s)))])
    geo = bpy.data.meshes.new(label)
    geo.from_pydata(coords, [], faces)
    geo.materials.append(material(key))
    geo.update()
    for f in geo.polygons:
        f.use_smooth = len(f.vertices) == 4
    for e in geo.edges:
        e.use_edge_sharp = abs(e.vertices[0] - e.vertices[1]) == s
    return place(label, geo, origin)


def settings_of(key):
    return cache[key].node_tree.nodes["Principled BSDF"].inputs


objs = dict(bpy.data.objects.items())
# New T1 profiles already place kiosk groups and their western directory.
recorded_bays = "aisle_support_EF" in parts and "aisle_support_AB" in parts
if recorded_bays:
    for marker in ("aisle_support_EF", "aisle_support_AB"):
        # Detailed shafts and shoes replace the single collision cylinder below.
        objs[marker].hide_render = objs[marker].hide_viewport = True
simple("Shadow line", (0.052, 0.047, 0.04), 0.59)
simple("Shadow reveal", (0.35, 0.32, 0.30), 0.52)
simple("Porcelain", (0.78, 0.77, 0.743), 0.42)
simple("Silver edge", (0.43, 0.45, 0.47), 0.28, 0.74)
simple("Heather", (0.527, 0.252, 0.846), 0.28, 0, 1.44)


simple("Webbing", (0.346, 0.019, 0.022), 0.67)
simple("Pearl", (0.621, 0.588, 0.56), 0.362, 0.263)
# F02 and F04. A suspended liner beneath the existing high roof.
low = roof_liner.HEIGHT
apron_pitch = roof_liner.PITCH
apron_start = roof_liner.FRONT


# Indirect daylight and display return calibrated together across F01 through F05.
# Unlisted lights retain their authored power.
BOUNCE_GAIN = {
    "Apron window": 0.994788,
    "Arcade light": 3.18654,
    "Arcade opening": 3.18654,
    "Check-in window": 0.994788,
    "Counter floor return": 0.584806,
    "Desk return": 0.584806,
    "Desk spread": 0.584806,
    "Fascia bounce": 1.427643,
    "Gallery sky": 0.55409,
    "Glazed entrance": 0.994788,
    "Glazing bounce": 0.24878641,
    "High window": 0.7322292,
    "Island rear fill": 0.234806,
    "Long face bounce": 0.8433054,
    "Mezzanine daylight": 0.65724171,
    "Oar daylight": 1.30642236,
    "Oar diffuser": 0.961612524,
    "Overcast well": 2.141676,
    "Reflected daylight": 0.411425884,
    "Shift": 0.371323,
    "Shop window": 3.18654,
    "Spine daylight": 0.43650433,
    "West clerestory": 0.24695,
    "West light": 1.43075646,
    "Window return": 0.2774585,
    "Work light": 0.584806,
}


def softbox(label, pos, aim, area, watts, color):
    area_light = bpy.data.lights.new(label, "AREA")
    area_light.shape = "RECTANGLE"
    area_light.size, area_light.size_y = area
    watts *= BOUNCE_GAIN.get(label, 1.0)
    # Keep the spill colour tied to the corresponding ribbon.
    if label == "Fascia bounce":
        color = (0.372, 0.458, 1)
    elif label == "Long face bounce":
        color = tuple(
            0.44 * v + 0.56 * w for v, w in zip(color, (0.483, 0.581, 1), strict=True)
        )
    if label in {"Desk return", "Desk spread", "Work light", "Counter floor return"}:
        color = (1, 0.874, 0.739)
    area_light.energy = watts
    area_light.color = color
    ob = place(label, area_light, pos)
    ob.rotation_quaternion = Vector(aim).to_track_quat("-Z", "Y")
    ob.visible_glossy = False
    return ob


# Match the glazing axes to the oar wells recorded above the suspended ceiling.
simple("Opal glass", (0.785, 0.936, 1), 0.5, 0, 2.19)
simple("Well cheek", (0.21, 0.228, 0.243), 0.41, 0.284)
# F01 shows a luminous blade bank. Keep the upper light unchanged,
# but soften the mirror return from the large face at a shallow angle.
simple("Aluminium aerofoil", (0.174, 0.181, 0.196), 0.331, 0.436)
simple("Sky return", (0.749, 0.892, 1.0), 0.31, 0, 7.88)
simple("Sun return", (1.0, 0.916, 0.794), 0.31, 0, 7.97)
# One partially transmitting outer layer over a single set of shading fins.
# The diffuse component approximates unresolved exterior sky and glazing.
for key in ("Sky return", "Sun return"):
    tree = cache[key].node_tree
    surface = tree.nodes["Principled BSDF"]
    window = tree.nodes.new("ShaderNodeBsdfTransparent")
    window.inputs[0].default_value = (0.964, 0.98, 0.995, 1)
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.342
    tree.links.new(window.outputs[0], mix.inputs[1])
    tree.links.new(surface.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
section = "Studio · Roof lights"


simple("Plaster return", (0.692, 0.661, 0.609), 0.36, 0.15)
simple("Satin lip", (0.818, 0.748, 0.614), 0.243, 0.367)


# The visible lips pick up light from the well. Do not outline every
# daylight opening with a uniformly lit strip.
simple("Cove enamel", (0.859, 0.818, 0.757), 0.353, 0.117)


# F02 and F04 nearly superpose these two axes. The long view F05
# resolves the pair. Reuse the original support behind the island head.
second_head = (*parts["column_0_3"]["pos"][:2], low)


# S07, F03 and F04. This column reaches the ceiling between the
# self-service aisle and the side gallery. The nearer one carries only
# the short balcony. Keep the collar on the outermost skylight axis.
aisle_axis, aisle_seat, aisle_radius = roof_liner.recorded_aisle(
    parts, fx, second_head[1]
)


def folded_cheek(rows):
    """One pressed trim strip. Rows run across the profile, then along the outline."""
    s = len(rows[0])
    assert s > 1 and all(len(row) == s for row in rows), "ragged return rows"
    points = [tuple(p) for row in rows for p in row]
    # Across a row, then along rows: the quad normal faces down.
    faces = [
        (a, a + 1, a + 1 + s, a + s)
        for r in range(len(rows) - 1)
        for a in range(r * s, r * s + s - 1)
    ]
    mesh = bpy.data.meshes.new("Folded cheek")
    mesh.from_pydata(points, [], faces)
    mesh.materials.append(material("Cove enamel"))
    mesh.update()
    for f in mesh.polygons:
        f.use_smooth = True
    # Longitudinal edges join one row to the next. Sharp there keeps the profile
    # crisp while shading stays smooth along the length.
    for e in mesh.edges:
        e.use_edge_sharp = abs(e.vertices[0] - e.vertices[1]) == s
    place("Folded cheek", mesh, (0, 0, 0))


@memoize
def slot_soffit(y0, y1, half, flare, slot=0.18, thick=0.27, base=14.85):
    # Two soffit panels with a slot cut through the pitched ceiling. The
    # slot is straight, then flares on a cosine curve to the full half
    # width at y1. The inner edge has a rounded rim and a vertical return.
    # Vertices carry the shared gallery pitch, so the mesh is reusable.
    flare = min(flare, y1 - y0)
    ys = [y0] if flare else [y0, y1]
    if flare:
        ys += [y1 - flare + flare * i / 28 for i in range(29)]
    coords, faces, ids = [], [], []
    for i, y in enumerate(ys):
        k = max(0.0, (y - (y1 - flare)) / flare) if flare else 0.0
        e = slot + (half - slot) * (0.5 - 0.5 * cos(pi * k))
        e = min(e, half - 0.012)
        r = min(0.05, 0.45 * (half - e))
        row = [(half, 0.0), (e + r, 0.0)]
        for a in (pi / 8, pi / 4, 3 * pi / 8, pi / 2):
            row.append((e + r - r * sin(a), r - r * cos(a)))
        row.append((e, thick))
        lift = base + gallery_rise(y)
        for sign in (1, -1):
            coords.extend((sign * u, y, lift + v) for u, v in row)
        if not i:
            continue
        n = len(row)
        for s, sign in enumerate((1, -1)):
            for j in range(n - 1):
                a = (i - 1) * 2 * n + s * n + j
                b = a + 2 * n
                quad = (a, a + 1, b + 1, b)
                faces.append(quad if sign > 0 else quad[::-1])
                ids.append(0 if j == 0 else 1)
    mesh = bpy.data.meshes.new("Soffit slot")
    mesh.from_pydata(coords, [], faces)
    for key in ("ceiling", "Plaster return"):
        mesh.materials.append(material(key))
    for f, j in zip(mesh.polygons, ids, strict=True):
        f.material_index = j
        f.use_smooth = True
    return mesh


# H02 and V13 at 42.65 s. Some columns arrive within the shaded
# opening. Keep the grid but terminate each blade at the same curb.
# The box and ring dimensions are estimates pending a detail drawing.
bay_line = roof_liner.BAY_LINE
well_stations = {}
# Approximate the extra shaft behind the F02 sign from the rear office,
# retaining the clear aisle visible from the upper level at CNS 124 s.
rear_x, rear_y, tail_radius = roof_liner.tail_pier(parts)
rear_axis = Vector((rear_x, rear_y, 0))


def well_socket(rings):
    points = [point for row in zip(*rings, strict=True) for point in row]
    faces = []
    for i in range(len(rings[0])):
        for j in range(6):
            p = i * 6 + j
            t = i * 6 + (j + 1) % 6
            faces.append((p, (p + 6) % len(points), (t + 6) % len(points), t))
    mesh = bpy.data.meshes.new("Well socket")
    mesh.from_pydata(points, [], faces)
    mesh.materials.append(material("Pearl"))
    mesh.materials.append(material("Shadow line"))
    for idx, poly in enumerate(mesh.polygons):
        poly.material_index = 1 if idx % 6 in (0, 5) else 0
    mesh.update()
    place("Well socket", mesh, (0, 0, 0))


def liner():
    roof = data.get("apron_liner") or roof_liner.apron(parts)
    if not roof:
        raise ValueError("Missing T1 roof anchors")
    for label, pos, dims, finish, tilt in roof["boxes"]:
        ob = block(label, pos, dims, finish)
        if tilt:
            ob.rotation_quaternion = Quaternion((1, 0, 0), tilt)
    for rows in roof["returns"]:
        folded_cheek(rows)
    for rings in roof["sockets"]:
        well_socket(rings)
    for well in roof["wells"]:
        x, y, end, width, posts = (well[k] for k in ("x", "y", "end", "half", "posts"))
        well_stations[x] = y, posts
        mid = (y + end) / 2
        length = end - y
        corner = roof_liner.CORNER
        for j, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            centre = (x + sx * (width - corner), mid + sy * (length * 0.5 - corner), 0)
            a = (j + 1) * pi / 2
            sweep(
                "Cove",
                centre,
                [
                    (corner - 0.037, low - 0.047),
                    (corner + 0.022, low - 0.047),
                    (corner + 0.022, low + 0.29),
                    (corner - 0.037, low + 0.29),
                ],
                a,
                a + pi / 2,
                "Pearl",
                20,
            )
            # Close the small triangular pieces between the curved and square panels.
            pts = [(centre[0] + corner * sx, centre[1] + corner * sy, low)]
            for k in range(21):
                t = a + pi * k / 40
                pts.append(
                    (centre[0] + corner * sin(t), centre[1] - corner * cos(t), low)
                )
            fill = bpy.data.meshes.new("Liner infill")
            fill.from_pydata(pts, [], [tuple(range(len(pts)))])
            fill.materials.append(material("ceiling"))
            place("Rounded corner", fill, (0, 0, 0))
        softbox(
            "Oar daylight",
            (x, mid, low + 1.191),
            (0, 0, -1),
            (width * 1.91, length - 0.1),
            length * 26.94,
            (0.81, 0.926, 1),
        )

    return roof


apron_spec = liner()


shaft_radii = roof_liner.column_radii(parts)


def track_end(x):
    opening, _ = well_stations[x]
    # F has a separate joint running from the desk to the second column.
    end = fy if x == fx else roof_liner.shoulder_start(x, opening, fx, second_head[1])
    assert 0 < end < opening
    return end


# The post between F and E has no island track of its own.
for (x, y), radius in shaft_radii.items():
    if x not in well_stations or y >= 88 or y in well_stations[x][1]:
        continue
    sweep(
        "Column collar",
        (x, y, 0),
        [
            (radius - 0.010, low - 0.042),
            (radius + 0.041, low - 0.042),
            (radius + 0.041, low),
            (radius - 0.010, low),
        ],
        0,
        2 * pi,
        "Shadow line",
        64,
    )
    sweep(
        "Column head",
        (x, y, 0),
        [
            (radius - 0.007, low - 0.071),
            (radius + 0.022, low - 0.071),
            (radius + 0.030, low - 0.042),
            (radius - 0.010, low - 0.042),
        ],
        0,
        2 * pi,
        "Pearl",
        48,
    )


island_axes = [parts[f"column_{i}_0"]["pos"][0] for i in range(6)]
for x in island_axes:
    run = track_end(x)
    entrance = apron_spec.get("entrance")
    spans = [(0, entrance[0]), (entrance[1], run)] if entrance else [(0, run)]
    for start, stop in spans:
        if start < run and start < stop:
            stop = min(stop, run)
            block(
                "Recess",
                (x, (start + stop) / 2, low - 0.011),
                (0.104, stop - start, 0.026),
                "Pearl",
            )
    for y in (4, 22, 40, 47.5):
        if y + 0.45 >= run:
            continue
        for j in (-1, 0, 1):
            block(
                "Slot",
                (x, y + 0.31 * j, low - 0.033),
                (0.106, 0.27, 0.017),
                slot_finish,
            )
            block(
                "Recessed lamp",
                (x, y + 0.31 * j, low - 0.045),
                (0.061, 0.18, 0.01),
                "linear_led",
            )
# Scale only the thin reveal on the recorded core, never the enclosure
# or display meshes. The desk, badge and equipment are already authored
# together in assets/checkin.py and carry real collision counterparts.
core_scale = parts["island_5_pod_wall"]["size"][0] / 2.52

# L07 and G05 place the ramp behind the last public counter.
# Stop deployed belts before its inboard end. Keep the recorded origins.
LEGACY_RAMP_RUN = 5.077

# Compact banks arrive with their final anchors and Y dimensions. The recorded
# worktop gives the station factor for studio-only parts; never fit these rows.
# Full-size layouts keep the legacy studio fit and every offset (factor 1).
# Use a whole pair to avoid magnifying millimetre rounding of the half-width.
bay_scale = round(
    (parts["island_5_worktop_e_2"]["pos"][1] - parts["island_5_worktop_e_0"]["pos"][1])
    / 4.4,
    6,
)
compact_bays = bay_scale < 0.999
if not compact_bays:
    bay_scale = 1.0


@memoize
def row_extent(island):
    stem = f"island_{island}_worktop_"
    edges = [
        (p["pos"][1] - p["size"][1], p["pos"][1] + p["size"][1])
        for name, p in parts.items()
        if name.startswith(stem)
    ]
    return min(a for a, _ in edges), max(b for _, b in edges)


def tail_profile(island):
    stem = f"island_{island}_"
    if stem + "tail_glass_0" not in parts:
        return parts[stem + "canopy_end_1"]["size"][0] - 0.157, 0.188
    # The first pane midpoint sits 5.5 steps before the axis. Its endpoints
    # carry a 1 mm overlap, so never take the arc from them.
    x, y, _ = parts[stem + "carpet_tail"]["pos"]
    mx, my, _ = parts[stem + "tail_glass_0"]["pos"]
    step = -atan2(mx - x, my - y) / 5.5
    return hypot(mx - x, my - y) / cos(step / 2), step


def tail_edge(island):
    glass_radius, step = tail_profile(island)
    nose = parts[f"island_{island}_carpet_tail"]["pos"][1] + glass_radius * cos(
        6 * step
    )
    return glass_radius, nose


def tail_flat(island):
    """Recorded flat tail panels of a new T1 island, keyed by side, or {}."""
    return {
        side: parts[f"island_{island}_tail_flat_{side}"]
        for side in ("e", "w")
        if f"island_{island}_tail_flat_{side}" in parts
    }


def flat_front(island):
    # The flat panel starts 0.38 behind the last worktop.
    return min(p["pos"][1] - p["size"][1] for p in tail_flat(island).values())


def ramp_run(island):
    if tail_flat(island):
        # Shared CAD fixes the flat front; the run follows from it and the nose.
        return tail_edge(island)[1] - flat_front(island)
    if not compact_bays:
        return LEGACY_RAMP_RUN
    run = tail_edge(island)[1] - row_extent(island)[1] - 0.38
    assert 2.4 < run < 3.7, (island, run)
    return run


def last_post(island):
    return tail_edge(island)[1] - ramp_run(island) - 0.254


def queue_post(island):
    if tail_flat(island):
        return last_post(island)
    # Queue extent is independent of the shorter compact-bay return.
    return tail_edge(island)[1] - LEGACY_RAMP_RUN - 0.254


if compact_bays:
    for island in range(6):
        for name, p in parts.items():
            if name.startswith(f"island_{island}_worktop_"):
                assert abs(p["size"][1] - 0.58 * bay_scale) < 0.000501, name


def paired_row(side):
    stem = "island_5_worktop_" + ("e" if side > 0 else "w") + "_"
    y = [parts.get(stem + str(n), {}).get("pos") for n in range(3)]
    return all(y) and abs(y[2][1] + y[0][1] - 2 * y[1][1]) > 0.01


def twin_hand(side, n):
    """Local y sign toward the other baggage lane of a pair, or 0."""
    stem = "island_5_belt_header_" + ("e" if side > 0 else "w") + "_"
    hand = -1 if n % 2 else 1
    return hand if paired_row(side) and stem + str(n + hand) in parts else 0


def desk_neighbour(side, n):
    """Local y sign toward a back-to-back desk, or 0."""
    stem = "island_5_desk_" + ("e" if side > 0 else "w") + "_"
    hand = 1 if n % 2 else -1
    return hand if paired_row(side) and stem + str(n + hand) in parts else 0


for name, p in parts.items():
    ob = objs[name]
    x, y, z = p["pos"]
    if (
        name.startswith("island_")
        and p["class"] in ("stanchion", "queue_belt")
        and not tail_flat(int(name.split("_")[1]))
    ):
        # A new T1 model arrives already trimmed in the shared CAD.
        limit = queue_post(int(name.split("_")[1]))
        if p["class"] == "stanchion" and y > limit:
            ob.hide_render = ob.hide_viewport = True
            continue
        if p["class"] == "queue_belt":
            half = p["size"][1]
            start, end = y - half, y + half
            count = int((min(limit, end) - start + 0.001) / 2.0)
            ob.location.y = start + count
            ob.scale.y *= count / half
    if name.startswith("entrance_sign_") or name in (
        "entrance_destination",
        "entrance_lounges",
    ):
        # Triangulated against F03, F04 and the partial sign in the lateral pan.
        q = Quaternion(Z, -0.122)
        offset = q @ Vector((x + 103, y - 44, 0))
        ob.location.x = fx - 12.824 + offset.x
        ob.location.y = 44.537 + offset.y
        ob.rotation_quaternion = q @ ob.rotation_quaternion
        if z > 3:
            ob.location.z += 0.521
            ob.scale.x = 1.019
        if name == "entrance_sign_post":
            ob.location.z += 0.2605
            ob.scale.z *= 1 + 0.521 / 4.84
    if not name.startswith("island_5_"):
        continue
    k = name[9:]
    if not recorded_bays and k.startswith("kiosk") and int(k.split("_")[-1]) < 4:
        # F06. Fit the first four freestanding shells to their floor
        # contacts in front of the sign. Keep each unit rigid.
        idx = int(k.split("_")[-1])
        home = Vector(parts[f"island_5_kiosk_base_{idx}"]["pos"])
        rel = Vector((x - home.x - 1.461 * idx, y - home.y, z))
        q = Quaternion(Z, pi / 2)
        ob.location = Vector((fx - 15.799, fy + 1.449, 0)) + q @ rel
        ob.rotation_quaternion = q @ ob.rotation_quaternion
    if not recorded_bays and k.startswith("totem"):
        ob.location += Vector((-4.83, 3.15, 0))
    # Use the recorded counter all the way through the access bay. Only
    # round exposed edges; no studio-only displacement or replacement.
    if k.startswith(("pod_bay_top", "pod_top_")):
        trim = ob.modifiers.new("Worktop edge", "BEVEL")
        trim.width = 0.002
        trim.segments = 2
    if k.startswith(("lamp_", "trim_")):
        ob.scale.xy = (0.28, 0.28)
    if p["class"] in ("stanchion", "queue_belt"):
        # S08 shows deployed belts, F02 shows posts parked at the west end.
        if x < fx:
            ob.hide_render = True
        elif p["class"] == "queue_belt":
            # Replaced below by one span per pair of posts.
            ob.hide_render = True
        else:
            ob.scale.xy = (0.91, 0.91)
    if k.startswith("ring_") and "u" in p and y - ring_y < 0:
        ob.data = ob.data.copy()
        ob.data.materials[0] = material("Heather")
for i, spot in enumerate(data["spots"]):
    light = objs[str(i)]
    light.data.energy *= 0.16 if spot["pos"][2] > 6 else 0.62
light = bpy.data.lights["Sun"]
# Test sun direction in layout coordinates. Not a surveyed solar position.
bpy.data.objects["Sun"].rotation_quaternion = (
    -Vector((0.488, 0.338, 0.815))
).to_track_quat("-Z", "Y")
light.angle = 0.097
light.energy = 2.21
bg.inputs["Strength"].default_value = 2.12
glass = next(
    n
    for n in material("skylight_glass").node_tree.nodes
    if n.type == "BSDF_TRANSPARENT"
)
glass.inputs[0].default_value = (0.614, 0.745, 0.846, 1)
settings_of(lamp_finish)["Emission Strength"].default_value = 0.42
for key in ("ceiling", "ceiling_2", "ceiling_13"):
    surface = settings_of(key)
    surface["Roughness"].default_value = 0.365
    surface["Coat Weight"].default_value = 0.095
    surface["Coat Roughness"].default_value = 0.295
# These blades run along local Y. The inherited vertical grain still
# belongs on the oak posts, not across the width of a long batten.
slat = settings_of("wood_slat")
mix = slat["Base Color"].links[0].from_node
grain = mix.inputs[0].links[0].from_node
grain.inputs["Vector"].links[0].from_node.inputs[1].default_value = (36, 1.12, 41)
# The H14 side view and the upper walk show a warm finish even
# away from direct sun. Let the highlights move across the ribs.
mix.inputs[1].default_value = (0.148, 0.078, 0.025, 1)
mix.inputs[2].default_value = (0.589, 0.324, 0.117, 1)
slat["Roughness"].default_value = 0.349
slat["Metallic"].default_value = 0.216
slat["Coat Weight"].default_value = 0.235
slat["Coat Roughness"].default_value = 0.193
# Clear the baked view-dependent spill. Only Cycles transport is used.
for key in ("ceiling", "ceiling_2", "ceiling_13"):
    mat = cache[key]
    bs = settings_of(key)
    for inp in ("Emission Color", "Emission Strength"):
        for link0 in list(bs[inp].links):
            mat.node_tree.links.remove(link0)
    bs["Emission Strength"].default_value = 0
    bs["Metallic"].default_value = 0.151
    bs["Roughness"].default_value = 0.232
    bs["Coat Weight"].default_value = 0.211
    bs["Coat Roughness"].default_value = 0.207
# Broad inward flux from the entrance and upper glazing.
softbox(
    "Apron window", (-81, 1.6, 7), (0, 1, -0.06), (74, 12), 5160, (0.907, 0.952, 1.0)
)
softbox(
    "West clerestory",
    (-149.6, 73, 11),
    (1, 0, -0.2),
    (38, 3.2),
    1750,
    (1.0, 0.96, 0.88),
)
softbox("Oar diffuser", (-90, 70, 16.9), (0, 0, -1), (3.04, 15), 190, (0.82, 0.94, 1))
# Clerestory glass above the entrance service corridor
softbox(
    "High window", (-113, 32, 10.8), (1, 0, -0.18), (44, 4.8), 1690, (1.0, 0.9, 0.77)
)


# F07, 227.5-228.5 s. No rectangular plate above the polished
# stone. Extend only the studio post, leaving its upper end fixed.
def flush_post():
    post = objs["entrance_sign_post"]
    for label in ("entrance_sign_socket", "entrance_sign_foot"):
        objs[label].hide_render = objs[label].hide_viewport = True
    source = parts["entrance_sign_post"]
    bottom = source["pos"][2] - source["size"][1]
    height = (post.location.z - bottom) * 2
    assert 0 < bottom < 0.2, bottom
    post.scale.z *= (height + bottom) / height
    post.location.z -= bottom / 2
    steel = simple("Brushed wayfinding", (0.691, 0.73, 0.768), 0.178, 0.928)
    post.material_slots[0].link = "OBJECT"
    post.material_slots[0].material = steel


flush_post()

# F02/F03. Shaded blue-grey cover glass with a luminous printed
# layer. Do not tint the separate legends around the other islands.
for title in ("entrance_destination", "entrance_lounges"):
    panel = objs[title]
    cover = panel.active_material.copy()
    panel.material_slots[0].link = "OBJECT"
    panel.material_slots[0].material = cover
    face = cover.node_tree.nodes["Principled BSDF"].inputs
    face["Emission Strength"].default_value *= 1.382
    face["Base Color"].default_value = (0.013, 0.038, 0.063, 1)
    face["Coat Weight"].default_value = 0.286
    face["Coat Roughness"].default_value = 0.116
    face["Roughness"].default_value = 0.194


def island_monogram():
    stroke, face_width, height = 0.119, 0.618, 1.083
    # F01, F02: the vertical stem is close to one tenth of the height.
    # Poses and sizes come from the recorded signs (assets.Ring); only the
    # decorative mesh is replaced here.
    carbon = simple("Display black", (0.006, 0.008, 0.011), 0.312)
    ink = simple("Backlit green", (0.178, 0.802, 0.029), 0.312, 0, 0.605)
    left, right = -face_width / 2, face_width / 2
    top, bottom = height / 2, -height / 2
    for name in ("face", "back"):
        sign = scene.objects["island_5_letter_" + name]
        # The display's local -Y is its outer surface; bounds are the sign's own.
        half_x, half_y, half_z = parts[sign.name]["size"]
        outer = -half_y
        outline = [
            (left, bottom),
            (left + stroke, bottom),
            (left + stroke, 0.012),
            (right - 0.064, 0.012),
            (right - 0.064, 0.012 + stroke),
            (left + stroke, 0.012 + stroke),
            (left + stroke, top - stroke),
            (right, top - stroke),
            (right, top),
            (left, top),
        ]
        verts = [
            (x, outer, z)
            for x, z in (
                (-half_x, -half_z),
                (half_x, -half_z),
                (half_x, half_z),
                (-half_x, half_z),
            )
        ]
        verts.extend((x, outer - 0.0006, z) for x, z in outline)
        mesh = bpy.data.meshes.new("F lightbox")
        mesh.from_pydata(verts, [], [(0, 1, 2, 3), tuple(range(4, len(verts)))])
        mesh.materials.append(carbon)
        mesh.materials.append(ink)
        mesh.polygons[1].material_index = 1
        mesh.update()
        sign.data = mesh


island_monogram()

section = "F · Canopy"
for idx in range(12):
    z = 2.736 + idx * 0.017
    sweep(
        "Core ventilation",
        (core_x, core_y, 0),
        [
            (2.525 * core_scale, z),
            (2.544 * core_scale, z),
            (2.544 * core_scale, z + 0.005),
            (2.525 * core_scale, z + 0.005),
        ],
        0,
        2 * pi,
        "Shadow line",
        150,
    )


# Read both heights from the recorded housing. The straight runs, the
# curved return and the top collar must stay attached when the LED changes.
def ring_heights(i):
    casing = parts[f"island_{i}_ring_fascia_0"]
    middle = casing["pos"][2]
    half = casing["size"][2]
    return middle - half, middle + half + 0.012


f_vent, f_deck = ring_heights(5)
# F01 / C04. Deep air outlets interrupt the continuous ribbon of louvres.
simple("Graphite metal", (0.116, 0.132, 0.151), 0.412, 0.315)
for center in (-1.42, -0.953, -0.568, -0.297, 0.189, 0.572, 0.942, 1.348):
    sweep(
        "Recessed outlet",
        (fx, ring_y, 0),
        [
            (6.76, f_vent + 0.044),
            (6.772, f_vent + 0.044),
            (6.772, f_vent + 0.218),
            (6.76, f_vent + 0.218),
        ],
        center - 0.053,
        center + 0.053,
        reader_finish,
        12,
    )
    for j in range(-3, 4):
        a = center + j * 0.017
        block(
            "Damper",
            (fx + 6.779 * sin(a), ring_y - 6.779 * cos(a), f_vent + 0.131),
            (0.014, 0.033, 0.172),
            "Graphite metal",
            a,
        )
for i in range(1, 10):
    z = f_vent + 0.013 + i * 0.027
    sweep(
        "Supply louvre",
        (fx, ring_y, 0),
        [(6.68, z), (6.761, z), (6.761, z + 0.012), (6.68, z + 0.012)],
        -pi / 2,
        pi / 2,
        "Graphite metal",
        180,
    )
# The western airside wall has a band of clerestory windows, with a shaded
# return below it in the cross-hall view.
x = -149.54
for z in (6.35, 10.6):
    block("Gallery fascia", (x, 68.9, z), (0.73, 137.76, 1.41), "Porcelain")
    block(
        "Window shadow",
        (x, 68.9, z - 0.704),
        (0.78, 137.76, 0.184),
        "Shadow reveal",
    )
for y in range(1, 137, 9):
    block("Glazing pier", (x, y, 8.18), (0.92, 0.36, 6.38), "Pearl")
block("Upper balcony", (x * 0.966, 68.9, 6.49), (10.62, 137.76, 0.52), "Porcelain")
block("Deep head", (x * 0.966, 68.9, 10.801), (10.68, 137.76, 0.233), "Porcelain")
block("Upper sill", (x * 0.931, 68.9, 6.274), (0.095, 137.76, 0.213), "Silver edge")

# Trace the ring in local arc length. Use letter geometry, not the site photo.
simple("Indigo carbon", (0.008, 0.022, 0.068), 0.39, 0, 0.19)
simple("Kingfisher", (0.008, 0.238, 0.55), 0.39, 0, 0.62)


def led(s, z, lift=0.0):
    r = 6.58 + (z - 3.553) * 0.268 + 0.026 + lift
    return (fx + r * sin(s / 6.58), ring_y - r * cos(s / 6.58), z)


def letter_band(label, pts, key):
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(pts, [], [tuple(range(len(pts)))])
    mesh.materials.append(material(key))
    return place(label, mesh, (0, 0, 0))


for i in range(128):
    x = -10.29 + 20.58 * i / 128
    y = x + 20.58 / 128
    letter_band(
        "Ticker",
        [led(x, 3.11), led(y, 3.11), led(y, 3.187), led(x, 3.187)],
        "Indigo carbon",
    )
font = bpy.data.fonts.load(
    str(
        next(
            Path(v).parent / "NotoSansSC-Bold.otf"
            for v in data["images"]
            if (Path(v).parent / "NotoSansSC-Bold.otf").is_file()
        )
    )
)


def label_3d(text, s, z, w, h, key):
    curve = bpy.data.curves.new("Signage", "FONT")
    curve.body = text
    curve.font = font
    curve.resolution_u = 5
    obj = place("Typeface", curve, (fx, ring_y, 0))
    obj.hide_render = True
    return (obj, s, z, w, h, key)


lettering = []
for i in range(-2, 3):
    # F01: in this phase of the ticker a bird straddles the centre
    # of the photographed arc. Other cuts show different airlines.
    centre = i * 3.91 + 1.24
    lettering.append(
        label_3d(
            "厦 门 航 空" if i % 2 else "XIAMENAIR",
            centre + 0.115,
            3.56,
            1.904,
            0.303,
            "Indigo carbon",
        )
    )
    v = [
        (-0.49, 0.13),
        (-0.36, 0.13),
        (-0.18, 0.075),
        (-0.089, 0.091),
        (0.07, 0.191),
        (0.28, 0.208),
        (0.5, 0.18),
        (0.29, 0.143),
        (0.13, 0.057),
        (-0.01, -0.07),
        (0.09, -0.105),
        (0.36, -0.148),
        (0.10, -0.159),
        (-0.045, -0.137),
        (-0.16, -0.078),
        (-0.27, 0.033),
    ]
    letter_band(
        "Wing", [led(centre - 1.353 + a * 0.928, 3.54 + b) for a, b in v], "Kingfisher"
    )
    lettering.append(
        label_3d(
            "请提前准备好有效证件    Please have your travel documents ready",
            centre,
            3.146,
            2.317,
            0.042,
            "Porcelain",
        )
    )
bpy.context.view_layer.update()
graph = bpy.context.evaluated_depsgraph_get()
for obj, s, z, w, h, key in lettering:
    g = bpy.data.meshes.new_from_object(obj.evaluated_get(graph))
    lo, hi = (Vector(q) for q in [obj.bound_box[0], obj.bound_box[6]])
    for v in g.vertices:
        u = (v.co.x - lo.x) / (hi.x - lo.x) - 0.5
        t = (v.co.y - lo.y) / (hi.y - lo.y) - 0.5
        v.co = led(s + u * w, z + t * h, 0.008)
    g.materials.append(material(key))
    g.update()
    place(obj.data.body, g, (0, 0, 0))


# Dark mineral inclusions and lippage break up the reflected stripe.
def blend(key, channel, color, fac, op="MULTIPLY"):
    mat = cache[key]
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    socket = settings_of(key)[channel]
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = op
    mix.inputs[0].default_value = fac
    if socket.is_linked:
        link(socket.links[0].from_socket, mix.inputs[1])
    else:
        mix.inputs[1].default_value = socket.default_value
    mix.inputs[2].default_value = (*color, 1)
    link(mix.outputs[0], socket)
    return mix


def terrazzo():
    key = "stone_floor"
    mat = cache[key]
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    bs = settings_of(key)
    point = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    blend(key, "Base Color", (0.744, 0.802, 0.76), 1.0)
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 80
    grain.inputs["Detail"].default_value = 3
    link(point, grain.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    low, high = ramp.color_ramp.elements
    low.position = 0.413
    high.position = 0.581
    low.color = (0.217, 0.206, 0.193, 1)
    high.color = (1.372, 1.324, 1.273, 1)
    link(grain.outputs[0], ramp.inputs[0])
    bw = blend(key, "Base Color", (1, 1, 1), 0.89)
    link(ramp.outputs[0], bw.inputs[2])
    # F03/F05. Small changes in the fraction of aggregate are easier
    # to read across the floor than a constant high contrast texture.
    flecks = nodes.new("ShaderNodeTexNoise")
    flecks.inputs["Scale"].default_value = 4.62
    flecks.inputs["Detail"].default_value = 2.0
    link(point, flecks.inputs[0])
    amount = nodes.new("ShaderNodeMapRange")
    amount.inputs["From Min"].default_value = 0.312
    amount.inputs["From Max"].default_value = 0.627
    amount.inputs["To Min"].default_value = 0.89
    amount.inputs["To Max"].default_value = 0.641
    link(flecks.outputs[0], amount.inputs[0])
    link(amount.outputs[0], bw.inputs[0])
    ripple = nodes.new("ShaderNodeTexNoise")
    ripple.inputs["Scale"].default_value = 4.74
    ripple.inputs["Detail"].default_value = 2
    link(point, ripple.inputs[0])
    n = nodes.new("ShaderNodeBump")
    n.inputs["Distance"].default_value = 0.00123
    n.inputs["Strength"].default_value = 0.246
    link(ripple.outputs[0], n.inputs["Height"])
    link(bs["Normal"].links[0].from_socket, n.inputs["Normal"])
    link(n.outputs[0], bs["Normal"])
    # The F03 reflections cross several slabs. Give each a small change
    # of polish and tint, with a shallow bevel at the joint.
    tiles = nodes.new("ShaderNodeTexBrick")
    link(point, tiles.inputs["Vector"])
    tiles.offset = 0
    for keyname, value in [
        ("Scale", 1),
        ("Brick Width", 1.2),
        ("Row Height", 1.2),
        ("Mortar Size", 0.0031),
        ("Mortar Smooth", 0.56),
        ("Bias", 0.0),
    ]:
        tiles.inputs[keyname].default_value = value
    for keyname, value in [
        ("Color1", (0.803, 0.804, 0.796, 1)),
        ("Color2", (1.06, 1.043, 1.037, 1)),
        ("Mortar", (0.136, 0.122, 0.119, 1)),
    ]:
        tiles.inputs[keyname].default_value = value
    slab = blend(key, "Base Color", (1, 1, 1), 0.82)
    link(tiles.outputs["Color"], slab.inputs[2])
    bevel = nodes.new("ShaderNodeBump")
    bevel.inputs["Distance"].default_value = 0.00072
    bevel.inputs["Strength"].default_value = 0.141
    link(tiles.outputs["Color"], bevel.inputs["Height"])
    link(n.outputs[0], bevel.inputs["Normal"])
    link(bevel.outputs[0], bs["Normal"])
    bs["IOR"].default_value = 1.432
    bs["Coat Weight"].default_value = 0.178
    bs["Coat Roughness"].default_value = 0.071
    if nodes.get("Stone XY") is not None:
        # The USD finish includes both joint and within-slab variation.
        return
    rough = nodes.new("ShaderNodeMath")
    rough.operation = "ADD"
    rough.inputs[1].default_value = 0.007
    link(bs["Roughness"].links[0].from_socket, rough.inputs[0])
    link(rough.outputs[0], bs["Roughness"])
    polish = nodes.new("ShaderNodeMath")
    polish.operation = "MULTIPLY_ADD"
    link(tiles.outputs["Color"], polish.inputs[0])
    polish.inputs[1].default_value = -0.393
    polish.inputs[2].default_value = 0.379196
    link(polish.outputs[0], rough.inputs[1])
    polished = nodes.new("ShaderNodeMath")
    polished.operation = "MULTIPLY"
    polished.inputs[1].default_value = 0.083
    link(rough.outputs[0], polished.inputs[0])
    link(polished.outputs[0], bs["Roughness"])
    # F03, F04. Broad changes of polish are visible within the slabs.
    # Work in metres, independent of camera and surface UVs.
    haze = nodes.new("ShaderNodeTexNoise")
    haze.inputs["Scale"].default_value = 0.811
    haze.inputs["Detail"].default_value = 3.72
    haze.inputs["Roughness"].default_value = 0.578
    link(point, haze.inputs[0])
    spread = nodes.new("ShaderNodeMapRange")
    spread.inputs["From Min"].default_value = 0.338
    spread.inputs["From Max"].default_value = 0.662
    spread.inputs["To Min"].default_value = -0.013
    spread.inputs["To Max"].default_value = 0.023
    link(haze.outputs[0], spread.inputs[0])
    variation = nodes.new("ShaderNodeMath")
    variation.operation = "ADD"
    link(polished.outputs[0], variation.inputs[0])
    link(spread.outputs[0], variation.inputs[1])
    link(variation.outputs[0], bs["Roughness"])


terrazzo()
# The flight information board is visible in the polished slab in F02.
settings_of(parts["island_5_pod_screen_0"]["material"])[
    "Emission Strength"
].default_value = 0.77
blend("oak", "Base Color", (0.756, 0.669, 0.488), 1.0)
# F03 and the moving shot. Reduce the albedo of the painted supports
# independently of the brighter faces inside the daylight recesses.
blend("plaster", "Base Color", (0.61, 0.625, 0.639), 1.0)
for name in ("Sky return", "Sun return"):
    settings_of(name)["Emission Strength"].default_value *= 2.376
blend("ceiling", "Base Color", (0.788, 0.777, 0.759), 1.0)
blend("stone_floor", "Base Color", (1.168, 1.098, 1.047), 1.0)
# C14 and F02: softer grey-blue pile, isolated ochre motifs and
# sparse light thread running along the long edge of the island.
blend("island_carpet", "Base Color", (1.263, 1.226, 1.128), 1.0)
for node in cache["island_carpet"].node_tree.nodes:
    if node.type == "VECT_MATH" and node.operation == "MULTIPLY":
        node.inputs[1].default_value = (0.097, 0.103, 0)
    if node.type == "TEX_IMAGE":
        ramp = cache["island_carpet"].node_tree.nodes.new("ShaderNodeBrightContrast")
        ramp.inputs["Contrast"].default_value = 0.396
        ramp.inputs["Bright"].default_value = 0.128
        links = cache["island_carpet"].node_tree.links
        target = node.outputs[0].links[0].to_socket
        links.new(node.outputs[0], ramp.inputs[0])
        links.new(ramp.outputs[0], target)
        break


def pile():
    key = "island_carpet"
    mat = cache[key]
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    point = nodes.new("ShaderNodeNewGeometry").outputs["Position"]

    def tuft(scale, lo, hi, threshold):
        mapping = nodes.new("ShaderNodeVectorMath")
        mapping.operation = "MULTIPLY"
        mapping.inputs[1].default_value = scale
        link(point, mapping.inputs[0])
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 1
        tex.inputs["Detail"].default_value = 2.1
        link(mapping.outputs[0], tex.inputs["Vector"])
        dye = nodes.new("ShaderNodeValToRGB")
        a, b = dye.color_ramp.elements
        a.position, b.position = threshold
        a.color = (*lo, 1)
        b.color = (*hi, 1)
        link(tex.outputs["Fac"], dye.inputs[0])
        mix = blend(key, "Base Color", (1, 1, 1), 0.732)
        link(dye.outputs["Color"], mix.inputs[2])

    tuft((63.1, 1.94, 0), (0.633, 0.693, 0.766), (1.468, 1.414, 1.318), (0.328, 0.686))
    tuft((10.6, 0.757, 0), (0.945, 0.958, 0.98), (1.61, 1.293, 0.742), (0.574, 0.736))
    settings_of(key)["Sheen Weight"].default_value = 0.269


pile()
# The filmed glass lift shows the second mullion and the sky through both walls.
for key in {
    p["material"]
    for name, p in parts.items()
    if name.startswith("lift_") and "_glass" in name
}:
    for node in cache[key].node_tree.nodes:
        if node.type == "BSDF_TRANSPARENT":
            node.inputs[0].default_value = (0.951, 0.976, 0.968, 1)
        if node.type == "LAYER_WEIGHT":
            node.inputs["Blend"].default_value = 0.095
for key in ("ceiling", "ceiling_2", "ceiling_13"):
    blend(key, "Base Color", (0.497, 0.461, 0.418), 0.58, "MIX")
for name, p in parts.items():
    ob = objs[name]
    x, y, z = p["pos"]
    if (
        name.startswith(
            (
                "ceiling_",
                "roof_",
                "boat_",
                "vent_",
                "apron_track",
                "apron_recess",
                "apron_glint",
                "apron_collar",
                "skylight_glazing",
            )
        )
        and z > 3
    ):
        if not (recorded_ridge and name.startswith(("boat_", "skylight_glazing"))):
            ob.location.z += 6.5
        # With a continuous liner, both returns meet the new soffits.
        # The raised flat ceiling behind the glazing used to block the
        # lower rows of the H04 skylight. Keep the outer roof structure.
        if recorded_ridge and name.startswith("ceiling_") and name[8:].isdigit():
            ob.hide_render = ob.hide_viewport = True
        if y < 104 and name.startswith("ceiling_") and p["material"] == "ceiling_2":
            ob.hide_render = ob.hide_viewport = True
        if (
            y < 88
            and ob.location.z > 18
            and name.startswith(
                ("ceiling_oar_", "apron_recess_", "apron_glint_", "apron_track_")
            )
        ):
            ob.hide_render = True
        if name.startswith("ceiling_oar_") and p["class"] == "luminaire" and z > 16:
            ob.hide_render = True
    elif name.startswith("column_") and p["class"] == "column":
        # The recorded west bearing now ends in the folded soffit. Older
        # recordings place it past the liner under the raised boat.
        if name == "column_6_0" and y < roof_liner.DEPTH:
            continue
        if recorded_ridge and name.split("_")[1] in {"7", "9", "11", "13", "15", "17"}:
            continue
        if p["shape"] == "cylinder" and z > 1.5:
            if "_branch_" in name:
                half_span = Quaternion(p["quat"]) @ Vector((0, 0, p["size"][1]))
                foot = Vector(p["pos"]) - half_span
                foot.z += 6.5
                assert abs(foot.z - 11.2) < 0.02, (name, foot)
                head = Vector(p["pos"]) + half_span
                head.y = min(rib_lines, key=lambda v: abs(head.y - v))
                head.z = 23.18
                axis = head - foot
                ob.location = (head + foot) * 0.5
                ob.rotation_quaternion = axis.to_track_quat("Z", "Y")
                ob.scale.z = axis.length / (2 * p["size"][1])
            elif z * 2 < 16:
                ob.location.z += 3.25
                ob.scale.z *= (z + 3.25) / z
            else:
                ob.location.z += 3.25
                ob.scale.z *= 12.25 / 9
    elif name.startswith("entrance_sign_") or name in (
        "entrance_destination",
        "entrance_lounges",
    ):
        ob.location.x += 0.316

for i, s in enumerate(data["spots"]):
    x, y, z = s["pos"]
    # The light grid in a new recording already follows the raised boat.
    under_boat = (x / 125.0) ** 2 + (
        (y - parts["boat_spine"]["pos"][1]) / 16.5
    ) ** 2 < 1
    if z > 14 and not (recorded_ridge and under_boat):
        objs[str(i)].location.z += 6.5
# T01, T03, T04 and L01 resolve which end of each batten is lit.
# The free end faces the ridge. The opposite end sits in the curved
# opening. Derive the tip heights from the recorded wave and preserve
# one run of stations shared by both cheeks of the roof.
section = "Studio · Timber ends"
simple("Tip lens", (0.938, 0.886, 0.739), 0.42, 0, 1.47)
simple("Tip rebate", (0.342, 0.258, 0.183), 0.382, 0.3)
blade_spans = {}


# The far bank rises over the shops in the 124-128 s pan. Keep the glass,
# trim and baffles on the same trial plane. The rear extent is unseen.
portal = data.get("court_portal")
if portal is None:
    # Prior T1 studies predate the recorded light court.
    old_court = gallery_court.plan(parts["boat_spine"]["pos"][1], fx)
    portal = court_portal.portal(parts, rear=old_court.rear)
upper = portal["upper"]
rear_edge = upper["start"]
rear_end = upper["end"]
rear_lift = upper["lift"]
rear_offset = upper.get("soffit", 14.85) - 14.85
pier_radius = upper.get("pier_radius", 0.416)


def gallery_rise(y):
    return rear_offset + rear_lift * max(0, (rear_end - y) / (rear_end - rear_edge))


fork_profiles = {i: timber_court.recorded_fork(parts, i) for i in range(7, 18, 2)}
fork_run = fork_profiles[11][1]
rim_samples = tuple(timber_court.recorded_rim(parts, rear) for rear in (False, True))


def rim(x, rear):
    return Vector(rim_samples[int(rear)](x))


if not recorded_ridge:
    objs["boat_spine"].location.z = timber_court.RIDGE


fork_axes = tuple(parts[f"column_{i}_0"]["pos"][0] for i in range(7, 18, 2))
# The complete current set is 137 purlins and 29 mullions (cap rails).
roof_set = (
    recorded_ridge
    and all(f"boat_purlin_{i}" in parts for i in range(137))
    and all(f"boat_mullion_{i}" in parts for i in range(29))
)


def fork_clearance(x):
    return min(abs(x - centre) for centre in fork_axes)


def blades():
    for name, p in parts.items():
        # These secondary members belong to the original section. The
        # replacement rails, transverse carriers and glazing bars are
        # built in ridge_frame from the revised end points.
        if name.startswith(
            ("boat_rail_", "boat_frame_", "boat_crosshead_")
            + (() if roof_set else ("boat_mullion_", "boat_purlin_"))
        ):
            objs[name].hide_render = objs[name].hide_viewport = True
            continue
        if not name.startswith("boat_batten_"):
            continue
        ob = objs[name]
        half = ob.rotation_quaternion @ Vector((0, p["size"][1], 0))
        ends = (ob.location - half, ob.location + half)
        if recorded_ridge:
            # USD already holds the final span and angle. Only the end caps,
            # underside inlay and rectangular rail profiles are visual detail.
            # Some sections rise toward the free end. The lamp is
            # always on the end nearest the spine, regardless of slope.
            mid = objs["boat_spine"].location.y
            tip, root = sorted(ends, key=lambda v: abs(v.y - mid))
            width = p["size"][0] / 0.10
            height = p["size"][2] / (0.08 * 1.745)
            q = ob.rotation_quaternion.copy()
        else:
            # Reopen earlier captures with the same cross-section function.
            a, b = sorted(ends, key=lambda v: v.z)
            centre = min(fork_axes, key=lambda axis: abs(a.x - axis))
            if abs(a.x - centre) < 0.35:
                ob.hide_render = ob.hide_viewport = True
                continue
            if abs(a.x - centre) < 0.724:
                a.x = centre + (0.724 if a.x > centre else -0.724)
            mid = objs["boat_spine"].location.y
            r, t, width, height = timber_court.section(
                a.x, a.y > mid, mid, abs(b.y - mid), a.z
            )
            root, tip = Vector(r), Vector(t)
            v = tip - root
            if v.y < 0:
                v = -v
            q = Quaternion((1, 0, 0), atan2(v.z, v.y))
            ob.location = (root + tip) * 0.5
            ob.rotation_quaternion = q
            ob.scale.y = v.length / (2 * p["size"][1])
            ob.scale.x = width
            ob.scale.z = 1.745 * height
        axis = (tip - root).normalized()
        blade_spans[name] = (root, tip)
        frame = block(
            "End ferrule",
            tip + axis * 0.009,
            (0.203 * width, 0.089, 0.285 * height),
            "Tip rebate",
        )
        frame.rotation_quaternion = q
        lens = block(
            "Light face",
            tip + axis * 0.058,
            (0.146 * width, 0.022, 0.214 * height),
            "Tip lens",
        )
        lens.rotation_quaternion = q


blades()

section = "Studio · Frame and glazing"
# Clerestory transoms and sills
for mid, dx, width in [
    ((0.0, 0.0, 21.25), 0.0, 300),
    ((0.0, 138.0, 21.25), 0.0, 300),
    ((-150.0, 69.0, 21.25), pi / 2, 138),
    ((150.0, 69.0, 21.25), pi / 2, 138),
]:
    # The projecting transom at y=138 used to run through the rear wells.
    # Refit the frame and the glazing to the upper side of the plenum.
    foot = 14.85 + gallery_rise(mid[1]) + 1.06 if mid[1] == 138 else 18.0
    mid = (*mid[:2], (24.5 + foot) / 2)
    block("Clerestory", mid, (width, 0.036, 24.5 - foot), "glass", dx)
    for z in (
        foot + 0.07,
        foot + 0.285 * (24.5 - foot),
        foot + 0.724 * (24.5 - foot),
        24.43,
    ):
        block("Transom", (mid[0], mid[1], z), (width, 0.18, 0.11), rail_finish, dx)
    for i in range(-int(width / 6), int(width / 6) + 1):
        block(
            "Glazing bar",
            (mid[0] + i * 3 * cos(dx), mid[1] + i * 3 * sin(dx), mid[2]),
            (0.095, 0.135, 24.5 - foot),
            rail_finish,
            dx,
        )


def branch(label, start, end, r0, r1, finish):
    v = Vector(end) - Vector(start)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=48,
        radius1=r0,
        radius2=r1,
        depth=v.length,
    )
    for face in bm.faces:
        face.smooth = len(face.verts) == 4
    g = bpy.data.meshes.new(label)
    bm.to_mesh(g)
    bm.free()
    g.materials.append(material(finish))
    ob = place(label, g, (Vector(end) + Vector(start)) * 0.5)
    ob.rotation_quaternion = v.to_track_quat("Z", "Y")
    return ob


block("Wing wall", (fx - 26, 32.2, 2.14), (0.15, 15, 4.28), "Porcelain")
for name, p in parts.items():
    ob = objs[name]
    if name.endswith(("_letter_face", "_letter_back")):
        settings_of(p["material"])["Emission Strength"].default_value = 0.816
    # Across the counter row in C04, C05 and CNS 14.5 s the view under
    # the ribbon is open. Passenger screens sit on the machine housings.
    if name.startswith("island_") and name.split("_", 2)[-1].startswith(
        ("bracket_", "housing_", "display_")
    ):
        ob.hide_render = True
    if name.startswith(
        (
            "island_5_desk_diffuser_",
            "island_5_desk_lamp_",
            "island_5_desk_return_",
            "island_5_bulkhead_",
            "island_5_louvre_",
            "island_5_pod_grille",
        )
    ):
        ob.hide_render = True
    island_key = "_".join(name.split("_", 2)[:2]) + "_"
    slotted = name.startswith("island_") and island_key + "canopy_w" in parts
    if slotted and name[len(island_key) :].startswith(
        ("desk_diffuser_", "desk_lamp_", "desk_return_", "bulkhead_", "louvre_")
    ):
        ob.hide_render = True
    if name.startswith(
        ("island_5_scale_ready_", "island_5_scale_lcd_", "island_5_status_")
    ):
        ob.hide_render = True
    if name.startswith("island_5_belt_cheek_") and not recorded_cases:
        ob.location.z -= 0.094
        ob.scale.z = 1.39
    if name.startswith(("island_5_curtain_", "island_5_flap_")) and not recorded_cases:
        ob.location.z -= 0.151
        ob.scale.z *= 1.34
    if name.startswith("island_5_belt_jamb_") and not recorded_cases:
        ob.location.z -= 0.149
        ob.scale.z *= 1.31
    if name.startswith("island_5_operator_shelf_") and (
        (
            int(name.rsplit("_", 1)[-1]) % 2
            and ("_w_" in name or int(name.rsplit("_", 1)[-1]) in (3, 9))
        )
        if paired_row(1 if "_e_" in name else -1)
        else int(name.rsplit("_", 1)[-1]) in (1, 4, 7, 10)
    ):
        # Free the near end for the adjacent tray return.
        ob.scale.y = 0.714
        ob.location.y += 0.147 * bay_scale
    if "_w_" in name and name.startswith(
        (
            "island_5_worktop_",
            "island_5_document_pad_",
            "island_5_notice_",
            "island_5_reader",
            "island_5_operator_",
        )
        + (() if recorded_cases else ("island_5_sloped_edge_", "island_5_belt_cheek_"))
    ):
        ob.hide_render = True
    if name.startswith("island_5_case_") or (
        name.startswith("island_5_") and p["class"] == "luggage"
    ):
        ob.hide_render = True
    if name.startswith("island_5_belt_header_") and not recorded_cases:
        x, y, z = ob.location
        side = 1 if x > fx else -1
        block(
            "Inspection cover",
            (x, y, 1.465),
            (0.55, 0.908 * bay_scale, 0.18),
            "Porcelain",
        )
        block(
            "Service fascia",
            (x + side * 0.24, y, 1.39),
            (0.058, 0.87 * bay_scale, 0.164),
            "Porcelain",
        )
        for i in range(16):
            block(
                "Exhaust slot",
                (x - 0.135 + side * 0.016 * i, y - 0.2 * bay_scale, 1.555),
                (0.007, 0.24 * bay_scale, 0.004),
                "Shadow reveal",
            )
    if (
        name.startswith(
            (
                "island_5_welcome_",
                "island_5_screen_",
                "island_5_stand_",
                "island_5_stem_",
            )
        )
        and "_pod_" not in name
    ):
        # The operator terminal belongs on the equipment pedestal.
        side = 1 if ob.location.x > fx else -1
        key = name.rsplit("_", 2)[1:]
        index = "_".join(key)
        header = Vector(parts["island_5_belt_header_" + index]["pos"])
        foot = Vector(parts["island_5_stand_" + index]["pos"])
        offset = (ob.location - foot) * 0.774
        ob.location = header + Vector((0.3 * side, 0, 0.28)) + offset
        ob.scale *= 0.774
        if side < 0 and name.startswith(("island_5_welcome_", "island_5_screen_")):
            # The local Y axis is normal to this face; scale only the width.
            ob.scale.x *= 1.62
        if name.startswith("island_5_stand_"):
            assert abs(ob.location.y - header.y) < 0.001
            assert 1.56 < ob.location.z < 1.58
        if name.startswith("island_5_stem_"):
            ob.scale.z = 1.19
            ob.location.z += 0.017
        if name.startswith("island_5_welcome_"):
            ob.data = ob.data.copy()
            # Store the recorded texture alongside the inactive screen.
            # Portraits of the empty desks show a mixture of power states.
            active = material(p["material"])
            active.use_fake_user = True
            ob["live_material"] = active.name
            ob.data.materials[0] = material(reader_finish)
    if name.startswith(("island_5_signal_", "island_5_window_")):
        ob.location.x += (1 if ob.location.x > fx else -1) * 0.16
    if name.startswith("island_5_beacon"):
        ob.location.z += 0.164
    if name.startswith(
        (
            "island_5_shadow_gap",
            "island_5_apron_",
            "island_5_inlay_",
            "island_5_plinth_",
            "island_5_toe_",
            "island_5_foot_w_",
        )
    ):
        ob.hide_render = True
    if name.startswith("island_5_desk_") and p["class"] == "checkin_counter":
        ob.hide_render = True
# Loading noses are assembled from different USD subparts. Check both rows
# together, including the mirrored screen pivots, before Cycles renders them.
prefix = "island_5_"
for name in parts:
    if not name.startswith(prefix + "belt_header_"):
        continue
    suffix = name.removeprefix(prefix + "belt_header_")
    deck = objs[prefix + "scale_" + suffix]
    surface_height = deck.location.z + parts[deck.name]["size"][2] * deck.scale.z
    for j in range(3):
        roller = objs[f"{prefix}roller_{suffix}_{j}"]
        assert (
            abs(roller.location.z + parts[roller.name]["size"][0] - surface_height)
            < 0.026
        )
    mount = objs[prefix + "stand_" + suffix]
    display = objs[prefix + "screen_" + suffix]
    assert (mount.location - display.location).xy.length < 0.003
# Baggage spine return and support pylons.
section = "F · Counters"
# End panel and inset porcelain band, seen edge-on in the CNS close-up.
# Keep the central spine below the sill and carry the jamb to the canopy.
block("Conveyor return", (fx, fy + 3.417, 0.608), (2.075, 1.863, 1.156), "oak")
block("Conveyor shoe", (fx, fy + 3.417, 0.052), (2.054, 1.841, 0.104), "Silver edge")
block("Conveyor crown", (fx, fy + 3.417, 1.344), (2.091, 1.886, 0.317), "solid_surface")
stop = parts["island_5_carpet_tail"]["pos"][1] + 0.414
start = fy + 4.36
# The recorded deck and supporting steel seats replace the studio trim.
if "island_5_spine_deck_0" not in parts:
    block(
        "Spine cap",
        (fx, (start + stop) / 2, 1.47),
        (1.703, stop - start, 0.084),
        "solid_surface",
    )
# Keep the end pier and its socket just ahead of the recorded shelf.
head_y = fy + 3.09
if front_deck := parts.get("island_5_spine_deck_0"):
    head_y = min(head_y, front_deck["pos"][1] - front_deck["size"][1] - 0.316)
block("Head pier", (fx - 0.557, head_y, 2.24), (0.509, 0.623, 1.49), "oak")
block("Head socket", (fx - 0.557, head_y, 1.535), (0.518, 0.632, 0.054), "Silver edge")
section = "F · Portable luggage chart"


# S07 and F03 show a wheeled frame with a printed blue chart and a
# separate green luggage panel. Its fine print cannot be resolved.
def luggage_sign():
    origin = Vector((fx - 13.544, fy - 5.316, 0))
    yaw = -0.234
    rot = Quaternion(Z, yaw)
    simple("Chart blue", (0.015, 0.155, 0.256), 0.514)
    simple("Chart ink", (0.014, 0.057, 0.096), 0.63)
    simple("Bag panel", (0.005, 0.134, 0.107), 0.423)

    def piece(name, dx, dy, z, w, depth, height, key="Silver edge"):
        return block(
            name, origin + rot @ Vector((dx, dy, z)), (w, depth, height), key, yaw
        )

    piece("Trolley base", 0, 0, 0.092, 0.788, 0.434, 0.039)
    piece("Lower bar", 0, 0, 0.402, 0.677, 0.027, 0.022)
    for sign in (-1, 1):
        x = sign * 0.342
        piece("Directory leg", x, 0, 0.968, 0.026, 0.027, 1.735)
        for side in (-1, 1):
            caster = Vector((x, side * 0.165, 0.035))
            axle = Vector((0.024, 0, 0))
            branch(
                "Castor",
                origin + rot @ (caster - axle),
                origin + rot @ (caster + axle),
                0.035,
                0.035,
                "Shadow line",
            )
    piece("Directory frame", 0, 0, 1.365, 0.699, 0.043, 0.962)
    piece("Printed sheet", 0, -0.023, 1.365, 0.665, 0.005, 0.926, "Chart blue")
    piece("Chart title", 0, -0.027, 1.763, 0.623, 0.003, 0.041, "Chart ink")
    for j in range(6):
        x = (j - 2.5) * 0.104
        for i in range(24):
            width = 0.062 + 0.018 * cos(i * 4.13 + j * 3.78)
            piece(
                "Chart row",
                x,
                -0.027,
                0.929 + i * 0.034,
                width,
                0.003,
                0.014,
                "Chart ink",
            )
    piece("Bag trim", 0, -0.023, 0.649, 0.742, 0.039, 0.477)
    piece("Bag plate", 0, -0.045, 0.649, 0.712, 0.007, 0.443, "Bag panel")
    for x in (-0.161, 0.161):
        piece("Case", x, -0.05, 0.672, 0.179, 0.004, 0.119, "Porcelain")
        piece("Handle", x, -0.05, 0.748, 0.062, 0.004, 0.009, "Porcelain")
        for sign in (-1, 1):
            piece(
                "Handle arm",
                x + 0.028 * sign,
                -0.05,
                0.737,
                0.007,
                0.004,
                0.02,
                "Porcelain",
            )
            piece(
                "Case strap",
                x + 0.052 * sign,
                -0.053,
                0.672,
                0.01,
                0.003,
                0.12,
                "Bag panel",
            )


luggage_sign()
section = "Studio · Directory"
# F04. Keep the foreground post inside the short bay before the
# setback. The projection and the depth of this return are estimates.
gallery_base = parts["entrance_mezzanine_slab"]
extension = parts.get("f_gallery_slab")
gallery_from = gallery_base["pos"][1] - gallery_base["size"][1]
if extension:
    gallery_bend = extension["pos"][1] + extension["size"][1]
    gallery_edge = extension["pos"][0] + extension["size"][0]
else:
    # Older recordings end at the measured slab, before the F04 projection.
    gallery_bend = gallery_base["pos"][1] + gallery_base["size"][1] - 3.16
    gallery_edge = fx - 18.09
gallery_front = gallery_bend - gallery_from
gallery_center = (gallery_from + gallery_bend) / 2
gallery_step = 2.817
if "f_gallery_pier" in parts:
    pier = parts["f_gallery_pier"]
    gx, gy, _ = pier["pos"]
    gr = pier["size"][0]
else:
    gx, gy, gr = fx - 18.752, gallery_bend - 1.454, 0.589
    branch("Apron column", (gx, gy, 0), (gx, gy, 7.14), gr, gr, "plaster")
branch("Skirting", (gx, gy, 0), (gx, gy, 0.337), gr + 0.016, gr + 0.016, rail_finish)
if "f_aisle_pier" not in parts:
    branch(
        "Aisle pier",
        (aisle_axis, aisle_seat, 0),
        (aisle_axis, aisle_seat, low),
        aisle_radius,
        aisle_radius,
        "plaster",
    )
branch(
    "Aisle cuff",
    (aisle_axis, aisle_seat, 0.004),
    (aisle_axis, aisle_seat, 0.328),
    aisle_radius + 0.014,
    aisle_radius + 0.014,
    "Brushed wayfinding",
)
sweep(
    "Aisle collar",
    (aisle_axis, aisle_seat, 0),
    [
        (aisle_radius - 0.002, low - 0.052),
        (aisle_radius + 0.061, low - 0.052),
        (aisle_radius + 0.061, low),
        (aisle_radius - 0.002, low),
    ],
    0,
    2 * pi,
    "Shadow line",
    72,
)
section = "F · Counters"


# White solid-surface workstations. The front panel folds under the
# work surface and steps back from the toe kick (C04/C05).
def profile(name, outline, depth, key):
    n = len(outline)
    pts = [(x, d, z) for d in (-depth * 0.5, depth * 0.5) for x, z in outline]
    faces = [tuple(range(n)), tuple(reversed(range(n, n * 2)))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, i + n, j + n, j))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(pts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=0.008,
        segments=3,
        affect="EDGES",
        clamp_overlap=True,
    )
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material(key))
    return mesh


# The 23.75 to 25.75 s self-drop pass shows a short sloping sill,
# distinct from the continuous worktop at the staffed counters in C12.
drop = profile(
    "Drop sill",
    [
        (0.052, 0.297),
        (0.385, 0.297),
        (0.433, 0.395),
        (0.434, 1.047),
        (0.427, 1.064),
        (0.181, 1.064),
        (0.124, 0.78),
        (0.054, 0.731),
        (-0.117, 0.731),
        (-0.117, 0.393),
    ],
    1.096,
    "solid_surface",
)
desk = profile(
    "Folded acrylic",
    [
        (0.008, 0.327),
        (0.314, 0.327),
        (0.414, 0.432),
        (0.434, 0.97),
        (0.425, 1.048),
        (0.402, 1.073),
        (0.016, 1.073),
    ],
    1.141,
    "solid_surface",
)
flank = profile(
    "Wing",
    [
        (0.02, 0.278),
        (0.507, 0.278),
        (0.63, 0.403),
        (0.63, 0.735),
        (0.19, 0.735),
        (0.155, 0.895),
        (0.104, 1.06),
        (0.02, 1.06),
    ],
    0.035,
    "solid_surface",
)
simple("Brass", (0.46, 0.354, 0.231), 0.39, 0.52)
for name, p in parts.items():
    if not name.startswith("island_5_desk_") or p["class"] != "checkin_counter":
        continue
    x, y, z = p["pos"]
    side = 1 if x > fx else -1
    angle = 0 if side == 1 else pi
    x += side * (p["size"][0] - 0.38)
    obj = place("Desk", drop if side < 0 else desk, (x, y, 0))
    obj.rotation_quaternion = Quaternion(Z, angle)
    obj.scale.y = bay_scale
    block(
        "Recessed plinth",
        (x + 0.123 * side, y, 0.169),
        (0.584, 1.126 * bay_scale, 0.331),
        "Brass",
    )
    block(
        "Toe shadow",
        (x + 0.11 * side, y, 0.036),
        (0.544, 1.117 * bay_scale, 0.053),
        "Shadow line",
    )
    for sign in (-1, 1):
        obs = place(
            "Side wrap", flank, (x + 0.415 * side, y + sign * 0.564 * bay_scale, 0)
        )
        obs.rotation_quaternion = Quaternion(Z, pi - angle)
        obs.scale.y = bay_scale
        if sign == desk_neighbour(side, int(name.rsplit("_", 1)[-1])):
            continue
        block(
            "Side slot",
            (x + 0.247 * side, y + sign * 0.585 * bay_scale, 0.888),
            (0.071, 0.02 * bay_scale, 0.216),
            "Shadow line",
        )
        for i in range(5):
            block(
                "Slot rib",
                (x + 0.25 * side, y + sign * 0.597 * bay_scale, 0.819 + i * 0.023),
                (0.044, 0.004 * bay_scale, 0.005),
                "Silver edge",
            )
        block(
            "Belt curb",
            (x + 0.044 * side, y + sign * 0.647 * bay_scale, 0.146),
            (0.86, 0.068 * bay_scale, 0.228),
            rail_finish,
        )
    if side < 0:
        block(
            "Tablet shoe",
            (x + 0.179, y, 0.681),
            (0.203, 0.394 * bay_scale, 0.055),
            "Graphite metal",
        )
        block(
            "Tablet tray",
            (x + 0.116, y, 0.631),
            (0.31, 0.618 * bay_scale, 0.064),
            "solid_surface",
        )
        block(
            "Inset tablet",
            (x + 0.19, y, 0.801),
            (0.058, 0.323 * bay_scale, 0.187),
            "Graphite metal",
        ).rotation_quaternion = Quaternion((0, 1, 0), -0.282)
        block(
            "Sill label",
            (x - 0.274, y + 0.298 * bay_scale, 1.066),
            (0.112, 0.182 * bay_scale, 0.003),
            "Pearl",
        )
    if side > 0:
        block(
            "Low fascia",
            (x + 0.18 * side, y, 0.693),
            (0.47, 1.054 * bay_scale, 0.079),
            "solid_surface",
        )
    # Paired access covers are visible below the self-drop row.
    for offset in (-0.135, 0.38) if side < 0 else (0.38,):
        offset *= bay_scale
        block(
            "Service hatch reveal",
            (x + 0.97 * side, y + offset, 0.008),
            (0.364, 0.346 * bay_scale, 0.003),
            "Shadow line",
        )
        block(
            "Service hatch",
            (x + 0.97 * side, y + offset, 0.010),
            (0.334, 0.316 * bay_scale, 0.002),
            rail_finish,
        )
        block(
            "Service hatch lid",
            (x + 0.97 * side, y + offset, 0.011),
            (0.33, 0.31 * bay_scale, 0.004),
            "Silver edge",
        )
        for delta in (-0.12, 0.12):
            block(
                "Key slot",
                (x + 0.97 * side, y + offset + delta * bay_scale, 0.014),
                (0.082, 0.014 * bay_scale, 0.002),
                "Shadow line",
            )
settings_of(diffuser_finish)["Emission Strength"].default_value = 1.57

# Close the upper light well at the edge of the landside liner. Let the
# glazed row above it feed the reflected ceiling through vertical ribs.
section = "Studio · Frame and glazing"
block("Liner return", (0, 80.0, 13.64), (299.9, 0.188, 0.225), "Porcelain")
for y in rib_lines:
    # At the wider shoulders the outer chords used to emerge below
    # the soffit, leaving a black line across the TVBS camera pass.
    inner = abs(y - objs["boat_spine"].location.y) <= 10
    # T13: the recorded roof already carries longitudinal chords across
    # the court. The old ties would cut the glazing into three strips.
    if (
        inner
        and recorded_ridge
        and {"boat_band_a_68", "boat_band_l_68"} <= parts.keys()
    ):
        continue
    level = 23.18 if inner else 24.586
    block("Roof tie", (0, y, level), (299.9, 0.776, 0.646), "plaster")
for j in range(5):
    x = fx + 36 * (1 + j)
    softbox(
        "Glazed entrance",
        (x, 1.8, 6.5),
        (0, 1, -0.03),
        (35, 11),
        3240,
        (0.877, 0.959, 1),
    )
    softbox(
        "Overcast well",
        (x, 80.6, 17.65),
        (0, -0.32, -1),
        (17.5, 8.6),
        783,
        (0.78, 0.913, 1.0),
    )
# Sealed clerestory at the end of the check-in hall.
block("East return", (149.94, 69, 11.81), (0.058, 138.0, 12.34), "glass")
for y in range(0, 139, 3):
    block("End mullion", (149.88, y, 11.81), (0.182, 0.085, 12.34), rail_finish)
for z in (5.67, 8.44, 11.16, 13.522, 16.05, 17.98):
    block("End cap", (149.81, 69, z), (0.162, 138, 0.09), rail_finish)
section = "F · Canopy"
# Low-angle reference at 14.5 s. A dark perforated collar seals the
# curved core to the soffit. Keep the active flight display below it.
sweep(
    "Service collar",
    (core_x, core_y, 0),
    [
        (2.497 * core_scale, 2.718),
        (2.533 * core_scale, 2.718),
        (2.533 * core_scale, 2.966),
        (2.497 * core_scale, 2.966),
    ],
    -pi,
    pi,
    "Graphite metal",
    192,
)
for i in range(84):
    a = 2 * pi * i / 84
    block(
        "Collar joint",
        (
            core_x + 2.545 * core_scale * sin(a),
            core_y - 2.545 * core_scale * cos(a),
            2.837,
        ),
        (0.009, 0.008, 0.222),
        "Shadow line",
        a,
    )
for side in (-1, 1):
    # A single, low-intensity return from the white ribbon surround.
    softbox(
        "Desk return",
        (fx + 3.8 * side, ring_y - 6.942, 3.085),
        (-0.41 * side, 0.54, -1),
        (3.146, 1.15),
        57.4,
        (0.836, 0.958, 1),
    )

# C09. Narrow circular detail at the soffit setback and recessed fittings.
for r in (4.425, 5.862):
    sweep(
        "Soffit joint",
        (fx, ring_y, 0),
        [(r, 2.949), (r + 0.013, 2.949), (r + 0.013, 2.96), (r, 2.96)],
        -pi / 2,
        pi / 2,
        "Shadow reveal",
        194,
    )
for angle in (-1.37, -0.784, -0.536, 0.283, 0.66, 1.19):
    x = fx + 4.43 * sin(angle)
    y = ring_y - 4.43 * cos(angle)
    branch("Housing", (x, y, 2.933), (x, y, 2.964), 0.076, 0.078, "Porcelain")
    branch("Housing lip", (x, y, 2.906), (x, y, 2.934), 0.058, 0.073, "Pearl")
    piece = geometry(
        dict(
            shape="sphere",
            name="Dark dome",
            size=(0.052,),
            material="screen",
            **{"class": "luminaire"},
        )
    )
    place("Dark dome", piece, (x, y, 2.909))
for angle in (-1.285, 0.03, 0.726):
    x = fx + 3.074 * sin(angle)
    y = core_y - 3.074 * cos(angle)
    branch("Pendant mount", (x, y, 2.858), (x, y, 2.966), 0.078, 0.068, "Porcelain")
    branch("Pendant collar", (x, y, 2.813), (x, y, 2.858), 0.119, 0.074, "Porcelain")
    branch("Pendant body", (x, y, 2.735), (x, y, 2.813), 0.107, 0.119, "Porcelain")
    dome = geometry(
        dict(
            shape="sphere",
            name="Pendant",
            size=(0.073,),
            material="screen",
            **{"class": "luminaire"},
        )
    )
    place("Pendant", dome, (x, y, 2.735))
section = "F · Counters"
# C04 and the 24 s lateral shot. Keep the baggage pass-through open.
# The cabinets flank the curtain. The rolled upper shoulder is one
# continuous surface from the lower kick to the edge of the shelf.
simple("Machine enamel", (0.815, 0.824, 0.831), 0.283, 0.083)
simple("Machine gasket", (0.05, 0.073, 0.089), 0.44, 0.37)
simple("Cabinet light", (0.025, 0.62, 0.155), 0.28, 0.021, 0.371)
simple("Amber lens", (0.87, 0.278, 0.019), 0.25, 0.045, 0.212)
simple("Tray steel", (0.372, 0.415, 0.451), 0.25, 0.78)
cheek = profile(
    "Roll top template",
    [
        (0, 0.108),
        (0.64, 0.108),
        (0.699, 0.158),
        (0.726, 0.703),
        (0.745, 0.933),
        (0.735, 1.023),
        (0.692, 1.103),
        (0.341, 1.494),
        (0.29, 1.523),
        (0, 1.523),
    ],
    0.071,
    "oak",
)
hood = profile(
    "Equipment cover template",
    [
        (0, 0.085),
        (0.451, 0.085),
        (0.472, 0.147),
        (0.481, 1.25),
        (0.428, 1.342),
        (0.241, 1.505),
        (0, 1.505),
    ],
    0.252,
    "Machine enamel",
)


# C04 shows an outer guide on each side of a belt. Place the trim
# relative to its USD header, including the mirrored east bank.
def return_panel(side, x, y, idx):
    def station(d, dy, z):
        return (x + side * d, y + dy * bay_scale, z)

    def panel(label, at, dims, key):
        return block(label, at, (dims[0], dims[1] * bay_scale, dims[2]), key)

    twin = twin_hand(side, idx)
    for hand in (-1, 1):
        if hand == twin:
            continue
        # Join the light coloured cover to the rising plywood side.
        case = place("Equipment shell", hood, station(-0.27, 0.68 * hand, 0))
        rail = place(
            "Bent oak", cheek, station(-0.483 if side < 0 else -0.348, 0.848 * hand, 0)
        )
        if side < 0:
            rail.scale.x = 0.824
        for ob in (case, rail):
            ob.rotation_quaternion = Quaternion(Z, 0 if side > 0 else pi)
            ob.scale.y = bay_scale
        panel(
            "Inspection joint",
            station(0.212, hand * 0.676, 0.586),
            (0.006, 0.217, 1.002),
            "Silver edge",
        )
        panel(
            "Lower cover",
            station(0.218, hand * 0.676, 0.584),
            (0.007, 0.211, 0.991),
            "Machine enamel",
        )
        for j in range(3):
            at = station(0.219, hand * (0.608 + j * 0.069), 1.193)
            branch(
                "Case vent",
                at,
                Vector(at) + Vector((side * 0.007, 0, 0)),
                0.028,
                0.028,
                "Tray steel",
            )
        for j in range(2):
            panel(
                "Latch",
                station(0.224, hand * 0.613, 0.68 + j * 0.037),
                (0.012, 0.014, 0.022),
                "Machine gasket",
            )
        panel(
            "Top panel",
            station(-0.283, hand * 0.569, 1.453),
            (0.45, 0.518, 0.102),
            "Machine enamel",
        )
        # Pair the low green/red indicators with small amber beacons.
        panel(
            "Signal base",
            station(0.149, hand * 0.327, 1.572),
            (0.063, 0.062, 0.032),
            "Machine gasket",
        )
        if hand == (-1 if twin == 1 else 1):
            for j, key in enumerate(("Machine gasket", "Brass", "Machine gasket")):
                branch(
                    "Status tower",
                    station(0.149, 0.327, 1.585 + j * 0.046),
                    station(0.149, 0.327, 1.631 + j * 0.046),
                    0.023,
                    0.023,
                    key,
                )
    if side < 0:
        # Narrow return over each side of the conveyor head. It joins
        # the sloping case and supports the indicator behind the lip.
        for hand in (-1, 1):
            if hand == twin:
                continue
            panel(
                "Housing shoulder",
                station(0.128, 0.526 * hand, 1.403),
                (0.603, 0.178, 0.215),
                "Machine enamel",
            )
            panel(
                "Housing pillar",
                station(0.295, 0.457 * hand, 0.755),
                (0.283, 0.159, 1.097),
                "Machine enamel",
            )
            branch(
                "Housing stud",
                station(0.451, 0.301 * hand, 1.397),
                station(0.472, 0.301 * hand, 1.397),
                0.026,
                0.026,
                "Graphite metal",
            )
        # The black curtain is recessed behind a raised hood. Continue
        # both sides back to the existing transfer tunnel.
        panel(
            "Drop hood",
            station(0.09, 0, 1.419),
            (0.716, 0.908, 0.173),
            "Machine enamel",
        )
        for hand in (-1, 1):
            panel(
                "Drop hood return",
                station(0.142, 0.458 * hand, 0.775),
                (0.6, 0.101, 1.12),
                "Machine enamel",
            )
            panel(
                "Drop status",
                station(0.451, 0.429 * hand, 1.307),
                (0.009, 0.109, 0.113),
                "Machine gasket",
            )
            panel(
                "Drop indicator",
                station(0.459, 0.429 * hand, 1.327),
                (0.009, 0.096, 0.052),
                "Cabinet light",
            )
            branch(
                "Indicator cowl",
                station(0.346, 0.325 * hand, 1.491),
                station(0.346, 0.325 * hand, 1.648),
                0.027,
                0.027,
                "Machine gasket",
            )
            branch(
                "Indicator lens",
                station(0.346, 0.325 * hand, 1.648),
                station(0.346, 0.325 * hand, 1.691),
                0.027,
                0.027,
                "Amber lens",
            )
        panel(
            "Cap rail", station(0.439, 0, 1.389), (0.039, 0.842, 0.079), "Silver edge"
        )
    # A bank of small exposed rollers sits beside selected desks.
    # Keep the tray below the front fascia of the neighbouring reader.
    if twin != 1 and (side < 0 or idx in (0, 3, 6, 9)):
        panel(
            "Tray return",
            station(0.539, 0.701, 0.43),
            (0.426, 0.241, 0.774),
            "Tray steel",
        )
        for sign in (-1, 1):
            panel(
                "Return flange",
                station(0.539, 0.701 + sign * 0.119, 0.746),
                (0.44, 0.016, 0.214),
                "Silver edge",
            )
        for j in range(9):
            dx = 0.349 + j * 0.047
            branch(
                "Return roller",
                station(dx, 0.588, 0.824),
                station(dx, 0.814, 0.824),
                0.021,
                0.021,
                "Silver edge",
            )


# Bag handling equipment, C03 and C04.
for name, p in parts.items():
    if not name.startswith("island_5_belt_header_"):
        continue
    if recorded_cases:
        # The shared cases already carry this equipment; skip the proxies.
        continue
    x, y, z = p["pos"]
    side = 1 if x > fx else -1
    lane_index = int(name.rsplit("_", 1)[-1])
    return_panel(side, x, y, lane_index)
    block(
        "Reader pedestal",
        (x + 0.267 * side, y, 1.53),
        (0.192, 0.292 * bay_scale, 0.056),
        "Porcelain",
    )["lane_index"] = lane_index
    block(
        "Screen hinge",
        (x + 0.30 * side, y, 1.606),
        (0.052, 0.055 * bay_scale, 0.108),
        "Silver edge",
    )["lane_index"] = lane_index
    for sign in (-1, 1):
        if sign == twin_hand(side, lane_index):
            continue
        block(
            "Outer cheek",
            (x + 0.196 * side, y + 0.49 * bay_scale * sign, 1.19),
            (0.37, 0.129 * bay_scale, 0.47),
            "Porcelain",
        )
        block(
            "Service joint",
            (x + 0.382 * side, y + 0.491 * bay_scale * sign, 1.118),
            (0.006, 0.11 * bay_scale, 0.112),
            "Shadow line",
        )
        for i in range(4):
            block(
                "Vent cover",
                (x + 0.389 * side, y + 0.491 * bay_scale * sign, 1.079 + i * 0.026),
                (0.014, 0.107 * bay_scale, 0.011),
                "Pearl",
            )
    block(
        "Tag outlet",
        (x + side * 0.277, y - 0.289 * bay_scale, 1.468),
        (0.01, 0.168 * bay_scale, 0.028),
        "Shadow line",
    )
    if name.endswith(("_2", "_5", "_7", "_10")):
        for j in range(5):
            block(
                "Tray stack",
                (x - 0.533 * side, y + 0.023 * bay_scale, 1.528 + j * 0.032),
                (0.43, 0.511 * bay_scale, 0.032),
                "Shadow line",
            )


def counter_face():
    """Mean outer x offset of the recorded F desks from the island axis."""
    faces = [
        abs(p["pos"][0] - fx) + p["size"][0]
        for name, p in parts.items()
        if name.startswith("island_5_desk_") and p["class"] == "checkin_counter"
    ]
    assert faces, "no recorded desks to take the counter face from"
    return sum(faces) / len(faces)


def counter_lighting():
    # The area lights share the fitted row's endpoints. With the local
    # Y axis aimed upward their long ends crossed the glass and the
    # sloping tail. Keep the long axis parallel to the baggage run.
    if compact_bays:
        first, end = row_extent(5)
    else:
        first = parts["island_5_carpet_head"]["pos"][1] + 2.943
        end = last_post(5) - 0.126
    length = end - first
    pitch = length / 4
    # Legacy lamps sat 1.03 m inboard of the 4.19 m counter face. Compact
    # islands follow the recorded face (assumed outer face of the desks).
    face = counter_face() if compact_bays else 4.19
    for side in (-1, 1):
        for j in range(4):
            lamp = softbox(
                "Work light",
                (fx + (face - 1.03) * side, first + pitch * (j + 0.5), 2.827),
                (-0.54 * side, 0, -1),
                (pitch * 0.924, 0.781),
                117.6 * pitch / 6.37,
                (0.971, 0.986, 1.0),
            )
            axis = lamp.rotation_quaternion @ Vector((1, 0, 0))
            assert abs(axis.y) > 0.999
        # Soft return just above the floor. A wide tilted panel would
        # extend under the floor and above the counter, wasting energy.
        softbox(
            "Counter floor return",
            (fx + (face + 0.18) * side, (first + end) * 0.5, 0.18),
            (-0.721 * side, 0, 0.58),
            (length, 0.412),
            69.4,
            (0.901, 0.932, 1),
        )


counter_lighting()


def move_stations():
    # C04/C05 and CNS 14.5 s. Compare the intake to the overhang from
    # below. This clearance trial is deliberately confined to the studio.
    lead = 0 if compact_bays else 1.03
    bank = bpy.data.collections["F · Counters"]
    fittings = []
    candidates = list(bank.objects) + list(
        bpy.data.collections["Studio · Frame and glazing"].objects
    )
    # Shared return beds travel with the row whatever their collection.
    candidates += [
        objs[n]
        for n in parts
        if n.startswith("island_5_return_bed_") and objs[n] not in candidates
    ]
    for ob in candidates:
        name = ob.name
        if name in parts:
            if not name.startswith("island_5_"):
                continue
            suffix = name[9:]
            if suffix.startswith(("oak_", "pier_", "spine_", "bulkhead_")) or not (
                "_w_" in suffix or "_e_" in suffix
            ):
                continue
        elif not (
            ob.name in bank.objects
            or name.startswith(("Inspection cover", "Service fascia", "Exhaust slot"))
        ):
            continue
        elif name.startswith(("Head pier", "Head socket", "Conveyor ", "Spine cap")):
            continue
        if abs(ob.location.x - fx) < 0.25:
            continue
        ob.location.y -= lead
        fittings.append(ob)

    transfer_start = len(bank.objects)
    for name, p in parts.items():
        if not name.startswith("island_5_transfer_"):
            continue
        nose = objs[name]
        side = 1 if nose.location.x > fx else -1
        inside = abs(nose.location.x - fx) - p["size"][0]
        # Extend the concealed run back to the central partition.
        start = 0.845
        housing = objs[name.replace("_transfer_", "_belt_header_")]
        end = abs(housing.location.x - fx) - 0.214
        assert start < inside < end, name
        y = nose.location.y
        # The tunnel reaches the housing, beyond the end of the belt.
        x = fx + side * (start + end) * 0.5
        for sign in (-1, 1):
            block(
                "Transfer cheek",
                (x, y + sign * 0.399 * bay_scale, 0.681),
                (end - start, 0.088 * bay_scale, 1.29),
                "Porcelain",
            )
        block(
            "Transfer hood",
            (x, y, 1.353),
            (end - start, 0.886 * bay_scale, 0.056),
            "Porcelain",
        )

    fittings.extend(list(bank.objects)[transfer_start:])
    if "island_5_pier_cap_e_0" not in parts:
        for name, ob in objs.items():
            if name.startswith("island_5_oak_"):
                ob.location.y -= lead
                fittings.append(ob)
    # Offset the screen as a group. The opposite row remains staffed.
    for ob in fittings:
        if ob.location.x > fx:
            continue
        if ob.name.startswith(
            (
                "island_5_screen_w_",
                "island_5_welcome_w_",
                "island_5_stand_w_",
                "island_5_stem_w_",
                "Screen hinge",
                "Reader pedestal",
            )
        ):
            index = ob.get("lane_index")
            if index is None:
                index = int(ob.name.rsplit("_", 1)[-1])
            # An odd lane of a pair has its desk on the other side.
            nudge = 0.786 * bay_scale
            ob.location.y += nudge if paired_row(-1) and index % 2 else -nudge
            ob.location.x += 0.261
        if ob.name.startswith(
            (
                "island_5_belt_header_",
                "island_5_belt_lip_",
                "island_5_curtain_",
                "island_5_flap_",
                "island_5_belt_jamb_",
                "island_5_label_slot_",
                "Inspection cover",
                "Service fascia",
                "Exhaust slot",
                "Tag outlet",
            )
        ):
            if not recorded_cases:
                ob.location.x -= 0.192
        if ob.name.startswith(
            (
                "island_5_beacon",
                "island_5_signal_",
                "island_5_window_",
                "Signal base",
                "Status tower",
                "Tray stack",
                "Service joint",
                "Vent cover",
                "Outer cheek",
            )
        ):
            ob.hide_render = ob.hide_viewport = True
    if not compact_bays:
        fit_row(5, fittings)


def fit_row(island, fittings):
    # Reconcile the existing station count with the clear span in front of
    # the sloped return. A common parent keeps desk, scale, rollers and trim
    # together. This is a visual spacing test, not a scale for simulation.
    prefix = f"island_{island}_"
    first = (
        min(o.location.y for o in fittings if o.name.startswith(prefix + "worktop_"))
        - 0.59
    )
    scales = [
        o
        for o in fittings
        if o.name.startswith(prefix + "scale_")
        and o.name[len(prefix) + 6 :][:2] in ("e_", "w_")
    ]
    # A paired row can end on a desk, beyond its last scale.
    limit = max(
        max(
            o.location.y + parts[o.name]["size"][1]
            for o in fittings
            if o.name.startswith(prefix + "worktop_")
        )
        + 0.01,
        max(o.location.y + parts[o.name]["size"][1] for o in scales) + 0.093,
    )
    start = parts[prefix + "carpet_head"]["pos"][1] + 2.943
    finish = last_post(island) - 0.126
    factor = (finish - start) / (limit - first)
    assert 0.65 < factor < 1.01, (island, first, limit, factor)
    root = place("Counter spacing " + str(island), None, (0, start - first * factor, 0))
    root.scale.y = factor
    for ob in fittings:
        assert ob.parent is None, ob.name
        ob.parent = root
    print("BAYS", island, len(scales), first, limit, factor, finish, flush=True)


for island in () if compact_bays else range(5):
    prefix = f"island_{island}_"
    recorded_supports = prefix + "pier_cap_e_0" in parts
    row = []
    for name, p in parts.items():
        if not name.startswith(prefix) or p["class"] in ("queue_belt", "stanchion"):
            continue
        suffix = name[len(prefix) :]
        if suffix.startswith("pier_") or (
            recorded_supports and suffix.startswith("oak_")
        ):
            continue
        if (
            ("_w_" in suffix or "_e_" in suffix)
            and not suffix.startswith(("pod_", "kiosk_", "letter_", "edge_"))
            and p["pos"][1] > fy + 2
        ):
            row.append(objs[name])
    fit_row(island, row)


move_stations()


def align_ribbon(island):
    # Keep the original wrap and its front/rear seams. Map each new desk
    # centre back to the source UV. The last desks used to be on the bend.
    stem = f"island_{island}_"
    panels = [
        p
        for name, p in parts.items()
        if name.startswith(stem + "ring_")
        and "u" in p
        and name[len(stem + "ring_") :].isdecimal()
    ]
    first = parts[stem + "carpet_head"]["pos"][1]
    last = parts[stem + "carpet_tail"]["pos"][1]
    long_side = max(panels, key=lambda p: p["size"][0])
    perimeter = 2 * long_side["size"][0] / (long_side["u"][1] - long_side["u"][0])
    arc = (perimeter - 2 * (last - first)) * 0.25
    radius = abs(long_side["pos"][0] - parts[stem + "carpet_head"]["pos"][0])
    uv = [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]
    for side, sign in (("e", 1), ("w", -1)):

        def coord(y, sign=sign):
            bend = asin(max(0.0, y - last) / radius)
            return (
                sign
                * (arc * (1 + 2 * bend / pi) + min(y, last) - first)
                / perimeter
                % 1
            )

        row = sorted(
            (p["pos"][1], objs[name].matrix_world.translation.y)
            for name, p in parts.items()
            if name.startswith(stem + "worktop_" + side + "_")
        )
        # Paired desks are unevenly spaced; two places apart is two pitches.
        dy = (row[2][1] - row[0][1]) / 2
        pitch = (row[2][0] - row[0][0]) / 2
        scale = (row[-1][1] - row[0][1]) / (row[-1][0] - row[0][0])
        assert scale > 0 and dy > 0 and pitch > 0
        assert all(b[0] > a[0] and b[1] > a[1] for a, b in pairwise(row))
        uv.append((coord(first), coord(first)))
        for initial, current in row:
            assert first < current < last and first < initial < last + radius
            assert abs(current - row[0][1] - scale * (initial - row[0][0])) < 0.001
            uv.append((coord(current), coord(initial)))
        source_y, world_y = row[0]
        uv.append(
            (
                coord(max(world_y - dy / 2, (first + world_y) / 2)),
                coord(max(source_y - pitch / 2, (first + source_y) / 2)),
            )
        )
        source_y, world_y = row[-1]
        uv.append(
            (
                coord(min(world_y + dy / 2, (world_y + last + radius) / 2)),
                coord(min(source_y + pitch / 2, (source_y + last + radius) / 2)),
            )
        )
    uv.sort()
    assert all(b[1] > a[1] for a, b in pairwise(uv))

    def sample(u):
        for (a, v), (b, w) in pairwise(uv):
            if u <= b + 1e-7:
                return v + (w - v) * (u - a) / (b - a)
        return 1.0

    for p in panels:
        obj = objs[p["name"]]
        a, b = p["u"]
        if abs(sample(a) - a) + abs(sample(b) - b) < 0.000001 and p["size"][0] < 1:
            continue
        mesh = obj.data.copy()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        w = p["size"][0]
        for knot, _ in uv:
            if a + 0.00001 < knot < b - 0.00001:
                bmesh.ops.bisect_plane(
                    bm,
                    geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                    dist=1e-6,
                    plane_co=(w * (2 * (knot - a) / (b - a) - 1), 0, 0),
                    plane_no=(1, 0, 0),
                )
        bm.to_mesh(mesh)
        bm.free()
        layer = mesh.uv_layers.active.data
        for loop in mesh.loops:
            u = a + (b - a) * (0.5 + 0.5 * mesh.vertices[loop.vertex_index].co.x / w)
            layer[loop.index].uv.x = sample(u)
        mesh.update()
        obj.data = mesh


bpy.context.view_layer.update()
for island in range(6):
    align_ribbon(island)
# Keep worktop origins evaluated until the LED numbering has been fitted.
for name, ob in objs.items():
    if name.startswith("island_5_worktop_w_"):
        ob.hide_viewport = True

section = "F · Queue"
# F02. In the west lane the belt posts are nested by the first desk.
for i in range(7):
    for k in ("foot", "post", "shoe", "collar", "cassette", "cap"):
        src = objs[f"island_5_{k}_w_0_{i}"]
        post = place(
            "Parked " + k,
            src.data,
            (fx - 7.09 + 0.34 * (i % 4), fy + 1.52 + 0.34 * (i // 4), src.location.z),
        )
        post.rotation_quaternion = src.rotation_quaternion
        post.scale.xy = (0.965, 0.965)
section = "F · Service desk"
# Clear bent sign holder at the low top. Its orientation follows the
# existing card, not the counter's tangent.
holder = objs["island_5_pod_card_frame"]
card_q = holder.rotation_quaternion.copy()
for dx in (-0.116, 0.116):
    rail = block(
        "Acrylic edge",
        holder.location + card_q @ Vector((dx, -0.004, 0)),
        (0.006, 0.019, 0.178),
        "glass",
    )
    rail.rotation_quaternion = card_q
for dz in (-0.088, 0.088):
    rail = block(
        "Acrylic lip",
        holder.location + card_q @ Vector((0, -0.006, dz)),
        (0.231, 0.018, 0.006),
        "glass",
    )
    rail.rotation_quaternion = card_q
cover = block(
    "Card sleeve",
    holder.location + card_q @ Vector((0, -0.012, 0)),
    (0.229, 0.002, 0.175),
    "glass",
)
cover.rotation_quaternion = card_q
# F01. The worktop ends in a raised wood partition before the baggage desks.
for side in (-1, 1):
    block(
        "Back worktop",
        (fx + side * 4.068, fy - 0.089, 0.905),
        (0.99, 0.522, 0.086),
        "solid_surface",
    )
    # The curved end guard and the porcelain stripe in F01 and C06
    # reach above the worktop. Keep the accessible opening clear.
    block(
        "Timber housing",
        (fx + 3.015 * side, fy + 0.201, 0.696),
        (1.11, 1.26, 1.294),
        "oak",
    )
    block(
        "Inset solid surface",
        (fx + 3.028 * side, fy + 0.201, 1.512),
        (1.154, 1.318, 0.338),
        "solid_surface",
    )
    block(
        "End cover", (fx + 4.076 * side, fy + 0.73, 0.703), (1.011, 0.776, 1.28), "oak"
    )
    block(
        "End stripe",
        (fx + 4.067 * side, fy + 0.737, 1.512),
        (0.924, 0.79, 0.338),
        "solid_surface",
    )
    g = profile(
        "Oak screen",
        [
            (0.0, 0.122),
            (0.523, 0.122),
            (1.068, 0.854),
            (1.167, 1.035),
            (1.208, 1.154),
            (1.201, 1.247),
            (1.092, 1.388),
            (0.803, 1.676),
            (0.0, 1.676),
        ],
        0.168,
        "oak",
    )
    t = place("Oak return", g, (fx + 3.614 * side, fy + 0.258, 0))
    t.rotation_quaternion = Quaternion(Z, pi if side < 0 else 0)
    for h in (1.181, 1.262):
        block(
            "Hinge", (fx + 3.681 * side, fy + 0.153, h), (0.124, 0.044, 0.063), "Brass"
        )
    branch(
        "Hinge pin",
        (fx + 3.682 * side, fy + 0.128, 1.141),
        (fx + 3.682 * side, fy + 0.128, 1.302),
        0.014,
        0.014,
        "Silver edge",
    )
    # Concealed task lighting above the working face.
    softbox(
        "Desk spread",
        (fx + 3.81 * side, fy - 0.42, 2.83),
        (-0.4 * side, -0.23, -1),
        (1.37, 1.43),
        24.2,
        (1.0, 0.968, 0.911),
    )
# Scalloped cheek on the first belt return. Profile turns back inward at
# the floor to leave room for the recessed plinth.
for side in (-1, 1):
    g = profile(
        "Return cheek",
        [
            (0, 0.063),
            (0.51, 0.063),
            (0.75, 0.437),
            (0.785, 0.531),
            (0.787, 0.649),
            (0.735, 0.796),
            (0.282, 1.501),
            (0, 1.501),
        ],
        0.112,
        "oak",
    )
    t = place("End cheek", g, (fx + 0.928 * side, fy + 4.383, 0))
    t.rotation_quaternion = Quaternion(Z, pi if side < 0 else 0)
    block(
        "End trim",
        (fx + side * 1.082, fy + 4.319, 0.76),
        (0.028, 0.035, 1.39),
        "Silver edge",
    )
# Edge-lit information strips set into the service core.
objs["island_5_pod_seam_8"].hide_render = True
for name, p in parts.items():
    if name in ("island_5_pod_id_w", "island_5_pod_id_e"):
        settings_of(p["material"])["Emission Strength"].default_value = 0.77
section = "Studio · Mezzanine"
# Reinstate the warm service passage behind the mezzanine.
for i in range(7):
    y = fy - 22.2 + i * 4.13
    block("Shop header", (fx - 25.775, y, 4.017), (0.278, 4.086, 0.52), "Pearl")
    block("Lintel pocket", (fx - 25.619, y, 3.816), (0.045, 4.06, 0.058), "Shadow line")
    block("Jamb", (fx - 25.834, y + 2.046, 1.98), (0.357, 0.143, 3.952), "Porcelain")
    block("Window seat", (fx - 25.82, y, 0.157), (0.381, 4.06, 0.314), "Porcelain")
    block("Shopfront", (fx - 25.713, y, 2.062), (0.039, 4.041, 3.512), "glass")
    for j in (-1, 0, 1):
        block(
            "Door stile",
            (fx - 25.685, y + j * 1.061, 2.074),
            (0.041, 0.052, 3.518),
            "Silver edge",
        )
    block("Side glow", (fx - 25.549, y, 3.735), (0.04, 3.926, 0.027), "Porcelain")
    softbox(
        "Arcade light",
        (fx - 24.64, y, 6.93),
        (-0.21, 0, -1),
        (2.85, 3.69),
        26.8,
        (1.0, 0.857, 0.721),
    )
softbox(
    "Mezzanine daylight",
    (fx - 29.64, 40.86, 9.71),
    (1, 0, -0.22),
    (28.83, 2.33),
    1800.0,
    (1.0, 0.958, 0.868),
)
softbox(
    "West light",
    (fx - 31.82, 64.39, 6.05),
    (1, 0, -0.19),
    (15.94, 5.871),
    1720.0,
    (0.84, 0.923, 1.0),
)


# H03 and the 33-36 s TVBS tilt. The fins over the stone wall
# recede behind the roofs. Extend only the upper room. Keep the floor
# boundary at the departure level and the original roof bearing.
def upper_room():
    end = rear_end
    start = rear_edge
    depth = end - start
    y = (end + start) * 0.5
    stop = objs["wall_airside"]
    top = stop.location.z + parts["wall_airside"]["size"][2]
    stop.location.z = 2.49
    stop.scale.z = 4.98 / top
    block(
        "Gallery wall head",
        (0, 138.17, 15.46 + gallery_rise(138.17)),
        (300, 0.266, 0.904),
        "Pearl",
    )
    for label, centre, dims, finish in upper["boxes"]:
        block(label, centre, dims, finish)
    simple("Gallery screen metal", (0.43, 0.44, 0.416), 0.352, 0.43)
    simple("Gallery reveal", (0.621, 0.672, 0.747), 0.47, 0.11)
    # TVBS, 33-38 s. The northern wells read as shaded louvres,
    # with a much smaller return than the check-in hall skylights.
    simple("Gallery baffle", (0.475, 0.477, 0.462), 0.385, 0.27)
    simple("Upper cove", (0.827, 0.846, 0.821), 0.372, 0.145, 0.262)
    simple("Gallery daylight", (0.845, 0.855, 0.865), 0.41, 0, 1.84)

    def slope(label, centre, dims, key):
        ob = block(label, centre, dims, key)
        # Share the pitched mesh between repeats. Offset the centre and
        # shear each horizontal layer, retaining vertical end cuts.
        if ob.data not in cache_mesh:
            mesh = ob.data.copy()
            for vertex in mesh.vertices:
                vertex.co.z -= vertex.co.y * rear_lift / depth
            mesh.update()
            cache_mesh[ob.data] = mesh
        ob.data = cache_mesh[ob.data]
        ob.location.z += gallery_rise(centre[1])
        return ob

    cache_mesh = {}
    openings = {well["x"]: well for well in upper["wells"]}
    for i in range(-8, 9):
        x = i * 18.0
        w = min(18.0, 300 - 2 * abs(x))
        bearings = [py for px, py in upper["piers"] if abs(px - x) < 0.01]
        if x in openings:
            well = openings[x]
            first, last, half = well["first"], well["last"], well["half"]
            shoulder = first - start
            centre = (first + last) / 2
            length = last - first
            for h in (-1, 1):
                slope(
                    "Rear soffit",
                    (x + h * (w / 4 + half / 2), y, 14.98),
                    (w / 2 - half, depth, 0.26),
                    "ceiling",
                )
                slope(
                    "Cove return",
                    (x + h * half, centre, 15.17),
                    (0.092, length, 0.614),
                    "Pearl",
                )
                slope(
                    "Perimeter trim",
                    (x + h * (half + 0.036), centre, 14.829),
                    (0.088, length, 0.059),
                    "Upper cove",
                )
                # Only the rear end keeps a closure. The front opens into
                # the flare and is capped by a slim header over the baffles.
                slope(
                    "Well closure",
                    (x + h * half / 2, last, 15.17),
                    (half, 0.091, 0.677),
                    "Gallery reveal",
                )
            slope(
                "Well header",
                (x, first + 0.03, 15.2675),
                (half * 2, 0.06, 0.295),
                "Gallery reveal",
            )
            slope(
                "Rear panel",
                (x, (last + end) / 2, 14.98),
                (half * 2, end - last, 0.26),
                "ceiling",
            )

            # The slot continues on both sides of each bearing. Keep the
            # short closing panels under the collars solid (S02, G08).
            def solid(a, b, *, x=x, half=half):
                slope(
                    "Rear panel",
                    (x, (a + b) / 2, 14.98),
                    (half * 2, b - a, 0.26),
                    "ceiling",
                )

            cut = start + min(0.24, shoulder * 0.3)
            solid(start, cut)
            pad = pier_radius + 0.18
            breaks = sorted(p for p in bearings if start < p < first - pad)
            runs = []
            for p in breaks:
                runs.append((cut, p - pad, False))
                solid(max(cut, p - pad), p + pad)
                cut = p + pad
            runs.append((cut, first, True))
            for cut, end_y, opens in runs:
                run = end_y - cut
                if run <= 0:
                    continue
                if run < 1.2:
                    solid(cut, end_y)
                    continue
                place(
                    "Rear soffit slot",
                    slot_soffit(cut, end_y, half, min(3.5, run * 0.7) if opens else 0),
                    (x, 0, 0),
                )
                # Recessed bottom, 0.27 m above the soffit face.
                slope(
                    "Recess floor",
                    (x, (cut + end_y) / 2, 15.13),
                    (half * 2, run, 0.02),
                    "Upper cove",
                )
                # T03 and T11. Short service recesses run along the centre
                # line, now seated under the recess floor.
                for pos in (shoulder * 0.211, shoulder * 0.559):
                    if not cut + 0.3 < start + pos < end_y - 0.3:
                        continue
                    slope(
                        "Upper slot",
                        (x, start + pos, 15.1075),
                        (0.092, 0.581, 0.029),
                        "Shadow line",
                    )
                    for delta in (-0.16, 0, 0.16):
                        slope(
                            "Upper lens",
                            (x, start + pos + delta, 15.0895),
                            (0.057, 0.073, 0.01),
                            "Opal glass",
                        )
            slope(
                "Roof light",
                (x, centre, 15.457),
                (half * 2, length, 0.084),
                "Gallery daylight",
            )
            count = round(length / 0.34)
            for t in range(count):
                yy = first + (t + 0.5) * length / count
                # Preserve space for the column shoe inside the grille.
                if any(abs(yy - p) < pier_radius + 0.11 for p in bearings):
                    for side in (-1, 1):
                        slope(
                            "Rear baffle",
                            (x + side * (half + pier_radius + 0.08) / 2, yy, 15.2525),
                            (half - pier_radius - 0.17, 0.054, 0.245),
                            "Gallery baffle",
                        )
                else:
                    slope(
                        "Rear baffle",
                        (x, yy, 15.2525),
                        (half * 2 - 0.11, 0.054, 0.245),
                        "Gallery baffle",
                    )
            for portion in (0.173, 0.521, 0.853):
                yy = first + portion * length
                softbox(
                    "Gallery sky",
                    (x, yy, 14.719 + gallery_rise(yy)),
                    (0, 0, -1),
                    (2 * half - 0.33, length / 3.05),
                    94.6 * length / 48.9,
                    (1.0, 0.922, 0.809),
                )
        else:
            slope("Rear soffit", (x, y, 14.98), (w, depth, 0.26), "ceiling")
        slope("Rear fascia", (x, start + 0.06, 15.205), (w, 0.12, 0.708), "Porcelain")
        slope("Sill", (x, start - 0.05, 14.862), (w, 0.115, 0.104), "Pearl")
        for yy in bearings:
            branch(
                "Upper pier",
                (x, yy, 5),
                (x, yy, 15.374 + gallery_rise(yy)),
                pier_radius,
                pier_radius,
                "plaster",
            )
            plate = 2 * (pier_radius + 0.06)
            slope("Pier escutcheon", (x, yy, 14.869), (plate, plate, 0.116), "Pearl")
        # The upper shopfront is barely visible between pavilion roofs.
        # Keep its last bay recessed and carry the piers to the floor.
        block("Gallery rail", (x, end - 0.684, 12.276), (w, 0.565, 0.159), "Pearl")
        for a in range(3):
            block(
                "Louvre",
                (x, end - 0.39, 13.967 + a * 0.146),
                (w, 0.381, 0.068),
                "Gallery screen metal",
            )
        for j in range(-2, 3):
            xx = x + j * w / 5
            block(
                "Wall panel",
                (xx, end - 0.267, 13.036),
                (w / 5 - 0.048, 0.23, 1.347),
                "Gallery reveal",
            )
            block(
                "Frontage pier",
                (xx - w / 10, end - 0.761, 8.685),
                (0.107, 0.612, 7.36),
                "Pearl",
            )
        # Deep shopfronts and high transoms in the occluded background.
        for j in range(-2, 3):
            xx = x + j * (w / 5)
            block(
                "Shop recess",
                (xx, end - 0.647, 7.216),
                (w / 5 - 0.064, 0.329, 4.432),
                "oak",
            )
            block(
                "Transom",
                (xx, end - 0.652, 11.11),
                (w / 5 - 0.088, 0.151, 1.81),
                "Gallery reveal",
            )
            block(
                "Transom cap", (xx, end - 0.735, 10.164), (w / 5, 0.336, 0.187), "Pearl"
            )


upper_room()
# S04 / S05. A two-level section steps down to the lower colonnade.
# Keep this assembly at the recorded west garden, away from the central gap.
for name in parts:
    if not name.startswith("mezz_arcade_"):
        continue
    ob = objs[name]
    ob.location.z = 5 + (ob.location.z - 5) * 0.788
    ob.scale.z *= 0.788
    ob.location.y += 1.43
    if ob.location.z > 8.11 and ob.location.x > fx + 3.149:
        ob.hide_render = True
    if name.startswith(("mezz_arcade_slab_1", "mezz_arcade_cornice_1")):
        ob.location.x -= 5.718
        ob.scale.x *= 0.5714
    if name.startswith("mezz_arcade_back"):
        ob.hide_render = True
block("Arcade plaster", (fx + 1, 137.2, 8.1), (27.3, 0.19, 6.22), "Porcelain")
for i in range(8):
    x = fx - 12.12 + i * 3.748
    block("Arcade splay", (x, 135.66, 6.52), (0.29, 3.874, 3.016), "Porcelain")
    if i in {0, 1, 4, 5, 7}:
        softbox(
            "Arcade wash",
            (x, 132.57, 7.147),
            (0, 1, -0.27),
            (1.15, 0.492),
            14.3,
            (1, 0.596, 0.325),
        )
for j in range(6):
    x = fx - 11.9 + 4.96 * j
    softbox(
        "Arcade sconce",
        (x, 132.41, 7.233),
        (0, 1, -0.3),
        (0.151, 0.302),
        5.13,
        (1.0, 0.543, 0.239),
    )
for j in (-2, -1, 0, 1, 2):
    softbox(
        "Arcade skylight",
        (fx + 18 * j, 127.23, 14.66),
        (0, 0, -1),
        (2.19, 10.27),
        233.0,
        (1.0, 0.922, 0.779),
    )
# A warm wash from the open mezzanine interrupts the flat ambient field.
softbox(
    "Arcade opening",
    (fx - 12.17, 108.81, 10.52),
    (0, -1, -0.31),
    (29.044, 5.166),
    2288.0,
    (1.0, 0.797, 0.588),
)
# Low, narrow flank of the commercial gallery in the 92 s high view.
for j in range(5):
    x = fx - 12.12 - 3.74 * (j + 0.5)
    block("Cloister infill", (x, 136.36, 6.71), (3.74, 0.24, 3.41), "oak")
    block("Cloister sill", (x, 133.49, 5.175), (3.71, 0.217, 0.34), "Pearl")
    block("Cloister transom", (x, 133.49, 7.576), (3.77, 0.19, 0.213), "oak")
    block("Shade", (x, 133.69, 6.314), (3.55, 0.052, 2.184), "Shadow reveal")
    for i in range(5):
        block(
            "Lattice", (x - 1.72 + i * 0.86, 133.4, 6.363), (0.044, 0.12, 2.09), "oak"
        )
    block("Tile cornice", (x, 133.4, 7.98), (3.746, 2.49, 0.243), "Shadow reveal")
    block("Cloister pier", (x - 1.826, 133.44, 6.591), (0.21, 0.223, 3.17), "oak")
    for i in range(14):
        block(
            "Fascia rafter",
            (x - 1.737 + i * 0.267, 132.69, 7.798),
            (0.079, 1.16, 0.095),
            "oak",
        )
section = "F · Queue"


def belt_span(a, b, sag):
    """A tensioned belt between two sockets. Sag is a visual estimate."""
    d = b - a
    direction = d.normalized()
    normal = Vector((-direction.y, direction.x, 0))
    vertical = Vector(Z)
    for sign, point in ((1, a), (-1, b)):
        latch = point + direction * (0.058 * sign)
        block(
            "Retainer",
            latch,
            (0.026, 0.038, 0.067),
            "Shadow line",
            direction.xy.angle_signed(Vector((0, 1))),
        )
        block(
            "Release tab",
            latch + vertical * 0.033,
            (0.022, 0.026, 0.009),
            "Shadow reveal",
        )
    # Parabolic approximation for the small deflection of the webbing.
    coords = []
    faces = []
    for i in range(21):
        u = i / 20
        p = (
            a
            + direction * (0.07 + u * (d.length - 0.14))
            - vertical * (4 * sag * u * (1 - u))
        )
        for t, v in (
            (-0.0016, -0.026),
            (0.0016, -0.026),
            (0.0016, 0.026),
            (-0.0016, 0.026),
        ):
            coords.append(p + t * normal + v * vertical)
        if i:
            for k in range(4):
                j = 4 * (i - 1) + k
                q = 4 * (i - 1) + (k + 1) % 4
                faces.append((j, q, q + 4, j + 4))
    mesh = bpy.data.meshes.new("Tensioned belt")
    mesh.from_pydata(coords, [], faces)
    mesh.materials.append(material("Webbing"))
    place("Webbing", mesh, (0, 0, 0))


def position_queue():
    # Keep the surveyed rows. Each post's fittings share its small placement offset.
    posts = {}
    for name, p in parts.items():
        if (
            not name.startswith("island_5_")
            or p["pos"][0] < fx
            or p["class"] != "stanchion"
            or p["pos"][1] > queue_post(5)
        ):
            continue
        row, index = map(int, name.rsplit("_", 2)[1:])
        offset = Vector(
            (
                0.018 * sin(index * 1.23 + row * 2.2),
                0.026 * cos(index * 1.77 - row * 0.66),
                0,
            )
        )
        ob = objs[name]
        ob.location += offset
        if "_cassette_" in name:
            posts[row, index] = ob.location.copy()
        if "_foot_" in name:
            # Narrow rubber lip underneath the weighted stainless foot.
            ob.scale.z *= 0.86
            ob.location.z += 0.0032
            base = ob.location.copy()
            base.z = 0.0068
            branch(
                "Rubber lip",
                base - Vector((0, 0, 0.0057)),
                base,
                0.145,
                0.144,
                cassette_finish,
            )
        if "_post_" in name:
            ob.scale.xy = (0.804, 0.804)
    rows = sorted({r for r, _ in posts})
    for row in rows:
        part = parts[f"island_5_tape_e_{row}"]
        y = part["pos"][1]
        half = part["size"][1]
        engaged = [
            p
            for (r, i), p in sorted(posts.items())
            if r == row and abs(p.y - y) < half + 0.04
        ]
        for j, (a, b) in enumerate(pairwise(engaged)):
            belt_span(a, b, 0.021 + 0.008 * cos(1.77 * j + 0.91 * row))
        if row != rows[-1]:
            i = max(j for r, j in posts if r == row) if row % 2 == 0 else 0
            belt_span(posts[row, i], posts[row + 1, i], 0.011)


position_queue()

# A thin expansion joint and base trim on the exposed edge of the liner.
section = "Studio · Mezzanine"
# The foreground support on F04 lands inside the soffit. Continue the slab
# over the post and carry the guard and reveals out to the same leading edge.
if not extension:
    for name, ob in objs.items():
        if name.startswith(("entrance_mezzanine_edge", "entrance_mezzanine_rail")):
            ob.location.x += 3.91
            ob.location.y = gallery_center
            ob.scale.y *= gallery_front / (gallery_base["size"][1] * 2)
    block(
        "Gallery slab extension",
        (fx - 20.045, gallery_center, 7.82),
        (3.91, gallery_front, 0.658),
        "Porcelain",
    )
    block(
        "Gallery soffit extension",
        (fx - 20.18, gallery_center, 7.192),
        (3.745, gallery_front, 0.157),
        "Porcelain",
    )
block(
    "Gallery reveal",
    (gallery_edge - 0.115, gallery_center, 7.348),
    (0.18, gallery_front, 0.166),
    "Shadow reveal",
)
block(
    "Gallery sill",
    (gallery_edge - 0.001, gallery_center, 9.255),
    (0.065, gallery_front, 0.058),
    "Silver edge",
)
for i in range(19):
    block(
        "Railing clip",
        (
            gallery_edge + 0.013,
            gallery_from + 0.04 + i * (gallery_front - 0.08) / 18,
            8.641,
        ),
        (0.019, 0.022, 1.127),
        "Silver edge",
    )
for i in range(14):
    block(
        "Undertray louvre",
        (fx - 19.86 - i * 0.143, gallery_center, 7.075),
        (0.055, gallery_front - 0.04, 0.08),
        "Pearl",
    )
block(
    "Mezzanine soffit trim",
    (gallery_edge + 0.11, gallery_center, 7.62),
    (0.163, gallery_front, 0.223),
    "Pearl",
)

# Turn the glass, handrail and lower reveal together at the corner.
turn_center = gallery_edge - gallery_step / 2
for label, z, h, thickness, mat in (
    ("Corner lining", 7.202, 0.178, 0.116, "Porcelain"),
    ("Corner joint", 7.372, 0.16, 0.078, "Shadow reveal"),
    ("Corner fascia", 7.808, 0.687, 0.125, "Pearl"),
    ("Corner guard", 8.7, 1.10, 0.036, "glass"),
    ("Corner rail", 9.263, 0.054, 0.068, "Silver edge"),
):
    if label == "Corner guard" and "f_gallery_corner_guard" in parts:
        continue
    block(label, (turn_center, gallery_bend, z), (gallery_step, thickness, h), mat)
for k in range(3):
    block(
        "Corner clip",
        (
            turn_center + (k - 1) * (gallery_step / 2 - 0.046),
            gallery_bend + 0.026,
            8.706,
        ),
        (0.038, 0.058, 1.108),
        "Silver edge",
    )
for j in range(4):
    y = 25.61 + j * 7.742
    softbox(
        "Shop window",
        (fx - 25.414, y, 2.87),
        (1, 0, -0.45),
        (4.371, 2.6),
        83.23,
        (1.0, 0.873, 0.758),
    )
# Broad secondary light from the upward-facing fascia and glazed return.
# This is a visual estimate of colour bleed, not a measured IES distribution.
softbox(
    "Fascia bounce",
    (fx, ring_y - 5.411, f_deck + 0.087),
    (0, -0.24, 1),
    (8.34, 2.871),
    202.0,
    (0.719, 0.441, 1.0),
)
softbox(
    "Long face bounce",
    (fx - 4.491, fy + 7.91, f_deck + 0.200),
    (-0.25, 0, 1),
    (1.878, 16.87),
    259.0,
    (0.954, 0.452, 0.601),
)
# F05. The east face also casts a broad, desaturated tint onto
# the lower ceiling. Both patches switch off with the powered fascia.
for offset, tone in ((2.113, (0.969, 0.671, 0.841)), (13.34, (1.0, 0.698, 0.523))):
    softbox(
        "Long face bounce",
        (fx + 6.77, fy + offset, f_deck + 0.388),
        (0.21, 0, 1),
        (1.58, 11.1),
        1087.0,
        tone,
    )
softbox(
    "Window return",
    (fx - 22.783, 44.311, 8.235),
    (0.57, 0, 0.72),
    (2.57, 15.521),
    904.0,
    (1.0, 0.783, 0.528),
)
softbox(
    "Check-in window",
    (fx - 1.671, 2.371, 8.52),
    (-0.17, 1, -0.022),
    (29.007, 6.981),
    2235.0,
    (0.778, 0.922, 1.0),
)
section = "Studio · Roof lights"
# A second narrow reveal running from a column to the light well.
for x in island_axes:
    if x == fx:
        # Run the joint to the next recorded column, also visible in F05.
        end = Vector(second_head)
        start = Vector((fx, fy, low))
        mid = (start + end) / 2
        v = end - start
        block(
            "Expansion joint",
            (mid.x, mid.y, low - 0.012),
            (0.141, v.length, 0.035),
            "Silver edge",
            v.xy.angle_signed(Vector((0, 1))),
        )
        # F02. Follow the same folded planes as the liner, including
        # the kink midway between the two columns. Only one small light
        # group is visible in the second span.
        for side in (-1, 1):
            block(
                "Track lip",
                (fx + side * 0.079, mid.y, low - 0.023),
                (0.017, v.length, 0.022),
                "Shadow reveal",
            )
        for j in (-1, 0, 1):
            at = mid.y - 0.39 + 0.331 * j
            block(
                "Track cup", (fx, at, low - 0.038), (0.149, 0.307, 0.021), slot_finish
            )
            block(
                "Track lens", (fx, at, low - 0.054), (0.074, 0.186, 0.012), "linear_led"
            )
        for y, sign in [(start.y, 1), (end.y, -1)]:
            block(
                "Track end",
                (fx, y + (shaft_radii[fx, y] + 0.083) * sign, low - 0.07),
                (0.166, 0.14, 0.089),
                "Graphite metal",
            )
        recess = shaft_radii[fx, end.y] + 0.018
        branch(
            "Head recess",
            (end.x, end.y, low - 0.046),
            end,
            recess,
            recess,
            "Shadow line",
        )
        block(
            "Bracket",
            (end.x - 0.32, end.y - 0.22, low - 0.091),
            (0.34, 0.096, 0.137),
            "Silver edge",
        )

    run = track_end(x)
    # A single reveal with two shadow gaps. Fixed length strips used to
    # cross the baffles on the central axes in the TVBS downward tilt.
    gap_start = 0.24
    for side in (-1, 1):
        block(
            "Shadow",
            (x + side * 0.064, (gap_start + run) / 2, low - 0.011),
            (0.011, run - gap_start, 0.024),
            "Shadow reveal",
        )
section = "Studio · Mezzanine"
# The warm soffit below the upper concourse has continuous edge reveals.
for j in range(7):
    y = 26.2 + j * 4.16
    block("Gallery soffit", (fx - 25.874, y, 7.191), (7.64, 4.143, 0.159), "Porcelain")
    block("Cove", (fx - 22.192, y, 7.081), (0.107, 4.125, 0.065), "Pearl")
    block("Slot diffuser", (fx - 22.614, y, 7.099), (0.077, 3.81, 0.025), "Opal glass")
    block("Side slot", (fx - 28.417, y, 7.092), (0.092, 3.81, 0.035), "Shadow line")
    block("Gallery trim", (fx - 21.996, y, 7.211), (0.135, 4.159, 0.229), "Pearl")
section = "Studio · Directory"


# A single continuous slab prevents coplanar shadowing where the two
# round ends used to overlap the straight strip. The camera-facing curve
# is estimated from F03, F04 and the end of the lateral shot at 12.5 s.
def carpet_shell(island):
    body = parts[f"island_{island}_carpet"]
    head = parts[f"island_{island}_carpet_head"]
    tail = parts[f"island_{island}_carpet_tail"]
    half_width = body["size"][0] * 1.507
    # F02 and F04 show the core reflected above the ribbon on the
    # stone. Keep the full width of the queuing lane in F05 and the
    # carpet under the low counter in F01, changing the head only.
    # CNS 8.5-12.5 s: truncate the reflected desk, preserving the
    # stone lane at the side of F. Only the end radius changes.
    depth = body["size"][0] * (1.435 if island == 5 else 1.245)
    z = body["size"][2]
    span = tail["pos"][1] - head["pos"][1]
    outline, trim = [], []
    radius, nose = tail_edge(island)
    # Leave a short return around the nose of the sloped counter.
    # Along the printed glass the polished stone comes up to the shoe.
    for k in range(129):
        t = (-0.5 + k / 128) * pi
        outline.append((half_width * sin(t), -depth * cos(t)))
    shoulder = nose - tail["pos"][1] + 0.275
    r = radius + 0.089
    for k in range(129):
        t = (0.5 + k / 128) * pi
        x = half_width * sin(t)
        y = max(max(0.0, r * r - x * x) ** 0.5, min(shoulder, -cos(t) * 7.21))
        outline.append((x, span + y))
    for i, (x, y) in enumerate(outline):
        tangent = Vector(outline[(i + 1) % len(outline)]) - Vector(outline[i - 1])
        normal = Vector((tangent.y, -tangent.x)).normalized()
        for r, h in ((0, 0.001), (0.019, 0.001), (0.019, 0.005), (0, 2 * z)):
            trim.append((x + r * normal.x, y + r * normal.y, h))
    n = len(outline)
    verts = [(x, y, h) for h in (-z, z) for x, y in outline]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        q = (i + 1) % n
        faces.append((i, q, n + q, n + i))
    mesh = bpy.data.meshes.new("Island · Seamless fitted carpet")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material(body["material"]))
    mesh.update()
    rim = bpy.data.meshes.new("Island · Carpet edging")
    quads = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(4):
            u = (k + 1) % 4
            quads.append((4 * i + k, 4 * j + k, 4 * j + u, 4 * i + u))
    rim.from_pydata(trim, [], quads)
    rim.materials.append(material("Silver edge"))
    rim.update()
    place("Threshold", rim, (*head["pos"][:2], 0))
    obj = objs[f"island_{island}_carpet"]
    obj.data = mesh
    obj.location = head["pos"]
    obj.rotation_quaternion = (1, 0, 0, 0)
    obj.scale = (1, 1, 1)
    for part in (head, tail):
        objs[part["name"]].hide_render = True


for i in range(6):
    carpet_shell(i)


# S03/S04. Keep the extents of the recorded blocks and replace the proxy
# boxes with dressed granite, sloping outcrops and individual leaf blades.
def dock_garden():
    from random import Random

    rng = Random(1977)

    def quarry(name, tint, scale, detail):
        mat = simple(name, tint, 0.711)
        nodes = mat.node_tree.nodes
        link = mat.node_tree.links.new
        bs = settings_of(name)
        pos = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = detail
        noise.inputs["Roughness"].default_value = 0.633
        link(pos, noise.inputs[0])
        ramp = nodes.new("ShaderNodeValToRGB")
        a, b = ramp.color_ramp.elements
        a.position = 0.287
        a.color = (*(v * 0.708 for v in tint), 1)
        b.position = 0.673
        b.color = (*(v * 1.128 for v in tint), 1)
        link(noise.outputs[0], ramp.inputs[0])
        link(ramp.outputs[0], bs["Base Color"])
        grit = nodes.new("ShaderNodeTexNoise")
        link(pos, grit.inputs[0])
        grit.inputs["Scale"].default_value = 47
        grit.inputs["Detail"].default_value = 4
        bump = nodes.new("ShaderNodeBump")
        link(grit.outputs[0], bump.inputs["Height"])
        bump.inputs["Distance"].default_value = 0.006
        bump.inputs["Strength"].default_value = 0.463
        link(bump.outputs[0], bs["Normal"])

    for i, value in enumerate([0.501, 0.53, 0.485, 0.413, 0.571]):
        quarry(f"Quay {i}", (value * 1.136, value, value * 0.844), 4.243, 5)
    quarry("Cliff", (0.459, 0.41, 0.353), 2.41, 6)

    def rock(ob, p):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2)
        w, d, h = p["size"]
        lean = rng.uniform(-0.191, 0.191)
        for v in bm.verts:
            x, y, z = v.co
            if z > 0.5:
                v.co = (
                    x * w * rng.uniform(0.61, 1.037) + lean,
                    y * d * rng.uniform(0.79, 1.11),
                    z * h * (rng.uniform(0.873, 1.062) + lean * x),
                )
            else:
                v.co = (x * w * rng.uniform(0.961, 1.013), y * d, -h - 0.28)
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=0.158,
            segments=3,
            profile=0.546,
            affect="EDGES",
            clamp_overlap=True,
        )
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=3, use_grid_fill=True)
        bm.normal_update()
        for v in bm.verts:
            a, b, c = v.co
            v.co += v.normal * (
                0.025 * sin(a * 5.3 + c * 8.28)
                + 0.012 * cos(b * 14.3 + a * 13.3)
                + rng.uniform(-0.007, 0.007)
            )
        for face in bm.faces:
            face.smooth = True
        g = bpy.data.meshes.new("Quarried edge")
        bm.to_mesh(g)
        bm.free()
        g.materials.append(material("Cliff"))
        ob.data = g

    leaf_keys = []
    for j, c in enumerate(
        [
            (0.012, 0.056, 0.018),
            (0.043, 0.121, 0.025),
            (0.078, 0.184, 0.041),
            (0.161, 0.228, 0.043),
            (0.015, 0.093, 0.049),
        ]
    ):
        key = f"Leaf blade {j}"
        simple(key, c, 0.415)
        leaf_keys.append(key)

    def rosette(index, drop):
        verts = []
        faces = []
        ids = []
        for j in range(23 if drop else 51):
            a = j * 2.39996 + index * 0.796
            side = Vector((-sin(a), cos(a), 0))
            axis = Vector((cos(a), sin(a), 0))
            length = rng.uniform(0.62, 1.18)
            bend = rng.uniform(0.56, 1.45)
            hue = rng.choice([0, 0, 1, 1, 1, 2, 2, 3, 4])
            wide = rng.uniform(0.086, 0.194)
            for k in range(6):
                t = k * 0.2
                r = length * t * bend
                h = length * t * (2.06 - bend - 0.694 * t * bend)
                if drop:
                    h = length * t * (-1.37 + 0.14 * cos(a))
                    r *= 0.537
                mid = axis * r + Vector((0, 0, h))
                width = 0.004 + wide * sin(pi * t) ** 0.68
                j0 = len(verts)
                verts.extend(
                    [
                        mid - side * width,
                        mid + Vector((0, 0, 0.377 * width)),
                        mid + side * width,
                    ]
                )
                if k:
                    for u in (j0, j0 + 1):
                        faces.append((u - 3, u, u + 1, u - 2))
                        ids.append(hue)
        g = bpy.data.meshes.new("Trailing sprig" if drop else "Garden foliage")
        g.from_pydata(verts, [], faces)
        for key in leaf_keys:
            g.materials.append(material(key))
        for f, idx in zip(g.polygons, ids, strict=True):
            f.material_index = idx
            f.use_smooth = True
        return g

    plants = [rosette(i, i > 4) for i in range(9)]
    for name, p in parts.items():
        ob = objs[name]
        x = p["pos"][0]
        if name.startswith("wall_dock_"):
            if p["size"][0] > 9:
                continue
            ob.data = ob.data.copy()
            ob.data.materials[0] = material("Quay " + str(rng.randrange(5)))
            ob.location.y -= 0.019 + rng.uniform(0, 0.028)
            ob.scale.z *= 0.987
        if not -140 < x < -36:
            continue
        if name.startswith("dock_boulder_"):
            rock(ob, p)
        if name.startswith(
            (
                "ledge_crown_",
                "ledge_vine_",
                "ledge_spray_",
                "dock_shrub_",
                "mezz_arcade_shrub_",
            )
        ):
            drop = name.startswith("ledge_vine")
            ob.data = plants[rng.randrange(5, 9) if drop else rng.randrange(5)]
            radius = max(p["size"])
            ob.rotation_quaternion = Quaternion(Z, rng.uniform(-pi, pi))
            height = 2.2 * p["size"][2]
            if drop:
                ob.location.z = 5.573
                radius = 0.33
            elif name.startswith("ledge_"):
                ob.location.z = 5.44
                height *= rng.uniform(0.596, 1.037)
            else:
                ob.location.z -= 0.133
            ob.scale = (radius, radius, height)

    return plants[:5]


section = "Studio · Quay"
leaf_meshes = dock_garden()


section = "Studio · Branches"


# The plaster skin is continuous where the ribs meet the tree in T06
# and the upward camera pan. Fuse the tubes into a moulded junction,
# keeping the centres of the existing bearings.
def cast_fork(root, limbs):
    bm = bmesh.new()
    origin = root.location.xy.to_3d()

    def add(start, end, a, b, *, arm=False):
        axis = end - start
        rot = axis.to_track_quat("Z", "Y")
        verts = bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=44,
            radius1=a,
            radius2=b,
            depth=axis.length,
        )["verts"]
        for v in verts:
            if arm:
                # T05/T06: broad flat faces with radiused corners on the
                # arms only. The remesh blends these into a circular trunk.
                x, y, z = v.co
                r = b if z > 0 else a
                norm = (abs(x) ** 7 + abs(y) ** 7) ** (1 / 7)
                if norm > 0:
                    v.co.x = 0.84 * r * x / norm
                    v.co.y = r * y / norm
            v.co = rot @ v.co + (start + end) * 0.5 - origin

    def ends(ob):
        zmax = max(v.co.z for v in ob.data.vertices)
        axis = ob.rotation_quaternion @ Vector((0, 0, zmax * ob.scale.z))
        return ob.location - axis, ob.location + axis

    foot, top = ends(root)
    radius = max(v.co.x for v in root.data.vertices) * root.scale.x
    add(foot, top, radius, radius * 1.027)
    for ob in limbs:
        a, b = ends(ob)
        # Each branch runs into the core to keep the union watertight.
        add(a - (b - a).normalized() * 0.21, b, radius * 0.667, 0.332, arm=True)
    g = bpy.data.meshes.new("Fork mould")
    bm.to_mesh(g)
    bm.free()
    g.materials.append(material("plaster"))
    mould = place("Tree mould", g, origin)
    fuse = mould.modifiers.new("Merge bearings", "REMESH")
    fuse.mode = "VOXEL"
    fuse.voxel_size = 0.052
    fuse.use_smooth_shade = True
    fair = mould.modifiers.new("Continuous plaster", "SMOOTH")
    fair.factor = 0.72
    fair.iterations = 85
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(mould.evaluated_get(graph))
    mesh.name = "Tapered fork"
    bpy.data.objects.remove(mould, do_unlink=True)
    assert len(mesh.vertices) > 3000
    return mesh


def fork_meshes(ridge, spring, fork_run, fork_reach, fork_girder):
    post = branch(
        "Trial post", (0, 0, 0), (0, 0, spring + 0.57), 0.849, 0.871, "plaster"
    )
    limbs = []
    for sign in (-1, 1):
        for x, y, h in [
            (sign * fork_run, 0, ridge),
            (0, sign * fork_reach, fork_girder),
        ]:
            limbs.append(
                branch("Trial arm", (0, 0, spring), (x, y, h), 0.61, 0.408, "plaster")
            )
    fork = cast_fork(post, limbs)
    # Extend the same plaster surface to the lower level without a joint
    # at the height of the absent slab.
    full = fork.copy()
    for v in full.vertices:
        if v.co.z < spring - 1.26:
            v.co.z -= gallery_court.DROP * (1 - max(v.co.z, 0) / (spring - 1.26))
    full.update()
    for ob in [post, *limbs]:
        bpy.data.objects.remove(ob, do_unlink=True)
    return fork, full


def tree_skin():
    # T05, L01 and the long mezzanine pan show branches reaching both
    # sides of the boat. Trial a single line of forks under the ridge,
    # retaining the recorded transverse axes. Only the central pair span the lower hall.
    mid = objs["boat_spine"].location
    for i in range(7, 18):
        for j in (0, 1):
            key = f"column_{i}_{j}"
            for n in (key, *(f"{key}_branch_{k}" for k in range(4))):
                if n in objs:
                    objs[n].hide_render = objs[n].hide_viewport = True
    # Share equal castings but keep a separate mould for the long valley
    # support. Archived USDs can have identical bearings at every column.
    moulds = {}
    for i in range(7, 18, 2):
        x = parts[f"column_{i}_0"]["pos"][0]
        if recorded_ridge:
            anchor = parts[f"column_{i}_0"]
            assert abs(anchor["pos"][1] - mid.y) < 0.001
            assert abs(anchor["size"][0] - timber_court.RADIUS) < 0.001
        if recorded_court:
            foot = round(anchor["pos"][2] - anchor["size"][1], 3)
        else:
            foot = 0 if i in (7, 9, 15, 17) else -gallery_court.DROP
        profile = fork_profiles[i]
        if profile not in moulds:
            moulds[profile] = fork_meshes(mid.z, *profile)
        fork, full = moulds[profile]
        place("Tree casting", full if foot < 0 else fork, (x, mid.y, 0))
        branch(
            "Tree foot",
            (x, mid.y, foot),
            (x, mid.y, foot + 0.249),
            0.86,
            0.86,
            rail_finish,
        )


tree_skin()

# The oblique sight line in the March 31 pan passes through the gap
# between E and F. Transform each machine as a single assembly.
section = "Studio · Cross aisle"


def kiosk_sign():
    # C10 and F06. Green square above two vertical labels, with
    # the smaller English line reading from top to bottom.
    white = simple("Directory ivory", (0.884, 0.912, 0.895), 0.442, 0.023, 0.875)
    simple("Kiosk green", (0.182, 0.479, 0.039), 0.451, 0.084, 0.663)
    simple("Kiosk black", (0.013, 0.014, 0.019), 0.372, 0.15)
    src = objs["island_5_totem"]
    pos = src.location
    objs["island_5_totem_face"].hide_viewport = objs[
        "island_5_totem_face"
    ].hide_render = True
    block(
        "Kiosk face", pos + Vector((0, -0.087, 0)), (0.572, 0.014, 2.451), "Kiosk black"
    )
    block(
        "Kiosk shoe",
        pos + Vector((0, 0, -1.219)),
        (0.611, 0.183, 0.058),
        "Graphite metal",
    )
    block(
        "Kiosk symbol",
        pos + Vector((0, -0.097, 0.964)),
        (0.39, 0.005, 0.39),
        "Kiosk green",
    )

    def label(text, x, z, size, angle=0):
        curve = bpy.data.curves.new("Vertical legend", "FONT")
        curve.font = font
        curve.body = text
        curve.align_x = curve.align_y = "CENTER"
        curve.size = size
        curve.resolution_u = 5
        curve.materials.append(white)
        ob = place("Kiosk legend", curve, pos + Vector((x, -0.104, z)))
        ob.rotation_quaternion = Quaternion((1, 0, 0), pi / 2) @ Quaternion(Z, angle)

    for i, c in enumerate("自助值机"):
        label(c, 0.074, 0.568 - i * 0.247, 0.551)
    label("Self Check-in", -0.118, 0.185, 0.348, -pi / 2)
    for a in (-1, 1):
        foot = pos + Vector((a * 0.083, -0.105, 0.819))
        branch(
            "Kiosk symbol head",
            foot + Vector((0, 0.001, 0.244)),
            foot + Vector((0, -0.003, 0.244)),
            0.024,
            0.024,
            "Directory ivory",
        )
        block(
            "Kiosk symbol torso",
            foot + Vector((0, 0, 0.141)),
            (0.066, 0.003, 0.122),
            "Directory ivory",
        )
        for b in (-1, 1):
            block(
                "Kiosk symbol leg",
                foot + Vector((0.018 * b, 0, 0.041)),
                (0.023, 0.003, 0.093),
                "Directory ivory",
            )
    block(
        "Kiosk symbol screen",
        pos + Vector((0.006, -0.105, 0.932)),
        (0.051, 0.004, 0.117),
        "Directory ivory",
    )
    block(
        "Kiosk symbol stand",
        pos + Vector((0.006, -0.105, 0.843)),
        (0.012, 0.004, 0.062),
        "Directory ivory",
    )


kiosk_sign()


def pot_spray(variant):
    # V07: sparse red spathes above broad glossy leaves. Use several
    # independent silhouettes so that the changing parallax reads in profile.
    vertices, faces, ids = [], [], []
    for k in range(45):
        flower = k >= 34
        a = 2.39996 * k + 0.448 * variant
        radial = Vector((cos(a), sin(a), 0))
        side = Vector((-sin(a), cos(a), 0))
        length = (0.112 if flower else 0.239) * (1 + 0.19 * cos(k * 17 + variant))
        width = length * (0.394 if flower else 0.302)
        z = (0.227 if flower else 0.134) + 0.056 * sin(k * 2.21 + variant)
        root = radial * (0.069 + 0.062 * cos(k + variant)) + Vector((0, 0, z))
        # Join the flower to the actual start of the curved blade.
        stem = root.xy.to_3d() * 0.452

        def stalk(base, tip, radius, shade, axis=side):
            cross = (tip - base).normalized().cross(axis).normalized()
            i = len(vertices)
            for point in (base, tip):
                for m in range(5):
                    theta = 2 * pi * m / 5
                    vertices.append(
                        point + radius * (axis * cos(theta) + cross * sin(theta))
                    )
            for m in range(5):
                b = i + (m + 1) % 5
                faces.append((i + m, b, b + 5, i + m + 5))
                ids.append(shade)

        tip = root - radial * length * 0.176
        stalk(stem, tip, 0.0037 if flower else 0.0027, 0)
        if flower:
            stalk(tip, tip + radial * 0.032 + Vector((0, 0, 0.071)), 0.0033, 5)
        for j in range(10):
            t = j / 9
            section = root + radial * length * (t - 0.176) + side * (0.01 * sin(4 * t))
            section.z += length * (0.911 * t - (0.361 if flower else 1.376) * t**2)
            half = 0.001 + width * sin(pi * t**0.72) ** 0.69
            ring = len(vertices)
            for lane in (-1, -0.5, 0, 0.5, 1):
                dy = half * (0.322 * abs(lane) + lane * 0.23 * cos(a) - 0.117 * lane**2)
                vertices.append(section + side * (lane * half) + Vector((0, 0, dy)))
            if j:
                for q in range(ring, ring + 4):
                    faces.append((q - 5, q, q + 1, q - 4))
                    ids.append(3 + k % 2 if flower else k % 3)
    mesh = bpy.data.meshes.new("Potted anthurium")
    mesh.from_pydata(vertices, [], faces)
    for key in (
        "Leaf blade 1",
        "Leaf blade 4",
        "Leaf blade 0",
        "Rose",
        "Crimson",
        "Spadix",
    ):
        mesh.materials.append(material(key))
    for poly, index in zip(mesh.polygons, ids, strict=True):
        poly.material_index = index
        poly.use_smooth = True
    mesh.update()
    return mesh


simple("Spadix", (0.73, 0.478, 0.076), 0.473)
simple("Crimson", (0.279, 0.008, 0.031), 0.36)
simple("Rose", (0.512, 0.021, 0.083), 0.371)
sprays = [pot_spray(n) for n in range(5)]


def aisle_kiosks():
    row = Quaternion(Z, -1.072)
    for name, p in parts.items():
        if recorded_bays or not name.startswith(("island_4_kiosk_", "island_5_kiosk_")):
            continue
        i = int(name.rsplit("_", 1)[-1])
        k = int(name[7])
        if (k == 5 and i < 4) or (k == 4 and i >= 4):
            continue
        base = Vector(parts[f"island_{k}_kiosk_base_{i}"]["pos"])
        base.z = 0
        idx = i - 4 if k == 5 else 7 - i
        centre = Vector((fx + 15.42, 46.73, 0))
        target = centre + row @ Vector(((idx - 3.5) * 1.334, 0, 0))
        ob = objs[name]
        ob.location = target + row @ (Vector(p["pos"]) - base)
        ob.rotation_quaternion = row @ Quaternion(p["quat"])
        if "kiosk_base_" not in name:
            continue
        pot = target + row @ Vector((-0.646, -0.104, 0))
        potted_flowers(pot, idx)
    for i in range(4):
        pot = Vector((fx - 16.183, fy + 0.7185 - 1.461 * i, 0))
        potted_flowers(pot, i + 1)


def potted_flowers(pot, idx):
    branch("Planter", pot, pot + Vector((0, 0, 0.401)), 0.138, 0.179, "Porcelain")
    branch(
        "Planter lip",
        pot + Vector((0, 0, 0.393)),
        pot + Vector((0, 0, 0.42)),
        0.187,
        0.187,
        "Pearl",
    )
    sprig = place("Flower pot", sprays[idx % 5], pot + Vector((0, 0, 0.408)))
    sprig.rotation_quaternion = Quaternion(Z, idx * 2.11)
    sprig.scale = (1, 1, 0.94 + 0.115 * cos(idx * 1.27))


aisle_kiosks()


def check_in_shell():
    # C08 / C10. Loft the broad base, narrow heel, reader shelf and
    # canted display as a continuous moulding. Local front faces -Y.
    profiles = (
        # Height, half width, front, back, section exponent.
        (0.006, 0.272, -0.295, 0.361, 2.45),
        (0.014, 0.282, -0.307, 0.369, 2.45),
        (0.031, 0.285, -0.309, 0.368, 2.45),
        (0.090, 0.27, -0.277, 0.353, 2.5),
        (0.22, 0.236, -0.203, 0.323, 2.62),
        (0.38, 0.206, -0.157, 0.299, 2.88),
        (0.48, 0.201, -0.148, 0.282, 3.35),
        (0.58, 0.204, -0.167, 0.266, 3.66),
        (0.69, 0.218, -0.216, 0.249, 4.4),
        (0.795, 0.237, -0.277, 0.232, 5.6),
        (0.844, 0.244, -0.293, 0.229, 6),
        (0.883, 0.248, -0.298, 0.224, 6),
        (0.903, 0.249, -0.289, 0.221, 6),
        (0.923, 0.249, -0.269, 0.221, 6),
        (0.967, 0.246, -0.137, 0.212, 6),
        (0.982, 0.246, -0.123, 0.21, 6),
        (1.45, 0.24, 0.034, 0.306, 5.6),
        (1.515, 0.239, 0.056, 0.31, 5.4),
        (1.545, 0.234, 0.071, 0.303, 5.2),
        (1.572, 0.221, 0.102, 0.289, 4.5),
        (1.588, 0.2, 0.151, 0.261, 3.7),
        (1.593, 0.161, 0.188, 0.234, 3.2),
    )
    verts, faces = [], []
    n = 64
    for j, (z, w, front, back, exponent) in enumerate(profiles):
        for i in range(n):
            t = i * 2 * pi / n
            c, s = cos(t), sin(t)
            norm = (abs(c) ** exponent + abs(s) ** exponent) ** (-1 / exponent)
            verts.append(
                (w * c * norm, (back + front + (back - front) * s * norm) / 2, z)
            )
            if j:
                a = (j - 1) * n + i
                b = (j - 1) * n + (i + 1) % n
                faces.append((a, b, b + n, a + n))
    faces.extend([tuple(reversed(range(n))), tuple(range(len(verts) - n, len(verts)))])
    mesh = bpy.data.meshes.new("Self check-in · formed case")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material("Warm solid surface"))
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = len(polygon.vertices) == 4
    return mesh


def fit_kiosks():
    shell = check_in_shell()
    displays = {}
    pitch = -0.324
    # Hide the original casings before placing the screens. Interleaving
    # the two steps would make power states depend on USD traversal order.
    stations = []
    for name in parts:
        if name.startswith("island_") and "_kiosk_" in name:
            objs[name].hide_render = True
            if "_kiosk_base_" in name:
                stations.append(name)
    active = []
    for name in stations:
        src = objs[name]
        i = int(name.rsplit("_", 1)[1])
        q = src.rotation_quaternion.copy()
        foot = Vector((src.location.x, src.location.y, 0))
        place("Self check-in", shell, foot).rotation_quaternion = q

        def detail(label, xyz, dims, finish, angle=0, *, foot=foot, q=q):
            ob = block(label, foot + q @ Vector(xyz), dims, finish)
            ob.rotation_quaternion = q @ Quaternion((1, 0, 0), angle)

        detail("Rear door", (0, 0.261, 1.198), (0.36, 0.013, 0.438), "Porcelain", -0.2)
        for k in range(4):
            detail(
                "Louvre",
                (0, 0.292 + k * 0.0024, 1.307 + k * 0.012),
                (0.203, 0.007, 0.004),
                "Silver edge",
                -0.2,
            )
        detail(
            "Printer slit",
            (0, -0.27, 0.766),
            (0.212, 0.016, 0.018),
            "Kiosk glass",
            0.52,
        )
        detail(
            "Boarding card slot",
            (0, -0.298, 0.852),
            (0.126, 0.009, 0.009),
            "Kiosk glass",
        )
        detail(
            "Reader",
            (-0.088, -0.209, 0.949),
            (0.166, 0.012, 0.104),
            "Kiosk glass",
            -1.253,
        )
        detail(
            "ID surround",
            (0.102, -0.207, 0.949),
            (0.118, 0.013, 0.092),
            "Silver edge",
            -1.253,
        )
        detail(
            "ID glass",
            (0.102, -0.208, 0.956),
            (0.102, 0.009, 0.08),
            "Kiosk glass",
            -1.253,
        )
        detail(
            "Screen housing",
            (0, -0.038, 1.247),
            (0.41, 0.035, 0.51),
            "Kiosk glass",
            pitch,
        )
        # Reuse the recorded bilingual check-in UI on the powered units.
        # Keep a local material override so neighbouring displays are untouched.
        if i % 4 in (0, 1):
            panel = objs[name.replace("_base_", "_screen_")]
            panel.hide_render = False
            active.append(panel)
            panel.location = foot + q @ Vector((0, -0.059, 1.254))
            panel.rotation_quaternion = q @ Quaternion((1, 0, 0), pitch)
            panel.scale = (0.742, 0.71, 1.097)
            slot = panel.material_slots[0]
            original = slot.material
            if original not in displays:
                displays[original] = original.copy()
                inputs = displays[original].node_tree.nodes["Principled BSDF"].inputs
                inputs["Emission Strength"].default_value *= 0.192
                inputs["Roughness"].default_value = 0.099
            slot.link = "OBJECT"
            slot.material = displays[original]
        detail(
            "Scanner eye", (0, 0.019, 1.47), (0.029, 0.007, 0.009), "Silver edge", pitch
        )
    assert active and all(not ob.hide_render for ob in active)


simple("Kiosk glass", (0.011, 0.016, 0.021), 0.071, 0.13)
settings_of("Kiosk glass")["Coat Weight"].default_value = 0.52
settings_of("Kiosk glass")["Coat Roughness"].default_value = 0.055
simple("Warm solid surface", (0.845, 0.839, 0.822), 0.237, 0.016)
fit_kiosks()


# Directional pavement visible in the near right foreground of the 12.5 s
# lateral shot. Approximate the run only along the observed cross aisle.
def floor_guides():
    # Darker brushed strips cross the reflected E sign in the CNS pan.
    simple("Brushed guide", (0.131, 0.135, 0.142), 0.391, 0.61)
    rail = profile(
        "Raised strip",
        [(-0.013, 0.0004), (0.013, 0.0004), (0.009, 0.005), (-0.009, 0.005)],
        0.281,
        "Brushed guide",
    )
    for i in range(69):
        for j in range(5):
            guide = place(
                "Guide rib", rail, (fx - 16.55 + 0.3 * i, 32.53 + 0.056 * j, 0.001)
            )
            guide.rotation_quaternion = Quaternion(Z, pi / 2)


floor_guides()
# A second line of daylight enters from the opposite clerestory.
# Reproduce its spill without turning the passenger-facing signs into lamps.
for k in range(6):
    xx = fx + 36 * k
    softbox(
        "Glazing bounce",
        (xx, 29.4, 11.61),
        (0, 0.44, -0.84),
        (31.96, 9.2),
        698,
        (0.854, 0.955, 1),
    )
    softbox(
        "Reflected daylight",
        (xx, 26.8, 1.02),
        (0, 0.21, 1),
        (31, 22.18),
        1550,
        (1.0, 0.943, 0.844),
    )
    softbox(
        "Spine daylight",
        (xx, 73.95, 15.72),
        (0, -0.41, -0.83),
        (32.46, 8.78),
        529,
        (0.93, 0.948, 1),
    )


# L04, H02. The doors sit below the visible grid. Horizontal framing and
# canopy brackets outside the glazing interrupt the sky from oblique angles.
section = "Studio · Landside"


def landside_silhouette():
    # V10 / V12: repetitive low gables visible through the doors. Only
    # their projected outlines are known. Keep the far side out of the
    # terminal circulation model and leave the sky open above the ridge.
    simple("Distant cladding", (0.585, 0.677, 0.747), 0.43, 0.11)
    simple("Distant glazing", (0.21, 0.316, 0.39), 0.343, 0.234)
    for bay in range(-12, 13):
        x = 14.0 * bay
        block("Far parapet", (x, -62.9, 0.731), (14, 0.55, 1.526), "Distant cladding")
        block("Far glazing", (x, -63.1, 2.704), (14, 0.216, 2.455), "Distant glazing")
        for side in (-1, 1):
            a = Vector((x, -59.7, 6.32))
            b = Vector((x + side * 7, -59.7, 3.85))
            top = block(
                "Far canopy",
                (a + b) / 2,
                ((a - b).length, 8.32, 0.18),
                "Distant cladding",
            )
            top.rotation_quaternion = Quaternion((0, 1, 0), side * atan2(2.47, 7))
            branch(
                "Far canopy lip",
                a + Vector((0, 4.16, 0)),
                b + Vector((0, 4.16, 0)),
                0.118,
                0.118,
                "Silver edge",
            )
        for j in range(5):
            block(
                "Far post",
                (x - 7 + 2.8 * j, -62.78, 2.753),
                (0.173, 0.194, 2.649),
                "Distant cladding",
            )
        block("Far beam", (x, -58, 3.912), (14, 0.432, 0.321), "Distant cladding")
        block("Far support", (x - 7, -57.95, 1.965), (0.411, 0.428, 3.93), "Pearl")


landside_silhouette()


def curtain_wall():
    # Keep the recorded 3 m pitch. The inherited mullions were half a
    # pitch away from the built-up mullions, doubling the verticals.
    for name, ob in objs.items():
        if name.startswith("facade_mullion_"):
            ob.hide_render = True
    for x in range(-144, 145, 12):
        for y in (-5.86, -18.54):
            block("Canopy strut", (x, y, 7.013), (0.495, 0.495, 14.076), "plaster")
            for side in (-1, 1):
                branch(
                    "Canopy web",
                    (x, y, 11.713),
                    (x + side * 2.231, y, 14.038),
                    0.155,
                    0.128,
                    "Pearl",
                )
            block("Canopy beam", (x, y, 14.211), (12, 0.57, 0.53), "Porcelain")
        block("External canopy", (x, -11.84, 14.52), (12, 22.9, 0.229), "Porcelain")
        for y in (-1.63, -21.517):
            block("Outer lintel", (x, y, 13.882), (12, 0.375, 0.534), "Silver edge")
        block("Road edge", (x, -23.94, 0.815), (12, 0.318, 1.81), "Porcelain")
        block("Outer railing", (x, -23.94, 1.86), (12, 0.093, 0.092), "Silver edge")
        for t in range(4):
            xx = x + (t - 1.5) * 3
            block("Transom fin", (xx, 0.21, 7.243), (0.165, 0.488, 13.088), "Pearl")
            block(
                "Transom cap", (xx, 0.467, 7.243), (0.181, 0.025, 13.088), "Silver edge"
            )
            for z in (2.301, 4.625, 6.973, 9.133, 10.724, 12.23, 13.51):
                block("Transom", (xx, 0.162, z), (3, 0.326, 0.178), "Pearl")
                block(
                    "Transom seal",
                    (xx, 0.163, z - 0.104),
                    (3, 0.167, 0.028),
                    "Shadow line",
                )
    # Avoid applying the tinted curtain wall twice at the sliding
    # doors. Give the additional outer pane its own thin glazing.
    for key, trans in (("Entry pane", 0.956), ("Landside pane", 0.744)):
        pane = material("glass").copy()
        pane.name = key
        cache[key] = pane
        for node in pane.node_tree.nodes:
            if node.type == "BSDF_TRANSPARENT":
                node.inputs[0].default_value = (0.985 * trans, trans, trans, 1)
    slot = objs["facade_landside"].material_slots[0]
    slot.link = "OBJECT"
    slot.material = cache["Landside pane"]
    # H09: glass sliding leaves under a wide head, seen again from
    # inside in V10. Retain the door axes recorded in the layout.
    for name, part in parts.items():
        if not (name.startswith("entrance_") and part["class"] == "door"):
            continue
        objs[name].hide_render = True
        x = part["pos"][0]
        half = part["size"][0] * 2.88
        for sign in (-1, 1):
            dx = x + sign * half
            block("Porch cheek", (dx, -2.14, 1.835), (0.064, 4.05, 3.67), "Entry pane")
            block("Porch end", (dx, -4.212, 1.819), (0.258, 0.325, 3.674), "Pearl")
            for dy in (-1.54, -2.887):
                block(
                    "Side stile", (dx, dy, 1.817), (0.132, 0.124, 3.634), "Silver edge"
                )
        block(
            "Entrance canopy",
            (x, -2.171, 3.884),
            (2 * half + 0.588, 5.033, 0.404),
            "Porcelain",
        )
        for face in (0.53, -4.21):
            block(
                "Door head", (x, face, 3.487), (2 * half + 0.183, 0.433, 0.399), "Pearl"
            )
            block(
                "Sliding track",
                (x, face, 3.278),
                (2 * half, 0.316, 0.101),
                "Graphite metal",
            )
            for j in range(9):
                dx = x + half * (j / 4 - 1)
                block(
                    "Porch stile",
                    (dx, face, 1.636),
                    (0.074, 0.109, 3.272),
                    "Silver edge",
                )
                if j == 8:
                    continue
                if face < 0:
                    block(
                        "Door glass",
                        (dx + half / 8, face, 1.635),
                        (half / 4 - 0.075, 0.024, 3.17),
                        "Entry pane",
                    )
                block(
                    "Kick plate",
                    (dx + half / 8, face, 0.099),
                    (half / 4 - 0.067, 0.059, 0.177),
                    "Silver edge",
                )
            block(
                "Porch panel", (x, face, 3.897), (5.684, 0.551, 0.634), "Graphite metal"
            )
            for j in range(8):
                dx = x + (j - 3.5) * 0.585
                block(
                    "Panel stroke",
                    (dx, face + (-0.279 if face < 0 else 0.279), 3.887),
                    (0.397, 0.021, 0.147),
                    "Pearl",
                )
    # F05. The band changes direction behind the first visible drum.
    # F03/F04 look up from the other side. A soffit closes the back of
    # the glazing above this part of the gallery. The return angle and
    # exact extent of this raised edge are provisional.
    simple("Clerestory return", (0.791, 0.914, 1.0), 0.38, 0.0, 1.631)
    face = gallery_edge - gallery_step
    # Inferred from F04/F05, not measured: three runs front -> edge -> back
    # -> north clear the aisle pier and keep the F05 bend.
    back = face + 0.75
    front = aisle_axis - 1.35
    edge = aisle_axis + 2.45
    bend = gallery_bend - 3.0
    end = aisle_seat - 2.25
    assert back + 0.15 < aisle_axis - aisle_radius
    assert back < front < edge
    assert end < aisle_seat - aisle_radius
    assert back - 0.613 > face
    top = low - 0.101
    sill = top - 0.95
    transom = sill + 0.43 * (top - sill)
    datum = 10.385  # shared lower datum of parapet and closure

    def upper_window(start, stop, count, backing=False):
        # Daylight: only the last run keeps an emissive backing. The others
        # let the real sky show through the panes.
        direction = Vector(stop) - Vector(start)
        angle = atan2(-direction.x, direction.y)
        step = direction.length / count
        for i in range(count):
            pt = Vector(start) + direction * ((i + 0.5) / count)

            def bar(label, dx, dy, z, w, span, d, key, pt=pt):
                centre = Vector((pt.x, pt.y, z)) + Quaternion(Z, angle) @ Vector(
                    (dx, dy, 0)
                )
                block(label, centre, (w, span, d), key, angle)

            bar(
                "Upper parapet",
                0,
                0,
                (datum + sill) / 2,
                0.173,
                step,
                sill - datum,
                "Pearl",
            )
            if backing:
                bar(
                    "Light beyond",
                    -0.136,
                    0,
                    (sill + top) / 2,
                    0.048,
                    step,
                    top - sill,
                    "Clerestory return",
                )
            bar(
                "High pane",
                0,
                0,
                (sill + top) / 2,
                0.048,
                step,
                top - sill,
                "Entry pane",
            )
            bar("Glazing crown", 0, 0, low, 0.221, step, 0.207, "Pearl")
            for delta in (-0.5 * step, 0):
                bar(
                    "High mullion",
                    0.069,
                    delta,
                    (sill + top) / 2,
                    0.134,
                    0.076,
                    top - sill,
                    "Silver edge",
                )
            for z in (sill, transom, top):
                bar("High lintel", 0.064, 0, z, 0.112, step, 0.067, "Silver edge")

    upper_window((front, 0), (edge, bend), 15)
    upper_window((edge, bend), (back, end), 4)
    upper_window((back, end), (back, 79.92), 6, backing=True)
    # Round cover posts hide the joints at both direction changes.
    for x, y in ((edge, bend), (back, end)):
        branch(
            "Corner cover post",
            (x, y, datum),
            (x, y, top + 0.1),
            0.124,
            0.124,
            "Pearl",
        )
    plan = [(back, 0), (front, 0), (edge, bend), (back, end)]
    pts = [(x, y, z) for z in (datum + 0.005, datum + 0.255) for x, y in plan]
    slab = bpy.data.meshes.new("Upper gallery closure")
    slab.from_pydata(
        pts,
        [],
        [(3, 2, 1, 0), (4, 5, 6, 7)]
        + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)],
    )
    slab.materials.append(material("ceiling"))
    slab.update()
    place("Gallery soffit return", slab, (0, 0, 0))
    block(
        "West gallery header",
        (back - 0.27, end / 2, 10.524),
        (0.686, end, 0.312),
        "Pearl",
    )
    # F05. The side gallery continues to the return facing the island.
    # The original gallery has a fascia at x=-112. The front edge
    # steps back here, exposing the window band above the guard.
    start = gallery_bend + 0.03
    length = (fy + 40.02 - start) / 4
    # F04 shows a dimmer upper reveal and a line across the
    # clerestory. Model depth behind the pane so the head shades
    # the glazing as the viewer approaches the gallery.
    simple("Diffuse gallery glass", (0.78, 0.832, 0.815), 0.62, 0, 0.51)
    for stop in (start, start + 4 * length):
        block(
            "Gallery jamb", (face - 1.839, stop, 10.423), (2.135, 0.113, 2.258), "Pearl"
        )
    for k in range(4):
        y = start + (k + 0.5) * length
        left = gallery_base["pos"][0] + gallery_base["size"][0]
        block(
            "Gallery return",
            ((left + face) / 2, y, 7.82),
            (face - left, length, 0.658),
            "Porcelain",
        )
        block(
            "Gallery joint",
            (face + 0.025, y, 7.524),
            (0.128, length, 0.158),
            "Shadow line",
        )
        block("Gallery face", (face + 0.016, y, 7.948), (0.156, length, 0.69), "Pearl")
        block("Gallery screen", (face, y, 8.711), (0.035, length, 1.12), "glass")
        block("Gallery rail", (face, y, 9.292), (0.066, length, 0.064), "Silver edge")
        block(
            "Gallery lining",
            (fx - 29.813, y, 4.352),
            (0.21, length, 8.664),
            "Porcelain",
        )
        block(
            "Vent crown",
            ((face + fx - 29.68) / 2, y, 11.861),
            (face - fx + 29.68, length, 0.611),
            "Porcelain",
        )
        block(
            "Exhaust",
            (face + 0.019, y, 11.742),
            (0.025, length - 0.067, 0.268),
            "Shadow line",
        )
        for j in range(7):
            block(
                "Frame clip",
                (face + 0.034, y - length / 2 + 0.034 + length * j / 7, 8.724),
                (0.054, 0.052, 1.12),
                "Silver edge",
            )
        # Reveal behind the glass. Its radiance approximates the
        # bright upper windows in F04, which are not directly surveyed.
        block(
            "Window return light",
            (face - 2.882, y, 10.425),
            (0.04, length, 2.211),
            "Diffuse gallery glass",
        )
        for z in (9.287, 11.55):
            block(
                "Window recess", (face - 1.807, y, z), (2.197, length, 0.087), "Pearl"
            )
        block(
            "Window transom",
            (face - 0.754, y, 10.071),
            (0.122, length, 0.059),
            "Silver edge",
        )
        for j in range(2):
            block(
                "Rear mullion",
                (face - 2.754, y - length / 2 + length * j / 2, 10.424),
                (0.198, 0.153, 2.25),
                "Pearl",
            )
        block("Window", (face - 0.796, y, 10.425), (0.036, length, 2.211), "Entry pane")
        for j in range(4):
            block(
                "Window support",
                (face - 0.771, y - length / 2 + 0.041 + length * j / 4, 10.427),
                (0.102, 0.071, 2.259),
                "Pearl",
            )
        for j in (-1, 1):
            block(
                "Wall light",
                (fx - 24.13, y + j * length * 0.25, 7.248),
                (2.814, 0.089, 0.044),
                "Opal glass",
            )
    # Pale closed bays behind the low soffit in F04. Retain the original
    # glass behind the lining. The use of these rooms is unknown.
    for name, part in parts.items():
        if not name.startswith("west_gallery_window_") or part["pos"][1] > fy + 22:
            continue
        bx, by, bz = part["pos"]
        block(
            "Pale lining",
            (bx + 0.041, by, bz),
            (0.032, part["size"][0] * 2 - 0.053, bz * 2 - 0.065),
            "Porcelain",
        )
        block(
            "Wall base",
            (bx + 0.066, by, 0.121),
            (0.052, part["size"][0] * 2 - 0.05, 0.235),
            "Silver edge",
        )
    # Gallery columns and feet use the recorded
    # west_gallery_pillar_* supports and skirts.
    # F05 trial: the Apron liner needs a glazed opening behind the high panes.
    west = face - 2.7
    return [
        (west, 0.22),
        (front - 0.2, 0.22),
        (edge - 0.2, bend),
        (back - 0.2, end),
        (west, end),
    ]


liner_slot = curtain_wall()


def roof_folds(slot):
    # Parallel oars in plan. The soffit rises toward the central timber light.
    # Fold heights are a model hypothesis from the F02/F04 and long-aisle views.
    front = apron_start
    candidates, bounds_planes = apron_spec["ridges"], apron_spec["limits"]
    section = apron_spec["datum"]
    cuts = apron_spec["cuts"]

    def surface(pos):
        def value(plane):
            a, b, c = plane
            return a * pos.x + b * pos.y + c

        return min(max(candidates, key=value), *bounds_planes, key=value)

    def rise(pos):
        a, b, c = surface(pos)
        return max(0, a * pos.x + b * pos.y + c) + roof_liner.offset(
            pos.x, section, pos.y, apron_spec.get("transition")
        )

    def liner_normals(mesh, matrix):
        # F07 at 224.5 s. The hip in the folded substrate showed up as a
        # sharp diagonal highlight. Average the pitch across the underside
        # only. Keep hard reveal edges, exact clearances and column seats.
        to_local = matrix.to_3x3().transposed()
        r = 3.94
        readings = (-2.41, 0, 2.41)
        normals = [(0.0, 0.0, 0.0)] * len(mesh.loops)
        cache_per_vertex = {}

        def normal(i):
            p = matrix @ mesh.vertices[i].co

            def z(x, y):
                return rise(p + Vector((x, y, 0)))

            a = sum(z(r, t) - z(-r, t) for t in readings) / (6 * r)
            b = sum(z(t, r) - z(t, -r) for t in readings) / (6 * r)
            return (to_local @ Vector((a, b, -1))).normalized()

        for f in mesh.polygons:
            if f.normal.z > -0.36:
                continue
            f.use_smooth = True
            for k in f.loop_indices:
                i = mesh.loops[k].vertex_index
                if i not in cache_per_vertex:
                    cache_per_vertex[i] = normal(i)
                normals[k] = cache_per_vertex[i]
        mesh.normals_split_custom_set(normals)
        mesh.update()

    bpy.context.view_layer.update()
    roof = list(bpy.data.collections["Studio · Roof lights"].objects)
    roof.append(bpy.data.objects["Liner return"])
    assert len(well_stations) == 13
    sockets = sum(len(posts) for _, posts in well_stations.values())
    assert sum(o.name.startswith("Well socket") for o in roof) == sockets
    assert sum(o.name.startswith("Crown bar") for o in roof) == 13 + sockets
    assert sum(o.name.split(".")[0] == "Roof light" for o in bpy.data.objects) == 13
    for ob in roof:
        matrix = ob.matrix_world.copy()
        inverse = matrix.inverted()
        if ob.name.startswith("Bay support"):
            # These supports have already been cut to the local soffit.
            continue
        bounds = [matrix @ Vector(v) for v in ob.bound_box]
        if max(p.y for p in bounds) < front and (
            not section
            or min(p.x for p in bounds) > section[1]
            or max(p.x for p in bounds) < -section[1]
        ):
            continue
        mesh = ob.data.copy() if ob.data.users > 1 else ob.data
        ob.data = mesh
        if ob.name.startswith(
            (
                "Apron liner",
                "Apron bead",
                "Apron seam",
                "Expansion joint",
                "Track lip",
                "Folded cheek",
                "Liner return",
                "Reveal",
                # All three members must follow the same roof folds.
                # A straight blade chord otherwise cuts into its bent rails.
                "Daylight baffle",
                "Well rafter",
                "Mullion",
                "Rim",
                "Clerestory glass",
                "Crown bar",
                "Well upper",
                "Recess",
                "Shadow",
                "Folded edge",
                "Gasket",
            )
        ):
            bm = bmesh.new()
            bm.from_mesh(mesh)
            planes = cuts
            if ob.name.startswith("Apron liner"):
                # Sample the transition at the same spacing on adjacent panels.
                planes = (
                    cuts
                    + [(1, 0, -i) for i in range(-148, 149, 3)]
                    + [(0, 1, -i) for i in range(39, 80, 2)]
                )
            slot_planes = []
            if (
                ob.name.startswith("Apron liner")
                and max(p.x for p in bounds) > min(x for x, _ in slot)
                and min(p.x for p in bounds) < max(x for x, _ in slot)
                and max(p.y for p in bounds) > min(y for _, y in slot)
                and min(p.y for p in bounds) < max(y for _, y in slot)
            ):
                slot_planes = roof_liner.inward_planes(slot)
            for a, b, c in planes + slot_planes:
                offsets = [a * p.x + b * p.y + c for p in bounds]
                if min(offsets) < -1e-5 and max(offsets) > 1e-5:
                    n = Vector((a, b, 0))
                    bmesh.ops.bisect_plane(
                        bm,
                        geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                        dist=1e-6,
                        plane_co=inverse @ (-n * c / n.length_squared),
                        plane_no=(matrix.to_3x3().transposed() @ n).normalized(),
                    )
            if slot_planes:
                # Same continuous liner: only the faces inside the slot get glass.
                mesh.materials.append(material("Entry pane"))
                index = len(mesh.materials) - 1
                for f in bm.faces:
                    p = matrix @ f.calc_center_median()
                    if all(a * p.x + b * p.y + c >= -1e-5 for a, b, c in slot_planes):
                        f.material_index = index
            bm.to_mesh(mesh)
            bm.free()
        for v in mesh.vertices:
            pos = matrix @ v.co
            pos.z += rise(pos)
            v.co = inverse @ pos
        mesh.update()
        if ob.name.startswith("Apron liner"):
            liner_normals(mesh, matrix)
    for ob in bpy.data.objects:
        if ob.type == "LIGHT" and ob.name.startswith("Oar daylight"):
            h = rise(ob.location)
            if h == 0:
                continue
            a, b, _ = surface(ob.location)
            ob.location.z += h
            ob.rotation_quaternion = Vector((a, b, -1)).to_track_quat("-Z", "Y")

    # Keep the court clear. The short pier returns to the island,
    # with a collar following the two local pitches of the liner.
    top = low + rise(rear_axis)
    # A recorded f_tail_pier is already drawn via parts; don't draw it twice.
    if "f_tail_pier" not in parts:
        branch(
            "Tail pier",
            rear_axis,
            rear_axis + Vector((0, 0, top + 0.216)),
            tail_radius,
            tail_radius,
            "plaster",
        )
    a, b, _ = surface(rear_axis)
    normal = Vector((-a, -b, 1)).normalized()
    seat = rear_axis + Vector((0, 0, top))
    branch(
        "Tail capital",
        seat - normal * 0.057,
        seat + normal * 0.023,
        tail_radius + 0.030,
        tail_radius + 0.030,
        "Shadow reveal",
    )
    branch(
        "Tail bearing",
        seat - normal * 0.019,
        seat + normal * 0.044,
        tail_radius + 0.063,
        tail_radius + 0.063,
        "Silver edge",
    )
    liner_transition()
    # T03 / C05. A shallow metal strip continues the neck of each well
    # to the outer springing. No continuous light source along this strip.
    for x in well_stations:
        start = Vector((x, 80.048, low + rise(Vector((x, 80.048, 0)))))
        finish = rim(x, False)
        v = finish - start
        q = Quaternion((1, 0, 0), atan2(v.z, v.y))
        for shift, height, width, depth, finish_key in [
            (0, -0.013, 0.259, 0.037, "Plaster return"),
            (-0.133, -0.012, 0.018, 0.029, "Silver edge"),
            (0.133, -0.012, 0.018, 0.029, "Silver edge"),
            (0, -0.037, 0.05, 0.014, "Shadow reveal"),
        ]:
            centre = (start + finish) * 0.5 + q @ Vector((shift, 0, height))
            member = block(
                "Spring trim", centre, (width, v.length - 0.04, depth), finish_key
            )
            member.rotation_quaternion = q


def liner_transition():
    # The 124 s shot shows a continuous soffit terminating at the
    # scalloped timber canopy. Follow the actual opening rather than the
    # rectangular edge of the low apron. Match the hips of roof_folds.
    panels = timber_court.returns(parts, legacy=not recorded_ridge)
    # Already in world coordinates. Adding these before roof_folds doubles the slope.
    tracks = data.get("court_tracks")
    if tracks is None:
        tracks = roof_liner.court_tracks(apron_spec, panels)
    for rows in tracks:
        folded_cheek(rows)
    for rear, panel in enumerate(panels):
        vertices = []
        faces = []
        labels = []
        outer = panel["outer"]
        for i, (x, h, edge, level, lip) in enumerate(panel["rows"]):
            vertices.extend(
                [
                    (x, outer, h),
                    (x, edge, level),
                    (x, edge, lip),
                    (x, outer, h + 0.23),
                ]
            )
            if i:
                for j in range(4):
                    a = 4 * (i - 1) + j
                    b = 4 * (i - 1) + (j + 1) % 4
                    quad = (a, b, b + 4, a + 4)
                    faces.append(tuple(reversed(quad)) if rear else quad)
                    labels.append(1 if j == 1 else 0)
        g = bpy.data.meshes.new("Soffit at boat")
        g.from_pydata(vertices, [], faces)
        for key in ("ceiling", "Pearl"):
            g.materials.append(material(key))
        for f, idx in zip(g.polygons, labels, strict=True):
            f.material_index = idx
        g.update()
        place("Return along boat", g, (0, 0, 0))
        if "clerestory" in panel:
            import clerestory_blender

            clerestory_blender.fit(scene, panel["clerestory"])


# Intermediate supports seen against the E and D counters in the lateral pan.
# Their spacing follows the existing oar grid. Locations remain provisional.
section = "Studio · Roof lights"
carrier = roof_liner.enquiry_support(parts)
for i in range(-4, 5, 2):
    x = i * 18
    # The V11-V12 traverse shows no pier crossing the intermediate
    # throat. The mirrored position by the facade is still provisional.
    y = 5.6 if abs(x) == 36 else bay_line
    height = low + (
        apron_pitch * (y - apron_start) + 1.356 if y > apron_start else 0.015
    )
    if i == 0 and carrier:
        start, end, radius = carrier["mast"]
        x, y, _ = start
        branch("Bay support", start, end, radius, radius, "plaster")
    else:
        branch("Bay support", (x, y, 0), (x, y, height), 0.547, 0.547, "plaster")
    branch("Bay support shoe", (x, y, 0.014), (x, y, 0.324), 0.572, 0.572, rail_finish)
roof_folds(liner_slot)


# H03/H04/H05, T05 and the CNS mezzanine shot at 126 s. The departures
# deck bridges openings under the timber canopy. Dimensions are estimated
# from the grid. The USD deck is also the contact surface for Go1.
section = "Studio · Light court"
simple("Well floor", (0.433, 0.417, 0.38), 0.265)
simple("Lift bronze", (0.134, 0.166, 0.164), 0.279, 0.61)
simple("Handrail rubber", (0.036, 0.043, 0.049), 0.316)
simple("Gallery wash", (0.965, 0.882, 0.725), 0.51, 0, 2.1)


# T05 and the high oblique clip show long strips of warm paving in the
# lower gallery. Keep the entire pattern in world coordinates.
def gallery_stone():
    mat = cache["Well floor"]
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    p = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    bs = settings_of("Well floor")
    tile = nodes.new("ShaderNodeTexBrick")
    tile.offset = 0.5
    for key, value in (
        ("Scale", 1),
        ("Brick Width", 2.41),
        ("Row Height", 0.691),
        ("Mortar Size", 0.0056),
        ("Mortar Smooth", 0.36),
        ("Color1", (0.409, 0.239, 0.112, 1)),
        ("Color2", (0.586, 0.393, 0.219, 1)),
        ("Mortar", (0.217, 0.153, 0.091, 1)),
    ):
        tile.inputs[key].default_value = value
    link(p, tile.inputs["Vector"])
    link(tile.outputs["Color"], bs["Base Color"])
    bs["Coat Weight"].default_value = 0.264
    bs["Coat Roughness"].default_value = 0.19
    n = nodes.new("ShaderNodeBump")
    n.inputs["Distance"].default_value = 0.00052
    n.inputs["Strength"].default_value = 0.253
    link(tile.outputs["Fac"], n.inputs["Height"])
    link(n.outputs[0], bs["Normal"])


def far_glazing():
    # In T05 and CNS at 126 s there is a two-tier glazed end over a
    # shaded lower level. Preserve the floor datum at the end piers.
    west = objs["wall_west_rear"]
    west.location.z = 1.997
    west.scale.z = 1.997 / 9
    block("Upper west glazing", (-150.06, 116, 10.97), (0.053, 44, 14.1), "glass")
    for y in range(95, 139, 3):
        block("Sill post", (-149.944, y, 11.006), (0.163, 0.119, 14.036), rail_finish)
    for z in (4.05, 5.33, 6.41, 8.01, 9.54, 11.13, 12.72, 14.21, 15.92, 17.92):
        block("Horizontal cap", (-149.946, 116, z), (0.153, 43.93, 0.086), rail_finish)
    # T05, T08, L01 and the TVBS turn show two separate rows of
    # windows. Shade the top lights with a return over the lower panes.
    east = objs["wall_east"]
    sill = 1.667
    east.scale.z = sill / (2 * parts["wall_east"]["size"][2])
    east.location.z = sill / 2
    block(
        "Lower vision panel",
        (149.905, 69, (sill + 5.64) / 2),
        (0.029, 138, 5.64 - sill),
        "glass",
    )
    for y in range(1, 138, 3):
        block(
            "Intermediate mullion",
            (149.87, y, (sill + 5.64) / 2),
            (0.114, 0.104, 5.64 - sill),
            "Silver edge",
        )
    for z in (1.672, 3.638):
        block("Lower cap", (149.795, 69, z), (0.157, 138, 0.091), rail_finish)
    for z, top in ((6.49, 9.252), (11.755, 16.721)):
        block(
            "Gallery fascia",
            (139.54, 69, (z + top) / 2),
            (0.787, 138, top - z),
            "Porcelain",
        )
        block("Window soffit", (144.884, 69, z + 0.234), (9.902, 138, 0.467), "plaster")
        block(
            "Window shadow",
            (139.114, 69, z + 0.079),
            (0.073, 138, 0.161),
            "Shadow reveal",
        )
        block("Window sill", (144.884, 69, top - 0.103), (9.902, 138, 0.205), "Pearl")
    for y in range(1, 138, 3):
        block("Window stile", (139.608, y, 10.503), (0.26, 0.132, 2.503), "Silver edge")
    for i in range(10):
        y = 132.8 - i * 14.4
        block("End gallery pier", (138.563, y, 8.82), (1.163, 0.897, 17.64), "plaster")
        block(
            "End wall shoe", (138.563, y, 0.189), (1.246, 0.984, 0.378), "Silver edge"
        )

    def west_rail():
        for y in range(95, 139, 9):
            xx = -143.7
            block("Atrium lintel", (xx, y, 4.137), (0.846, 8.993, 0.472), "Porcelain")
            block(
                "Board joint",
                (xx + 0.431, y, 4.032),
                (0.021, 8.99, 0.048),
                "Shadow line",
            )
            block("Lower window", (xx, y, 2.224), (0.031, 8.973, 3.338), "glass")
            for offset in (-2.232, 0, 2.232):
                block(
                    "Lower mullion",
                    (xx, y + offset, 2.133),
                    (0.166, 0.092, 3.631),
                    "Silver edge",
                )

    west_rail()
    for side in (-1, 1):
        for i in range(5):
            yy = 96.1 + i * 9.02
            block(
                "Exterior canopy pier",
                (side * 156, yy, 7.69),
                (0.46, 0.466, 15.38),
                "plaster",
            )
            block(
                "Perimeter sunshade",
                (side * 156, yy, 15.72),
                (12.4, 9.016, 0.645),
                "Pearl",
            )


def landing(cx, y, d, flight, drop):
    # Return the sloping handrail into each landing. The previously
    # unconnected ends showed up against the white floor on the reverse cut.
    for yy, z, direction in ((y, 0, -d), (y + d * flight, -drop, d)):
        block(
            "Landing plate",
            (cx, yy + direction * 0.536, z + 0.009),
            (1.392, 1.103, 0.029),
            "Silver edge",
        )
        for i in range(11):
            block(
                "Comb joint",
                (cx, yy + direction * (0.033 + 0.021 * i), z + 0.025),
                (1.181, 0.007, 0.004),
                "Graphite metal",
            )
        for sx in (-0.651, 0.651):
            px = cx + sx
            block(
                "Return side",
                (px, yy + direction * 0.317, z + 0.429),
                (0.064, 0.644, 0.843),
                "Lift glazing",
            )
            block(
                "Return skirt",
                (px, yy + direction * 0.407, z + 0.13),
                (0.182, 0.824, 0.237),
                "Silver edge",
            )
            block(
                "Return rail",
                (px, yy + direction * 0.292, z + 0.963),
                (0.091, 0.618, 0.061),
                "Handrail rubber",
            )
            last = Vector((px, yy + direction * 0.6, z + 0.963))
            for j in range(1, 13):
                a = j * pi / 12
                point = Vector(
                    (
                        px,
                        yy + direction * (0.6 + 0.356 * sin(a)),
                        z + 0.607 + 0.356 * cos(a),
                    )
                )
                branch("Handrail return", last, point, 0.041, 0.041, "Handrail rubber")
                last = point


def lower_fronts():
    # H14. The dark glazing below the balcony has a visible second plane.
    simple("Lower tinted bay", (0.084, 0.152, 0.223), 0.33, 0.12, 0.352)
    simple("Lower warm bay", (0.364, 0.291, 0.205), 0.39, 0.15, 0.474)
    simple("Lower opal", (0.897, 0.886, 0.822), 0.4, 0.06, 0.721)
    for side in (-1, 1):
        y = 104 + side * 16.32
        for j in range(-9, 10):
            x = j * 9.38
            block(
                "Shop backing",
                (x, y + side * 1.143, -3.519),
                (9.374, 0.24, 5.417),
                "Lower tinted bay" if j % 3 else "Lower warm bay",
            )
            for n in range(-2, 3):
                block(
                    "Lower bay post",
                    (x + 1.87 * n, y + side * 0.963, -4.014),
                    (0.102, 0.093, 4.1),
                    "Lift bronze",
                )
                block(
                    "Lower bay light",
                    (x + 1.87 * n, y + side * 0.883, -2.185),
                    (1.56, 0.033, 0.165),
                    "Lower opal",
                )
            block("Downstand", (x, y, -1.374), (9.374, 0.63, 1.113), "Porcelain")
            block(
                "Shadow slot",
                (x, y - 0.321 * side, -1.733),
                (9.374, 0.028, 0.126),
                "Graphite metal",
            )
            block(
                "Strip lens",
                (x, y - 0.344 * side, -1.869),
                (8.979, 0.048, 0.043),
                "Gallery wash",
            )
            block("Lower pane", (x, y, -3.98), (9.376, 0.038, 4.134), "glass")
            for index in range(-2, 3):
                block(
                    "Lower bar",
                    (x + index * 1.872, y, -4.017),
                    (0.078, 0.114, 4.181),
                    "Silver edge",
                )
            block("Spandrel base", (x, y, -5.992), (9.363, 0.19, 0.423), "Lift bronze")
            if j % 2 == 0:
                softbox(
                    "Indirect retail",
                    (x, y - 0.994 * side, -1.133),
                    (0, -side * 0.13, -1),
                    (8.64, 3.82),
                    228,
                    (1, 0.798, 0.609),
                )


gallery_stone()
far_glazing()
lower_fronts()


def safety_glass():
    # Glass is a thin pane with steel channels. Keep the diagonal glimpse
    # through the other side of the shaft.
    g = material("glass").copy()
    g.name = "Blue green laminated glass"
    for node in g.node_tree.nodes:
        if node.type == "BSDF_TRANSPARENT":
            node.inputs[0].default_value = (0.888, 0.974, 0.978, 1)
        elif node.type == "LAYER_WEIGHT":
            node.inputs["Blend"].default_value = 0.249
    cache["Lift glazing"] = g
    # H03, G07 and the turn across the lift at 12.5 s. The pale tint
    # scatters a little incident light. Other curtain walls stay clear.
    pane = g.copy()
    pane.name = "Shaft laminate"
    nodes = pane.node_tree.nodes
    link = pane.node_tree.links.new
    trans = next(n for n in nodes if n.type == "BSDF_TRANSPARENT")
    fres = next(n for n in nodes if n.type == "LAYER_WEIGHT")
    ref = (
        next(n for n in nodes if n.type == "MIX_SHADER")
        .inputs[2]
        .links[0]
        .from_socket.node
    )
    output = next(n for n in nodes if n.type == "OUTPUT_MATERIAL").inputs[0]
    mix = nodes.new("ShaderNodeMixShader")
    bs = nodes.new("ShaderNodeBsdfDiffuse")
    bs.inputs[0].default_value = (0.495, 0.821, 0.741, 1)
    link(output.links[0].from_socket, mix.inputs[1])
    link(bs.outputs[0], mix.inputs[2])
    link(mix.outputs[0], output)
    trans.inputs[0].default_value = (0.925, 0.993, 0.976, 1)
    mix.inputs[0].default_value = 0.154
    fres.inputs["Blend"].default_value = 0.138
    ref.inputs["Roughness"].default_value = 0.079
    cache["Shaft laminate"] = pane


simple("Bronze rail", (0.374, 0.219, 0.117), 0.296, 0.75)


def bridge_guard(x, front, rear):
    # G08 and the EBC turn from 150 to 155 s. The bronze handrail turns
    # away from the path, below the glass edge. Width and pitch are estimates.
    side = 1 if x > 0 else -1
    run = rear - front
    pitch = run / 16
    for i in range(16):
        mid = front + (i + 0.5) * pitch
        block(
            "Clear balustrade",
            (x, mid, 0.683),
            (0.031, pitch - 0.011, 1.308),
            "Lift glazing",
        )
        block(
            "Guard shoe", (x, mid, 0.052), (0.064, pitch - 0.005, 0.097), "Silver edge"
        )
    inset = x - side * 0.098
    bend = 0.299
    for i in range(17):
        y = front + bend + i * (run - 2 * bend) / 16
        branch(
            "Turned rail post",
            (inset, y, 0.014),
            (inset, y, 0.897),
            0.019,
            0.019,
            "Bronze rail",
        )
        branch(
            "Rail ferrule",
            (inset, y, 0.003),
            (inset, y, 0.067),
            0.032,
            0.032,
            "Bronze rail",
        )
        branch(
            "Rail stay",
            (inset, y, 0.857),
            (inset - side * 0.074, y, 0.923),
            0.015,
            0.015,
            "Bronze rail",
        )
    rx = inset - side * 0.074
    for z, rad in ((0.301, 0.016), (0.937, 0.023)):
        branch(
            "Bronze tube",
            (rx, front + bend, z),
            (rx, rear - bend, z),
            rad,
            rad,
            "Bronze rail",
        )
        for end, direction in ((front, -1), (rear, 1)):
            if direction == 1 and "court_1_landing_nose" in parts:
                branch(
                    "Bronze tube",
                    (rx, end - bend, z),
                    (rx, end, z),
                    rad,
                    rad,
                    "Bronze rail",
                )
                continue
            last = (rx, end - direction * bend, z)
            for j in range(1, 17):
                a = pi * j / 32
                p = (
                    rx + side * bend * (1 - cos(a)),
                    end - direction * bend * (1 - sin(a)),
                    z,
                )
                branch("Rail bend", last, p, rad, rad, "Bronze rail")
                last = p
            branch(
                "Rail return",
                last,
                (rx + side * 1.069, end, z),
                rad,
                rad,
                "Bronze rail",
            )
    for end in (front, rear):
        if end == rear and "court_1_landing_nose" in parts:
            continue
        branch(
            "Rail end post",
            (rx + side * 1.042, end, 0.0),
            (rx + side * 1.042, end, 0.937),
            0.017,
            0.017,
            "Bronze rail",
        )


def balustrade(x, y, xx, yy, *, height=0):
    centre_bridge = (
        height == 0
        and abs(x - xx) < 0.001
        and x in (court.bays[1].right, court.bays[2].left)
    )
    if centre_bridge:
        if cambered_bridge:
            return  # Both landings and the sloping guard are recorded.
        assert yy > y
        # H05: the handrail continues across the solid landing. Read
        # its end from the recorded centre guard even on older layouts.
        key = "court_1_guard_1_bar_1" if x < 0 else "court_2_guard_0_bar_1"
        rail = parts.get(key)
        if rail:
            yy = rail["pos"][1] + rail["size"][1]
        bridge_guard(x, y, yy)
        return
    finish = "Silver edge"
    span = Vector((xx - x, yy - y, 0))
    steps = max(1, round(span.length / 1.44))
    rot = 0 if abs(xx - x) > 0.01 else pi / 2
    mid = Vector(((x + xx) / 2, (y + yy) / 2, height))
    for label, h, w, d, key in [
        ("Edge channel", 0.064, 0.094, 0.125, "Silver edge"),
        ("Glazed guard", 0.587, 0.022, 1.045, "glass"),
        ("Top rail", 1.132, 0.072, 0.059, finish),
        ("Middle rail", 0.356, 0.035, 0.024, finish),
    ]:
        block(label, mid + Vector((0, 0, h)), (span.length, w, d), key, rot)
    for i in range(steps + 1):
        a = Vector((x, y, height + 0.572)) + span * (i / steps)
        block("Stainless post", a, (0.047, 0.073, 1.137), finish, rot)


def lift_shaft(bay, y):
    # Read the width and head from the same shaft as the collision volume.
    x, w, head = bay.lift, bay.half_width, bay.head
    depth = gallery_court.DROP
    mid, height = (head - depth) / 2, head + depth
    for dx in (0.072 - w, w - 0.072):
        for dy in (-1.51, 1.51):
            block(
                "Lift stanchion",
                (x + dx, y + dy, mid),
                (0.132, 0.131, height),
                "Silver edge",
            )
        for dy in (-0.49, 0.49):
            block(
                "Car guide",
                (x + dx * 0.724, y + dy, mid),
                (0.102, 0.081, height - 0.056),
                "Lift bronze",
            )
        block(
            "Shaft side",
            (x + dx, y, mid),
            (0.04, 2.95, height - 0.011),
            "Shaft laminate",
        )
    for sign in (-1, 1):
        for dx in (-(w - 0.054) / 2, (w - 0.054) / 2):
            block(
                "Shaft front",
                (x + dx, y + sign * 1.525, mid),
                (w - 0.081, 0.035, height - 0.011),
                "Shaft laminate",
            )
        block(
            "Door joint",
            (x, y + sign * 1.527, mid),
            (0.042, 0.095, height - 0.03),
            "Silver edge",
        )
        for dx in (-0.89, 0.89):
            block(
                "Lift reveal",
                (x + dx, y + sign * 1.57, 1.344),
                (0.118, 0.164, 2.687),
                "Silver edge",
            )
        block(
            "Landing display",
            (x, y + sign * 1.588, 2.626),
            (1.828, 0.123, 0.241),
            "Graphite metal",
        )
    for h in gallery_court.crossbar_heights(head):
        for sign in (-1, 1):
            block(
                "Spandrel",
                (x, y + sign * 1.502, h),
                (2 * w, 0.143, 0.117),
                "Silver edge",
            )
            block(
                "Spandrel side",
                (x + sign * (w - 0.058), y, h),
                (0.143, 3.105, 0.117),
                "Silver edge",
            )
    block("Overrun", (x, y, head + 0.066), (2 * w + 0.038, 3.146, 0.141), "Lift bronze")
    for sign in (-1, 1):
        block(
            "Call plate",
            (x + sign * (w - 0.16), y - 1.574, 1.107),
            (0.121, 0.035, 0.274),
            "Lift bronze",
        )
        block(
            "Cab sill", (x, y + sign * 1.62, 0.022), (1.83, 0.331, 0.043), rail_finish
        )
        block(
            "Service spine",
            (x + sign * (w - 0.132), y, (2.43 + head - 0.125) / 2),
            (0.061, 0.521, head - 2.555),
            "Lift bronze",
        )
    block("Car ceiling", (x, y, 2.404), (2 * w - 0.50, 2.466, 0.151), "Pearl")
    block("Car floor", (x, y, 0.05), (2 * w - 0.48, 2.521, 0.109), "Lift bronze")
    block(
        "Car panel",
        (x, y + 0.974, 1.2),
        (min(1.924, 2 * w - 0.52), 0.057, 2.304),
        "Shaft laminate",
    )


def descent(x, y, direction, *, drop=gallery_court.DROP):
    # Double escalator from the top edge to the floor below.
    flight = drop * (gallery_court.RUN / gallery_court.DROP)
    n = round(drop / (gallery_court.DROP / 34))
    pitch = direction * atan2(drop, flight)
    for j in (-1, 1):
        cx = x + j * 0.821
        landing(cx, y, direction, flight, drop)
        block(
            "Escalator bed",
            (cx, y + direction * flight * 0.5, -drop * 0.5 - 0.279),
            (1.53, (flight**2 + drop**2) ** 0.5, 0.52),
            "Lift bronze",
        ).rotation_quaternion = Quaternion((1, 0, 0), -pitch)
        for i in range(n):
            block(
                "Cleated step",
                (
                    cx,
                    y + direction * flight * (i + 0.5) / n,
                    -drop * (i + 0.5) / n - 0.081,
                ),
                (1.204, flight / n + 0.002, 0.189),
                "Graphite metal",
            )
        for edge in (-0.651, 0.651):
            for key, offset, w, h in (
                ("Lift glazing", 0.417, 0.06, 1.012),
                ("Silver edge", 0.114, 0.187, 0.214),
                ("Handrail rubber", 0.963, 0.091, 0.061),
            ):
                ob = block(
                    "Inclined guard",
                    (cx + edge, y + direction * flight * 0.5, -drop * 0.5 + offset),
                    (w, (flight**2 + drop**2) ** 0.5, h),
                    key,
                )
                ob.rotation_quaternion = Quaternion((1, 0, 0), -pitch)


# Inner flights run parallel to the central tree row, in a notch cut into
# the front deck. Bay.stairs is the x of their upper end.


def bay_descent(bay, front):
    if not bay.outward:
        descent(bay.stairs, front, 1)
        return
    x, y = bay.stairs, front - gallery_court.NOTCH_DEPTH / 2
    before = set(bpy.data.objects.keys())
    descent(x, y, 1)
    # Build along +Y, then turn everything emitted, landings included, about
    # the centre of the upper edge so that +Y becomes outboard X.
    angle = -pi / 2 if x > 0 else pi / 2
    c, s = cos(angle), sin(angle)
    made = set(bpy.data.objects.keys()) - before
    turn = Quaternion((0, 0, 1), angle)
    for name in made:
        ob = bpy.data.objects[name]
        if ob.parent is not None and ob.parent.name in made:
            continue
        # matrix_basis is current without a depsgraph update. Compose the
        # location explicitly so the rotation is about (x, y).
        loc, rot, scale = ob.matrix_basis.decompose()
        dx, dy = loc.x - x, loc.y - y
        ob.rotation_mode = "QUATERNION"
        ob.location = (x + c * dx - s * dy, y + s * dx + c * dy, loc.z)
        ob.rotation_quaternion = turn @ rot
        ob.scale = scale


# Planting in the finished hall, visible from the retail mezzanine and
# in the side view of the F/E kiosks. Keep the landings and rail clear.
simple("Bark", (0.142, 0.079, 0.047), 0.714)
simple("Mulch", (0.061, 0.038, 0.022), 0.838)


def court_planter(x, y, width, seed):
    from random import Random

    rng = Random(seed)
    block("Planter foot", (x, y, 0.108), (width - 0.074, 1.276, 0.206), "Pearl")
    block("Enamel planter", (x, y, 0.294), (width, 1.39, 0.312), "Porcelain")
    block("Mulch", (x, y, 0.452), (width - 0.12, 1.28, 0.045), "Mulch")

    def shrub(c, h, r):
        ob = place("Foliage", rng.choice(leaf_meshes), c)
        ob.rotation_quaternion = Quaternion(Z, rng.uniform(-pi, pi))
        ob.scale = (r, r, h)

    for k in range(round(width * 4.0)):
        xx = x - width / 2 + (k + 0.5) / round(width * 4.0) * width
        shrub(
            (xx, y + rng.uniform(-0.419, 0.419), 0.468),
            rng.uniform(0.318, 0.7),
            rng.uniform(0.274, 0.628),
        )
    # Layered crowns with a rising leader and asymmetric laterals.
    for sign in (-1, 1):
        foot = Vector((x + sign * width * 0.341, y, 0.45))
        for i in range(3):
            elbow = foot + Vector(
                (
                    rng.uniform(-0.214, 0.214),
                    rng.uniform(-0.131, 0.131),
                    rng.uniform(0.347, 0.591),
                )
            )
            branch("Trunk", foot, elbow, 0.061 - i * 0.009, 0.045 - i * 0.007, "Bark")
            for j in range(3):
                theta = i * 0.73 + j * 2.161
                tip = elbow + Vector(
                    (0.4 * cos(theta), 0.347 * sin(theta), 0.171 + 0.128 * j)
                )
                branch("Lateral", elbow, tip, 0.026, 0.014, "Bark")
                shrub(tip, 0.276, rng.uniform(0.42, 0.753))
            foot = elbow
        shrub(foot + Vector((0, 0, 0.33)), 0.417, 0.569)


def finish_gardens():
    """Replace ellipsoid crowns in place, leaving USD anchors and extents editable."""
    from random import Random

    meshes = {}

    def spray(kind, finish, variant):
        key = (kind, finish, variant)
        if key in meshes:
            return meshes[key]
        rng = Random(f"{kind}/{variant}")
        mesh = bpy.data.meshes.new("Garden · " + kind)
        colour = data["materials"][finish]["rgb"]
        for j, gain in enumerate((0.49, 0.83, 1.17, 1.61)):
            name = f"Frond · {finish} · {j}"
            if name not in cache:
                # Thin leaf blades transmit some skylight through the crown.
                tint = tuple(min(1, gain * c) for c in colour)
                leaf = simple(name, tint, 0.486)
                tree = leaf.node_tree
                through = tree.nodes.new("ShaderNodeBsdfTranslucent")
                through.inputs["Color"].default_value = (*tint, 1)
                mix = tree.nodes.new("ShaderNodeMixShader")
                mix.inputs[0].default_value = 0.34
                tree.links.new(tree.nodes["Principled BSDF"].outputs[0], mix.inputs[1])
                tree.links.new(through.outputs[0], mix.inputs[2])
                tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs[0])
            mesh.materials.append(material(name))
        verts, faces, shades = [], [], []

        def blade(base, delta, side, lift, dye):
            start = len(verts)
            verts.append(base)
            for t, w in ((0.34, 0.81), (0.72, 1.0)):
                mid = base + delta * t + Vector((0, 0, lift * 4 * t * (1 - t)))
                verts.extend(
                    (mid + w * side, mid + Vector((0, 0, -0.028)), mid - w * side)
                )
            verts.append(base + delta)
            for indices in (
                (0, 2, 1),
                (0, 3, 2),
                (1, 2, 5, 4),
                (2, 3, 6, 5),
                (4, 5, 7),
                (5, 6, 7),
            ):
                faces.append(tuple(start + v for v in indices))
                shades.append(dye)

        count = {"fern": 71, "pine": 223, "bloom": 38}[kind]
        for i in range(count):
            theta = i * 2.39996 + rng.uniform(-0.11, 0.11)
            u = Vector((cos(theta), sin(theta), 0))
            v = Vector((-u.y, u.x, rng.uniform(-0.47, 0.47)))
            r = (i / count) ** 0.5
            top = (1 - r**2) ** 0.5
            tint = rng.choice((0, 1, 1, 2, 2, 3))
            if kind == "fern":
                blade(
                    Vector((0, 0, -0.67)),
                    u * r + Vector((0, 0, 1.78 * top - 0.035)),
                    v * rng.uniform(0.073, 0.164),
                    0.381 * r,
                    tint,
                )
                continue
            heart = r * u + Vector((0, 0, top * rng.uniform(0.33, 1.09) - 0.25))
            if kind == "pine":
                # Overlapping sprays with short needles at their tips.
                blade(heart * 0.19, heart * 0.81, v * 0.135, 0.082, max(0, tint - 1))
                for j in (-1, 0, 1):
                    blade(
                        heart * 0.84,
                        u * 0.182
                        + v * (0.094 * j)
                        + Vector((0, 0, rng.uniform(0.04, 0.31))),
                        v * 0.037,
                        0.04,
                        tint,
                    )
            else:
                for j in range(5):
                    a = theta + j * 2 * pi / 5
                    blade(
                        heart,
                        Vector((0.138 * cos(a), 0.138 * sin(a), 0.135)),
                        Vector((-sin(a), cos(a), 0.09)) * 0.07,
                        0.04,
                        tint,
                    )
        mesh.from_pydata(verts, [], faces)
        mesh.polygons.foreach_set("material_index", shades)
        mesh.update()
        meshes[key] = mesh
        return mesh

    for name, p in parts.items():
        if not name.startswith("garden_"):
            continue
        ob = objs[name]
        kind = name.split("_")[2]
        if kind in ("pine", "fern", "bloom"):
            ob.data = spray(kind, p["material"], int(name.split("_")[-1]) % 3)
            ob.scale = p["size"]
        elif kind == "rim":
            bevel = ob.modifiers.new("Enamel edge", "BEVEL")
            bevel.width = 0.024
            bevel.segments = 4
            ob.active_material = material("Porcelain")
        elif kind == "rock":
            ob.data = ob.data.copy()
            for pt in ob.data.vertices:
                x, y, z = pt.co
                pt.co *= 1 + 0.11 * sin(x * 16 + y * 9) * cos(z * 14 - x * 11)
            ob.data.update()


finish_gardens()

# Keep the recorded obstacle extents. Round only the edges of the reusable
# plastic sections, leaving both the handholds and floor contacts intact.
for name, ob in objs.items():
    if name.startswith("portable_"):
        trim = ob.modifiers.new("Moulded edge", "BEVEL")
        trim.width = min(0.016, min(parts[name]["size"]) * 0.28)
        trim.segments = 3


def bridge_arch(left, right, front, rear):
    # T05. A shallow arch below the horizontal deck. Leave the glass
    # above at one level, with a slim recessed frame on the lower edge.
    span = rear - front
    for lower in (False, True):
        verts = []
        faces = []
        margin = 0.025 if lower else 0.066
        for i, (t, z) in enumerate(gallery_court.soffit()):
            y = front + t * span
            hi = z + 0.012 if lower else -0.052
            lo = z - 0.081 if lower else z
            verts.extend(
                [
                    (left - margin, y, hi),
                    (right + margin, y, hi),
                    (right + margin, y, lo),
                    (left - margin, y, lo),
                ]
            )
            if i:
                for k in range(4):
                    a = 4 * (i - 1) + k
                    b = 4 * (i - 1) + (k + 1) % 4
                    faces.append((a, b, b + 4, a + 4))
        faces.extend([(3, 2, 1, 0), (256, 257, 258, 259)])
        g = bpy.data.meshes.new("Bridge soffit")
        g.from_pydata(verts, [], faces)
        g.materials.append(material("Graphite metal" if lower else "Porcelain"))
        g.update()
        place("Bridge haunch", g, (0, 0, 0))
    for sign in (-1, 1):
        y = (front + rear) * 0.5 + sign * (0.5 * span - 0.85)
        x = 0.5 * (left + right)
        branch("Bridge pier", (x, y, -6.21), (x, y, -2.57), 0.327, 0.39, "plaster")
        for dx in [-1, 1]:
            branch(
                "Bridge bearing",
                (x, y, -3.16),
                (
                    x + dx * min(1.476, (right - left) / 2 - 0.20),
                    y - 1.61 * sign,
                    -1.224,
                ),
                0.251,
                0.177,
                "plaster",
            )


# Estimate the far edge of the court from the two flanking displays
# in G07, checked against H14 and G08. Preserve the main bridge axis.
court = (
    gallery_court.recorded(parts)
    if recorded_court
    else gallery_court.plan(parts["boat_spine"]["pos"][1], fx)
)
court_rear = court.rear


def gallery_voids():
    source = parts["floor"]
    (x, y, _), (w, d, _) = source["pos"], source["size"]
    front, rear = court.front, court.rear
    spans = [(bay.left, bay.right) for bay in court.bays]
    if recorded_court:
        # Keep the actual floor meshes, including all bridge decks. The
        # higher-detail finish replaces only the recorded fixture proxies.
        for key, ob in objs.items():
            if key == "court_lower":
                ob.active_material = material("Well floor")
            elif key in ("court_end_0", "court_end_1", "court_wall_0", "court_wall_1"):
                # Keep the recorded envelope when the outer wells move.
                ob.active_material = material(
                    "Pearl" if key == "court_wall_0" else "Porcelain"
                )
            elif key.startswith("court_") and key.endswith("_notch_face"):
                # Recorded face of the stair notch. No second fascia is added.
                ob.active_material = material("Porcelain")
            elif cambered_bridge and key.startswith(
                (
                    "court_1_front_landing_",
                    "court_2_front_landing_",
                    "court_1_front_guard_",
                    "court_2_front_guard_",
                    "court_1_guard_1_",
                    "court_2_guard_0_",
                    "bridge_rail_",
                )
            ):
                if "pane" in key or "nose" in key:
                    ob.active_material = material("Lift glazing")
                elif "foot" in key:
                    ob.active_material = material("Silver edge")
                else:
                    ob.active_material = material("Bronze rail")
            elif key.startswith(("court_1_landing_", "court_2_landing_")):
                # The recorded return closes the three exposed edges.
                if key.endswith(("pane", "nose")):
                    ob.active_material = material("Lift glazing")
                else:
                    ob.active_material = material("Bronze rail")
            elif key.startswith("court_"):
                ob.hide_render = ob.hide_viewport = True
    else:
        objs["floor"].hide_render = objs["floor"].hide_viewport = True

    def deck(a, b, c, e):
        if recorded_court:
            return
        slab = block(
            "Departure slab",
            ((a + b) / 2, (c + e) / 2, -0.41),
            (b - a, e - c, 0.82),
            source["material"],
        )
        # Preserve the original continuous map across bridges. Identically
        # sized mirrored slabs can share a mesh until the UV origin changes.
        slab.data = slab.data.copy()
        tex = data["materials"][source["material"]]
        if tex["maps"]:
            u, v = tex["tiling"]
            for loop in slab.data.uv_layers.active.data:
                loop.uv.x += (slab.location.x - x) * u
                loop.uv.y += (slab.location.y - y) * v

    notches = sorted(bay.notch for bay in court.bays if bay.outward)
    if notches:
        # Recorded layouts already carry floor and floor_apron_lip_* meshes.
        lip = front - gallery_court.NOTCH_DEPTH
        deck(x - w, x + w, y - d, lip)
        edge_x = x - w
        for lo, hi in notches:
            deck(edge_x, lo, lip, front)
            edge_x = hi
        deck(edge_x, x + w, lip, front)
    else:
        deck(x - w, x + w, y - d, front)
    deck(x - w, x + w, rear, y + d)
    if not recorded_court:
        half = gallery_court.lower_half_span(court)
        axis = parts["boat_spine"]["pos"][1]
        block("Lower concourse", (x, axis, -6.317), (2 * half, 45, 0.214), "Well floor")
        block(
            "Lower gallery backdrop",
            (x, axis + 21.2, -3.5),
            (2 * half, 0.271, 5.51),
            "Porcelain",
        )
        block(
            "Lower gallery street",
            (x, axis - 20, -3.5),
            (2 * half, 0.271, 5.51),
            "Pearl",
        )
        for sign in (-1, 1):
            block(
                "End return",
                (sign * (half - gallery_court.RETURN_INSET), axis, -3.427),
                (0.293, 42, 5.593),
                "Porcelain",
            )
    left = x - w
    for bay_index, bay in enumerate(court.bays):
        a, b = bay.left, bay.right
        deck(left, a, front, rear)
        if left != x - w and not (cambered_bridge and bay_index == 2):
            bridge_arch(left, a, front, rear)
        left = b
        centre = (a + b) / 2
        for line in bay.guards(front, rear):
            balustrade(*line)
        for side in (a, b):
            if side not in (spans[0][0], spans[-1][1]):
                continue
            for shade, h, dz in (
                ("Porcelain", -0.452, 0.913),
                ("Graphite metal", -1.01, 0.19),
            ):
                block(
                    "Bridge face",
                    (side, (front + rear) / 2, h),
                    (0.167, rear - front, dz),
                    shade,
                )
        side = 1 if centre > 0 else -1
        outer = a == spans[0][0] or b == spans[-1][1]
        stairs_x = bay.stairs
        if outer:
            court_planter(
                side * (min(abs(a), abs(b)) + 1.74),
                front - 1.19,
                5.55,
                int(centre * 7.9) + 1363,
            )
        lift_shaft(bay, front + 1.505)
        bay_descent(bay, front)
        if bay.outward:
            notch_lo, notch_hi = bay.notch
            if not recorded_court:
                block(
                    "White fascia",
                    ((notch_lo + notch_hi) / 2, lip, -0.426),
                    (notch_hi - notch_lo, 0.126, 0.886),
                    "Porcelain",
                )
        for end, pos in enumerate((front, rear)):
            if recorded_court:
                edge = parts[f"court_{bay_index}_edge_{end}"]
                location = edge["pos"]
                dimensions = tuple(2 * v for v in edge["size"])
            else:
                lo, hi = a, b
                if bay.outward and end == 0:
                    lo, hi = (stairs_x, b) if stairs_x < 0 else (a, stairs_x)
                location = ((lo + hi) / 2, pos, -0.426)
                dimensions = (hi - lo, 0.126, 0.886)
            block("White fascia", location, dimensions, "Porcelain")
            underside = location[2] - dimensions[2] / 2
            block(
                "Dark reveal",
                (location[0], pos, underside - 0.10),
                (dimensions[0], 0.12, 0.203),
                "Graphite metal",
            )
        pier_count = 3 if outer else 2
        for j in range(pier_count):
            xx = a + (b - a) * (j + 0.5) / pier_count
            for pos in (front - 2.35, rear + 2.24):
                if (
                    bay.outward
                    and pos < front
                    and notch_lo - 0.41 < xx < notch_hi + 0.41
                ):
                    # This pier and its cove would pass through the flight.
                    continue
                branch(
                    "Lower pier",
                    (xx, pos, -6.21),
                    (xx, pos, -0.79),
                    0.409,
                    0.409,
                    "plaster",
                )
                block(
                    "Lower cove", (xx, pos, -1.056), (6.44, 0.18, 0.113), "Gallery wash"
                )
            block("Stone joint", (xx, 104, -6.208), (0.036, 38, 0.006), "Shadow reveal")
        softbox(
            "Reflected lower light",
            (centre, 103.4, -1.25),
            (0, 0, -1),
            (b - a - 1, 16),
            697,
            (1, 0.882, 0.703),
        )
    deck(left, x + w, front, rear)


safety_glass()
gallery_voids()

# H03 and G08. The central wall display spans about six times its
# height. Its lower edge follows the lintel, above the through passage.
display = objs["security_banner"]
banner_centre, banner_dims = portal["banner"]
display.scale.x *= banner_dims[0] / (2 * parts["security_banner"]["size"][0])
display.scale.z *= banner_dims[2] / (2 * parts["security_banner"]["size"][2])
display.location = banner_centre


def frame_banner():
    # Keep the original title proportions on the shorter LED surface.
    p = parts["security_banner"]
    mat = material(p["material"])
    tree = mat.node_tree
    tex = settings_of(p["material"])["Emission Color"].links[0].from_node
    uv = tree.nodes.new("ShaderNodeTexCoord")
    fit = tree.nodes.new("ShaderNodeVectorMath")
    fit.operation = "MULTIPLY_ADD"
    ratio = tex.image.size[0] / tex.image.size[1]
    sx = 0.681
    sy = sx * ratio / (banner_dims[0] / banner_dims[2])
    fit.inputs[1].default_value = (sx, sy, 1)
    fit.inputs[2].default_value = (0.5 - sx / 2, 0.5 - sy / 2, 0)
    tree.links.new(uv.outputs["UV"], fit.inputs[0])
    tree.links.new(fit.outputs[0], tex.inputs["Vector"])
    tex.extension = "EXTEND"
    pos = display.location
    for edge in (-1, 1):
        block(
            "Banner edge",
            (pos.x + edge * (banner_dims[0] / 2 + 0.048), pos.y, pos.z),
            (0.095, 0.345, banner_dims[2] + 0.15),
            "Graphite metal",
        )
        block(
            "Banner rail",
            (pos.x, pos.y, pos.z + edge * (banner_dims[2] / 2 + 0.036)),
            (banner_dims[0], 0.347, 0.073),
            "Graphite metal",
        )
        for i in range(3):
            block(
                "Banner cleat",
                (pos.x + edge * (1.25 + i * 3.74), pos.y + 0.497, pos.z - 0.876),
                (0.159, 0.83, 0.218),
                "Graphite metal",
            )


frame_banner()


def waves(mat, short=False):
    tree = mat.node_tree
    link = tree.links.new
    new = tree.nodes.new
    surface = tree.nodes["Principled BSDF"].inputs
    color = surface["Emission Color"].links[0].from_socket
    if short:
        fit = color.node.inputs["Vector"].links[0].from_node
        sx = 0.539
        sy = 1.53
        fit.inputs[1].default_value = (sx, sy, 1)
        fit.inputs[2].default_value = (0.5 - sx / 2, 0.5 - sy / 2, 0)

    def op(name, a, b=0.0):
        n = new("ShaderNodeMath")
        n.operation = name
        for i, v in enumerate((a, b)):
            if isinstance(v, float):
                n.inputs[i].default_value = v
            else:
                link(v, n.inputs[i])
        return n.outputs[0]

    uv = new("ShaderNodeSeparateXYZ")
    link(new("ShaderNodeTexCoord").outputs["Generated"], uv.inputs[0])
    u, v = uv.outputs[0], uv.outputs[2]
    for scale, offset, amp, bottom, tint in [
        (5.84, 0.14, 0.116, 0.223, (0.24, 0.691, 0.99, 1)),
        (5.97, -0.44, 0.106, 0.15, (0.024, 0.474, 0.97, 1)),
        (6.492, 0.551, 0.074, 0.087, (0.009, 0.229, 0.813, 1)),
    ]:
        y = op(
            "ADD",
            bottom,
            op(
                "MULTIPLY",
                amp,
                op("COSINE", op("ADD", offset, op("MULTIPLY", u, scale))),
            ),
        )
        n = new("ShaderNodeMixRGB")
        n.blend_type = "MULTIPLY"
        n.inputs[2].default_value = tint
        link(op("MULTIPLY", op("SUBTRACT", y, v), 22.0), n.inputs[0])
        link(color, n.inputs[1])
        color = n.outputs[0]
    link(color, surface["Emission Color"])
    link(color, surface["Base Color"])


def flank_panels():
    # H14, T08 and the G07 panorama. Twin displays partially cover
    # the face of the far slab. Programme content changed during rehearsals.
    compact = display.active_material.copy()
    waves(display.active_material)
    waves(compact, True)
    short = compact.node_tree.nodes["Principled BSDF"].inputs
    short["Emission Strength"].default_value *= 0.554
    short["Roughness"].default_value = 0.386
    for (px, y, mid), dims in portal["flanks"]:
        width = dims[0] + 0.118
        height = dims[2] + 0.131
        panel = display.copy()
        panel.name = "Bridge display"
        panel.data = display.data.copy()
        panel.active_material = compact
        panel.location = (px, y, mid)
        panel.dimensions = dims
        display.users_collection[0].objects.link(panel)
        block(
            "Display chassis",
            (px, y + 0.148, mid),
            (width, 0.117, height),
            "Graphite metal",
        )
        for edge in (-1, 1):
            block(
                "Display cheek",
                (px + edge * (width / 2 - 0.029), y, mid),
                (0.058, 0.178, height),
                "Pearl",
            )
            block(
                "Display cap",
                (px, y, mid + edge * ((height) / 2 - 0.033)),
                (width - 0.116, 0.178, 0.066),
                "Graphite metal",
            )
        for j in range(5):
            tx = px + (j - 2) * 2.184
            block(
                "Display post",
                (tx, court_rear - 0.062, 1.048),
                (0.085, 0.119, 2.102),
                "Silver edge",
            )
            for z in (0.331, 1.93):
                block(
                    "Display clip",
                    (tx, y + 0.241, z),
                    (0.096, 0.091, 0.13),
                    "Silver edge",
                )


flank_panels()


def passage_study():
    for name in portal["replace"]:
        if name != "security_banner":
            objs[name].hide_viewport = objs[name].hide_render = True
    simple("Frosted return", (0.165, 0.191, 0.186), 0.344, 0.25, 0.028)
    simple("Distant pane", (0.133, 0.167, 0.183), 0.321, 0.216, 0.039)
    simple("Passage diffuser", (0.941, 0.92, 0.843), 0.285, 0.112, 1.439)
    simple("Court horizon", (0.695, 0.848, 0.91), 0.266, 0.066, 1.63)
    for label, centre, dims, finish in portal["boxes"]:
        block(label, centre, dims, finish)
    for side, y in portal["lights"]:
        softbox(
            "Passage return",
            (banner_centre[0] + side * 6.72, y, 3.985),
            (-side, 0, -0.597),
            (2.26, 3.73),
            20.52,
            (0.984, 0.936, 0.838),
        )


passage_study()


section = "Studio · Ridge joinery"
simple("Oak spline", (0.428, 0.241, 0.109), 0.41, 0.128)
simple("Clevis", (0.275, 0.282, 0.266), 0.341, 0.671)
simple("Ridge timber", (0.277, 0.194, 0.111), 0.48, 0.119)


def tie(label, a, b, width, depth, key):
    # Local Y follows the span, keeping the seam up at the crest.
    start, end = Vector(a), Vector(b)
    v = end - start
    ob = block(label, (start + end) * 0.5, (width, v.length, depth), key)
    ob.rotation_quaternion = v.to_track_quat("Y", "Z")
    return ob


def ridge_frame():
    # T04. The golden ribs end on a narrower secondary rail with paired
    # struts returning to the central box beam. The glazing sits above it.
    mid = objs["boat_spine"].location
    recorded_bands = any(n.startswith("boat_band_") for n in parts)
    for name, (side, low, high) in timber_court.band_joints(parts).items():
        ob = objs[name]
        ob.data = ob.data.copy()
        for vertex in ob.data.vertices:
            if side * vertex.co.y > 0:
                vertex.co.y = low if vertex.co.z < 0 else high
        ob.data.update()
    inlay_finish = simple("Rib inlay", (0.403, 0.233, 0.107), 0.378, 0.207)
    coat = inlay_finish.node_tree.nodes["Principled BSDF"].inputs
    coat["Coat Weight"].default_value = 0.18
    coat["Coat Roughness"].default_value = 0.221
    # L01 and Xiang'an Fabu, November. The timber knees meet a lower
    # rail inside the batten, leaving the white glazing frame visible.
    # T04 / V05: secondary glazing bars run across the deep carriers,
    # with triangular webs above the lower chord. Pitch is estimated.
    roof = simple("Roof extrusion", (0.827, 0.819, 0.793), 0.335, 0.156)
    if roof_set:
        # Keep the recorded purlins and mullions as the geometry. Only the
        # finish is replaced, per object, so shared meshes stay untouched.
        pur = {i: objs[f"boat_purlin_{i + 68}"] for i in range(-68, 69)}
        cap = [objs[f"boat_mullion_{k}"] for k in range(29)]
        for ob in (*pur.values(), *cap):
            if not ob.data.materials:
                ob.data.materials.append(roof)
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = roof
        # Half bay = recorded cap rail spacing. Nodes sit on those rails.
        ys = sorted(ob.location.y for ob in cap)
        pitch = (ys[-1] - ys[0]) / (len(ys) - 1)
        # T04 / T13: the 1.006 m truss depth is a visual estimate.
        depth = 1.006
        reach = {}  # truss index -> whole half bays per side (even)
        for i in range(-68, 69, 4):
            half = parts[f"boat_purlin_{i + 68}"]["size"][1] * pur[i].scale.y
            reach[i] = int(half / pitch) // 2 * 2
            if reach[i] < 2:
                del reach[i]
                continue
            x, top = pur[i].location.x, pur[i].location.z
            low = top - depth
            n = reach[i]
            # Lower chord ends on the last low node, one bay inside the top.
            block(
                "Truss chord",
                (x, mid.y, low),
                (0.146, 2 * (n - 1) * pitch, 0.151),
                "Pearl",
            )
            for side in (-1, 1):
                for k in range(n):
                    z0, z1 = (top, low) if k % 2 == 0 else (low, top)
                    tie(
                        "Glazing brace",
                        (x, mid.y + side * k * pitch, z0),
                        (x, mid.y + side * (k + 1) * pitch, z1),
                        0.074,
                        0.088,
                        "Roof extrusion",
                    )
    else:
        for i in range(-68, 69):
            x = mid.x + i * timber_court.PURLIN_PITCH
            span = mid.y - rim(x, False).y
            block(
                "Purlin", (x, mid.y, 25.547), (0.099, span * 2, 0.168), "Roof extrusion"
            )
            if i % 4 or span < 2:
                continue
            block("Truss chord", (x, mid.y, 24.541), (0.146, span * 2, 0.151), "Pearl")
            bays = max(2, round(span / 1.75))
            for side in (-1, 1):
                for bay in range(bays):
                    a = mid.y + side * span * bay / bays
                    b = mid.y + side * span * (bay + 1) / bays
                    low, high = (24.541, 25.547) if bay % 2 else (25.547, 24.541)
                    tie(
                        "Glazing brace",
                        (x, a, low),
                        (x, b, high),
                        0.074,
                        0.088,
                        "Roof extrusion",
                    )
        for j in range(-14, 15):
            block(
                "Cap rail",
                (0, mid.y + j, 25.692),
                (250 * (1 - (j / 14.635) ** 2) ** 0.5, 0.083, 0.125),
                "Roof extrusion",
            )
    # In T13 the narrow trusses are tied by diagonals in plan.
    # Model a secondary grid on the glazing side of the white box beams.
    # Pitch and plate dimensions are visual estimates from T04 / T13.
    for j in (-10, -6, -2, 2, 6, 10):
        y = mid.y + j
        step = timber_court.PURLIN_PITCH
        if roof_set:
            # Chord only spans trusses whose lower chord reaches this line.
            seats = [i for i, n in reach.items() if abs(j) <= (n - 1) * pitch]
            if len(seats) < 2:
                continue
            lo, hi = min(seats), max(seats)
            top = pur[lo].location.z
            low = top - depth
            x0, x1 = pur[lo].location.x, pur[hi].location.x
            block(
                "Longitudinal chord",
                ((x0 + x1) / 2, y, low),
                (x1 - x0, 0.094, 0.108),
                "Roof extrusion",
            )
            for i in range(lo, hi):
                a, b = pur[i].location.x, pur[i + 1].location.x
                z0, z1 = (low, top) if i % 2 == 0 else (top, low)
                tie(
                    "Longitudinal web",
                    (a, y, z0),
                    (b, y, z1),
                    0.049,
                    0.057,
                    "Roof extrusion",
                )
            for i in seats:
                x = pur[i].location.x
                # Upper chord node to lower node: seats the chord on the truss.
                block(
                    "Truss post",
                    (x, y, (top + low) / 2),
                    (0.074, 0.074, depth),
                    "Pearl",
                )
                block("Truss node", (x, y, low), (0.327, 0.327, 0.205), "Pearl")
                for sign in (-1, 1):
                    if lo <= i + sign * 2 <= hi:
                        tie(
                            "Plan strap",
                            (x, y, low),
                            (
                                pur[i + sign * 2].location.x,
                                y - 2 * (1 if j > 0 else -1),
                                top,
                            ),
                            0.037,
                            0.044,
                            "Roof extrusion",
                        )
            continue
        full = int(125 * (1 - (j / 14.635) ** 2) ** 0.5 / step)
        block(
            "Longitudinal chord",
            (0, y, 24.541),
            (2 * full * step, 0.094, 0.108),
            "Roof extrusion",
        )
        for i in range(-full, full):
            x = i * step
            low, high = (24.541, 25.547) if i % 2 == 0 else (25.547, 24.541)
            tie(
                "Longitudinal web",
                (x, y, low),
                (x + step, y, high),
                0.049,
                0.057,
                "Roof extrusion",
            )
            if i % 4:
                continue
            block("Truss node", (x, y, 24.541), (0.327, 0.327, 0.205), "Pearl")
            for sign in (-1, 1):
                if abs(i + sign * 2) <= full:
                    tie(
                        "Plan strap",
                        (x, y, 24.541),
                        (x + sign * step * 2, y - 2 * (1 if j > 0 else -1), 25.547),
                        0.037,
                        0.044,
                        "Roof extrusion",
                    )
    # T04 shows the underside of beams crossing the longitudinal spine.
    # The white fork toes meet the primary girders at the six column axes.
    for i in range(7, 18, 2):
        x = parts[f"column_{i}_0"]["pos"][0]
        _, _, fork_reach, fork_girder = fork_profiles[i]
        if recorded_ridge:
            head = parts[f"boat_crosshead_{(i - 7) // 2}"]
            block("Crosshead", head["pos"], tuple(2 * v for v in head["size"]), "Pearl")
        else:
            width = mid.y - rim(x, False).y
            block(
                "Crosshead",
                (x, mid.y, fork_girder + 0.413),
                (0.885, width * 2, 1.066),
                "Pearl",
            )
        for side in (-1, 1):
            block(
                "Head shoe",
                (x, mid.y + side * fork_reach, fork_girder - 0.062),
                (0.941, 0.91, 0.254),
                "Porcelain",
            )
    for bank in ("a", "l"):
        last = None
        for i in range(301):
            name = f"boat_batten_{bank}_{i}_0"
            if name not in blade_spans:
                last = None
                continue
            ob = objs[name]
            foot, head = blade_spans[name]
            sign = 1 if head.y > mid.y else -1
            seat = head.lerp(foot, min(0.12, 0.674 / (head - foot).length))
            half_depth = parts[name]["size"][2] * ob.scale.z
            width = parts[name]["size"][0] * ob.scale.x
            lift = Vector((0, 0, timber_court.RAIL_CLEARANCE + half_depth))
            # New seats follow the rib normal; legacy seats stay world-vertical.
            seat += ob.rotation_quaternion @ lift if recorded_ridge else lift
            inlay = block(
                "Rib underside",
                ob.location
                + ob.rotation_quaternion @ Vector((0, 0, -half_depth - 0.0014)),
                (0.96 * width, (head - foot).length - 0.032, 0.005),
                "Rib inlay",
            )
            inlay.rotation_quaternion = ob.rotation_quaternion
            # Use the recorded connections. In the central bay the rail
            # now passes below the fork, while its hanger must clear it.
            if recorded_ridge:
                linked = f"boat_rail_{bank}_{i}" in parts
                braced = f"boat_frame_{bank}_{i}" in parts
            else:
                linked = last is not None and not any(
                    last.x < a < seat.x for a in fork_axes
                )
                braced = (i % 5 == 2 or fork_clearance(head.x) <= 1.19) and abs(
                    head.y - mid.y
                ) >= 1.36
            if linked and last is not None:
                ends = (last, seat)
                if recorded_ridge:
                    rail = f"boat_rail_{bank}_{i}"
                    axis = objs[rail].rotation_quaternion @ Vector(
                        (0, 0, parts[rail]["size"][1])
                    )
                    ends = sorted(
                        (objs[rail].location - axis, objs[rail].location + axis),
                        key=lambda p: p.x,
                    )
                tie("Glazing rail", *ends, 0.087, 0.128, "Ridge timber")
            last = seat
            if not braced:
                continue
            if recorded_ridge:
                # Keep the recorded knee attachment even on historical worlds.
                frame = f"boat_frame_{bank}_{i}"
                axis = objs[frame].rotation_quaternion @ Vector(
                    (0, 0, parts[frame]["size"][1])
                )
                # The root is whichever recorded end is nearest the ridge.
                root, seat = sorted(
                    (objs[frame].location - axis, objs[frame].location + axis),
                    key=lambda p: abs(p.y - mid.y),
                )
            else:
                root = (head.x, mid.y + sign * 0.537, mid.z - 0.246)
            tie("Ridge knee", root, seat, 0.181, 0.249, "Oak spline")
            block(
                "Bracket plate",
                (head.x, seat.y, seat.z - 0.081),
                (0.241, 0.331, 0.126),
                "Clevis",
            )
            block(
                "Heel shoe",
                (head.x, root[1] + sign * 0.086, root[2] - 0.041),
                (0.249, 0.391, 0.245),
                "Clevis",
            )
            if (
                not recorded_bands
                and i % 10 == 2
                and min(
                    abs(head.x - parts[f"column_{j}_0"]["pos"][0])
                    for j in range(7, 18, 2)
                )
                > 1.2
            ):
                tie(
                    "Glass carrier",
                    (head.x, mid.y, 24.18),
                    (head.x, foot.y, 24.18),
                    0.276,
                    0.505,
                    "Pearl",
                )
    for i in range(-12, 13):
        x = mid.x + i * 9.6
        # Avoid the two points where the longitudinal arms bear on
        # the box beam. Move the recess and its lenses as a unit.
        if abs(fork_clearance(x + 0.19) - fork_run) < 0.829:
            x += 2.358 if x > 0 else -2.358
        block(
            "Box beam joint",
            (x, mid.y, mid.z - 0.301),
            (0.033, 2 * parts["boat_spine"]["size"][1] - 0.018, 0.011),
            "Graphite metal",
        )
        block(
            "Spine recess",
            (x + 0.19, mid.y, mid.z - 0.312),
            (0.293, 0.379, 0.036),
            "Shadow reveal",
        )
        for y in (-0.093, 0, 0.093):
            block(
                "Recessed lens",
                (x + 0.19, mid.y + y, mid.z - 0.335),
                (0.093, 0.054, 0.018),
                "Gallery wash",
            )


ridge_frame()


section = "Studio · Island returns"


def stippled_glass():
    # G05. The lower half is opaque with a dotted transition to clear glass.
    # Position coordinates keep the pattern continuous around the bend.
    glass = simple("Printed glass", (0.666, 0.751, 0.737), 0.235, 0.073)
    tree = glass.node_tree
    new = tree.nodes.new
    link = tree.links.new
    point = new("ShaderNodeNewGeometry").outputs["Position"]
    vector = new("ShaderNodeSeparateXYZ")
    link(point, vector.inputs[0])
    z = vector.outputs["Z"]
    tex = new("ShaderNodeTexVoronoi")
    tex.inputs["Randomness"].default_value = 0.839
    tex.inputs["Scale"].default_value = 18.31
    link(point, tex.inputs["Vector"])

    def op(code, a, b):
        node = new("ShaderNodeMath")
        node.operation = code
        for k, v in enumerate((a, b)):
            if isinstance(v, float):
                node.inputs[k].default_value = v
            else:
                link(v, node.inputs[k])
        return node.outputs[0]

    dots = op("MULTIPLY", tex.outputs["Distance"], 1.08)
    ramp = op("ADD", dots, op("MULTIPLY", z, 0.797))
    area = op("LESS_THAN", ramp, 1.469)
    weight = new("ShaderNodeLayerWeight")
    weight.inputs["Blend"].default_value = 0.186
    factor = op("MAXIMUM", area, op("ADD", 0.034, weight.outputs["Fresnel"]))
    mix = new("ShaderNodeMixShader")
    window = new("ShaderNodeBsdfTransparent")
    window.inputs[0].default_value = (0.913, 0.959, 0.922, 1)
    link(factor, mix.inputs[0])
    link(window.outputs[0], mix.inputs[1])
    link(tree.nodes["Principled BSDF"].outputs[0], mix.inputs[2])
    link(mix.outputs[0], tree.nodes["Material Output"].inputs["Surface"])


def island_return(i):
    # Footprint taken from each existing tail. G05 and the lateral CNS
    # mezzanine shot constrain the silhouette, not the internal partitions.
    key = f"island_{i}_"
    x, y, _ = parts[key + "carpet_tail"]["pos"]
    cap = parts[key + "canopy_end_1"]
    top = cap["pos"][2] - cap["size"][1]
    radius, nose = tail_edge(i)
    step = tail_profile(i)[1]
    arc_end = 6 * step
    run = ramp_run(i)
    slope = run / LEGACY_RAMP_RUN
    # The shared CAD records the panes and already trims the belt,
    # backboard and bulkheads.
    recorded = key + "tail_glass_0" in parts
    flats = tail_flat(i)
    # exact strip() replaces these shared boxes; tail_side_ glass is reused.
    for label in parts if flats else ():
        if label.startswith(
            tuple(f"{key}tail_{kind}_" for kind in ("flat", "toe", "slope", "fill"))
        ):
            objs[label].hide_render = objs[label].hide_viewport = True
    for part in () if recorded else ("belt", "backboard", "bulkhead_e", "bulkhead_w"):
        name = key + part
        ob = objs[name]
        half = parts[name]["size"][1]
        end = ob.location.y + half
        # The rectangular bulkheads used to pierce the curved LED fascia.
        reach = abs(ob.location.x - x) + parts[name]["size"][0]
        limit = y + (radius**2 - reach**2) ** 0.5 - 0.224
        # TVBS 15.9 s and G05. The rear glass reveals columns across
        # the island. End the central screen with the last desk.
        # F has a separate lining behind the rear office.
        limit = min(limit, y + 0.414 if i == 5 else last_post(i) + 0.284)
        trim = max(0, end - limit)
        ob.location.y -= 0.5 * trim
        ob.scale.y *= 1 - trim / (2 * half)
        assert ob.location.y + half * ob.scale.y <= limit + 0.002

    # Each chord is straight. Shorter facets on the end lend the
    # handrail and printed glass a shared alignment through the turn.
    def pt(t, h=0):
        return Vector((x + radius * sin(t), y + radius * cos(t), h))

    def edge(label, a, b, z1, z2, key, width):
        v = b - a
        angle = atan2(v.y, v.x)
        return block(
            label,
            (a + b) * 0.5 + Vector(Z) * ((z1 + z2) * 0.5),
            (v.length + 0.002, width, z2 - z1),
            key,
            angle,
        )

    def strip(label, a, b, h0, h1, key, depth):
        v = (b - a).normalized()
        n = Vector((-v.y, v.x, 0)) * depth * 0.5
        verts = []
        for f in (n, -n):
            verts.extend(
                [
                    a + f + Vector(Z) * 0.068,
                    b + f + Vector(Z) * 0.068,
                    b + f + Vector(Z) * h1,
                    a + f + Vector(Z) * h0,
                ]
            )
        faces = [
            (3, 2, 1, 0),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ]
        m = bpy.data.meshes.new(label)
        m.from_pydata(verts, [], faces)
        m.materials.append(material(key))
        place(label, m, (0, 0, 0))

    if recorded:
        glass = material("Printed glass")
        for k in range(12):
            ob = objs[f"{key}tail_glass_{k}"]
            if not ob.data.materials:
                ob.data.materials.append(glass)
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = glass
            ob.hide_render = False
            ob.hide_viewport = False

    # Keep a passage to the last belt at each end.
    for j in range(-6, 7):
        a = pt(j * step)
        block(
            "Tail post",
            a + Vector(Z) * (top / 2),
            (0.051, 0.055, top),
            "Graphite metal",
            -j * step,
        )
        if j == 6:
            continue
        b = pt((j + 1) * step)
        if j == -1:
            # L07 shows a break in the screen near the end. Its handedness
            # and the door type are provisional, pending a rear view of F.
            if not recorded:
                edge("Portal transom", a, b, 2.514, top - 0.036, "Printed glass", 0.016)
            edge("Door head", a, b, 2.479, 2.529, "Graphite metal", 0.071)
            continue
        if not recorded:
            edge(
                "Printed vision panel", a, b, 0.135, top - 0.049, "Printed glass", 0.014
            )
        edge("Base shoe", a, b, 0.009, 0.151, "Silver edge", 0.106)
        edge("Tail head", a, b, top - 0.063, top + 0.018, "Graphite metal", 0.086)
    for side in (-1, 1):
        a = pt(arc_end * side)
        # L07 and G05. The sloping counter projects from the partition.
        # Maintain an uninterrupted passage between it and the last scale.
        out = Vector((side, 0, 0))
        flat = None
        if flats:
            # The shared flat panel gives the width, level height, transition b
            # and front d. The tilted lid gives the low end of the slope.
            sfx = next(s for s, f in flats.items() if (f["pos"][0] - x) * side > 0)
            flat = flats[sfx]
            lid = parts[f"{key}tail_slope_{sfx}"]
            width = 2 * flat["size"][0]
            level = flat["pos"][2] + flat["size"][2]
            b = a + Vector((0, flat["pos"][1] + flat["size"][1] - a.y, 0))
            d = a + Vector((0, flat["pos"][1] - flat["size"][1] - a.y, 0))
            c = d + Vector((0, 0.432, 0))
            # Top face at the lid midpoint lies halfway between the two ends.
            lid_top = (
                lid["pos"][2]
                + (Quaternion(lid["quat"]) @ Vector((0, 0, lid["size"][2]))).z
            )
            low = 2 * lid_top - level
            legs = [(a, b, low, level), (b, c, level, level), (c, d, level, level)]
        else:
            b = a + Vector((0, -2.374 * slope, 0))
            c = a + Vector((0, -run + 0.432 * slope, 0))
            d = a + Vector((0, -run, 0))
            assert abs(d.y + run - nose) < 0.001
            width = 2.85
            legs = [
                (a, b, 0.235, 1.071),
                (b, c, 1.071, 1.071),
                (c, d, 1.071, 0.955),
            ]
        if flat:
            ob = objs[f"{key}tail_side_{sfx}"]
            if not ob.data.materials:
                ob.data.materials.append(material("Printed glass"))
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = material("Printed glass")
            ob.hide_render = ob.hide_viewport = False
        for start, end, h0, h1 in legs:
            strip(
                "Solid return",
                start + out * (width / 2),
                end + out * (width / 2),
                h0,
                h1,
                "solid_surface",
                width,
            )
            strip(
                "Champagne inlay",
                start + out * width,
                end + out * width,
                h0 - 0.126,
                h1 - 0.126,
                "Champagne apron",
                0.025,
            )
            v = end - start + Vector(Z) * (h1 - h0)
            for off in (0.062, width - 0.062):
                ob = block(
                    "Return seam",
                    (start + end) / 2 + out * off + Vector(Z) * ((h0 + h1) / 2),
                    (0.011, v.length, 0.005),
                    "Silver edge",
                )
                ob.rotation_quaternion = Quaternion((1, 0, 0), atan2(h1 - h0, v.y))
            edge(
                "Toe shadow",
                start + out * width / 2,
                end + out * width / 2,
                0.008,
                0.086,
                "Graphite metal",
                width - 0.124,
            )
            if not flat:
                edge(
                    "Side light", start, end, 0.119, top - 0.047, "Printed glass", 0.017
                )
            edge(
                "Head channel",
                start,
                end,
                top - 0.056,
                top + 0.007,
                "Graphite metal",
                0.071,
            )
            count = max(1, round((start - end).length / 1.17))
            for k in range(1, count + 1):
                block(
                    "Partition stile",
                    start.lerp(end, k / count) + Vector(Z) * (top / 2),
                    (0.044, 0.047, top),
                    "Graphite metal",
                )
        edge("End cheek", a, a + out * width, 0.066, 0.172, "Silver edge", 0.028)
        edge(
            "End plinth",
            a + out * 0.081,
            a + out * (width - 0.081),
            0.006,
            0.069,
            "Graphite metal",
            0.05,
        )
        # Fine joints and flush drawer pulls in the side-facing apron.
        for k in range(3):
            start = b.lerp(c, k / 3)
            stop = b.lerp(c, (k + 1) / 3)
            block(
                "Apron joint",
                start + out * (width + 0.013) + Vector(Z) * 0.507,
                (0.008, 0.012, 0.874),
                "Shadow reveal",
            )
            mid = start.lerp(stop, 0.5) + out * (width + 0.013)
            block(
                "Drawer reveal",
                mid + Vector(Z) * 0.641,
                (0.008, (stop - start).length, 0.01),
                "Shadow reveal",
            )
            for z in (0.896, 0.58):
                block(
                    "Recessed pull",
                    mid + Vector(Z) * z,
                    (0.011, 0.157, 0.029),
                    "Graphite metal",
                )


simple("Champagne apron", (0.576, 0.434, 0.251), 0.297, 0.482)


stippled_glass()
for i in range(6):
    island_return(i)


# L05 / L06. Planting at the end of the screen in the fitted-out hall.
# Test this at F only. L07 and the early TVBS pan both show bare paving.
section = "F · Return planting"


def planted_return():
    from random import Random

    rng = Random(64091)
    x, y, _ = parts["island_5_carpet_tail"]["pos"]
    r, _ = tail_edge(5)
    for key, shade in [
        ("Wax leaf", (0.021, 0.098, 0.029)),
        ("Leaf tip", (0.114, 0.238, 0.051)),
        ("Leaf fold", (0.008, 0.052, 0.018)),
        ("Bromeliad", (0.485, 0.012, 0.027)),
        ("Blush", (0.591, 0.075, 0.134)),
        ("Petal", (0.377, 0.023, 0.238)),
    ]:
        simple(key, shade, 0.362)

    def base(t, width, height=0.129):
        return Vector((x + sin(t) * (r + width), y + cos(t) * (r + width), height))

    def blades(label, flower=None):
        pts = []
        faces = []
        colors = []
        if flower:
            count = 25
        else:
            count = 18
        for i in range(count):
            yaw = 2.39996 * i + rng.uniform(-0.166, 0.166)
            u = Vector((cos(yaw), sin(yaw), 0))
            v = Vector((-u.y, u.x, 0))
            n = (i + 0.5) / count
            length = rng.uniform(0.82, 1.13)
            width = rng.uniform(0.058, 0.134) if flower else rng.uniform(0.079, 0.168)
            color = rng.choice([0, 0, 0, 1, 2])
            if flower and i > 14:
                color = 3
            start = len(pts)
            for j in range(10):
                t = j / 9
                dx = (1.067 - 0.927 * n) * (0.62 * t + 0.38 * t * t)
                dz = t * (1.32 + 0.338 * n) - t * t * (1.21 - 0.4 * n)
                center = length * (u * dx + Vector(Z) * dz)
                half = width * (0.026 + sin(t * pi) ** (0.764 if flower else 0.515))
                if not flower:
                    half *= 0.44 + t
                pts.extend(
                    (
                        center - v * half,
                        center + Vector(Z) * half * 0.36,
                        center + v * half,
                    )
                )
                if j:
                    a = start + j * 3
                    faces.extend(
                        [(a - 3, a, a + 1, a - 2), (a - 2, a + 1, a + 2, a - 1)]
                    )
                    colors.extend((color, color))
        mesh = bpy.data.meshes.new(label)
        mesh.from_pydata(pts, [], faces)
        for key in ("Wax leaf", "Leaf tip", "Leaf fold", flower):
            if key:
                mesh.materials.append(material(key))
        for face, k in zip(mesh.polygons, colors, strict=True):
            face.material_index = k
            face.use_smooth = True
        mesh.update()
        return mesh

    fan = blades("Bird nest fern")
    flowers = [blades("Flower spike", key) for key in ("Blush", "Bromeliad", "Petal")]

    def plant(mesh, p, w, h):
        ob = place("Leaf cluster", mesh, p)
        ob.rotation_quaternion = Quaternion(Z, rng.uniform(-pi, pi))
        ob.scale = (w, w, h)

    for a, b in ((-1.082, -0.218), (0.033, 1.089)):
        width = 1.013
        sweep(
            "Curved planter",
            (x, y, 0),
            [
                (r + 0.074, 0.009),
                (r + width - 0.016, 0.009),
                (r + width, 0.029),
                (r + width, 0.146),
                (r + width - 0.017, 0.162),
                (r + width - 0.094, 0.162),
                (r + width - 0.111, 0.145),
                (r + width - 0.111, 0.081),
                (r + 0.074, 0.081),
            ],
            pi - b,
            pi - a,
            "solid_surface",
            58,
        )
        sweep(
            "Plant bed",
            (x, y, 0),
            [
                (r + 0.077, 0.079),
                (r + width - 0.096, 0.079),
                (r + width - 0.096, 0.126),
                (r + 0.077, 0.126),
            ],
            pi - b,
            pi - a,
            "Mulch",
            58,
        )
        for t in (a, b):
            block(
                "Stone end",
                base(t, 0.534, 0.086),
                (0.061, 0.915, 0.148),
                "solid_surface",
                -t,
            )
        for _ in range(53):
            t = rng.uniform(a + 0.031, b - 0.031)
            plant(
                rng.choice(leaf_meshes[:5]),
                base(t, rng.uniform(0.252, 0.837)),
                rng.uniform(0.169, 0.381),
                rng.uniform(0.124, 0.338),
            )
        for i in range(21):
            t = a + 0.059 + (b - a - 0.118) * i / 20
            plant(
                fan,
                base(t, rng.uniform(0.289, 0.66)),
                rng.uniform(0.253, 0.439),
                rng.uniform(0.438, 0.883),
            )
        for _ in range(6):
            t = rng.uniform(a + 0.084, b - 0.084)
            plant(
                fan, base(t, 0.458), rng.uniform(0.324, 0.416), rng.uniform(0.84, 1.412)
            )
        for k in range(5):
            t = a + 0.078 + (b - a - 0.153) * k / 4
            mesh = rng.choice(flowers)
            for _ in range(6):
                plant(
                    mesh,
                    base(t + rng.uniform(-0.034, 0.034), rng.uniform(0.524, 0.842)),
                    rng.uniform(0.089, 0.172),
                    rng.uniform(0.24, 0.568),
                )
        # L05/L06. A narrow branched crown and a lower cluster of
        # broad leaves. Stagger the heights across the opening.
        slope = 1 if a > 0 else -1
        for k in range(2):
            broad = k == (0 if slope > 0 else 1)
            foot = base(a + (b - a) * (0.278 + 0.443 * k), 0.415 if broad else 0.528)
            root = foot + Vector((-0.031, 0.028, 0.31))
            branch("Stem", foot, root, 0.033, 0.029, "Bark")
            if broad:
                for j in range(4):
                    v = Vector(
                        (
                            0.091 * j - 0.187,
                            rng.uniform(-0.111, 0.112),
                            rng.uniform(0.362, 0.707),
                        )
                    )
                    crown = root + v
                    branch("Branch", root, crown, 0.019, 0.011, "Bark")
                    plant(fan, crown, 0.28, 0.422)
                    plant(leaf_meshes[2], crown, 0.325, 0.385)
            else:
                for j in range(6):
                    theta = j * 2.397
                    offset = Vector((0.296 * cos(theta), 0.193 * sin(theta), 0))
                    tip = root + offset + Vector(Z) * rng.uniform(0.862, 1.322)
                    fork = root.lerp(tip, 0.56) + Vector((0.052, -0.028, 0))
                    branch("Stem", root, fork, 0.018, 0.011, "Bark")
                    branch("Branch", fork, tip, 0.011, 0.005, "Bark")
                    for u in range(4):
                        direction = theta + u * 2.117
                        bud = tip + Vector(
                            (
                                0.155 * cos(direction),
                                0.112 * sin(direction),
                                0.116 * u - 0.104,
                            )
                        )
                        branch(
                            "Twigs", fork.lerp(tip, 0.68), bud, 0.005, 0.0026, "Bark"
                        )
                        plant(
                            leaf_meshes[1],
                            bud,
                            rng.uniform(0.129, 0.235),
                            rng.uniform(0.163, 0.296),
                        )
                        if u == 3:
                            plant(fan, bud, 0.184, 0.186)


planted_return()
section = "Studio · Tail fit-out"


def tail_finish():
    x, y, _ = parts["island_5_carpet_tail"]["pos"]
    r, _ = tail_edge(5)
    # L06. The landscape strip wraps around the opposite end of the
    # same display. Ramp into the brighter artwork over the last bay.
    screen = material(parts["island_5_ring_48"]["material"]).node_tree
    power = screen.nodes["Principled BSDF"].inputs["Emission Strength"]
    point = screen.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    split = screen.nodes.new("ShaderNodeSeparateXYZ")
    scale = screen.nodes.new("ShaderNodeMapRange")
    scale.interpolation_type = "SMOOTHERSTEP"
    scale.inputs["From Min"].default_value = y + 2.41
    scale.inputs["From Max"].default_value = y + 4.58
    scale.inputs["To Min"].default_value = power.default_value
    scale.inputs["To Max"].default_value = 2.197
    screen.links.new(point, split.inputs[0])
    screen.links.new(split.outputs["Y"], scale.inputs[0])
    screen.links.new(scale.outputs[0], power)
    t = -0.094
    normal = Vector((sin(t), cos(t), 0))
    mid = Vector((x, y, 0)) + normal * (r * cos(t) + 0.031)
    block(
        "Portal fascia",
        mid + Vector(Z) * 2.723,
        (1.203, 0.105, 0.421),
        "Graphite metal",
        -t,
    )
    curve = bpy.data.curves.new("Door lettering", "FONT")
    curve.font = font
    curve.body = "行李检查室   Baggage Check"
    curve.align_x = curve.align_y = "CENTER"
    curve.size = 0.207
    curve.extrude = 0.001
    curve.materials.append(material("Pearl"))
    label = place("Entrance plaque", curve, mid + normal * 0.059 + Vector(Z) * 2.724)
    label.rotation_quaternion = Quaternion(Z, pi - t) @ Quaternion((1, 0, 0), pi / 2)
    # The return is partly visible behind the last wood pier in F01.
    # Trial side lights, using the same frit as the L07 end wall.
    # Leave an opaque centre behind the conveyor and the check room.
    block("Ivory lining", (x, y + 0.46, 1.456), (5.472, 0.126, 2.901), "Porcelain")
    for hand in (-1, 1):
        for step in range(3):
            xx = x + hand * (2.736 + step * 1.107)
            block(
                "Side jamb", (xx, y + 0.46, 1.456), (0.043, 0.135, 2.901), "Silver edge"
            )
            if step == 2:
                continue
            xx += hand * 0.5535
            block(
                "Tail return",
                (xx, y + 0.46, 1.471),
                (1.068, 0.019, 2.796),
                "Printed glass",
            )
            for zz in (0.039, 2.882):
                block(
                    "Return sill",
                    (xx, y + 0.46, zz),
                    (1.069, 0.105, 0.073),
                    "Silver edge",
                )
    for ix in range(2):
        desk_x = x - 1.757 + 1.352 * ix
        block("Rear credenza", (desk_x, y + 2.795, 0.466), (1.343, 0.677, 0.917), "oak")
        block(
            "Laminated top",
            (desk_x, y + 2.795, 0.946),
            (1.355, 0.733, 0.043),
            "solid_surface",
        )
        for side in (-1, 1):
            block(
                "Drawer",
                (desk_x + side * 0.331, y + 3.15, 0.514),
                (0.654, 0.032, 0.759),
                "oak",
            )
            block(
                "Pull tab",
                (desk_x + side * 0.13, y + 3.195, 0.784),
                (0.137, 0.046, 0.022),
                "Silver edge",
            )
        block(
            "Rear terminal",
            (desk_x, y + 2.807, 1.279),
            (0.54, 0.063, 0.344),
            "Graphite metal",
        )
        block(
            "Terminal screen",
            (desk_x, y + 2.844, 1.28),
            (0.503, 0.013, 0.313),
            "Kiosk glass",
        )
        block(
            "Terminal support",
            (desk_x, y + 2.793, 1.046),
            (0.068, 0.051, 0.166),
            "Silver edge",
        )
        block(
            "Terminal plate",
            (desk_x, y + 2.803, 0.985),
            (0.306, 0.203, 0.017),
            "Graphite metal",
        )
        block(
            "Keyboard",
            (desk_x, y + 3.028, 0.982),
            (0.464, 0.158, 0.025),
            "Graphite metal",
        )
    block("Tail bench", (x - 1.419, y + 1.686, 0.448), (1.841, 0.846, 0.879), "oak")
    block(
        "Bench top",
        (x - 1.419, y + 1.686, 0.912),
        (1.901, 0.887, 0.051),
        "solid_surface",
    )
    block(
        "Task panel",
        (x - 1.677, y + 1.701, 1.322),
        (0.525, 0.074, 0.351),
        "Graphite metal",
    )
    block(
        "Task foot", (x - 1.677, y + 1.701, 1.049), (0.041, 0.067, 0.251), "Silver edge"
    )
    softbox(
        "Island rear fill",
        (x, y + 2.01, 2.817),
        (0, 0.43, -1),
        (5.25, 1.18),
        428,
        (1, 0.679, 0.353),
    )


tail_finish()

# CNS at 124 to 128 s. A pair of escalators runs from departures up to
# the commercial arcade. This is a separate circulation route from the
# descending flights beside the lift shafts in the centre of the hall.
section = "Studio · Mezzanine landing"


def arcade_access():
    x = fx + 23.51
    y = 125.28
    drop = 5.0
    # The returns and handrails follow the same local pitch and the same
    # landing construction, rotated as an assembly along the quay wall.
    current = set(bpy.data.objects)
    descent(0, 0, 1, drop=drop)
    q = Quaternion(Z, pi * 0.5)
    for ob in set(bpy.data.objects) - current:
        ob.location = q @ ob.location + Vector((x, y, drop))
        ob.rotation_quaternion = q @ ob.rotation_quaternion
    block(
        "Arcade landing", (x + 2.033, 127.36, 4.695), (4.076, 8.03, 0.605), "Porcelain"
    )
    block("Terrace floor", (x + 2.034, 127.36, 5.012), (4.077, 8.032, 0.028), "Quay 0")
    balustrade(x, 123.34, x + 4.065, 123.34, height=drop)
    balustrade(x + 4.065, 123.34, x + 4.065, 129.41, height=drop)
    balustrade(x, 126.91, x, 129.41, height=drop)
    # Slender, recessed display case below the escalator landing.
    block("Arcade plinth", (x + 2.037, 126.47, 2.182), (3.951, 5.881, 4.365), "Pearl")
    block(
        "Arcade recess",
        (x + 2.024, 123.49, 2.286),
        (3.65, 0.148, 3.916),
        "Shadow reveal",
    )
    for i in range(5):
        block(
            "Case fin",
            (x + 0.24 + i * 0.89, 123.381, 2.341),
            (0.042, 0.081, 3.73),
            "Silver edge",
        )
    # Alternate light and dark plies at the long gallery fascia.
    xx = x - 20.76
    for h, depth, key in [
        (4.582, 0.839, "Porcelain"),
        (4.064, 0.204, "Shadow reveal"),
        (3.92, 0.078, "Pearl"),
        (5.045, 0.085, "Silver edge"),
    ]:
        block("Shop cornice", (xx, 125.432, h), (18.63, 0.236, depth), key)
    block("Shop balcony", (xx, 127.655, 4.71), (18.7, 4.489, 0.585), "Porcelain")
    balustrade(xx - 9.32, 125.42, xx + 9.32, 125.42, height=drop)
    balustrade(xx + 9.32, 125.42, xx + 9.32, 129.56, height=drop)
    balustrade(xx - 9.32, 125.42, xx - 9.32, 129.56, height=drop)
    block("Retail shade", (xx, 128.442, 1.915), (18.36, 1.254, 3.867), "Graphite metal")
    for j in range(12):
        px = xx - 8.36 + j * 1.518
        block(
            "Retail glazing", (px, 126.277, 1.855), (1.49, 0.039, 3.719), "Lift glazing"
        )
        block(
            "Retail jamb",
            (px + 0.758, 126.253, 1.923),
            (0.063, 0.115, 3.857),
            "Silver edge",
        )
        if j % 3 == 1:
            block(
                "Retail cove", (px, 126.052, 3.725), (3.91, 0.112, 0.051), "Opal glass"
            )
    for px in (xx - 9.044, xx + 9.044):
        branch(
            "Colonnade", (px, 125.992, 0), (px, 125.992, 4.522), 0.307, 0.307, "plaster"
        )
    # The open space between the stone-wall pavilions takes the
    # support. The two earlier trial piers passed through tiled roofs.
    for px in (xx + 2.62,):
        branch(
            "Clerestory post",
            (px, 126.063, drop),
            (px, 126.063, 14.88),
            0.418,
            0.418,
            "plaster",
        )
        branch(
            "Arcade cuff",
            (px, 126.063, drop),
            (px, 126.063, drop + 0.306),
            0.423,
            0.423,
            "Silver edge",
        )


arcade_access()


section = "Studio · Fascia crowns"
simple("Raised lip", (0.31, 0.325, 0.342), 0.383, 0.61)
simple("Hood glass", (0.86, 0.88, 0.924), 0.269, 0.142, 0.58)


def plenum_finish():
    # The open service deck in the March 31 view is visibly mottled.
    # Keep the coordinated side and end finishes in world space.
    mat = simple("Exterior casing", (0.31, 0.308, 0.307), 0.46, 0.318)
    tree = mat.node_tree
    link = tree.links.new
    nodes = tree.nodes
    p = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    n = nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 5.3
    n.inputs["Detail"].default_value = 3.45
    n.inputs["Roughness"].default_value = 0.677
    link(p, n.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    a, b = ramp.color_ramp.elements
    a.color = (0.138, 0.141, 0.148, 1)
    a.position = 0.339
    b.color = (0.427, 0.414, 0.394, 1)
    b.position = 0.549
    link(n.outputs[0], ramp.inputs[0])
    bs = nodes["Principled BSDF"].inputs
    link(ramp.outputs[0], bs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00095
    bump.inputs["Strength"].default_value = 0.436
    link(n.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], bs["Normal"])


plenum_finish()


def crown_light(x, y, z, angle):
    # The tiny tilted faces in the 124.1 s close crop have no extra
    # area source. The ceiling still receives light from the skylight.
    q = Quaternion(Z, angle)
    point = Vector((x, y, z))
    block(
        "Fixing plate",
        point + Vector((0, 0, 0.015)),
        (0.364, 0.205, 0.025),
        "Graphite metal",
        angle,
    )
    for side in (-1, 1):
        block(
            "Trunnion",
            point + q @ Vector((side * 0.149, 0, 0.067)),
            (0.017, 0.063, 0.107),
            "Raised lip",
            angle,
        )
    tilt = q @ Quaternion((1, 0, 0), 0.23)
    for part, h, d, key, dims in [
        ("Hood", 0.106, 0.054, "Graphite metal", (0.281, 0.162)),
        ("Hood lens", 0.136, 0.007, "Hood glass", (0.242, 0.139)),
    ]:
        ob = block(
            part,
            point + Vector((0, 0, 0.105)) + tilt @ Vector((0, 0, h - 0.105)),
            (*dims, d),
            key,
        )
        ob.rotation_quaternion = tilt


def fascia_crown(i):
    key = f"island_{i}_"
    recorded_well = key + "canopy_w" in parts
    if recorded_well:
        west, east, front, rear = (
            parts[f"{key}canopy_{k}"] for k in ("w", "e", "front", "rear")
        )
        x = (west["pos"][0] + east["pos"][0]) / 2
        y, dy = west["pos"][1], west["size"][1]
        radius = east["pos"][0] + east["size"][0] - x
    else:
        source = parts[key + "canopy"]
        x, y, _ = source["pos"]
        radius, dy, _ = source["size"]
    vent, deck = ring_heights(i)
    # C01/C02 and the rear quarter of the 124 s pan. A raised, narrow lip
    # follows the outer casing, with an inset maintenance surface behind it.
    slit = 0.0
    if recorded_well:
        slit = east["pos"][0] - east["size"][0] - x
        length = rear["pos"][1] - rear["size"][1] - front["pos"][1] - front["size"][1]
        assert slit > 0 and length > 0
        # Recorded jambs rise into the shell's depth. Keep the full shell
        # outside them and close each jamb top with a thin cap.
        for k in ("w", "e", "front", "rear"):
            jamb = parts[f"{key}canopy_jamb_{k}"]
            top = jamb["pos"][2] + jamb["size"][2]
            assert top < deck - 0.0005
            block(
                "Well cap",
                (jamb["pos"][0], jamb["pos"][1], (top + deck - 0.0005) / 2),
                (2 * jamb["size"][0], 2 * jamb["size"][1], deck - 0.0005 - top),
                "Exterior casing",
            )
            if k == "e":
                inset = 2 * jamb["size"][0]
        width = radius + 0.3715
        for side in (-1, 1):
            block(
                "Check-in side",
                (x + side * (width + slit + inset) / 2, y, deck - 0.052),
                (width - slit - inset, dy * 2, 0.103),
                "Exterior casing",
            )
            block(
                "Check-in bridge",
                (x, y + side * (dy + length * 0.5 + inset) * 0.5, deck - 0.052),
                ((slit + inset) * 2, dy - length * 0.5 - inset, 0.103),
                "Exterior casing",
            )
            block(
                "Lip",
                (x + side * (slit + 0.043), y, deck + 0.058),
                (0.086, length + 0.172, 0.116),
                "Raised lip",
            )
            block(
                "Lip across",
                (x, y + side * (length * 0.5 + 0.043), deck + 0.058),
                (slit * 2, 0.086, 0.116),
                "Raised lip",
            )
    else:
        block(
            "Island cover",
            (x, y, deck - 0.052),
            (2 * radius + 0.743, dy * 2, 0.103),
            "Exterior casing",
        )
    for sign in (-1, 1):
        end = y + sign * dy
        branch(
            "Island head",
            (x, end, deck - 0.096),
            (x, end, deck),
            radius + 0.37,
            radius + 0.37,
            "Exterior casing",
        )
        # Continue the two concentric curved steps with parallel pieces.
        for inner, outer, bottom, top, key in [
            (5.994, 6.724, -0.055, 0.012, "Pearl"),
            (5.519, 6.209, 0.001, 0.164, "Raised lip"),
            (5.509, 6.219, 0.164, 0.183, "Pearl"),
            (5.28, 5.485, 0.002, 0.044, "Raised lip"),
        ]:
            a = pi / 2 if sign > 0 else -pi / 2
            sweep(
                "Crown fascia",
                (x, end, deck),
                [(inner, bottom), (outer, bottom), (outer, top), (inner, top)],
                a,
                a + pi,
                key,
                72,
            )
            block(
                "Crown side",
                (x + sign * (inner + outer) / 2, y, deck + (top + bottom) / 2),
                (outer - inner, dy * 2, top - bottom),
                key,
            )
        for j in range(8):
            yy = y - dy + dy * (j + 0.5) / 4
            crown_light(x + sign * 5.945, yy, deck + 0.183, -sign * pi / 2)
            seam_y = yy + dy / 8 - 0.017
            mid = x + sign * (2.83 + slit / 2)
            length = 4.914 - slit
            segments = [(mid - length / 2, mid + length / 2)]
            # Trim the joint to the outer edge of the cap plate.
            gap = abs(seam_y - rear_axis.y)
            clearance = tail_radius + 0.058
            if gap < clearance:
                delta = (clearance**2 - gap**2) ** 0.5
                lo, hi = segments[0]
                segments = [
                    (lo, min(hi, rear_axis.x - delta)),
                    (max(lo, rear_axis.x + delta), hi),
                ]
            for lo, hi in segments:
                if hi - lo > 0.001:
                    block(
                        "Cover joint",
                        ((lo + hi) / 2, seam_y, deck + 0.001),
                        (hi - lo, 0.011, 0.004),
                        "Raised lip",
                    )
        for j in (-1, 0, 1):
            theta = j * 0.984
            crown_light(
                x + 5.945 * sin(theta),
                end + sign * 5.945 * cos(theta),
                deck + 0.183,
                (pi - theta) if sign < 0 else theta,
            )
        for k in range(-6, 7):
            t = k * pi / 12
            block(
                "Fascia joint",
                (x + 5.869 * sin(t), end + sign * 5.869 * cos(t), deck + 0.184),
                (0.012, 0.707, 0.004),
                "Graphite metal",
                -sign * t,
            )
    for sign in (-1, 1):
        block(
            "Long grille recess",
            (x + sign * 6.647, y, vent + 0.14),
            (0.028, dy * 2, 0.217),
            "Graphite metal",
        )
        for j in range(8):
            block(
                "Blade",
                (x + sign * 6.673, y, vent + 0.047 + j * 0.026),
                (0.042, dy * 2, 0.008),
                "Pearl",
            )


for i in range(6):
    fascia_crown(i)


def tail_sleeve():
    # Trim only the top and bottom leaves of the island where they
    # meet the new plaster shaft. Keep the belt and worktops intact.
    x, y, _ = rear_axis
    core_radius = tail_radius + 0.016
    cutter = branch(
        "Tail core", (x, y, 2.78), (x, y, 4.68), core_radius, core_radius, "plaster"
    )
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    slotted = "island_5_canopy_w" in parts
    panels = (
        {f"island_5_canopy_{k}" for k in ("w", "e", "front", "rear")}
        if slotted
        else {"island_5_canopy"}
    )
    lower = panels | {"island_5_canopy_end_1"}
    top_parts = (
        ("Island head", "Check-in side", "Check-in bridge")
        if slotted
        else ("Island head", "Island cover")
    )
    # The cutter reaches whatever its footprint touches. The rear and end
    # leaves, below and above, must always be hit; side leaves only when the
    # radius really reaches them (the wider T1 slot normally keeps clear).
    radius = core_radius

    def base(ob):
        stem, _, tail = ob.name.rpartition(".")
        return stem if stem and tail.isdigit() else ob.name

    def reaches(ob, name):
        c = [ob.matrix_world @ Vector(v) for v in ob.bound_box]
        lo_x, hi_x = min(v.x for v in c), max(v.x for v in c)
        lo_y, hi_y = min(v.y for v in c), max(v.y for v in c)
        if name == "Island head":  # a solid disc
            return hypot(x - (lo_x + hi_x) / 2, y - (lo_y + hi_y) / 2) < (
                (hi_x - lo_x) / 2 + radius
            )
        return hypot(max(lo_x - x, 0, x - hi_x), max(lo_y - y, 0, y - hi_y)) < radius

    required = {
        "island_5_canopy_rear" if slotted else "island_5_canopy",
        "island_5_canopy_end_1",
        "Check-in bridge" if slotted else "Island cover",
        "Island head",
    }
    targets = []
    for ob in scene.objects:
        name = base(ob)
        if name not in lower and name not in top_parts:
            continue
        if reaches(ob, name):
            targets.append((ob, name))
    missing = required - {name for _, name in targets}
    assert not missing, (sorted(missing), [ob.name for ob, _ in targets])
    for ob, name in targets:
        before = (len(ob.data.vertices), len(ob.data.polygons))
        cut = ob.modifiers.new("Column sleeve", "BOOLEAN")
        cut.operation = "DIFFERENCE"
        cut.solver = "EXACT"
        cut.object = cutter
        bpy.context.view_layer.update()
        mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        ob.modifiers.remove(cut)
        assert len(mesh.vertices) > 40, ob.name
        # A required leaf must really be cut, not just touched by its box.
        if name in required:
            assert (len(mesh.vertices), len(mesh.polygons)) != before, ob.name
        ob.data = mesh
    bpy.data.objects.remove(cutter, do_unlink=True)
    for z in (2.949, f_deck + 0.015):
        branch(
            "Collar at tail",
            (x, y, z - 0.016),
            (x, y, z + 0.016),
            tail_radius + 0.047,
            tail_radius + 0.047,
            "Silver edge",
        )


tail_sleeve()


section = "Studio · Court fixtures"


def court_guide(x, y, yaw, height, width, turn):
    # CNS 124/126/128 s. Reuse the entry artwork as a placeholder.
    # The two cantilevers sit at 90 degrees to one steel post.
    branch("Guide post", (x, y, 0), (x, y, height + 0.52), 0.065, 0.065, rail_finish)
    branch("Foot trim", (x, y, 0), (x, y, 0.066), 0.219, 0.219, "Silver edge")
    branch("Post socket", (x, y, 0.066), (x, y, 0.154), 0.12, 0.12, rail_finish)
    for i in range(1 + turn):
        q = Quaternion(Z, yaw + i * pi * 0.5)
        reach = width * (0.75 if i else 1.0)
        h = width / 6.69
        for j, outline in enumerate(("entrance_destination", "entrance_lounges")):
            z = height + (0.5 - j) * (h + 0.035)
            offset = -reach * 0.5 - 0.063
            center = Vector((x, y, z)) + q @ Vector((offset, 0, 0))
            block("Guide box", center, (reach, 0.14, h), "sign", yaw + i * pi * 0.5)
            mesh = geometry(
                dict(
                    shape="box",
                    name="Guide legend",
                    size=(reach / 2 - 0.033, 0.005, h / 2 - 0.025),
                    u=(0.002, 0.495),
                    material=parts[outline]["material"],
                    **{"class": "display"},
                )
            )
            for side in (-1, 1):
                face = place(
                    "Guide legend", mesh, center + q @ Vector((0, side * 0.076, 0))
                )
                face.rotation_quaternion = q @ Quaternion(Z, pi if side > 0 else 0)


def amenities_sign():
    # TVBS 13.75 to 15.75 s resolves the red symbols and two separate
    # wings. As in S09, the post divides both rows. Small legends on the
    # far wing and reverse face are illustrative, not surveyed directions.
    x = parts["island_2_carpet_tail"]["pos"][0] - 12.24
    y = 80.73
    center = Vector((x, y, 0))
    yaw = 0.124
    q = Quaternion(Z, yaw)
    top = 4.516
    simple("Wayfinding red", (0.732, 0.041, 0.033), 0.39, 0.051, 0.75)
    simple("Wayfinding white", (0.895, 0.885, 0.815), 0.38, 0.028, 0.76)
    simple("Guide enamel", (0.029, 0.035, 0.041), 0.424, 0.143)
    branch(
        "Amenities post", center, center + Vector(Z) * top, 0.081, 0.081, rail_finish
    )
    branch(
        "Amenities shoe",
        center,
        center + Vector(Z) * 0.091,
        0.212,
        0.212,
        "Silver edge",
    )
    for side in (-1, 1):
        for row in range(2):
            z = top - 0.234 - row * 0.479
            mid = center + q @ Vector((side * 1.421, 0, z))
            block("Directory panel", mid, (2.654, 0.131, 0.446), "Guide enamel", yaw)
            block(
                "Panel clasp",
                center + q @ Vector((side * 0.092, 0, z)),
                (0.076, 0.085, 0.283),
                "Silver edge",
                yaw,
            )
            for face in (-1, 1):
                rot = q @ Quaternion(Z, pi if face == 1 else 0)
                direct = -face * side

                def label(text, dx, dz, size, mid=mid, rot=rot):
                    curve = bpy.data.curves.new("Directory face", "FONT")
                    curve.font = font
                    curve.body = text
                    curve.align_x = curve.align_y = "CENTER"
                    curve.size = size * 2.54
                    curve.resolution_u = 3
                    curve.materials.append(material("Wayfinding white"))
                    ob = place(
                        "Wayfinding type", curve, mid + rot @ Vector((dx, -0.079, dz))
                    )
                    ob.rotation_quaternion = rot @ Quaternion((1, 0, 0), pi / 2)

                label("→" if direct > 0 else "←", 1.119 * direct, 0, 0.443)
                if side < 0 and row == 0:
                    text, en = "洗手间", "Toilet"
                    icons = [(-0.985, "亲"), (-0.621, "婴"), (0.47, "女"), (0.81, "男")]
                    anchor = 0.009
                elif side < 0:
                    text, en = "货币兑换", "Currency Exchange"
                    icons = [(-0.627, "¥"), (0.787, "$")]
                    anchor = 0.112
                    label("提款", -1.05, 0.062, 0.173)
                    label("ATM", -1.05, -0.105, 0.113)
                elif row == 0:
                    text, en = "行李寄存", "Left Baggage"
                    icons = [(-0.769, "存")]
                    anchor = -0.022
                else:
                    text, en = "餐厅", "Dining"
                    icons = [(-0.737, "餐"), (0.713, "饮"), (1.07, "咖")]
                    anchor = -0.051
                label(text, anchor, 0.074, 0.218)
                label(en, anchor, -0.11, 0.107)
                for dx, icon in icons:
                    block(
                        "Directory tile",
                        mid + rot @ Vector((dx, -0.071, 0)),
                        (0.322, 0.009, 0.32),
                        "Wayfinding red",
                        yaw,
                    )
                    label(icon, dx, 0, 0.258)


def court_details():
    simple("Standby panel", (0.173, 0.189, 0.213), 0.451, 0.097)
    simple("Cabinet red", (0.312, 0.028, 0.031), 0.389, 0.108)
    # The near display rests on the stone edge beside the guardrail.
    # Only the low display is supported here. In H03 the upper return
    # is clear, with a view to a glass lift beyond the balustrade.
    x, y, z, w, h, angle = fx + 37.447, 113.76, 1.242, 7.02, 2.446, -pi / 2
    origin = Vector((x, y, z))
    q = Quaternion(Z, angle)
    block("Video wall", origin, (w, 0.282, h), "Graphite metal", angle)
    count = round(w / 1.02)
    for k in range(count):
        for j in (-1, 1):
            local = Vector(((k + 0.5) * w / count - w / 2, -0.155, j * (h - 0.057) / 4))
            block(
                "Standby panel",
                origin + q @ local,
                (w / count - 0.012, 0.034, (h - 0.079) * 0.5),
                "Standby panel",
                angle,
            )
    block("Display sill", (x, y, z - h / 2), (w + 0.084, 0.415, 0.095), "Pearl", angle)
    x = parts["column_9_0"]["pos"][0]
    block("Pier cabinet", (x, 102.848, 0.571), (1.184, 0.432, 1.142), "Cabinet red")
    block("Door joint", (x, 102.628, 0.569), (0.014, 0.009, 1.135), "Shadow reveal")
    block("Pull", (x + 0.061, 102.61, 0.572), (0.025, 0.049, 0.183), "Silver edge")
    amenities_sign()
    court_guide(fx - 1.75, 90.43, 0.057, 3.82, 4.09, False)
    court_guide(fx + 20.64, 87.14, -1.543, 4.173, 3.74, True)
    court_guide(fx + 15.49, 122.86, -0.365, 3.679, 3.143, False)


court_details()


# CNS 124-128 s. The blue segmented run across the stone appears only
# in the fit-out footage. Keep it out of the regular departures views.
section = "Studio · Court strip"
simple("Strip blue", (0.107, 0.321, 0.542), 0.458, 0.077)
simple("Strip recess", (0.078, 0.167, 0.279), 0.46, 0.022)
for i in range(120):
    block(
        "Court strip",
        (fx + 19.19, 85.39 + 0.292 * i, 0.003),
        (0.304, 0.292, 0.006),
        "Strip blue",
    )
    for dx in (-0.062, 0.062):
        block(
            "Strip inset",
            (fx + 19.19 + dx, 85.39 + 0.292 * i, 0.0065),
            (0.056, 0.183, 0.0014),
            "Strip recess",
        )
bpy.data.collections[section].hide_render = True
bpy.data.collections[section].hide_viewport = True


# H01, H02, H06 and V06: the inquiry desk between C and D is independent
# of their baggage spines. Its suspended halo has an open centre.
section = "Studio · Enquiry"


def enquiry():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import enquiry_design as design

    recorded = {n: v["pos"] for n, v in parts.items() if n.startswith("enquiry_")}
    for name in recorded:
        objs[name].hide_render = objs[name].hide_viewport = True
    axis = (
        parts["island_2_pod_wall"]["pos"][0] + parts["island_3_pod_wall"]["pos"][0]
    ) / 2
    y = fy + 0.42
    if recorded:
        axis, y, _ = recorded["enquiry_core"]
    centre = (axis, y, 0)

    def fitting(title, dx, dy, z, dims, key):
        return block(title, (axis + dx, y + dy, z), dims, key)

    def inscription(text, dx, dy, z, size, key):
        curve = bpy.data.curves.new("Enquiry lettering", "FONT")
        curve.body = text
        curve.font = font
        curve.align_x = "CENTER"
        curve.align_y = "CENTER"
        curve.size = size
        curve.extrude = 0.006
        curve.resolution_u = 5
        curve.materials.append(material(key))
        ob = place("Enquiry type", curve, (axis + dx, y + dy, z))
        ob.rotation_quaternion = Quaternion((1, 0, 0), pi / 2)

    fitting("Enquiry core", 0, 0, 1.913, (*design.CORE[:2], 3.637), "Porcelain")
    fitting("Recessed toe", 0, 0, 0.105, (7.013, 3.72, 0.21), "Silver edge")
    fitting("Enquiry crown", 0, 0, 3.755, (7.156, 3.821, 0.106), "Pearl")
    fitting("Top vent", 0, 0, 3.879, (6.975, 3.688, 0.152), "Graphite metal")
    fitting("Head cap", 0, 0, 3.988, (7.044, 3.762, 0.093), "Porcelain")
    for side in (-1, 1):
        for i in range(-3, 4):
            fitting(
                "Intake",
                i * 0.972,
                side * 1.891,
                0.967,
                (0.935, 0.023, 0.848),
                "Silver edge",
            )
        for i in range(21):
            fitting(
                "Louvre blade",
                0,
                side * 1.911,
                0.58 + i * 0.039,
                (6.764, 0.034, 0.018),
                "Pearl",
            )
        for i in range(-3, 3):
            fitting(
                "Core joint",
                (i + 0.5) * 0.972,
                side * 1.886,
                1.91,
                (0.007, 0.009, 3.578),
                "Pearl",
            )
        for i in range(10):
            fitting(
                "Head fin",
                (i - 4.5) * 0.693,
                side * 1.863,
                3.875,
                (0.038, 0.061, 0.16),
                "Pearl",
            )
    fitting(
        "Information plaque", -0.392, -1.91, 2.831, (0.547, 0.054, 0.546), "Cabinet red"
    )
    inscription("?", -0.392, -1.95, 2.859, 0.596, "Porcelain")
    inscription("问询", 0.294, -1.904, 2.942, 0.306, "Graphite metal")
    inscription("Enquiry", 0.294, -1.904, 2.716, 0.181, "Graphite metal")
    for a, b, high in design.ARCS:
        for key, (inner, outer, z0, z1) in design.sections(high).items():
            title, finish = {
                "shell": ("Counter shell", "solid_surface"),
                "cap": ("Desk cap", "solid_surface"),
                "plinth": ("Desk plinth", "Brass"),
            }[key]
            sweep(
                title,
                centre,
                [(inner, z0), (outer, z0), (outer, z1), (inner, z1)],
                a,
                b,
                finish,
            )
    sweep(
        "Halo",
        centre,
        design.HALO,
        0,
        2 * pi,
        "Porcelain",
        192,
    )
    sweep(
        "Idle crescent",
        centre,
        [(5.32, 4.586), (5.344, 4.586), (5.622, 5.193), (5.583, 5.193)],
        -1.11,
        1.11,
        "Graphite metal",
    )
    sweep(
        "Halo reveal",
        centre,
        [(4.58, 4.528), (4.884, 4.528), (4.884, 4.573), (4.58, 4.573)],
        0,
        2 * pi,
        "Pearl",
        192,
    )
    # H08: a deeper collar surrounds the carrier. The near cables
    # fan out in front of the column rather than ending inside it.
    support = carrier or design.suspension(axis, y, low)
    for p0, p1, radius in support["stays"]:
        root, end = Vector(p0), Vector(p1)
        branch("Halo stay", root, end, radius, radius, "Silver edge")
        branch("Cable fitting", end, end.lerp(root, 0.059), 0.048, 0.041, "Pearl")
        branch("Tie rod", (axis, y, 4.912), end, 0.066, 0.066, "Pearl")
    branch("Cable collar", (axis, y, 4.035), (axis, y, 7.261), 0.684, 0.684, "Pearl")
    branch("Cable band", (axis, y, 6.877), (axis, y, 7.162), 0.701, 0.701, "Porcelain")

    if recorded:
        import enquiry_studio

        images = {}
        for key, tag in [("led", "led_0"), ("emblem", "emblem"), ("access", "access")]:
            look = data["materials"][parts["enquiry_" + tag]["material"]]
            if "emissiveColor" not in look["maps"]:
                return
            images[key] = data["images"][look["maps"]["emissiveColor"]]
        enquiry_studio.decorate(recorded, images)


enquiry()


def vestibule_lifts():
    # H02 and V10. Adapt the glazed lift family. Only the upper portion
    # is visible. There is no evidence here for an opening in the floor.
    for side in (-1, 1):
        x, y = side * 16.651, 13.87
        for sign in (-1, 1):
            xx = x + sign * 1.986
            yy = y + sign * 1.632
            block(
                "Entrance shaft side",
                (xx, y, 3.514),
                (0.052, 3.273, 7.025),
                "Lift glazing",
            )
            block(
                "Entrance shaft face",
                (x, yy, 3.514),
                (3.99, 0.043, 7.025),
                "Lift glazing",
            )
            block(
                "Well rail",
                (x + sign * 1.461, y, 3.534),
                (0.209, 0.188, 7.063),
                "Lift bronze",
            )
            for j in (-1, 1):
                block(
                    "Lift upright",
                    (xx, y + j * 1.64, 3.527),
                    (0.146, 0.147, 7.055),
                    "Silver edge",
                )
            for z in (0.145, 2.69, 3.16, 5.487, 6.98):
                block("Cross piece", (x, yy, z), (4.113, 0.139, 0.145), "Lift bronze")
                block("Side bar", (xx, y, z), (0.139, 3.397, 0.145), "Lift bronze")
            block(
                "Cab door",
                (x + sign * 0.578, y + 1.685, 1.32),
                (1.13, 0.067, 2.62),
                "Lift glazing",
            )
            block(
                "Door post",
                (x + sign * 1.16, y + 1.74, 1.32),
                (0.166, 0.176, 2.67),
                "Silver edge",
            )
        block("Cab head", (x, y, 2.614), (3.154, 2.51, 0.241), "Graphite metal")
        block(
            "Cab indicator",
            (x, y + 1.744, 2.921),
            (2.517, 0.169, 0.336),
            "Graphite metal",
        )
        block("Cab cover", (x, y, 7.111), (4.107, 3.411, 0.167), "Silver edge")
        block("Cab foot", (x, y, 0.101), (4.044, 3.363, 0.189), "Graphite metal")


def inner_pier():
    # V10 at 26-30 s and V13: a second, nearer enclosure tied to
    # the centre line. The function of the equipment inside is unknown.
    # Derive the vertical scale from the recorded cap top. USD recorded before
    # the height and width parameters has no way to say otherwise: it keeps
    # the legacy ones. The cap spans the full width.
    legacy = gallery_court.CENTRE_CABINET_LEGACY_HEIGHT
    cap = parts.get("centre_cabinet_cap")
    cap_top = cap["pos"][2] + cap["size"][2] if cap else legacy
    k = cap_top / legacy
    kx = cap["size"][0] * 2 / gallery_court.CENTRE_CABINET_LEGACY_WIDTH if cap else 1.0

    def cabinet_block(label, xyz, dims, key):
        """block() with z scaled about the ground and x about the centre."""
        block(
            label,
            (x + (xyz[0] - x) * kx, xyz[1], xyz[2] * k),
            (dims[0] * kx, dims[1], dims[2] * k),
            key,
        )

    if "centre_cabinet" in parts:
        x, y, _ = parts["centre_cabinet"]["pos"]
        # Finish the recorded envelope with recessed panels and vent fins.
        for name, obj in objs.items():
            if name.startswith("centre_cabinet"):
                obj.hide_render = obj.hide_viewport = True
    else:
        x, y = fx + 90, fy + 17.54
    # Follow the right edge through V10. At 28.5 s the column has
    # nearly cleared the left edge but the return is still very narrow.
    if "centre_pier" not in parts:
        # Pier top stays fixed; its foot keeps the overlap with the cap.
        foot = cap_top - gallery_court.CENTRE_PIER_OVERLAP
        branch("Inner pier", (x, y, foot), (x, y, low + 4.465), 0.486, 0.486, "plaster")
    cabinet_block("Inner enclosure", (x, y, 1.956), (5.716, 1.226, 3.78), "Porcelain")
    cabinet_block("Inner footing", (x, y, 0.135), (5.662, 1.167, 0.211), "Silver edge")
    cabinet_block(
        "Enclosure slot", (x, y, 3.935), (5.684, 1.206, 0.178), "Graphite metal"
    )
    cabinet_block("Enclosure cap", (x, y, 4.082), (5.746, 1.285, 0.116), "Porcelain")
    for side in (-1, 1):
        for j in range(6):
            xx = x + (j - 2.5) * 0.943
            cabinet_block(
                "Enclosure intake",
                (xx, y + side * 0.616, 1.426),
                (0.922, 0.026, 1.717),
                "Silver edge",
            )
            for i in range(23):
                cabinet_block(
                    "Intake fin",
                    (xx, y + side * 0.631, 0.593 + i * 0.076),
                    (0.916, 0.018, 0.042),
                    "Graphite metal",
                )
            cabinet_block(
                "Panel joint",
                (xx + 0.471, y + side * 0.613, 3.071),
                (0.007, 0.009, 1.548),
                "Pearl",
            )
            cabinet_block(
                "Upper slot",
                (xx, y + side * 0.605, 3.931),
                (0.395, 0.022, 0.054),
                "sign",
            )
        for dx in (-2.661, 0, 2.661):
            cabinet_block(
                "Latch",
                (x + dx, y + side * 0.62, 3.293),
                (0.051, 0.03, 0.05),
                "sign",
            )
        cabinet_block(
            "Panel door",
            (x + side * 2.867, y, 1.911),
            (0.041, 1.066, 3.489),
            "Pearl",
        )
        cabinet_block(
            "Pull handle",
            (x + side * 2.9, y, 2.979),
            (0.039, 0.052, 1.058),
            "Silver edge",
        )
        for dy in (-0.306, 0.306):
            cabinet_block(
                "Side vent",
                (x + side * 2.847, y + dy, 3.94),
                (0.019, 0.358, 0.066),
                "sign",
            )


vestibule_lifts()
inner_pier()


def backlit_guide():
    # V11 at 36.25 s. The forward track passes above the post. Dimensions
    # and lateral placement in the adjoining aisle remain estimates.
    x, y, z = fx + 126.40, fy + 17.45, 4.278
    width, height = 8.217, 1.373
    key = "Service wayfinding"
    data["materials"][key] = {"maps": {}}
    sign = simple(key, (0.018, 0.021, 0.028), 0.281, 0.173, 2.17)
    texture = sign.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(data["studio_guide"])
    inputs = sign.node_tree.nodes["Principled BSDF"].inputs
    sign.node_tree.links.new(texture.outputs["Color"], inputs["Emission Color"])
    branch(
        "Service guide", (x, y, 0), (x, y, z + height / 2), 0.104, 0.104, rail_finish
    )
    branch("Service guide base", (x, y, 0), (x, y, 0.146), 0.241, 0.241, rail_finish)
    for side in (-1, 1):
        origin = (x, y + side * 0.173, z)
        block("Guide housing", origin, (width, 0.144, height), "sign")
        panel = geometry(
            dict(
                shape="box",
                name="Service panel",
                size=(width * 0.5 - 0.026, 0.006, height * 0.5 - 0.021),
                u=(0.0, 1.0),
                material=key,
                **{"class": "display"},
            )
        )
        ob = place("Service panel", panel, (x, y + side * 0.251, z))
        ob.rotation_quaternion = Quaternion(Z, pi if side > 0 else 0)
    for dz in (-0.48, 0.48):
        block("Guide bearer", (x, y, z + dz), (width - 0.27, 0.224, 0.109), rail_finish)


backlit_guide()


def west_aisle_sign():
    # F03, F04 and S07 show a second double guide between the check-in
    # totem and the garden. The post is an estimate using the aisle axis.
    # Use S12 and S09 as type references. Exact copy here is unknown.
    base = Vector((fx - 12.583, fy + 32.25, 0))
    top = 4.92
    branch(
        "West guide post",
        base,
        base + Vector(Z) * top,
        0.088,
        0.088,
        "Brushed wayfinding",
    )
    legends = (
        (
            ("国际/港/澳/台出发", "Intl & HK/Macao/Taiwan Departures"),
            ("国际/港/澳/台超规行李", "Oversized Baggage"),
            ("机场头等舱尊享区", "Airport Premium Lounge"),
            ("行李检查 A", "Baggage Check A"),
        ),
        (
            ("国内头等舱区", "Domestic Premium Lounge"),
            ("行李检查 C", "Baggage Check C"),
            ("国内超规行李", "Domestic Oversized Baggage"),
            ("行李检查 B", "Baggage Check B"),
        ),
    )
    for side in (-1, 1):
        for row in range(2):
            mid = base + Vector((side * 1.62, 0, top - 0.263 - 0.552 * row))
            block("West guide leaf", mid, (3.021, 0.117, 0.526), "Guide enamel")
            block(
                "West guide clasp",
                mid - Vector((side * 1.52, 0, 0)),
                (0.103, 0.073, 0.281),
                "Silver edge",
            )
            for face in (-1, 1):
                rot = Quaternion(Z, pi if face == 1 else 0)
                wing = -side * face
                zh, en = legends[(face + 1) // 2][wing + 1 + row]
                block(
                    "West guide icon",
                    mid + rot @ Vector((0.918 * wing, -0.064, 0)),
                    (0.343, 0.009, 0.343),
                    "Kiosk green",
                )
                for text, dx, dz, size in (
                    (zh, -0.329 * wing, 0.091, 0.216),
                    (en, -0.329 * wing, -0.111, 0.102),
                    ("→" if wing > 0 else "↑", 1.306 * wing, 0, 0.353),
                    ("✈" if row == 0 else "▣", 0.918 * wing, 0, 0.206),
                ):
                    curve = bpy.data.curves.new("Guide type", "FONT")
                    curve.font = font
                    curve.body = text
                    curve.align_x = curve.align_y = "CENTER"
                    curve.size = size * 2.54
                    curve.resolution_u = 3
                    curve.materials.append(material("Wayfinding white"))
                    ob = place(
                        "West guide type", curve, mid + rot @ Vector((dx, -0.073, dz))
                    )
                    ob.rotation_quaternion = rot @ Quaternion((1, 0, 0), pi / 2)


west_aisle_sign()
# S02, S11, and the walk facing the quay at 535-558 s. A diffuse
# return from the open roof reaches the wall and recessed glazing.
for x in range(-117, 118, 18):
    softbox(
        "Quay return",
        (x, 114.35, 14.46),
        (0, 1, -0.779),
        (16.85, 6.73),
        1788,
        (1, 0.907, 0.796),
    )

section = "Studio · Spring equipment"
# V11, 39.5-40.33 s. The low units appear only during fit-out.
# Keep this separate from the fixed architecture until corroborated.
for part, (dx, length, height) in enumerate(
    ((-2.54, 2.91, 1.186), (0.22, 2.53, 1.276), (2.62, 2.117, 1.251))
):
    x, y = fx + 126.63 + dx, fy - 10.55
    block(
        "Equipment base",
        (x, y, 0.085),
        (length - 0.111, 1.631, 0.154),
        "Graphite metal",
    )
    block(
        "Low unit", (x, y, height / 2 + 0.072), (length, 1.745, height - 0.144), "Pearl"
    )
    block(
        "Top sheet",
        (x, y, height + 0.017),
        (length + 0.031, 1.769, 0.034),
        "Silver edge",
    )
    if part:
        block(
            "Inset gap",
            (x, y + 0.875, height - 0.151),
            (length - 0.073, 0.037, 0.049),
            "Graphite metal",
        )
    else:
        block("Raised cover", (x, y, 1.416), (length, 0.678, 0.414), "Pearl")
bpy.data.collections[section].hide_render = True
bpy.data.collections[section].hide_viewport = True


def prepare_views():
    cameras = {}
    for name, spec in data["cameras"].items():
        ob = (
            scene.camera
            if not cameras
            else place(name, bpy.data.cameras.new(name), (0, 0, 0))
        )
        ob.name = name
        cam = ob.data
        cam.sensor_fit = "HORIZONTAL"
        cam.sensor_width = 36
        cam.clip_start = 0.05
        cam.clip_end = 500
        cam.lens = spec["lens"]
        cam.shift_y = spec["shift_y"]
        ob.location = spec["eye"]
        ob.rotation_quaternion = (Vector(spec["target"]) - ob.location).to_track_quat(
            "-Z", "Y"
        )
        ob["height_over_width"] = spec["aspect"]
        cameras[name] = ob
    return cameras


def select_view(name, width):
    scene.camera = cameras[name]
    scene.render.resolution_x = width
    scene.render.resolution_y = round(width * scene.camera["height_over_width"])


def animate_camera(track):
    # Integer Blender frames 1..720 correspond to 0..719 in the source movie.
    cam = bpy.data.cameras.new("Concourse")
    cam.sensor_width = 36
    cam.sensor_fit = "HORIZONTAL"
    cam.clip_start = 0.05
    cam.clip_end = 500
    holder = place("Walk · 24 fps", cam, track[0][0])
    holder.rotation_mode = "QUATERNION"
    for frame, (pos, (x, y, z, w), fov) in enumerate(track, 1):
        holder.location = pos
        holder.rotation_quaternion = (w, x, y, z)
        cam.lens = 18 * (9 / 16) / tan(radians(fov) * 0.5)
        for channel in ("location", "rotation_quaternion"):
            holder.keyframe_insert(data_path=channel, frame=frame)
        cam.keyframe_insert(data_path="lens", frame=frame)
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = len(track)
    scene.timeline_markers.new("Entrance", frame=1)
    scene.timeline_markers.new("Inspection", frame=529)
    scene.frame_set(1)
    scene["track_sha256"] = data["track_sha256"]


def save_native():
    # A packed file can be opened directly, without a web runtime or Python.
    scene.name = "XMN · T1 / F"
    if data.get("track"):
        animate_camera(data["track"])
    scene["study_sha256"] = data["study_sha256"]
    scene.unit_settings.system = "METRIC"
    scene["layout_sha256"] = data["world_sha256"]
    scene["purpose"] = (
        "Architectural study only. Ceiling and equipment positions estimated."
    )
    scene.render.filepath = "//F04.png"
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active
            view.region_3d.view_perspective = "CAMERA"
            view.region_3d.view_camera_zoom = 7
            view.overlay.show_overlays = False
            view.shading.color_type = "MATERIAL"
            view.clip_end = 600
    for obj in list(bpy.data.objects):
        if obj.hide_render:
            obj.hide_viewport = True
    for mat in cache.values():
        if mat.node_tree and "Principled BSDF" in mat.node_tree.nodes:
            mat.diffuse_color = (
                mat.node_tree.nodes["Principled BSDF"]
                .inputs["Base Color"]
                .default_value
            )
    for image in bpy.data.images:
        if (
            image.source == "GENERATED"
            and image.users
            and image.name == "Exterior luminance"
        ):
            image.file_format = "OPEN_EXR"
            image.pack()
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(
        filepath=str(job.parent / "F.blend"), compress=True, relative_remap=True
    )
    manifest = dict(
        layout_sha256=data["world_sha256"],
        study_sha256=data["study_sha256"],
        guide_sha256=data["guide_sha256"],
        track_sha256=data.get("track_sha256"),
        cameras=data["cameras"],
        blender=bpy.app.version_string,
        width=data["width"],
        samples=data["samples"],
        exposure=scene.view_settings.exposure,
    )
    (job.parent / "cameras.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


cameras = prepare_views()
# Treat the pin spots as secondary lights on this daytime pass.
for lamp in bpy.data.lights:
    if lamp.type in {"SPOT", "POINT"}:
        lamp.energy *= 0.14
scene.objects["Sun"].rotation_quaternion = (-Vector((0.184, 0.118, 1))).to_track_quat(
    "-Z", "Y"
)
scene.objects["Sun"].data.energy = 9.87
scene.objects["Sun"].data.angle = 0.042
scene.objects["Sun"].data.color = (1, 0.872, 0.709)
scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.89
scene.view_settings.look = "AgX - High Contrast"
scene.view_settings.exposure = 0.44
select_view("F04", data["width"])
save_native()
for name in data["views"]:
    select_view(name, data["width"])
    scene.render.filepath = str(job.parent / (name + ".png"))
    bpy.ops.render.render(write_still=True)
