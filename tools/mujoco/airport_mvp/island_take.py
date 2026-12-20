"""Blender worker for the ten-second F island review shot. Positions in metres."""

import json
import math
import runpy
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

job = Path(sys.argv[-1])
ctx = runpy.run_path(str(Path(__file__).with_name("cycles_scene.py")))
scene, cam, parts = ctx["scene"], ctx["cam"], ctx["parts"]
root = Path("outputs/mujoco/assets/rocketbox").resolve()
out = job.parent
still = ctx["data"].get("passengers")
if not still:
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.cycles.use_animated_seed = False
    scene.cycles.sample_clamp_indirect = 2.5
    scene.render.image_settings.compression = 10
    scene.view_settings.exposure = 0.77
    scene.render.fps = 24
fx, fy, _ = parts.get("column_0_2", parts["island_5_pod_wall"])["pos"]
camera = scene.camera


def material(key, color, gloss=0.44, metal=0):
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    mat = bpy.data.materials.new(key)
    mat.use_nodes = True
    bs = mat.node_tree.nodes["Principled BSDF"].inputs
    bs["Base Color"].default_value = (*color, 1)
    bs["Roughness"].default_value = gloss
    bs["Metallic"].default_value = metal
    return mat


def apparel(key):
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    mat = material(key, (0.3, 0.3, 0.3), 0.63)
    tree = mat.node_tree
    bs = tree.nodes["Principled BSDF"].inputs
    t = tree.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(str(root / (key + "_color.tga")))
    if key.endswith("opacity"):
        t.image.alpha_mode = "STRAIGHT"
        tree.links.new(t.outputs["Alpha"], bs["Alpha"])
    tree.links.new(t.outputs["Color"], bs["Base Color"])
    if key.endswith("body") and (root / (key + "_normal.tga")).exists():
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.inputs["Strength"].default_value = 0.44
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(root / (key + "_normal.tga")))
        tex.image.colorspace_settings.name = "Non-Color"
        tree.links.new(tex.outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs[0], bs["Normal"])
    return mat


def obj(name, mesh, parent=None):
    ob = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(ob)
    ob.parent = parent
    return ob


def make_bag(parent, tone, handle, gripped):
    import bmesh

    colors = [
        (0.028, 0.09, 0.145),
        (0.44, 0.10, 0.035),
        (0.44, 0.39, 0.32),
        (0.10, 0.11, 0.14),
        (0.23, 0.036, 0.046),
        (0.17, 0.31, 0.28),
    ]
    shell = material("ABS" + str(tone), colors[tone], 0.29, 0.29)
    black = material("rubber", (0.014, 0.015, 0.019), 0.56)
    steel = material("brushed silver", (0.52, 0.55, 0.57), 0.24, 0.84)
    bag = obj("Spinner", None, parent)
    hx, hy, hz = handle
    bag.location = (hx, hy + 0.10, 0)
    if not gripped:
        bag.rotation_euler.z = 0.32 - 0.25 * tone
    h = [0.56, 0.49, 0.63, 0.53, 0.58, 0.46][tone]

    def piece(p, d, m, r=0.01, wheel=False):
        key = str((d, m.name, r, wheel))
        mesh = bpy.data.meshes.get(key)
        if mesh is None:
            bm = bmesh.new()
            if wheel:
                bmesh.ops.create_cone(
                    bm,
                    cap_ends=True,
                    segments=18,
                    radius1=d[0],
                    radius2=d[0],
                    depth=d[1],
                )
            else:
                bmesh.ops.create_cube(bm, size=1)
                bmesh.ops.scale(bm, vec=Vector(d), verts=list(bm.verts))
            bmesh.ops.bevel(
                bm,
                geom=list(bm.edges),
                offset=r,
                segments=4,
                affect="EDGES",
                clamp_overlap=True,
            )
            mesh = bpy.data.meshes.new(key)
            bm.to_mesh(mesh)
            bm.free()
            mesh.materials.append(m)
        bit = obj("Case", mesh, bag)
        bit.location = p
        if wheel:
            bit.rotation_euler.y = math.pi / 2

    z = 0.071 + h / 2
    piece((0, 0, z), (0.365, 0.24, h), shell, 0.055)
    piece((0, 0, z), (0.364, 0.018, h - 0.018), black, 0.008)
    for s in (-1, 1):
        for j in range(-3, 4):
            piece((j * 0.042, s * 0.119, z), (0.018, 0.012, h - 0.105), shell, 0.006)
        for t in (-1, 1):
            piece((s * 0.134, t * 0.079, 0.035), (0.035, 0.032), black, 0.005, True)
            piece((s * 0.134, t * 0.079, 0.076), (0.025, 0.027, 0.052), black)
            piece((s * 0.152, t * 0.079, 0.035), (0.015, 0.004), steel, 0.001, True)
        piece(
            (s * 0.073, -0.10, (hz + h + 0.06) / 2),
            (0.014, 0.016, hz - h - 0.06),
            steel,
            0.004,
        )
        piece((s * 0.073, -0.10, h + 0.073), (0.031, 0.033, 0.028), black)
    piece((0, -0.10, hz), (0.17, 0.029, 0.027), black)
    piece((0, 0.03, h + 0.087), (0.135, 0.032, 0.028), black)
    piece((0.016, 0.125, z + h * 0.29), (0.065, 0.005, 0.024), steel, 0.002)
    if tone in (0, 2, 4):
        piece(
            (0.11, 0.129, z - 0.06),
            (0.046, 0.007, 0.117),
            material("Baggage tag", (0.83, 0.76, 0.52)),
            0.003,
        )
        for n in range(7):
            piece(
                (0.11, 0.134, z - 0.101 + n * 0.004),
                (0.036, 0.002, 0.0017),
                black,
                0.0003,
            )

    return bag


def ticket(parent, hand):
    """Paper slip in local hand space. Front edge points up towards the reader."""
    import bmesh

    card = obj("Boarding slip", None, parent)
    card.location = Vector(hand) + Vector((0.103, -0.088, 0.036))
    card.rotation_euler.x = -0.61
    for name, colour, size, offset in (
        ("Paper", (0.91, 0.89, 0.82), (0.178, 0.078, 0.0014), (0, 0, 0)),
        ("Blue strip", (0.018, 0.10, 0.29), (0.176, 0.016, 0.001), (0, -0.029, 0.001)),
        ("Stub", (0.08, 0.105, 0.13), (0.028, 0.033, 0.001), (0.056, 0.009, 0.001)),
    ):
        key = "Ticket " + name
        mesh = bpy.data.meshes.get(key)
        if not mesh:
            mesh = bpy.data.meshes.new(key)
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1)
            bmesh.ops.scale(bm, vec=Vector(size), verts=list(bm.verts))
            bm.to_mesh(mesh)
            bm.free()
            mesh.materials.append(material(key, colour, 0.75))
        obj(name, mesh, card).location = offset


people = []
cache = {}


def add(actor, x, y, yaw=90, scale=1, phase=0, tone=None, rate=1, height=0):
    if actor not in cache:
        folder = Path(ctx["data"]["baked"]) if still else out / "baked"
        with np.load(folder / (actor + ".npz")) as data:
            from face_mesh import refine_head

            cache[actor] = refine_head(dict(data))
    a = cache[actor]
    group = obj(actor, None)
    group.scale = (scale,) * 3
    # Raw motion goes down the local Y axis.
    ang = math.radians(yaw + 90)
    group.rotation_euler.z = ang
    geo = bpy.data.meshes.new(actor)
    geo.from_pydata(a["xyz"][0].tolist(), [], a["tri"].tolist())
    for key in a["materials"]:
        geo.materials.append(apparel(str(key)))
    geo.polygons.foreach_set("material_index", a["slots"].astype("i"))
    geo.polygons.foreach_set("use_smooth", np.ones(len(geo.polygons), bool))
    geo.uv_layers.new().data.foreach_set("uv", a["uv"].astype("f").ravel())
    geo.update()
    obj(actor, geo, group)
    if tone is not None:
        bag = make_bag(
            group, tone, a["handle"], bool(a["pull"]) or actor.endswith("_hold")
        )
        if still:
            from queue_study import surface_height

            bx, by, _ = bag.location
            case_x = x + scale * (bx * math.cos(ang) - by * math.sin(ang))
            case_y = y + scale * (bx * math.sin(ang) + by * math.cos(ang))
            bag.location.z = (surface_height(parts, case_x, case_y) - height) / scale
    if still and actor.endswith(("_hold", "_read")):
        phase %= len(a["xyz"])
        if actor.endswith("_read"):
            ticket(group, a["hands"][phase])
    dist = a["distance"]
    n = len(dist) - 1

    def pose(t):
        f = (t * 24 * rate if a["walking"] else t * 10) + phase
        if not a["walking"]:
            f = n - abs(f % (2 * n) - n)
        k = min(int(f), n - 1) if not a["walking"] else int(f) % n
        u = 1 if f == n and not a["walking"] else f % 1
        delta = (
            int(f) // n * dist[-1]
            + (1 - u) * dist[k]
            + u * dist[k + 1]
            - dist[phase % n]
        ) * scale
        group.location = (
            (x, y, height)
            if still
            else (
                fx + x + delta * math.sin(ang),
                fy + y - delta * math.cos(ang),
                0,
            )
        )
        vertices = a["xyz"][k] * (1 - u) + a["xyz"][k + 1] * u
        vertices[:, 2] -= vertices[:, 2].min()
        geo.vertices.foreach_set("co", vertices.ravel())
        geo.update()
        return tuple(group.location[:2])

    people.append(pose)


def movie_cast():
    # Two lanes, clear of the service desk and the camera. Speeds follow each gait.
    add("m07", 10.7, -9.3, 180, 1.015, 6, 0, 1.23)
    add("f08", -3.7, -7.3, 0, 0.98, 13, 1, 1.1)
    add("f01", 4.2, -9.6, 180, 0.95, 11, None, 1.15)
    add("m05", 17.85, -9.25, 180, 1, 21, 2, 1.13)
    add("m09", 3.0, -7.25, 0, 1, 7, None, 1.06)
    add("f07", -8.7, -7.4, 0, 1, 18, None, 1.1)
    # Kiosks, service desk, and travellers waiting for their turn.
    for i, (a, j) in enumerate(
        zip(
            ["m01", "f09", "m03", "f05", "m12", "f04", "m08"],
            [0, 1, 3, 4, 5, 6, 7],
            strict=True,
        )
    ):
        x, y, _ = parts["island_5_kiosk_" + str(j)]["pos"]
        add(
            a,
            x - fx,
            y - fy - 0.98,
            85 + i % 3 * 5,
            0.955 + 0.028 * (i % 4),
            i * 13,
            (i + 1) % 6 if i % 3 else None,
        )
    add("f02", 1.38, -2.95, -68, 0.984, 19)
    add("m08", -1.27, -2.96, -115, 0.97, 41)
    for i, (a, x, y, yaw, tone) in enumerate(
        [
            ("f02", 1.4, -4.75, 110, 5),
            ("m02", 2.3, -4.43, 116, None),
            ("f11", -2, -4.48, 65, 3),
            ("m10", -3, -4.08, 47, None),
            ("f03", 4.2, -2.38, 137, 2),
            ("m04", -5.6, -2.06, 85, 0),
            ("m11", 8.6, -2.15, 98, 4),
            ("f12", 8.1, -3.22, 78, None),
            ("m06", 6.3, -2.44, 71, 1),
            ("f09", -7.4, -2.33, 109, 1),
            ("m08", -10.6, -3.4, 54, 0),
            ("f05", -12, -3.55, 130, None),
            ("f04", -14, -5.8, 86, 3),
            ("m12", -13.3, -5.7, 125, None),
            ("f02", -17.4, -1.8, 9, None),
            ("m06", -18.3, -2.5, 48, 2),
            ("m03", 11.9, -3.9, 128, None),
            ("f11", 12.7, -4.05, 122, 1),
            ("f09", 13.6, 0.3, 55, 2),
            ("m01", 15.4, 1.6, 98, 0),
            ("f12", 10.9, 5.2, 101, None),
            ("m02", 11.4, 6.5, 60, 2),
        ]
    ):
        add(a, x, y, yaw, 0.947 + 0.024 * (i % 5), i * 17 % 108, tone)


def frame(i):
    t = i / 24
    centres = [pose(t) for pose in people]
    eye = Vector(
        (fx + 13.4 - 0.97 * t, fy - 14.7 + 0.052 * t, 0.66 + 0.009 * math.sin(13 * t))
    )
    target = Vector((fx + 0.1 + 0.145 * t, fy + 0.65, 2.56 + 0.025 * t))
    camera.location = eye
    camera.rotation_quaternion = (target - eye).to_track_quat("-Z", "Y")
    cam.lens = 23.2 - 0.235 * t
    scene.render.filepath = str(out / "frames" / f"{i:04}.png")
    (out / "frames" / f"{i:04}.json").write_text(
        json.dumps(
            dict(eye=list(eye), target=list(target), lens=cam.lens, people=centres)
        ),
        encoding="utf-8",
    )
    bpy.ops.render.render(write_still=True)


if still:
    for passenger in still:
        add(**passenger)
    for pose in people:
        pose(0)
    for view in ctx["data"]["views"]:
        ctx["render_view"](view)
else:
    movie_cast()
    for i in ctx["data"]["frames"]:
        frame(i)
