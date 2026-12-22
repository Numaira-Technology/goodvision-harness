"""A generic handset in metres with the screen facing local +Z."""

import math

import bmesh
import bpy
from mathutils import Matrix

_W, _L, _T = 0.075, 0.155, 0.009


def _mat(name, color, metallic, roughness, coat=0.0, coat_rough=0.03):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.0)
    m.metallic, m.roughness = metallic, roughness
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    values = {
        "Base Color": (*color, 1.0),
        "Metallic": metallic,
        "Roughness": roughness,
        "IOR": 1.52,
        "Coat Weight": coat,
        "Coat Roughness": coat_rough,
    }
    for key, value in values.items():
        if key in b.inputs:
            b.inputs[key].default_value = value
    return m


def _paint(bm, faces, mats):
    bm.normal_update()
    for f in faces:
        nz = f.normal.z
        f.material_index = mats[0] if nz > 0.7 else mats[2] if nz < -0.7 else mats[1]
        f.smooth = max(abs(c) for c in f.normal) < 0.999


def _rrect(w, h, r, seg=12):
    pts = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        cx, cy = sx * (w / 2 - r), sy * (h / 2 - r)
        for i in range(seg + 1):
            a = math.pi / 2 * (k + i / seg)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _slab(bm, x, y, w, h, r, z0, z1, rim, mats):
    before = set(bm.faces)
    pts = _rrect(w, h, r)
    bot = [bm.verts.new((x + px, y + py, z0)) for px, py in pts]
    top = [bm.verts.new((x + px, y + py, z1)) for px, py in pts]
    ft = bm.faces.new(top)
    fb = bm.faces.new(bot[::-1])
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    bmesh.ops.bevel(
        bm,
        geom=list(ft.edges) + list(fb.edges),
        offset=rim,
        segments=5,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )
    _paint(bm, set(bm.faces) - before, mats)


def _disk(bm, x, y, r, z0, z1, mat):
    before = set(bm.faces)
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=48,
        radius1=r,
        radius2=r,
        depth=z1 - z0,
        matrix=Matrix.Translation((x, y, (z0 + z1) / 2)),
    )
    _paint(bm, set(bm.faces) - before, (mat, mat, mat))


def _key(bm, y, h, mat):
    before = set(bm.faces)
    g = bmesh.ops.create_cube(
        bm,
        size=1.0,
        matrix=Matrix.Translation((_W / 2 + 0.0002, y, 0.0))
        @ Matrix.Diagonal((0.0012, h, 0.0028, 1.0)),
    )
    edges = list({e for v in g["verts"] for e in v.link_edges})
    bmesh.ops.bevel(
        bm,
        geom=edges,
        offset=0.0004,
        segments=3,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )
    _paint(bm, set(bm.faces) - before, (mat, mat, mat))


def build_phone(collection, rig, bone_name, world_matrix):
    mats = (
        _mat("phone_black_glass", (0.004, 0.004, 0.005), 0.0, 0.02, 1.0, 0.02),
        _mat("phone_aluminium_frame", (0.62, 0.63, 0.65), 1.0, 0.32),
        _mat("phone_frosted_back", (0.045, 0.055, 0.07), 0.0, 0.38, 0.6, 0.25),
    )
    bm = bmesh.new()
    _slab(bm, 0.0, 0.0, _W, _L, 0.010, -_T / 2, _T / 2, 0.0025, (0, 1, 2))
    cx, cy, back = 0.019, 0.053, -_T / 2
    _slab(
        bm, cx, cy, 0.020, 0.032, 0.007, back - 0.0012, back + 0.0003, 0.0004, (2, 1, 2)
    )
    for dy in (0.0078, -0.0078):
        _disk(bm, cx, cy + dy, 0.0056, back - 0.0020, back - 0.0010, 1)
        _disk(bm, cx, cy + dy, 0.0043, back - 0.0021, back - 0.0015, 0)
    _key(bm, 0.040, 0.022, 1)
    _key(bm, 0.012, 0.012, 1)

    mesh = bpy.data.meshes.new("Phone")
    bm.to_mesh(mesh)
    bm.free()
    for m in mats:
        mesh.materials.append(m)

    itinerary(mesh)
    body = bpy.data.objects.new("Phone", mesh)
    collection.objects.link(body)
    pb = rig.pose.bones[bone_name]
    parent = (
        rig.matrix_world @ pb.matrix @ Matrix.Translation((0.0, pb.bone.length, 0.0))
    )
    body.parent = rig
    body.parent_type = "BONE"
    body.parent_bone = bone_name
    body.matrix_parent_inverse = parent.inverted()
    body.matrix_basis = Matrix(world_matrix)
    return body


def itinerary(mesh):
    """Synthetic travel screen, packed into the rig for offline renders."""
    import tempfile
    from pathlib import Path

    import blf
    import imbuf
    import numpy as np

    w, h = 384, 792
    letters = imbuf.new((w, h))
    filename = str(
        Path(bpy.utils.system_resource("DATAFILES"))
        / "fonts"
        / "Noto Sans CJK Regular.woff2"
    )
    font = blf.load(filename)
    if font < 0:
        raise RuntimeError("Restore the CJK font shipped with Blender")
    with blf.bind_imbuf(font, letters):
        blf.color(font, 1, 1, 1, 1)

        def line(x, y, size, text):
            blf.size(font, size)
            blf.position(font, x, h - y, 0)
            blf.draw_buffer(font, text)

        line(42, 54, 15, "10:24")
        line(42, 124, 31, "我的行程")
        line(49, 191, 16, "今日出行    /    国内航班")
        line(49, 260, 35, "厦门    →    上海")
        line(49, 293, 18, "Xiamen                 Shanghai")
        line(48, 373, 16, "计划起飞                预计到达")
        line(48, 414, 30, "12:30         14:15")
        line(48, 515, 23, "自助值机")
        line(48, 558, 17, "出发大厅    /    F 岛")
        line(48, 626, 20, "行李托运")
        line(152, 708, 20, "查看详情")
    blf.unload(filename)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "Travel.png")
        imbuf.write(letters, filepath=path)
        glyphs = bpy.data.images.load(path, check_existing=False)
        alpha = np.array(glyphs.pixels[:], dtype="f").reshape(h, w, 4)[::-1, :, 3:4]
        bpy.data.images.remove(glyphs)
    # Texture coordinates are relative to the glass so it can move with the hand.
    px = np.ones((h, w, 4), dtype="f")
    rgb = px[:, :, :3]
    rgb[:] = (0.009, 0.02, 0.044)
    rgb[150:454, 26:-26] = (0.018, 0.107, 0.253)
    rgb[329:331, 48:-48] = (0.12, 0.32, 0.53)
    rgb[474:654, 26:-26] = (0.032, 0.055, 0.09)
    rgb[584:586, 48:-48] = (0.055, 0.085, 0.115)
    rgb[672:729, 26:-26] = (0.02, 0.24, 0.43)
    rgb[41:49, 302:339] = (0.65, 0.79, 0.89)
    rgb[757:762, 142:242] = (0.48, 0.56, 0.63)
    rgb += alpha * (0.89 - rgb)
    y, x = np.ogrid[:h, :w]
    rim = np.hypot(np.maximum(abs(x - 192) - 151, 0), np.maximum(abs(y - 396) - 355, 0))
    rgb[(rim > 34) | ((x - 192) ** 2 + (y - 32) ** 2 < 11**2)] = 0.001
    image = bpy.data.images.new("Itinerary", width=w, height=h, float_buffer=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(px[::-1].ravel())
    image.pack()
    uv = mesh.uv_layers.new(name="Display")
    for loop in mesh.loops:
        x, y, _ = mesh.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = (0.5 + x / 0.070, 0.5 + y / 0.150)
    mat = mesh.materials[0].copy()
    mat.name = "Flight display"
    mesh.materials.append(mat)
    for face in mesh.polygons:
        if face.center.z > _T / 2 - 0.00001 and face.normal.z > 0.999:
            face.material_index = len(mesh.materials) - 1
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    # The glass includes the bezel, so its outer UVs run beyond the
    # active display. Repeating the itinerary makes the frame light up.
    texture.extension = "CLIP"
    tree.links.new(texture.outputs["Color"], bs.inputs["Emission Color"])
    bs.inputs["Emission Strength"].default_value = 0.66
    bs.inputs["Coat Weight"].default_value = 0
    bs.inputs["Specular IOR Level"].default_value = 0.075
    bs.inputs["Roughness"].default_value = 0.25
    mesh.update()
