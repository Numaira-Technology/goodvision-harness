"""Build in Blender the MetaHuman that "metahuman_export.py local" wrote.

The body comes from its DNA, so it has Epic's correctives. An unrigged head has
no DNA. Its mesh hangs on the body's skeleton with a neutral face.
"""

import importlib
import json
import struct
import typing

import numpy as np

ADDON = "bl_ext.user_default.mfb.blender"
DTYPES = {"F32": "<f4", "U32": "<u4", "I32": "<i4", "U16": "<u2"}
# Material slots of the head. The other shells need Unreal's own shaders.
SKIN, TEETH, EYES = 0, 1, (3, 4)
# How far the shoe's sole reaches below the bare foot, and its back past the heel.
SOLE_M, HEEL_M = 0.022, 0.012
# Below this height only her arms show. Shirt, trousers and shoes hide the rest.
BARE_M = 1.0
JEANS_M = 0.85  # On F, whose sweater starts just above.


class Person(typing.NamedTuple):
    body: object
    skin: list
    worn: list
    hair: list
    full: object  # The skin as it was before the covered part was removed.


def read_safetensors(path):
    data = path.read_bytes()
    (size,) = struct.unpack_from("<Q", data)
    header = json.loads(data[8 : 8 + size])
    meta = header.pop("__metadata__", {})
    tensors = {
        name: np.frombuffer(
            data[8 + size + t["data_offsets"][0] : 8 + size + t["data_offsets"][1]],
            DTYPES[t["dtype"]],
        ).reshape(t["shape"])
        for name, t in header.items()
    }
    return tensors, meta


def from_unreal(points):
    """Centimetres, left-handed, facing +Y to metres, right-handed, facing -Y."""
    return np.asarray(points, float) * (0.01, -0.01, 0.01)


def keep_bones(names, parents, wanted):
    """For each bone the nearest one up its chain that the skeleton has, or None."""
    out = []
    # Unreal lists parents first.
    for name, parent in zip(names, parents, strict=True):
        above = out[parent] if parent >= 0 else None
        out.append(name if name in wanted else above)
    return out


def weld(points):
    """Join the copies of a vertex that Unreal makes along seams."""
    _, first, joined = np.unique(
        np.round(points, 6), axis=0, return_index=True, return_inverse=True
    )
    return first, joined.ravel()


def with_weights(fitted, sizes):
    """The fitted clothes, skinned like the garment size they were made from."""
    for tensors, meta in sizes:
        if all(
            np.array_equal(fitted[k], tensors[k])
            for k in ("triangles", "uvs", "materials")
        ):
            skeleton = {k: tensors[k] for k in ("bones", "weights", "parents")}
            return fitted | skeleton, meta
    raise ValueError("No garment size has the same mesh as the fitted clothes")


def warp(source, target):
    """Smooth map of space that carries source points onto target points."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    n = len(source)
    flat = np.column_stack([np.ones(n), source])
    system = np.zeros((n + 4, n + 4))
    system[:n, :n] = np.linalg.norm(source[:, None] - source[None], axis=2)
    system[:n, n:], system[n:, :n] = flat, flat.T
    weights = np.linalg.solve(system, np.concatenate([target, np.zeros((4, 3))]))

    def apply(points):
        out = np.empty((len(points), 3))
        for i in range(0, len(points), 20000):
            p = np.asarray(points[i : i + 20000], float)
            near = np.sqrt(
                np.maximum(
                    (p**2).sum(1)[:, None] - 2 * p @ source.T + (source**2).sum(1), 0
                )
            )
            basis = np.column_stack([near, np.ones(len(p)), p])
            out[i : i + 20000] = basis @ weights
        return out

    return apply


def same_spots(a, b, count=600):
    """Points on head a and where the same skin is on head b.

    Both use Epic's face UVs. Vertex numbers differ between exports.
    """
    ia, ib = (np.unique(h["triangles"][h["materials"][:, 0] == SKIN]) for h in (a, b))
    ia = ia[np.linspace(0, len(ia) - 1, count).astype(int)]
    ia = ia[weld(a["points"][ia])[0]]
    gaps = np.linalg.norm(a["uvs"][ia][:, None] - b["uvs"][ib][None], axis=2)
    if gaps.min(1).max() > 2e-3:
        raise ValueError("The heads do not share their UV layout")
    return from_unreal(a["points"][ia]), from_unreal(b["points"][ib[gaps.argmin(1)]])


def covered(points, normals, tree, reach=0.05):
    """Which skin points have cloth right above them."""
    from mathutils import Vector

    return np.array(
        [
            tree.ray_cast(Vector(p) - Vector(n) * 0.01, Vector(n), reach)[0] is not None
            for p, n in zip(points, normals, strict=True)
        ]
    )


def hang(mesh, body):
    """Make a mesh in the body's rest space follow its skeleton."""
    from mathutils import Matrix

    mesh.parent = body
    mesh.matrix_parent_inverse = Matrix.Identity(4)
    mesh.matrix_basis = Matrix.Identity(4)
    for old in [m for m in mesh.modifiers if m.type == "ARMATURE"]:
        mesh.modifiers.remove(old)
    mesh.modifiers.new("Skeleton", "ARMATURE").object = body


def make_mesh(name, tensors, meta, slots, body):
    """One object from the triangles in these material slots."""
    import bpy

    chosen = np.isin(tensors["materials"][:, 0], slots)
    # The handedness changes, and with it the winding.
    corners = tensors["triangles"][chosen][:, ::-1]
    points = from_unreal(tensors["points"])
    first, joined = weld(points)
    used, faces = np.unique(joined[corners], return_inverse=True)
    faces = faces.reshape(-1, 3)
    solid = np.array([len(set(f)) == 3 for f in faces.tolist()])
    faces, corners = faces[solid], corners[solid]
    data = bpy.data.meshes.new(name)
    data.from_pydata(points[first[used]].tolist(), [], faces.tolist())
    if len(data.polygons) != len(faces):
        raise ValueError(f"{name}: Blender dropped faces")
    uv = tensors["uvs"][corners.ravel()].copy()
    uv[:, 1] = 1 - uv[:, 1]
    data.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())
    slot = np.searchsorted(slots, tensors["materials"][chosen][solid][:, 0])
    data.polygons.foreach_set("material_index", slot.astype(np.int32))
    data.shade_smooth()
    obj = bpy.data.objects.new(name, data)
    body.users_collection[0].objects.link(obj)
    kept = keep_bones(
        meta["bones"].split(), tensors["parents"][:, 0], body.data.bones.keys()
    )
    totals = {}
    vertices = first[used]
    for v, (bones, weights) in enumerate(
        zip(tensors["bones"][vertices], tensors["weights"][vertices], strict=True)
    ):
        for bone, weight in zip(bones, weights, strict=True):
            if weight:
                if kept[bone] is None:
                    raise ValueError(f"{name} hangs on a bone the body lacks")
                key = kept[bone], v
                totals[key] = totals.get(key, 0) + float(weight)
    for (bone, v), weight in totals.items():
        group = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
        group.add([v], weight, "REPLACE")
    hang(obj, body)
    return obj


def make_strands(name, tensors, move, body, thinnest=0.00003):
    """Hair curves fixed to the head bone."""
    import bpy

    groups = sorted({k.split(".")[0] for k in tensors})
    counts = np.concatenate([tensors[f"{g}.counts"].ravel() for g in groups])
    points = np.concatenate([tensors[f"{g}.points"] for g in groups])
    radii = np.concatenate([tensors[f"{g}.radii"].ravel() for g in groups])
    data = bpy.data.hair_curves.new(name)
    data.add_curves(counts.astype(int).tolist())
    data.attributes["position"].data.foreach_set(
        "vector", move(from_unreal(points)).astype(np.float32).ravel()
    )
    radius = data.attributes.get("radius") or data.attributes.new(
        "radius", "FLOAT", "POINT"
    )
    width = np.maximum(radii / 100, thinnest).astype(np.float32)
    radius.data.foreach_set("value", width)
    obj = bpy.data.objects.new(name, data)
    body.users_collection[0].objects.link(obj)
    obj.parent, obj.parent_type, obj.parent_bone = body, "BONE", "head"
    # Blender parents to the tail of a bone.
    bone = body.data.bones["head"]
    tail = bone.matrix_local.copy()
    tail.translation = bone.tail_local
    obj.matrix_parent_inverse = tail.inverted()
    return obj


class Nodes:
    """A Principled material fed from the exported textures."""

    def __init__(self, name, folder, **values):
        import bpy

        self.folder, self.images = folder, bpy.data.images
        self.material = bpy.data.materials.new(name)
        self.material.use_nodes = True
        self.tree = self.material.node_tree
        self.shader = self.tree.nodes["Principled BSDF"]
        for key, value in values.items():
            self.shader.inputs[key.replace("_", " ")].default_value = value

    def new(self, kind, **values):
        node = self.tree.nodes.new(f"ShaderNode{kind}")
        for key, value in values.items():
            setattr(node, key, value)
        return node

    def link(self, out, to):
        self.tree.links.new(out, to)

    def texture(self, file, data=False, vector=None, extension="REPEAT"):
        node = self.new("TexImage", extension=extension)
        node.image = self.images.load(str(self.folder / file), check_existing=True)
        node.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        if vector:
            self.link(vector, node.inputs["Vector"])
        return node.outputs["Color"]

    def times(self, color, by):
        node = self.new("Mix", data_type="RGBA", blend_type="MULTIPLY")
        node.inputs["Factor"].default_value = 1
        self.link(color, node.inputs["A"])
        if isinstance(by, (tuple, list, np.ndarray)):
            node.inputs["B"].default_value = (*map(float, by[:3]), 1)
        else:
            self.link(by, node.inputs["B"])
        return node.outputs["Result"]

    def blend(self, a, b, by):
        node = self.new("Mix", data_type="RGBA")
        self.link(by, node.inputs["Factor"])
        self.link(a, node.inputs["A"])
        self.link(b, node.inputs["B"])
        return node.outputs["Result"]

    def scaled_uv(self, scale):
        uv = self.new("TexCoord")
        node = self.new("Mapping")
        node.inputs["Scale"].default_value = (scale, scale, 1)
        # About the middle of the texture.
        node.inputs["Location"].default_value = (0.5 - scale / 2,) * 2 + (0,)
        self.link(uv.outputs["UV"], node.inputs["Vector"])
        return node.outputs["Vector"]

    def relief(self, file, strength=1.0, vector=None):
        """Unreal's normal maps have green pointing down."""
        color = self.texture(file, data=True, vector=vector)
        split, join = self.new("SeparateColor"), self.new("CombineColor")
        flip = self.new("Math", operation="SUBTRACT")
        flip.inputs[0].default_value = 1
        self.link(color, split.inputs[0])
        self.link(split.outputs["Red"], join.inputs["Red"])
        self.link(split.outputs["Green"], flip.inputs[1])
        self.link(flip.outputs[0], join.inputs["Green"])
        # Two-channel maps lose blue. Up is right for all but steep slopes.
        join.inputs["Blue"].default_value = 1
        node = self.new("NormalMap")
        node.inputs["Strength"].default_value = strength
        self.link(join.outputs[0], node.inputs["Color"])
        self.link(node.outputs["Normal"], self.shader.inputs["Normal"])

    def color(self, out):
        self.link(out, self.shader.inputs["Base Color"])
        return self.material


def skin(name, folder, color, normal, gain=(1, 1, 1)):
    nodes = Nodes(
        name,
        folder,
        Roughness=0.52,
        Subsurface_Weight=0.35,
        Subsurface_Scale=0.004,
        Subsurface_Radius=(1.0, 0.35, 0.2),
        Specular_IOR_Level=0.4,
    )
    nodes.relief(normal)
    return nodes.color(nodes.times(nodes.texture(color), gain))


def eye(folder, maps, iris=0.1742):
    """Sclera with the iris laid on it. A clear coat stands for the cornea."""
    nodes = Nodes("Eye", folder, Roughness=0.35, Coat_Weight=1, Coat_Roughness=0.03)
    white = nodes.times(nodes.texture(maps["Sclera Basecolor"]), (0.83, 0.76, 0.72))
    inner = nodes.scaled_uv(0.5 / iris)
    ring = nodes.texture(maps["Iris"], vector=inner, extension="EXTEND")
    # Epic's brown is lit through a cornea that this eye does not have.
    ring = nodes.times(ring, (0.55, 0.45, 0.38))
    away = nodes.new("VectorMath", operation="DISTANCE")
    away.inputs[1].default_value = (0.5, 0.5, 0)
    nodes.link(inner, away.inputs[0])
    edge = nodes.new("MapRange")
    for key, value in zip(
        ("From Min", "From Max", "To Min", "To Max"), (0.44, 0.5, 1, 0), strict=True
    ):
        edge.inputs[key].default_value = value
    nodes.link(away.outputs["Value"], edge.inputs["Value"])
    return nodes.color(nodes.blend(white, ring, edge.outputs["Result"]))


def cloth(name, folder, maps, color):
    nodes = Nodes(name, folder, Roughness=0.9, Sheen_Weight=0.15)
    nodes.relief(maps["normalmap"], 1.0)
    # Occlusion is in red only. The other channels hold unrelated masks.
    split = nodes.new("SeparateColor")
    nodes.link(nodes.texture(maps["AO"], data=True), split.inputs[0])
    return nodes.color(nodes.times(split.outputs["Red"], color))


def hair_material(name, melanin):
    import bpy

    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    shader = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    shader.parametrization = "MELANIN"
    # Without a difference between strands, black hair renders as one dark sheet.
    info = tree.nodes.new("ShaderNodeHairInfo")
    vary = tree.nodes.new("ShaderNodeMapRange")
    vary.inputs["To Min"].default_value = melanin - 0.10
    vary.inputs["To Max"].default_value = melanin
    tree.links.new(info.outputs["Random"], vary.inputs["Value"])
    tree.links.new(vary.outputs["Result"], shader.inputs["Melanin"])
    tree.links.new(info.outputs["Random"], shader.inputs["Random"])
    shader.inputs["Melanin Redness"].default_value = 0.3
    shader.inputs["Roughness"].default_value = 0.28
    shader.inputs["Radial Roughness"].default_value = 0.35
    shader.inputs["Random Roughness"].default_value = 0.2
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(shader.outputs[0], out.inputs["Surface"])
    return material


def pixels(path):
    """Linear colour of an image, first row at the bottom."""
    import bpy

    image = bpy.data.images.load(str(path), check_existing=True)
    flat = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(flat)
    rgb = flat.reshape(image.size[1], image.size[0], -1)[..., :3]
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def look_up(picture, uv):
    """The body's UVs lie in the second UDIM tile, though it has one texture."""
    size = np.array(picture.shape[1::-1])
    x, y = (np.asarray(uv) % 1 * size).astype(int).T
    return picture[y, x]


def seam_gain(head, body, face_color, body_color):
    """What to multiply the body's grey skin with to continue the face's tone.

    Unreal tints it by the skin tone chosen in the editor. Where neck and body
    meet, both textures show the same skin.
    """
    from mathutils.kdtree import KDTree

    def vertex_uvs(obj):
        uv = np.zeros((len(obj.data.vertices), 2))
        layer = obj.data.uv_layers[0].data
        for loop in obj.data.loops:
            uv[loop.vertex_index] = layer[loop.index].uv
        return uv

    tree = KDTree(len(body.data.vertices))
    for i, v in enumerate(body.data.vertices):
        tree.insert(v.co, i)
    tree.balance()
    pairs = [
        (i, near[1])
        for i, v in enumerate(head.data.vertices)
        if (near := tree.find(v.co))[2] < 0.001
    ]
    if len(pairs) < 50:
        raise ValueError(f"Head and body share only {len(pairs)} vertices")
    i, j = np.array(pairs).T
    a = look_up(face_color, vertex_uvs(head)[i])
    b = look_up(body_color, vertex_uvs(body)[j])
    return np.median(a, 0) / np.median(b, 0)


def borrow_shoes(rig, body, skins):
    """The F passenger's sneakers, moved from her feet to these."""
    from mathutils import Matrix, Vector

    out = []
    points = np.array([v.co for v in skins.data.vertices])
    for s in "lr":
        source = next(
            o for o in rig.children_recursive if o.name == f"Traveller.shoe_{s}"
        )
        bone = rig.pose.bones[f"foot_{s}"]
        at_rest = bone.bone.matrix_local @ bone.matrix.inverted()
        to_rest = at_rest @ rig.matrix_world.inverted() @ source.matrix_world
        shoe = source.copy()
        shoe.data = source.data.copy()
        body.users_collection[0].objects.link(shoe)
        shoe.parent_type, shoe.hide_render = "OBJECT", False
        shoe.data.transform(to_rest)
        old, new = (
            Vector((b[f"ball_{s}"].head_local - b[f"foot_{s}"].head_local).to_2d())
            for b in (rig.data.bones, body.data.bones)
        )
        shoe.data.transform(Matrix.Rotation(-old.angle_signed(new), 4, "Z"))
        c = np.array([v.co for v in shoe.data.vertices])
        side = 1 if s == "l" else -1
        foot = points[(points[:, 0] * side > 0) & (points[:, 2] < 0.05)]
        shift = [
            (foot[:, 0].min() + foot[:, 0].max() - c[:, 0].min() - c[:, 0].max()) / 2,
            foot[:, 1].max() + HEEL_M - c[:, 1].max(),
            foot[:, 2].min() - SOLE_M - c[:, 2].min(),
        ]
        shoe.data.transform(Matrix.Translation(shift))
        group = shoe.vertex_groups.new(name=f"foot_{s}")
        group.add(range(len(shoe.data.vertices)), 1, "REPLACE")
        hang(shoe, body)
        out.append(shoe)
    return out


LOWER = ("pelvis", "thigh_l", "thigh_r", "calf_l", "calf_r")


def leg_frames(joints):
    """Per bone of the lower body: where it starts, its direction and length."""
    middle = (joints["thigh_l"] + joints["thigh_r"]) / 2
    out = {"pelvis": (middle, np.array([0, 0, -1.0]), 1.0)}
    for s in "lr":
        for bone, end in (("thigh", "calf"), ("calf", "foot")):
            along = joints[f"{end}_{s}"] - joints[f"{bone}_{s}"]
            size = np.linalg.norm(along)
            out[f"{bone}_{s}"] = joints[f"{bone}_{s}"], along / size, size
    return out


def refit(points, weights, old, new):
    """Carry clothes from one body's legs to another's.

    Weights have a column per bone in LOWER. Each bone turns and stretches its
    share of the cloth. Across the bone everything grows with the hip width.
    """
    from passenger_metahuman import turn

    wide = np.linalg.norm(new["thigh_l"] - new["thigh_r"])
    wide /= np.linalg.norm(old["thigh_l"] - old["thigh_r"])
    before, after = leg_frames(old), leg_frames(new)
    out = np.zeros_like(points)
    for column, bone in enumerate(LOWER):
        (start, axis, size), (to, to_axis, to_size) = before[bone], after[bone]
        away = points - start
        along = (away @ axis)[:, None] * axis
        shaped = (away - along) * wide + along * to_size / size
        out += weights[:, column : column + 1] * (to + shaped @ turn(axis, to_axis).T)
    return out


def borrow_jeans(rig, body):
    """The F passenger's jeans, refitted: Epic's only outfit has shorts."""
    import bmesh

    parts = rig.users_collection[0].objects
    source = next(o for o in parts if o.name.startswith("Traveller.surface"))
    jeans = source.copy()
    jeans.data = source.data.copy()
    jeans.name, jeans.hide_render = "Jeans", False
    body.users_collection[0].objects.link(jeans)
    points = np.array([v.co for v in jeans.data.vertices])
    if jeans.data.shape_keys:
        # Keys would keep showing the old shape, whatever the vertices say.
        mix = jeans.shape_key_add(name="Mix", from_mix=True)
        points = np.array([p.co for p in mix.data])
        jeans.shape_key_clear()
    names = {g.index: g.name for g in jeans.vertex_groups}
    alias = {"foot_l": "calf_l", "ball_l": "calf_l", "spine_01": "pelvis"}
    alias |= {k.replace("_l", "_r"): v.replace("_l", "_r") for k, v in alias.items()}
    weights = np.zeros((len(points), len(LOWER)))
    others = np.zeros(len(points))
    for v in jeans.data.vertices:
        for g in v.groups:
            name = alias.get(names[g.group], names[g.group])
            if name in LOWER:
                weights[v.index, LOWER.index(name)] += g.weight
            else:
                others[v.index] += g.weight
    keep = (points[:, 2] < JEANS_M) & (weights.sum(1) > others)
    weights /= np.maximum(weights.sum(1), 1e-6)[:, None]
    old, new = (
        {b.name: np.array(b.head_local) for b in skeleton.data.bones}
        for skeleton in (rig, body)
    )
    placed = refit(points, weights, old, new)
    jeans.data.vertices.foreach_set("co", placed.astype(np.float32).ravel())
    # Moved vertices do not take their old normals along.
    if "custom_normal" in jeans.data.attributes:
        jeans.data.attributes.remove(jeans.data.attributes["custom_normal"])
    jeans.vertex_groups.clear()
    for column, bone in enumerate(LOWER):
        group = jeans.vertex_groups.new(name=bone)
        for i in np.flatnonzero(keep & (weights[:, column] > 1e-3)):
            group.add([int(i)], float(weights[i, column]), "REPLACE")
    work = bmesh.new()
    work.from_mesh(jeans.data)
    work.verts.ensure_lookup_table()
    gone = [work.verts[i] for i in np.flatnonzero(~keep)]
    bmesh.ops.delete(work, geom=gone, context="VERTS")
    work.to_mesh(jeans.data)
    work.free()
    for old_modifier in [m for m in jeans.modifiers if m.type != "SUBSURF"]:
        jeans.modifiers.remove(old_modifier)
    hang(jeans, body)
    jeans.modifiers.move(len(jeans.modifiers) - 1, 0)
    lighten(jeans)
    return jeans


def tree_of(mesh):
    from mathutils.bvhtree import BVHTree

    data = mesh.data
    return BVHTree.FromPolygons(
        [v.co for v in data.vertices], [p.vertices for p in data.polygons]
    )


def tuck(jeans, skin, start=0.77, end=0.83, gap=0.003):
    """Draw the waist in to the skin, so that the shirt can hang over it.

    The seat below is only kept from sinking into the skin.
    """
    tree = tree_of(skin)
    for v in jeans.data.vertices:
        if v.co.z < 0.6:
            continue
        spot, normal, *_ = tree.find_nearest(v.co)
        out = (v.co - spot).dot(normal)
        share = min(1.0, max(0.0, (v.co.z - start) / (end - start)))
        v.co += normal * (gap - out) * (share if out > gap else 1)


def follow_hips(jeans, skin, start=0.70, end=0.77):
    """Give the seat and waist the weights of the skin under them.

    F's hips were hidden by her sweater, and hang on her thighs far up.
    """
    from mathutils.kdtree import KDTree

    tree = KDTree(len(skin.data.vertices))
    for v in skin.data.vertices:
        tree.insert(v.co, v.index)
    tree.balance()
    names = {g.index: g.name for g in skin.vertex_groups}
    own = {g.index: g.name for g in jeans.vertex_groups}
    for v in jeans.data.vertices:
        share = min(1.0, (v.co.z - start) / (end - start))
        if share <= 0:
            continue
        blend = {own[g.group]: g.weight * (1 - share) for g in v.groups}
        near = tree.find_n(v.co, 4)
        for _, i, _ in near:
            for g in skin.data.vertices[i].groups:
                name = names[g.group]
                blend[name] = blend.get(name, 0) + g.weight * share / len(near)
        for name, weight in blend.items():
            group = jeans.vertex_groups.get(name) or jeans.vertex_groups.new(name=name)
            group.add([v.index], weight, "REPLACE")


def outer_layer(shirt, skin, reach=0.008, below=1.27):
    """Drop the turned-in cloth of the hems, but not the doubled collar.

    It takes no part in how the shirt looks, but in a cloth simulation the two
    layers of a hem catch on each other and roll up.
    """
    import bmesh

    own, body = tree_of(shirt), tree_of(skin)
    gone = []
    for v in (v for v in shirt.data.vertices if v.co.z < below):
        spot, *_ = body.find_nearest(v.co)
        away = (v.co - spot).normalized()
        if own.ray_cast(v.co + away * 0.0004, away, reach)[0] is not None:
            gone.append(v.index)
    work = bmesh.new()
    work.from_mesh(shirt.data)
    work.verts.ensure_lookup_table()
    bmesh.ops.delete(work, geom=[work.verts[i] for i in gone], context="VERTS")
    # Loose scraps would fall to the ground.
    left, pieces = set(work.verts), []
    while left:
        piece, stack = set(), [next(iter(left))]
        while stack:
            v = stack.pop()
            if v not in piece:
                piece.add(v)
                stack += [e.other_vert(v) for e in v.link_edges]
        pieces.append(piece)
        left -= piece
    main = max(pieces, key=len)
    scraps = [v for piece in pieces if piece is not main for v in piece]
    bmesh.ops.delete(work, geom=scraps, context="VERTS")
    work.to_mesh(shirt.data)
    work.free()
    return len(gone), len(scraps)


def lighten(jeans, value=1.35, saturation=0.8):
    """From F's mid blue to a light wash."""
    for i, material in enumerate(jeans.data.materials):
        if material is None or not material.use_nodes:
            continue
        jeans.data.materials[i] = material = material.copy()
        tree = material.node_tree
        for shader in [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]:
            base = shader.inputs["Base Color"]
            wash = tree.nodes.new("ShaderNodeHueSaturation")
            wash.inputs["Value"].default_value = value
            wash.inputs["Saturation"].default_value = saturation
            wash.inputs["Color"].default_value = base.default_value
            if base.is_linked:
                tree.links.new(base.links[0].from_socket, wash.inputs["Color"])
            tree.links.new(wash.outputs["Color"], base)


def drop_covered(skin_mesh, clothes):
    """Remove skin under cloth, so that it cannot poke through in a stride."""
    import bmesh

    hidden = np.zeros(len(skin_mesh.data.vertices), bool)
    points = np.array([v.co for v in skin_mesh.data.vertices])
    normals = np.array([v.normal for v in skin_mesh.data.vertices])
    for mesh in clothes:
        hidden |= covered(points, normals, tree_of(mesh))
    # Keep a rim, because openings show a little of the skin inside.
    edges = np.array([e.vertices for e in skin_mesh.data.edges])
    for _ in range(3):
        a, b = hidden[edges[:, 0]], hidden[edges[:, 1]]
        hidden[edges[a != b].ravel()] = False
    # Rays can leave through a hem. The hands are further out.
    hidden |= (points[:, 2] < BARE_M) & (abs(points[:, 0]) < 0.25)
    work = bmesh.new()
    work.from_mesh(skin_mesh.data)
    work.verts.ensure_lookup_table()
    gone = [work.verts[i] for i in np.flatnonzero(hidden)]
    bmesh.ops.delete(work, geom=gone, context="VERTS")
    work.to_mesh(skin_mesh.data)
    work.free()
    return int(hidden.sum())


def assemble(folder, rig):
    told = json.loads((folder / "traveller.json").read_text(encoding="utf-8"))
    maps = {
        name: {e["slot"]: e["textures"] for e in slots}
        for name, slots in told["materials"].items()
    }
    options = told["spec"].get("options", {})
    addon = importlib.import_module(f"{ADDON}.assemble")
    (dna,) = folder.glob("*_Body.dna")
    built = addon.assemble(
        addon.AssembleOptions(
            body_dna=str(dna), name="MetaHuman", face_board=False, materials=False
        )
    )
    body = built["armatures"]["body"]
    (torso,) = built["meshes"]
    tensors, meta = read_safetensors(folder / "head.safetensors")
    head = make_mesh("head_lod0_mesh", tensors, meta, [SKIN, TEETH, *EYES], body)
    gain = seam_gain(
        head,
        torso,
        pixels(folder / "Face_Basecolor.png"),
        pixels(folder / maps["body"]["body_shader_shader"]["Basecolor"]),
    )
    print("SKIN gain", gain.round(2))
    face, eyes = maps["face"], maps["face"]["eyeLeft_shader_shader"]
    teeth = Nodes("Teeth", folder, Roughness=0.3)
    for material in (
        skin("Face", folder, "Face_Basecolor.png", "Face_Normal.png"),
        teeth.color(teeth.texture(face["teeth_shader_shader"]["BaseColor"])),
        *[eye(folder, eyes)] * 2,
    ):
        head.data.materials.append(material)
    body_maps = maps["body"]["body_shader_shader"]
    torso.data.materials.clear()
    torso.data.materials.append(
        skin("Body", folder, body_maps["Basecolor"], body_maps["Normal"], gain)
    )
    outfit, outfit_meta = with_weights(
        read_safetensors(folder / "clothes.safetensors")[0],
        map(read_safetensors, sorted(folder.glob("size_*.safetensors"))),
    )
    clothes = []
    for i, entry in enumerate(told["materials"]["clothes"]):
        part = entry["slot"].rsplit("_", 1)[-1]
        if part == "Short":
            continue
        color = options.get("Outfits", {}).get(f"PrimaryColor{part}", (0.5, 0.5, 0.5))
        mesh = make_mesh(part, outfit, outfit_meta, [i], body)
        mesh.data.materials.append(cloth(part, folder, entry["textures"], color))
        if part == "Shirt":
            print("SHIRT without inner layer", outer_layer(mesh, torso))
        clothes.append(mesh)
    shoes = borrow_shoes(rig, body, torso)
    jeans = borrow_jeans(rig, body)
    tuck(jeans, torso)
    follow_hips(jeans, torso)
    shoes.append(jeans)
    full = torso.copy()
    full.data = torso.data.copy()
    print("SKIN hidden", drop_covered(torso, [*clothes, *shoes]), "vertices")
    source, _ = read_safetensors(folder / "groom_head.safetensors")
    move = warp(*same_spots(source, tensors))
    melanin = options.get("Hair", {}).get("Melanin", 0.9)
    hair = []
    for name in ("hair", "eyebrows", "eyelashes"):
        strands, _ = read_safetensors(folder / f"{name}.safetensors")
        obj = make_strands(name, strands, move, body)
        obj.data.materials.append(hair_material(name, melanin))
        hair.append(obj)
    return Person(body, [torso, head], [*clothes, *shoes], hair, full)
