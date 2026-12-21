"""Fit the carry-on grip and shade the MPFB donor hands in bind space."""

import bpy
import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
NAIL_SLOT = 3
# MCP, PIP, DIP gains and longitudinal/lateral Gaussian widths in metres.
JOINTS = ((0.80, 0.0085, 0.0090), (1.00, 0.0070, 0.0110), (0.55, 0.0045, 0.0100))


# MPFB pose-space bone directions fitted to the bevelled 36 x 22 mm grip
# after the receiving rig's wrist rotation. The short fifth finger cannot
# follow the same arc as the middle finger without going through the grip.
CASE_GRIP = {
    "thumb": (
        (0.7898, -0.5538, -0.2635),
        (0.7705, 0.3931, -0.5018),
        (-0.138, 0.5381, -0.8315),
    ),
    "index": (
        (0.1633, 0.0139, -0.9865),
        (0.9635, 0.0752, -0.2568),
        (0.7582, 0.0681, 0.6485),
    ),
    "middle": (
        (0.4683, 0.0045, -0.8836),
        (0.9986, 0.0286, 0.0452),
        (0.5446, 0.0337, 0.838),
    ),
    "ring": (
        (0.4171, 0.0073, -0.9088),
        (0.9933, 0.0518, -0.1032),
        (0.6682, 0.0514, 0.7422),
    ),
    "pinky": (
        (0.286, 0.0122, -0.9582),
        (0.9084, 0.0975, -0.4066),
        (0.9288, 0.1185, 0.3512),
    ),
}


def pose_grip(rig):
    from traveller_cast import point_bone

    for digit, directions in CASE_GRIP.items():
        for joint, direction in enumerate(directions, start=1):
            point_bone(rig, f"{digit}_0{joint}_r", direction)


def release_folds(hand):
    # Transferring the curled pose can fold the inner knuckles back through
    # themselves. Smooth only the crossing faces, leaving the nail beds alone.
    import bmesh
    from mathutils.bvhtree import BVHTree

    hand.faces.ensure_lookup_table()
    for _ in range(5):
        tree = BVHTree.FromBMesh(hand)
        fold = set()
        for i, j in tree.overlap(tree):
            if i >= j:
                continue
            a, b = hand.faces[i], hand.faces[j]
            if not any(v in a.verts for v in b.verts):
                fold.update(a.verts)
                fold.update(b.verts)
        if not fold:
            break
        bmesh.ops.smooth_vert(
            hand,
            verts=list(fold),
            factor=0.5,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )


def _smooth(lo, hi, x):
    t = np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _set_attr(mesh, name, kind, values):
    old = mesh.attributes.get(name)
    if old is not None:
        mesh.attributes.remove(old)
    attr = mesh.attributes.new(name, kind, "POINT")
    key = "vector" if kind == "FLOAT_VECTOR" else "value"
    attr.data.foreach_set(key, np.asarray(values, dtype=np.float32).ravel())


def _write_masks(obj, side):
    mesh, n = obj.data, len(obj.data.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    nor = np.empty(n * 3, dtype=np.float32)
    # Sample the Basis to keep pores attached during a grip change.
    rest = mesh.shape_keys.reference_key.data if mesh.shape_keys else mesh.vertices
    rest.foreach_get("co", co)
    mesh.vertices.foreach_get("normal", nor)
    co, nor = co.reshape(-1, 3).astype(float), nor.reshape(-1, 3).astype(float)

    names = [f"{f}_{i:02d}_{side}" for f in FINGERS for i in (1, 2, 3)]
    missing = [g for g in names if g not in obj.vertex_groups]
    if missing:
        raise ValueError(f"{obj.name} 缺少 vertex group {missing}")
    column = {obj.vertex_groups[g].index: i for i, g in enumerate(names)}
    weights, total = np.zeros((n, len(names))), np.zeros(n)
    for v in mesh.vertices:
        for g in v.groups:
            # The donor includes helper groups unrelated to skinning.
            if g.group in column or obj.vertex_groups[g.group].name == "hand_" + side:
                total[v.index] += g.weight
            if g.group in column:
                weights[v.index, column[g.group]] = g.weight
    weights /= np.maximum(total, 1e-6)[:, None]
    weights = weights.reshape(n, len(FINGERS), 3)

    nail = np.zeros(n, dtype=bool)
    for p in mesh.polygons:
        if p.material_index == NAIL_SLOT:
            nail[list(p.vertices)] = True
    owner = weights.sum(axis=2).argmax(axis=1)

    knuckle, along, tip = np.zeros(n), np.zeros(n), np.zeros(n)
    nail_data = np.zeros((n, 3))
    for fi, finger in enumerate(FINGERS):
        w = weights[:, fi]
        body = w * (~nail)[:, None]
        mass = body.sum(axis=0)
        own_nail = nail & (owner == fi) & (w[:, 2] > 0.3)
        if mass.min() < 1e-6 or not own_nail.any():
            raise ValueError(
                f"{obj.name}/{finger} 缺少蒙皮权重或指甲面 "
                f"请检查 vertex group 与 material slot {NAIL_SLOT}"
            )
        centers = (body.T @ co) / mass[:, None]
        # The nail defines the dorsal side even for a curled finger.
        to_nail = co[own_nail].mean(axis=0) - centers[2]
        parents = (np.clip(1.0 - w.sum(axis=1), 0.0, 1.0), w[:, 0], w[:, 1])
        for ji, (gain, su, sv) in enumerate(JOINTS):
            transition = 4.0 * parents[ji] * w[:, ji] * ~nail
            if transition.sum() < 1e-5:
                continue
            pivot = (transition @ co) / transition.sum()
            axis = _unit(centers[ji] - (pivot if ji == 0 else centers[ji - 1]))
            dorsal = _unit(to_nail - axis * (to_nail @ axis))
            lateral = np.cross(axis, dorsal)
            u, s = (co - pivot) @ axis, (co - pivot) @ lateral
            falloff = np.exp(-((u / su) ** 2) - (s / sv) ** 2)
            member = np.clip(parents[ji] + w[:, ji], 0.0, 1.0)
            facing = 0.15 + 0.85 * _smooth(-0.1, 0.65, nor @ dorsal)
            # The thumb begins at the CMC joint, under the palm.
            level = gain * (0.15 if finger == "thumb" and ji == 0 else 1.0)
            mask = level * falloff * member * facing
            stronger = mask > knuckle
            knuckle[stronger], along[stronger] = mask[stronger], u[stronger]

        axis = _unit(centers[2] - centers[1])
        dorsal = _unit(to_nail - axis * (to_nail @ axis))
        lateral = np.cross(axis, dorsal)
        d = (co - centers[2]) @ axis
        lo, hi = (
            np.percentile(d[w[:, 2] > 0.5], (2, 99))
            if (w[:, 2] > 0.5).any()
            else (0, 1)
        )
        tip = np.maximum(
            tip, _smooth(0.50, 1.0, (d - lo) / max(hi - lo, 1e-6)) * w[:, 2]
        )
        nd = d[own_nail]
        nail_data[own_nail, 0] = ((co[own_nail] - centers[2]) @ lateral) * 1000.0
        nail_data[own_nail, 1] = (nd - nd.min()) / max(float(np.ptp(nd)), 1e-6)
        nail_data[own_nail, 2] = (
            (fi + 1) * 0.618 + (0.37 if side == "r" else 0.0)
        ) % 1.0

    _set_attr(mesh, "hand_rest", "FLOAT_VECTOR", co)
    _set_attr(mesh, "hand_knuckle", "FLOAT", np.clip(knuckle, 0.0, 1.0))
    _set_attr(mesh, "hand_tip", "FLOAT", np.clip(tip, 0.0, 1.0))
    _set_attr(mesh, "hand_along_mm", "FLOAT", along * 1000.0)
    _set_attr(
        mesh, "hand_nail", "FLOAT_VECTOR", nail_data
    )  # Transverse mm, root-to-tip fraction, per-digit seed.
    mesh.update()


class _Graph:
    def __init__(self, mat):
        self.tree = mat.node_tree
        self.bsdf = next(
            (x for x in self.tree.nodes if x.type == "BSDF_PRINCIPLED"), None
        )
        if self.bsdf is None:
            raise ValueError(f"材质 {mat.name} 中没有 Principled BSDF")

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def node(self, kind, inputs, out=0, **props):
        x = self.tree.nodes.new(kind)
        x.location = (
            self.bsdf.location.x - 300,
            self.bsdf.location.y - 100 * len(self.tree.nodes),
        )
        x.hide = True
        for key, value in props.items():
            setattr(x, key, value)
        for key, value in inputs.items():
            self.put(x.inputs[key], value)
        return x.outputs[out]

    def math(self, op, *args):
        return self.node("ShaderNodeMath", dict(enumerate(args)), operation=op)

    def mix(self, blend, fac, a, b):
        # The RGBA sockets share names with the scalar and vector sockets.
        return self.node(
            "ShaderNodeMix", {0: fac, 6: a, 7: b}, 2, data_type="RGBA", blend_type=blend
        )

    def attr(self, name, out=2):
        return self.node("ShaderNodeAttribute", {}, out, attribute_name=name)

    def noise(self, vec, scale, detail=2.0):
        return self.node(
            "ShaderNodeTexNoise", {"Vector": vec, "Scale": scale, "Detail": detail}
        )

    def ramp(self, x, lo, hi, a=0.0, b=1.0):
        return self.node(
            "ShaderNodeMapRange",
            {0: x, 1: lo, 2: hi, 3: a, 4: b},
            interpolation_type="SMOOTHSTEP",
        )

    def rest_mm(self):
        return self.node(
            "ShaderNodeVectorMath",
            {0: self.attr("hand_rest", 1), 1: (1000.0,) * 3},
            operation="MULTIPLY",
        )

    def source(self, name):
        s = self.bsdf.inputs[name]
        return s.links[0].from_socket if s.is_linked else tuple(s.default_value)

    def bump(self, height_mm, strength):

        inputs = {"Strength": strength, "Distance": 0.001, "Height": height_mm}
        normal = self.bsdf.inputs["Normal"]
        if normal.is_linked:
            inputs["Normal"] = normal.links[0].from_socket
        self.put(normal, self.node("ShaderNodeBump", inputs))

    def set(self, **values):
        for key, value in values.items():
            self.put(self.bsdf.inputs[key.replace("_", " ")], value)


def _skin(mat):
    g = _Graph(mat)
    m, mm = g.math, g.rest_mm()
    knuckle, tip = g.attr("hand_knuckle"), g.attr("hand_tip")
    broad, fine = g.noise(mm, 0.12), g.noise(mm, 2.2, 3.0)

    edge = g.node(
        "ShaderNodeTexVoronoi", {"Vector": mm, "Scale": 1.4}, feature="DISTANCE_TO_EDGE"
    )
    groove = g.ramp(edge, 0.0, 0.10, 1.0, 0.0)

    phase = m(
        "MULTIPLY_ADD",
        g.attr("hand_along_mm"),
        6.28318 / 1.7,
        m("MULTIPLY", g.noise(mm, 0.45), 5.0),
    )
    stripe = m("POWER", m("MULTIPLY_ADD", m("SINE", phase), 0.5, 0.5), 4.0)
    crease = m("MULTIPLY", stripe, knuckle)

    color = g.node(
        "ShaderNodeHueSaturation",
        {
            "Hue": 0.495,
            "Saturation": 0.83,
            "Value": 0.965,
            "Color": g.source("Base Color"),
        },
    )
    color = g.mix("MULTIPLY", 1.0, color, (0.96, 0.98, 1.0, 1.0))
    color = g.mix(
        "MULTIPLY", g.ramp(broad, 0.38, 0.65, 0.0, 0.47), color, (0.97, 0.86, 0.85, 1.0)
    )
    flush = m("ADD", m("MULTIPLY", knuckle, 0.56), m("MULTIPLY", tip, 0.48))
    flush = m("MULTIPLY", flush, g.ramp(broad, 0.25, 0.70, 0.65, 1.0))
    color = g.mix("MULTIPLY", flush, color, (1.0, 0.70, 0.68, 1.0))
    shade = m("ADD", m("MULTIPLY", crease, 0.61), m("MULTIPLY", groove, 0.115))
    color = g.mix("MULTIPLY", shade, color, (0.62, 0.45, 0.40, 1.0))

    medium = g.noise(mm, 0.88, 3)
    speck = g.ramp(medium, 0.38, 0.67, 0.015, 0.142)
    color = g.mix("MULTIPLY", speck, color, (0.63, 0.54, 0.50, 1))
    rough = m("MULTIPLY_ADD", fine, 0.14, 0.38)
    rough = m("ADD", rough, m("MULTIPLY", knuckle, 0.06))
    rough = m("ADD", rough, m("MULTIPLY", groove, 0.04))
    rough = m("SUBTRACT", rough, m("MULTIPLY", tip, 0.03))

    height = m("MULTIPLY", m("SUBTRACT", fine, 0.5), 0.044)
    height = m("SUBTRACT", height, m("MULTIPLY", groove, 0.033))
    height = m("SUBTRACT", height, m("MULTIPLY", crease, 0.14))
    g.bump(height, 0.65)
    g.set(
        Base_Color=color,
        Roughness=rough,
        IOR=1.4,
        Coat_Weight=0.0,
        Subsurface_Weight=0.085,
        Subsurface_Radius=(1.0, 0.35, 0.18),
        Subsurface_Scale=0.003,
    )


def _nails(mat):
    g = _Graph(mat)
    m, mm = g.math, g.rest_mm()
    data = g.attr("hand_nail", 1)
    lateral, length, rnd = (
        g.node("ShaderNodeSeparateXYZ", {0: data}, i) for i in range(3)
    )
    cloud = g.noise(mm, 0.35)

    color = g.node(
        "ShaderNodeHueSaturation",
        {
            "Hue": 0.497,
            "Saturation": m("MULTIPLY_ADD", rnd, 0.12, 0.84),
            "Value": m("MULTIPLY_ADD", rnd, 0.07, 0.97),
            "Color": g.source("Base Color"),
        },
    )
    color = g.mix(
        "MULTIPLY", g.ramp(cloud, 0.35, 0.70, 0.08, 0.26), color, (1.0, 0.84, 0.82, 1.0)
    )

    pos = m("ADD", length, m("MULTIPLY", m("SUBTRACT", cloud, 0.5), 0.10))
    pale = m(
        "ADD", g.ramp(pos, 0.08, 0.24, 0.16, 0.0), g.ramp(pos, 0.86, 0.96, 0.0, 0.30)
    )
    color = g.mix("MIX", pale, color, (0.78, 0.67, 0.59, 1.0))

    ridge = g.node(
        "ShaderNodeTexNoise",
        {"W": m("MULTIPLY_ADD", rnd, 40.0, lateral), "Scale": 1.6, "Detail": 2.0},
        noise_dimensions="1D",
    )
    height = m("ADD", m("MULTIPLY", ridge, 0.014), m("MULTIPLY", cloud, 0.010))
    rough = m("ADD", m("MULTIPLY_ADD", cloud, 0.12, 0.25), m("MULTIPLY", rnd, 0.05))
    g.bump(height, 0.6)
    g.set(
        Base_Color=color,
        Roughness=rough,
        IOR=1.5,
        Coat_Weight=0.0,
        Subsurface_Weight=0.06,
        Subsurface_Radius=(1.0, 0.45, 0.30),
        Subsurface_Scale=0.0015,
    )


def detail_hands(col):
    """Apply the shared materials once, without modifying the grasp."""
    hands = [(col.objects[f"Hand_{side}"], side) for side in ("l", "r")]
    for obj, side in hands:
        if len(obj.material_slots) <= NAIL_SLOT:
            raise ValueError(f"{obj.name} 需要至少 {NAIL_SLOT + 1} 个 material slot")
        _write_masks(obj, side)
    for slot, build in ((0, _skin), (NAIL_SLOT, _nails)):
        for obj, _ in hands:
            mat = obj.material_slots[slot].material
            if mat is None:
                raise ValueError(f"{obj.name} 的 material slot {slot} 为空")

            if not mat.get("hand_detail"):
                build(mat)
                mat["hand_detail"] = True
