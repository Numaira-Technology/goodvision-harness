"""Comb short cuts and tied hair over the fitted MPFB scalp in bind space."""

import random
from math import cos, sin, tau

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from passenger_hair import render_fibres


def scalp(obj):
    # In ponytail01 the tail has more vertices than the scalp. Only the
    # continuous fitted cap spans the skull from temple to temple.
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    pending = set(mesh.verts)
    parts = []
    while pending:
        seed = pending.pop()
        stack = [seed]
        part = {seed}
        while stack:
            v = stack.pop()
            for edge in v.link_edges:
                u = edge.other_vert(v)
                if u in pending:
                    pending.remove(u)
                    part.add(u)
                    stack.append(u)
        parts.append(part)

    def span(part):
        xs = [v.co.x for v in part]
        return max(xs) - min(xs)

    cap = max(parts, key=span)
    if span(cap) < 0.10:
        raise ValueError(
            "Expected a continuous fitted MPFB scalp spanning both temples"
        )
    bmesh.ops.delete(
        mesh, geom=[v for v in mesh.verts if v not in cap], context="VERTS"
    )
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    mod = next(m for m in obj.modifiers if m.type == "ARMATURE")
    active = mod.show_viewport
    mod.show_viewport = False
    try:
        data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        verts = [v.co.copy() for v in data.vertices]
        # Some parts of the fitted shell cover the ears or forehead but
        # are invisible on the diffuse map. Do not seed or trace there.
        bs = next(
            n
            for n in obj.active_material.node_tree.nodes
            if n.type == "BSDF_PRINCIPLED"
        )
        image = bs.inputs["Alpha"].links[0].from_node.image
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        width, height = image.size
        uv = data.uv_layers["UVMap"].data

        def visible(t):
            u, v = sum((uv[i].uv for i in t.loops), Vector((0, 0))) / 3
            return (
                pixels[
                    (int(v * height) % height * width + int(u * width) % width) * 4 + 3
                ]
                > 0.68
            )

        tris = [tuple(t.vertices) for t in data.loop_triangles if visible(t)]
    finally:
        mod.show_viewport = active
    if not tris:
        raise ValueError("Check scalp UVs and the diffuse alpha channel")
    return verts, tris


def flow(k, p, top):
    x, y, z = p
    h = top - z
    if k == "D":
        return Vector((-x, 0.055 - y, top - 0.073 - z)).normalized()
    crown = max(0, 1 - 10 * h)
    fringe = max(0, min(1, (-y - 0.060) * 17))
    if k == "B":
        return Vector(
            (
                -1.06 * crown + 0.056 * sin(y * 112),
                0.85 + 0.14 * cos(x * 47),
                fringe * 0.52 - (1 - fringe) * 0.55 - h * 6,
            )
        )
    return Vector(
        (
            -0.33 * crown + 0.1 * cos(y * 82),
            1,
            fringe * 0.5 - (1 - fringe) * 0.77 - h * 3,
        )
    )


def comb(k, verts, tris, rng, strand):
    from mathutils.geometry import area_tri

    surface = BVHTree.FromPolygons(verts, tris, all_triangles=True)
    top = max(v.z for v in verts)
    areas = [area_tri(verts[a], verts[b], verts[c]) for a, b, c in tris]
    for a, b, c in rng.choices(tris, weights=areas, k=2600):
        u, v = rng.random(), rng.random()
        if u + v > 1:
            u, v = 1 - u, 1 - v
        p = verts[a] * (1 - u - v) + verts[b] * u + verts[c] * v
        crown = max(0, 1 - (top - p.z) * 10)
        length = (
            rng.uniform(0.022, 0.043) + 0.018 * crown
            if k == "B"
            else rng.uniform(0.045, 0.078)
        )
        height = (
            rng.uniform(0.002, 0.006) * (0.48 + 0.54 * crown)
            if k != "D"
            else rng.uniform(0.001, 0.003)
        )
        if k == "C":
            height *= 1.20
        offset = Vector([rng.uniform(-0.075, 0.075) for _ in range(3)])
        path = []
        d = None
        for j in range(16):
            q, n, _, gap = surface.find_nearest(p)
            if j and (gap > 0.002 or (q - path[-1][0]).length < 0.00065):
                break
            aim = flow(k, q, top) + offset
            tangent = aim - n * aim.dot(n)
            if tangent.length < 0.01:
                break
            tangent.normalize()
            d = tangent if d is None else d.lerp(tangent, 0.45).normalized()
            path.append((q, n, d.cross(n).normalized()))
            p = q + d * length / 15
        if len(path) < 4:
            continue
        for _ in range(9):
            spread = rng.gauss(0, 0.00135)
            lift = height * rng.uniform(0.68, 1.28)
            if rng.random() < 0.018:
                lift *= 1.6
            shift = rng.uniform(-0.001, 0.001)
            end = max(4, len(path) - rng.randrange(3))
            phase = rng.random() * tau
            line = []
            for j, (q, n, tangent) in enumerate(path[:end]):
                t = j / (end - 1)
                hump = sin(t * 2.74)
                side = (
                    spread * (1 - 0.52 * hump)
                    + shift * t
                    + 0.00029 * sin(phase + t * 7)
                )
                up = lift * hump - 0.0012 * (1 - t) + 0.00023 * sin(phase + t * 9) * t
                line.append(q + n * up + tangent * side)
            for _ in range(2):
                line = [
                    line[0],
                    *[
                        (a + 2 * b + c) * 0.25
                        for a, b, c in zip(line, line[1:], line[2:], strict=False)
                    ],
                    line[-1],
                ]
            strand(line, rng.uniform(0.000032, 0.000056))


def bun(rng, strand, pivot):
    # Tucked roll around the tie. Spiral each lock across its neighbours.
    for i in range(300):
        start = tau * i / 300
        radius = rng.uniform(0.036, 0.043)
        twist = rng.uniform(2.1, 3.12)
        for _ in range(17):
            angle = start + rng.gauss(0, 0.022)
            r = radius + rng.gauss(0, 0.00095)
            line = []
            for j in range(23):
                t = j / 22
                a = angle + twist * t
                b = t * tau - 1.57
                dist = 0.002 + (r - 0.002) * (0.5 + 0.5 * cos(b)) ** 0.78
                y = pivot.y + 0.010 + 0.026 * sin(b) + 0.002 * cos(7 * angle) * t
                line.append(Vector((dist * cos(a), y, pivot.z + dist * sin(a) * 0.91)))
            strand(line, rng.uniform(0.000041, 0.000068))


def groom(k, rig, obj):
    rng = random.Random(119 + ord(k))
    vertices, edges, radii = [], [], []

    def strand(line, r):
        start = len(vertices)
        vertices.extend(line)
        edges.extend((j, j + 1) for j in range(start, len(vertices) - 1))
        radii.extend(
            r * (1 - 0.92 * (j / (len(line) - 1)) ** 3) for j in range(len(line))
        )

    verts, tris = scalp(obj)
    comb(k, verts, tris, rng, strand)
    if k == "D":
        bun(rng, strand, Vector((0, 0.055, max(v.z for v in verts) - 0.073)))
    mat = obj.active_material
    bs = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bs.inputs["Specular IOR Level"].default_value = 0.067
    bs.inputs["Roughness"].default_value = 0.69
    data = bpy.data.meshes.new("Combed guides")
    data.from_pydata(vertices, edges, [])
    data.update()
    data.attributes.new("Fibre radius", "FLOAT", "POINT").data.foreach_set(
        "value", radii
    )
    guides = bpy.data.objects.new(k + ".locks", data)
    obj.users_collection[0].objects.link(guides)
    guides.parent = rig
    guides.matrix_parent_inverse = obj.matrix_parent_inverse
    guides.matrix_basis = obj.matrix_basis
    guides.vertex_groups.new(name="head").add(list(range(len(vertices))), 1, "REPLACE")
    guides.modifiers.new("Head", "ARMATURE").object = rig
    tree = render_fibres(guides, k + ".fibres").node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    shader.inputs["Roughness"].default_value = 0.34
    if k == "B":
        shader.inputs["Roughness"].default_value = 0.45
        shader.inputs["Random Roughness"].default_value = 0.17
        shader.inputs["IOR"].default_value = 1.39
    if k == "C":
        attr = tree.nodes.new("ShaderNodeHairInfo")
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        low, high = ramp.color_ramp.elements
        shader.parametrization = "COLOR"
        low.color = (0.245, 0.25, 0.26, 1)
        low.position = 0.046
        high.color = (0.008, 0.007, 0.006, 1)
        high.position = 0.22
        tree.links.new(attr.outputs["Random"], ramp.inputs[0])
        tree.links.new(ramp.outputs[0], shader.inputs["Color"])
