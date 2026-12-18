"""Build the inner glazing and its trusses from shared geometry."""


def fit(scene, lights):
    import bpy
    from mathutils import Vector

    verts = []
    faces = []
    for a, b, w, d in lights["frames"]:
        v = Vector(b) - Vector(a)
        q = v.to_track_quat("Y", "Z")
        mid = (Vector(a) + Vector(b)) * 0.5
        idx = len(verts)
        verts.extend(
            [
                mid + q @ Vector((x * w * 0.5, y * v.length * 0.5, z * d * 0.5))
                for z in (-1, 1)
                for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        )
        faces.extend(
            [
                tuple(i + idx for i in f)
                for f in [
                    (3, 2, 1, 0),
                    (4, 5, 6, 7),
                    (0, 1, 5, 4),
                    (1, 2, 6, 5),
                    (2, 3, 7, 6),
                    (3, 0, 4, 7),
                ]
            ]
        )

    def mesh(name, vertices, quads, mat):
        data = bpy.data.meshes.new(name)
        data.from_pydata(vertices, [], quads)
        data.materials.append(mat)
        scene.collection.objects.link(bpy.data.objects.new(name, data))

    m = bpy.data.materials.get("Court aluminium") or bpy.data.materials.new(
        "Court aluminium"
    )
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (0.37, 0.365, 0.34, 1)
    bs.inputs["Metallic"].default_value = 0.24
    bs.inputs["Roughness"].default_value = 0.36
    mesh("Daylight lattice", verts, faces, m)
    g = bpy.data.materials.get("Ceramic frit") or bpy.data.materials.new("Ceramic frit")
    g.use_nodes = True
    n = g.node_tree.nodes
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    mix = n.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.31
    link = g.node_tree.links.new
    for k, shader in enumerate(["Transparent", "Translucent"], 1):
        sh = n.new("ShaderNodeBsdf" + shader)
        sh.inputs[0].default_value = (0.39, 0.61, 0.83, 1)
        link(sh.outputs[0], mix.inputs[k])
    link(mix.outputs[0], out.inputs[0])
    pts = [p for quad in lights["panes"] for p in quad]
    mesh(
        "Inner daylight glass",
        pts,
        [tuple(range(i, i + 4)) for i in range(0, len(pts), 4)],
        g,
    )
