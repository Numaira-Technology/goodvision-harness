"""Replay a recorded Three.js passenger take in the approved F island .blend."""

import argparse
import base64
import hashlib
import itertools
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
QUADS = np.array(
    [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
)
DARK = 0x272E32


def rotations(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def principled(key):
    mat = bpy.data.materials.new(key)
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat, next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def plain(colour, metal=0.0):
    key = f"replay {colour:06x} {metal}"
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    # Three.js hex colours are sRGB; Blender base colour is scene linear.
    c = np.array([(colour >> s) & 255 for s in (16, 8, 0)]) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    mat, bs = principled(key)
    bs.inputs["Base Color"].default_value = (*c, 1)
    bs.inputs["Roughness"].default_value = 0.55
    bs.inputs["Metallic"].default_value = metal
    return mat


def textured(url, tmp):
    key = "replay " + hashlib.sha1(url.encode()).hexdigest()[:16]
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    head, payload = url.split(",", 1)
    if not (head.startswith("data:image/") and head.endswith(";base64")):
        raise ValueError(f"{key}: cast textures must be base64 image data URLs")
    path = tmp / (key.replace(" ", "-") + "." + head[11:-7])
    path.write_bytes(base64.b64decode(payload))
    image = bpy.data.images.load(str(path))
    image.pack()
    image.name = key
    mat, bs = principled(key)
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tree.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.81
    if head == "data:image/png;base64":
        # motion.js alphaTest 0.38: hair cards are cut, not blended.
        clip = tree.nodes.new("ShaderNodeMath")
        clip.operation = "GREATER_THAN"
        clip.inputs[1].default_value = 0.38
        tree.links.new(tex.outputs["Alpha"], clip.inputs[0])
        tree.links.new(clip.outputs[0], bs.inputs["Alpha"])
    return mat


def boxes(name, parts):
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    verts, faces, slots, mats = [], [], [], []
    for i, (colour, centre, size, metal, yaw) in enumerate(parts):
        c, s = math.cos(yaw), math.sin(yaw)
        turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        verts += (CORNERS * np.abs(size) @ turn.T + centre).tolist()
        faces += (QUADS + 8 * i).tolist()
        mat = plain(colour, metal)
        if mat not in mats:
            mats.append(mat)
        slots += [mats.index(mat)] * 6
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    for mat in mats:
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", np.array(slots, "i"))
    mesh.update()
    return mesh


def part(colour, centre, size, metal=0.0, yaw=0.0):
    return colour, centre, size, metal, yaw


def phone():
    return boxes(
        "replay phone",
        [
            part(0x17212A, (0, 0, 0), (0.077, 0.153, 0.012)),
            part(0xA2C9D8, (0, 0, 0.006), (0.069, 0.143, 0.002)),
            part(0x34404A, (0.017, -0.055, -0.008), (0.031, 0.034, 0.005)),
        ],
    )


def case(z):
    parts = [
        part(0x8499A2, (0, 0.092, 0.333 - z), (0.356, 0.214, 0.538)),
        part(0x384850, (0, 0.102, 0.333 - z), (0.362, 0.018, 0.54)),
        *[
            part(0x91A4AE, (i * 0.043, -0.018, 0.333 - z), (0.016, 0.013, 0.461))
            for i in range(-3, 4)
        ],
        part(DARK, (0, 0, 0), (0.154, 0.035, 0.031)),
        part(DARK, (0.18, 0.14, 0.35 - z), (0.013, 0.03, 0.117)),
        part(0xF3E6C9, (0.105, -0.034, 0.516 - z), (0.054, 0.008, 0.116), 0, 0.12),
    ]
    for side in (-1, 1):
        parts.append(
            part(
                0xB2B9BB,
                (side * 0.064, 0, (0.59 - z) / 2),
                (0.011, 0.013, z - 0.59),
                0.45,
            )
        )
        # Wheels are boxes with the motion.js cylinder's bounds.
        parts += [
            part(DARK, (side * 0.142, dy, 0.035 - z), (0.032, 0.07, 0.07))
            for dy in (0.014, 0.167)
        ]
    return boxes(f"replay case {z:.4f}", parts)


def character(style, d, tmp):
    bind = np.asarray(d["bind_xyz"], float)
    rest = np.asarray(d["rest"], float)
    joints = np.asarray(d["joints"], int)
    weights = np.asarray(d["weights"], float)
    tri = np.asarray(d["tri"], int).reshape(-1, 3)
    order = np.asarray(d["order"], int)
    sizes = np.asarray(d["sizes"], int)
    uv = np.asarray(d["uv"], float).reshape(-1, 3, 2)
    if (
        rest.shape != (80, 3)
        or joints.shape != weights.shape
        or joints.shape[0] != len(bind)
    ):
        raise ValueError(
            f"{style}: cast needs 80 rest joints and 4 skin weights per vertex"
        )
    if not np.allclose(weights.sum(1), 1):
        raise ValueError(
            f"{style}: unweighted vertex, rebuild cast.json from the FBX skin"
        )
    if (
        len(uv) != len(tri)
        or sorted(order) != list(range(len(tri)))
        or sizes.sum() != 3 * len(tri)
    ):
        raise ValueError(f"{style}: uv, order and sizes must cover every triangle once")
    mesh = bpy.data.meshes.new("replay " + style)
    mesh.from_pydata(bind.tolist(), [], tri[order].tolist())
    for url in d["textures"]:
        mesh.materials.append(textured(url, tmp))
    mesh.polygons.foreach_set(
        "material_index", np.repeat(np.arange(len(sizes)), sizes // 3).astype("i")
    )
    mesh.uv_layers.new(name="UVMap").data.foreach_set(
        "uv", uv[order].astype("f").ravel()
    )
    mesh.shade_smooth()
    mesh.update()
    return dict(
        mesh=mesh, offset=bind[:, None] - rest[joints], joints=joints, weights=weights
    )


def skin(c, motion):
    rot = rotations(motion[:, 3:].astype(float))[c["joints"]]
    moved = np.einsum("vkij,vkj->vki", rot, c["offset"]) + motion[c["joints"], :3]
    return np.einsum("vk,vki->vi", c["weights"], moved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    folder = args.folder.resolve()
    cast = json.loads((folder / "cast.json").read_text(encoding="utf-8"))
    with np.load(folder / "take.npz") as take:
        t = {k: take[k] for k in take.files}
    motion, placement, props, cams = (
        t["motion"],
        t["placement"],
        t["props"],
        t["camera"],
    )
    names, styles, kinds = (
        [str(v) for v in t[k]] for k in ("names", "styles", "kinds")
    )
    events = json.loads(str(t["events"]))
    n, a = motion.shape[:2]
    if (
        motion.shape[2:] != (80, 7)
        or placement.shape != (n, a, 4)
        or props.shape != (n, a, 7)
    ):
        raise ValueError(
            "take.npz: motion (N,A,80,7), placement (N,A,4), props (N,A,7)"
        )
    if (
        cams.shape != (n, 4, 4)
        or len(set(names)) != a
        or len(styles) != a
        or len(kinds) != a
    ):
        raise ValueError(
            "take.npz: camera (N,4,4) and one unique name, style, kind per actor"
        )
    if missing := set(styles) - set(cast):
        raise ValueError(f"take.npz styles absent from cast.json: {sorted(missing)}")
    if odd := set(kinds) - {"phone", "case", "none"}:
        raise ValueError(
            f"take.npz kinds must be phone, case or none, not {sorted(odd)}"
        )
    frames = args.frames if args.frames is not None else list(range(n))
    if any(not 0 <= f < n for f in frames):
        raise ValueError(f"--frames must lie in 0..{n - 1}")

    s = bpy.context.scene
    c = s.camera
    if not c:
        raise ValueError("Open the approved T1 departure .blend first")
    pref = bpy.context.preferences.addons["cycles"].preferences
    if sys.platform == "darwin":
        pref.compute_device_type = "METAL"
        pref.get_devices()
        for d in pref.devices:
            d.use = d.type == "METAL"
        s.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
    s.render.engine = "CYCLES"
    s.render.use_persistent_data = True
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.render.fps = int(t["fps"])
    s.cycles.samples = args.samples
    s.cycles.use_denoising = True
    aspect = 9 / 16
    s.render.resolution_x = args.width
    s.render.resolution_y = round(args.width * aspect)
    # The take owns the camera; a keyed or constrained camera would override it.
    c.animation_data_clear()
    c.data.animation_data_clear()
    c.constraints.clear()
    c.data.lens_unit = "MILLIMETERS"
    c.data.sensor_fit = "VERTICAL"
    c.data.sensor_height = 24
    c.data.lens = 12 / math.tan(math.radians(float(t["fovy"])) / 2)
    c.data.clip_start = 0.04
    c.data.shift_x = c.data.shift_y = 0
    c.data.dof.use_dof = False

    with tempfile.TemporaryDirectory() as tmp:
        built = {k: character(k, cast[k], Path(tmp)) for k in dict.fromkeys(styles)}
    actors = []
    for i, (name, style, kind) in enumerate(zip(names, styles, kinds, strict=True)):
        root = bpy.data.objects.new("replay " + name, None)
        body = bpy.data.objects.new(name + " body", built[style]["mesh"].copy())
        prop = None
        if kind != "none":
            handle = cast[style].get("handle") or props[0, i, :3]
            prop = bpy.data.objects.new(
                f"{name} {kind}", phone() if kind == "phone" else case(float(handle[2]))
            )
            prop.rotation_mode = "QUATERNION"
        for ob in (root, body, prop):
            if ob:
                s.collection.objects.link(ob)
                ob.parent = root if ob is not root else None
        actors.append((name, built[style], root, body, prop))

    out = folder / "cycles"
    out.mkdir(exist_ok=True)
    for f in frames:
        c.matrix_world = Matrix(cams[f].astype(float).tolist())
        skinned = []
        for i, (_name, ch, root, body, prop) in enumerate(actors):
            x, y, z, yaw = placement[f, i].astype(float)
            root.location = (x, y, z)
            root.rotation_euler = (0, 0, yaw)
            xyz = skin(ch, motion[f, i])
            body.data.vertices.foreach_set("co", xyz.astype("f").ravel())
            body.data.update()
            skinned.append(xyz[:3])
            if prop:
                px, py, pz, qx, qy, qz, qw = props[f, i].astype(float)
                prop.location = (px, py, pz)
                prop.rotation_quaternion = (qw, qx, qy, qz)
        bpy.context.view_layer.update()
        report = {}
        for (name, _, _, body, prop), xyz in zip(actors, skinned, strict=True):
            m = np.array(body.matrix_world)
            report[name] = dict(
                vertices=(xyz @ m[:3, :3].T + m[:3, 3]).tolist(),
                prop=list(prop.matrix_world.translation) if prop else None,
            )
        record = dict(
            frame=f,
            camera=[list(r) for r in c.matrix_world],
            actors=report,
            events=events,
        )
        (out / f"{f:04}.json").write_text(
            json.dumps(record, indent=1), encoding="utf-8"
        )
        if not args.check_only:
            s.render.filepath = str(out / f"{f:04}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
