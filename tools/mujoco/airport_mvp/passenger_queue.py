"""Stand whole clothed scans in the F-island belt queue and film them from the Go1.

A scan's folds, weight shift and arm position were captured together. Earlier
studies that kept the head and swapped the clothes, legs or phone lost that
agreement and looked worse at 3 m than the untouched scan. So a scan here is
only landed, shrunk in texture and swayed by a few degrees. It cannot walk.

    blender -b --factory-startup --python passenger_queue.py -- CAST.blend --scans SCANS
    blender -b F-phone.blend --python passenger_queue.py -- CAST.blend --out OUT \
        [--views full hall low rear] [--film robot-trace.csv]

SCANS holds one folder per HSRD-100 LOD1 scan (Digital Reality Lab, CC BY 4.0,
https://huggingface.co/datasets/digitalrealitylab/HSRD-100).
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import clip_camera
from camera_track import trace_poses

# Two lanes of one belt serpentine: people in the west lane walk back towards
# the robot, people in the east lane walk away from it. Metres in the hall,
# yaw in degrees from facing -Y. A bag is (right, forward, yaw, colour) from
# its owner. HSR0028 appears twice, so the second time faces away.
WEST, EAST = -81.93, -80.47
CAST = (
    ("HSR0028-Body-010", WEST - 0.08, 55.95, 14, (-0.52, 0.05, 8, None)),
    ("HSR0040-Body-004", WEST + 0.06, 57.45, -16, None),
    ("HSR0112-Body-007", WEST - 0.05, 58.95, 9, (0.50, 0.02, -6, (0.03, 0.03, 0.035))),
    ("HSR0027-Body-006", WEST + 0.05, 60.40, -31, None),
    ("HSR0015-Body-009", EAST + 0.04, 56.80, 171, (0.50, 0.04, 5, (0.36, 0.05, 0.06))),
    ("HSR0023-Body-029", EAST - 0.06, 58.15, 148, None),
    (
        "HSR0028-Body-052",
        EAST + 0.07,
        59.55,
        196,
        (-0.48, 0.03, -9, (0.44, 0.40, 0.33)),
    ),
    ("HSR0081-Body-011", EAST - 0.03, 61.20, 184, None),
)
CARPET_Z = 0.006
FPS = 24


def floor_cut(height, up, area, *, bin_m=0.004, limit_m=0.020):
    """Height that removes the patch of studio floor captured under the shoes.

    The patch is almost the only surface near the ground that faces up. Shoes
    show their first upward surface, the toe cap, a few centimetres higher.
    """
    height = np.asarray(height, float)
    ground = height.min()
    flat = np.asarray(up) > 0.8
    for i in range(round(limit_m / bin_m)):
        low = ground + i * bin_m
        layer = flat & (height >= low) & (height < low + bin_m)
        if np.asarray(area)[layer].sum() < 0.0015:
            return low
    raise ValueError("The scan has no clear gap between the floor patch and the shoes")


def sway_weights(z, tall):
    def smooth(a, b):
        u = np.clip((np.asarray(z, float) / tall - a) / (b - a), 0, 1)
        return u * u * (3 - 2 * u)

    body, head = smooth(0.06, 0.55), smooth(0.80, 0.88)
    return {"feet": 1 - body, "body": body - head, "head": head}


def sway(t, seed):
    """Degrees of side lean, forward lean and head turn while waiting."""
    a, b, c = np.random.default_rng(seed).uniform(0, math.tau, 3)
    return (
        0.55 * math.sin(math.tau * t / 5.3 + a),
        0.35 * math.sin(math.tau * t / 3.9 + b),
        4.0 * math.sin(math.tau * t / 7.1 + c) + 1.2 * math.sin(math.tau * t / 2.7 + a),
    )


def mount_to_camera(quat):
    """The mount looks along +X with +Z up. A Blender camera looks along -Z."""
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    mount = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return mount @ np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])


def land(obj, texture_px):
    """Trim the captured floor, put the soles on the origin and fit GPU memory."""
    import bmesh

    mesh = obj.data
    n = len(mesh.polygons)
    normal, centre, area = np.empty(n * 3), np.empty(n * 3), np.empty(n)
    mesh.polygons.foreach_get("normal", normal)
    mesh.polygons.foreach_get("center", centre)
    mesh.polygons.foreach_get("area", area)
    cut = floor_cut(centre[2::3], normal[2::3], area)
    # Imported split normals do not survive an edited mesh.
    if custom := mesh.attributes.get("custom_normal"):
        mesh.attributes.remove(custom)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.bisect_plane(
        bm,
        geom=[*bm.verts, *bm.edges, *bm.faces],
        plane_co=(0, 0, cut),
        plane_no=(0, 0, 1),
        clear_inner=True,
    )
    for v in bm.verts:
        v.co.z -= cut
    bm.to_mesh(mesh)
    bm.free()
    for node in obj.data.materials[0].node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image.size[0] > texture_px:
            node.image.scale(texture_px, texture_px)
    return cut


def bind_sway(obj):
    import bpy

    data = bpy.data.armatures.new(obj.name + " sway")
    rig = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(rig)
    rig.matrix_world = obj.matrix_world.copy()
    bpy.context.view_layer.objects.active = rig
    z = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", z)
    z = z[2::3]
    tall = z.max()
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, low, high in (
        ("feet", None, 0, 0.05),
        ("body", "feet", 0.05, 0.84),
        ("head", "body", 0.84, 1),
    ):
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = (0, 0, low * tall), (0, 0, high * tall)
        bone.parent = data.edit_bones[parent] if parent else None
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, values in sway_weights(z, tall).items():
        group = obj.vertex_groups.new(name=name)
        # One call per weight step. A call per vertex takes seconds per scan.
        steps = np.rint(values * 255).astype(int)
        for step in np.unique(steps[steps > 0]):
            group.add(np.flatnonzero(steps == step).tolist(), step / 255, "REPLACE")
    obj.parent = rig
    obj.matrix_basis.identity()
    obj.modifiers.new("Sway", "ARMATURE").object = rig
    return rig


def pose_sway(rig, t, seed):
    side, forward, turn = (math.radians(v) for v in sway(t, seed))
    for bone in rig.pose.bones:
        bone.rotation_mode = "XYZ"
    # Bones point up, so their local Y is the vertical axis.
    rig.pose.bones["body"].rotation_euler = (forward, 0, side)
    rig.pose.bones["head"].rotation_euler = (0, turn, 0)


def park_case(parts, x, y, yaw, colour):
    """Copy the F carry-on upright on its wheels, with its own shell colour."""
    import bpy
    from mathutils import Matrix, Vector

    corners = [o.matrix_world @ Vector(c) for o in parts for c in o.bound_box]
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    move = (
        Matrix.Translation((x, y, CARPET_Z))
        @ Matrix.Rotation(yaw, 4, "Z")
        @ Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    )
    copies = []
    for part in parts:
        copy = part.copy()
        copy.matrix_world = move @ part.matrix_world
        copy.hide_render = False
        bpy.context.scene.collection.objects.link(copy)
        copies.append(copy)
        if colour and part.name.startswith("Carry-on"):
            slot = copy.material_slots[0]
            shell = slot.material.copy()
            node = next(n for n in shell.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            node.inputs["Base Color"].default_value = (*colour, 1)
            slot.link = "OBJECT"
            slot.material = shell
    return copies


def prepare(scans, library, texture_px=4096):
    """Build the cast once, away from the hall.

    Every bpy.ops call in the hall re-evaluates tens of thousands of objects
    and takes seconds, so the hall only appends finished passengers.
    """
    import bpy
    from passenger_scan import import_scan

    bpy.ops.wm.read_factory_settings(use_empty=True)
    built = set()
    for seed, (name, *_) in enumerate(CAST):
        obj = import_scan(scans / name, (0, 0, 0))
        obj.name = f"Passenger {seed}"
        cut = land(obj, texture_px)
        built |= {obj, bind_sway(obj)}
        print(f"LAND {name} floor patch {cut * 1000:.0f} mm")
    for image in bpy.data.images:
        image.pack()
    bpy.data.libraries.write(str(library), built, compress=True)


def stage(library):
    import bpy
    from mathutils import Matrix
    from passenger_scan import hide_reader

    reader = bpy.context.scene.objects["Traveller"]
    case = [o for o in hide_reader(reader) if o.type == "MESH"]
    bpy.context.view_layer.update()
    people, bags = [], []
    names = [f"Passenger {i}" for i in range(len(CAST))]
    with bpy.data.libraries.load(str(library)) as (_, wanted):
        wanted.objects = names + [f"{n} sway" for n in names]
    loaded = wanted.objects
    for seed, (_, x, y, yaw, bag) in enumerate(CAST):
        obj, rig = loaded[seed], loaded[seed + len(CAST)]
        for part in (obj, rig):
            bpy.context.scene.collection.objects.link(part)
        turn = math.radians(yaw)
        rig.matrix_world = Matrix.Translation((x, y, CARPET_Z)) @ Matrix.Rotation(
            turn, 4, "Z"
        )
        pose_sway(rig, 0, seed)
        people.append((obj, rig, seed))
        if bag:
            right, forward, spin, colour = bag
            c, s = math.cos(turn), math.sin(turn)
            bags.append(
                park_case(
                    case,
                    x + right * c + forward * s,
                    y + right * s - forward * c,
                    turn + math.radians(spin),
                    colour,
                )
            )
    for part in case:
        part.hide_render = True
        part.hide_set(True)
    bpy.context.view_layer.update()
    return people, bags


def contacts(people, bags):
    """Pairs of bodies, bags and hall fittings whose surfaces cross."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    graph = bpy.context.evaluated_depsgraph_get()

    def tree(objects):
        verts, faces = [], []
        for obj in objects:
            ev = obj.evaluated_get(graph)
            mesh = ev.to_mesh()
            base = len(verts)
            verts += [ev.matrix_world @ v.co for v in mesh.vertices]
            faces += [[base + i for i in p.vertices] for p in mesh.polygons]
            ev.to_mesh_clear()
        return BVHTree.FromPolygons(verts, faces) if faces else None

    owned = {o for o, *_ in people} | {o for bag in bags for o in bag}
    xs = [c[1] for c in CAST]
    ys = [c[2] for c in CAST]
    near = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj in owned or obj.hide_render:
            continue
        box = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        lo = [min(c[i] for c in box) for i in range(3)]
        hi = [max(c[i] for c in box) for i in range(3)]
        if (
            hi[0] > min(xs) - 1.2
            and lo[0] < max(xs) + 1.2
            and hi[1] > min(ys) - 1.2
            and lo[1] < max(ys) + 1.2
            and hi[2] > 0.05
            and lo[2] < 1.95
        ):
            near.append(obj)
    solids = [(o.name, tree([o])) for o, *_ in people]
    solids += [(f"Bag {i}", tree(bag)) for i, bag in enumerate(bags)]
    hall = [(o.name, tree([o])) for o in near]
    print(f"CHECKED {len(solids)} bodies and bags against {len(hall)} hall fittings")
    return [
        (a, b)
        for i, (a, first) in enumerate(solids)
        for b, second in solids[i + 1 :] + hall
        if second and first.overlap(second)
    ]


def sole_gaps(people):
    import bpy

    graph = bpy.context.evaluated_depsgraph_get()
    gaps = {}
    for obj, *_ in people:
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh()
        gaps[obj.name] = min((ev.matrix_world @ v.co).z for v in mesh.vertices)
        gaps[obj.name] -= CARPET_Z
        ev.to_mesh_clear()
    return gaps


def queue_views():
    """The four lenses of the single-passenger comparison, on the queue."""
    from passenger_views import TERMINAL_VIEWS

    lead, last = CAST[0], CAST[4]
    views = {
        key: (np.array([lead[1], lead[2], 0]), TERMINAL_VIEWS[key])
        for key in ("full", "hall")
    }
    # The usual low lens lands on a belt post. Look between the two posts.
    _, target, lens, w, h = TERMINAL_VIEWS["low"]
    views["low"] = (views["full"][0], ((0.30, -2.4, 0.66), target, lens, w, h))
    # Behind the leader stands the next passenger. Look at the backs of the
    # opposite lane instead, from the same distance.
    _, _, lens, w, h = TERMINAL_VIEWS["rear"]
    views["rear"] = (
        np.array([last[1], last[2], 0]),
        ((0.64, -2.62, 1.47), (0.11, 0, 0.89), lens, w, h),
    )
    return views


def setup_gpu(samples):
    import bpy
    from passenger_views import setup

    scene = setup(samples)
    if sys.platform != "darwin":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        if not any(d.use for d in prefs.devices):
            raise RuntimeError("Render on a machine with an OptiX GPU")
        scene.cycles.device = "GPU"
    return scene


def film(scene, people, trace, out, start, seconds, fovy, width):
    from mathutils import Matrix

    poses = trace_poses(trace)
    times = np.array([p[0] for p in poses])
    camera = scene.camera
    camera.data.sensor_fit = "VERTICAL"
    camera.data.sensor_height = 24
    camera.data.lens = 12 / math.tan(math.radians(fovy) / 2)
    camera.data.dof.use_dof = False
    scene.render.resolution_x, scene.render.resolution_y = width, width * 9 // 16
    for i in range(round(seconds * FPS)):
        t = start + i / FPS
        _, position, quat = poses[int(np.abs(times - t).argmin())]
        view = Matrix(mount_to_camera(quat).tolist()).to_4x4()
        view.translation = position
        camera.matrix_world = view
        for _, rig, seed in people:
            pose_sway(rig, t, seed)
        scene.render.filepath = str(out / f"{i:04d}.png")
        if not Path(scene.render.filepath).is_file():
            import bpy

            bpy.ops.render.render(write_still=True)


def main():
    import bpy
    from mathutils import Vector
    from passenger_views import shot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cast", type=Path)
    parser.add_argument("--scans", type=Path, help="Build the cast file and stop")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--views", nargs="*", default=[])
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--scale", type=float, default=0.75)
    parser.add_argument("--film", type=Path)
    parser.add_argument("--start", type=float, default=13.5)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--fovy", type=float, default=clip_camera.ROBOT_FOVY)
    parser.add_argument("--width", type=int, default=clip_camera.ROBOT_SIZE[0])
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if args.scans:
        prepare(args.scans.resolve(), args.cast.resolve())
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = setup_gpu(args.samples)
    people, bags = stage(args.cast.resolve())
    missing = [
        i.filepath
        for i in bpy.data.images
        if i.source == "FILE"
        and not i.packed_file
        and not Path(bpy.path.abspath(i.filepath)).is_file()
    ]
    crossing = contacts(people, bags)
    gaps = sole_gaps(people)
    print("MISSING", missing)
    print("CONTACTS", crossing)
    print("GAPS_MM", {k: round(v * 1000, 2) for k, v in gaps.items()})
    if missing or crossing or max(map(abs, gaps.values())) > 0.002:
        raise SystemExit("Fix missing textures, crossing meshes or floating soles")
    for key in args.views:
        origin, (eye, target, lens, w, h) = queue_views()[key]
        shot(
            scene,
            out / f"{key}.png",
            Vector(origin) + Vector(eye),
            Vector(origin) + Vector(target),
            lens,
            round(w * args.scale),
            round(h * args.scale),
        )
    if args.save:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(
            filepath=str(out / "F-queue.blend"), copy=True, compress=True
        )
    if args.film:
        frames = out / "film"
        frames.mkdir(exist_ok=True)
        film(
            scene,
            people,
            args.film,
            frames,
            args.start,
            args.seconds,
            args.fovy,
            args.width,
        )


if __name__ == "__main__":
    main()
