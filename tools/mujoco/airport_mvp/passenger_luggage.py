"""Cases and bags of different sizes, materials and wear for the passengers.

    B="blender -b --factory-startup --python-exit-code 1"
    $B --python passenger_luggage.py -- kit LUGGAGE.blend [--only hard20]
    $B --python passenger_luggage.py -- check LUGGAGE.blend
    $B --python passenger_luggage.py -- studio LUGGAGE.blend OUT.png [--only trunk28]
    $B F-phone.blend --python passenger_luggage.py -- lineup LUGGAGE.blend OUT.png

A case stands on z = 0 with the rails and their wheels at +X, so it is towed
towards +X with the front pockets facing up, as people do. Everything is built
here from published sizes: the free modern luggage models that need no login are
either old trunks or carry a brand.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from luggage_build import build
from luggage_spec import SPECS


def make_kit(dest, only):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    built = [build(name) for name in only]
    dest.parent.mkdir(parents=True, exist_ok=True)
    bpy.data.libraries.write(
        str(dest), {b.col for b in built}, fake_user=True, compress=True
    )
    for b in built:
        count = sum(len(o.data.polygons) for o in b.col.objects if o.type == "MESH")
        print("KIT", b.name, len(b.col.objects), "objects", count, "faces")


# Parts that are not in a published size: the handle when it is pulled out, and
# what the traveller hung on.
LOOSE = ("Rail", "Handle", "Tag", "Bag strip", "Strap", "Haul loop")


def extent(col, names=None):
    """Lowest and highest corner of a kit's parts, in metres."""
    import bpy

    bpy.context.view_layer.update()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for obj in col.objects:
        part = obj.name.split(".")[1]
        if (
            obj.type != "MESH"
            or (names or (lambda p: not p.startswith(LOOSE)))(part) is False
        ):
            continue
        points = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get("co", points)
        world = np.array(obj.matrix_world)
        points = points.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        low, high = np.minimum(low, points.min(0)), np.maximum(high, points.max(0))
    return low, high


def misfits(spec, low, high, wheels, bar, *, limit=0.006):
    """What is wrong with the size of a built kit, in words."""
    bad = []
    for axis, want, got in zip(
        ("depth", "width", "height"), spec.size, high - low, strict=True
    ):
        if abs(got - want) > limit:
            bad.append(f"{axis} {got:.3f} m instead of {want:.3f}")
    if abs(low[2]) > 0.001:
        bad.append(f"stands {1000 * low[2]:.1f} mm above the floor")
    if spec.wheel and np.ptp(wheels) + abs(wheels[0]) > 0.001:
        bad.append(f"wheels end at {np.round(wheels, 4).tolist()}")
    if spec.wheel and abs(bar - spec.reach) > 0.004:
        bad.append(f"handle reaches {bar:.3f} m instead of {spec.reach:.3f}")
    return bad


def check(kit, only):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    failed = False
    for name, col in load(kit, only).items():
        spec = SPECS[name]
        low, high = extent(col)
        wheels, bar = [0.0], 0.0
        if spec.wheel:
            wheels = [
                min((o.matrix_world @ v.co).z for v in o.data.vertices)
                for o in col.objects
                if o.name.split(".")[1] == "Tyre"
            ]
            bar = extent(col, lambda p: p == "Handle")[1][2]
        bad = misfits(spec, low, high, wheels, bar)
        failed |= bool(bad)
        size = " x ".join(f"{100 * v:.1f}" for v in high - low)
        print("SIZE", name, size, "cm, handle", f"{100 * bar:.1f} cm", bad or "PASS")
    if failed:
        raise SystemExit(1)


def load(kit, names=None):
    """Append kits by name and return {name: collection}."""
    import bpy

    with bpy.data.libraries.load(str(Path(kit).resolve())) as (src, dst):
        dst.collections = [
            c for c in src.collections if names is None or c.split(".", 1)[1] in names
        ]
    out = {}
    for col in dst.collections:
        bpy.context.scene.collection.children.link(col)
        out[col.name.split(".")[1]] = col
    return out


def root_of(col):
    return next(o for o in col.objects if o.parent is None and o.type == "EMPTY")


def studio(kit, out, only, turn_deg, eye, target, fovy, size, samples):
    """A quick look under two soft lights, for working on one piece."""
    import bpy
    import clip_camera
    from mathutils import Matrix
    from passenger_views import setup
    from passenger_walk import set_camera

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    cases = load(kit, only)
    x = 0.0
    for name in only:
        root = root_of(cases[name])
        wide = SPECS[name].size[1]
        x += wide / 2
        root.matrix_world = Matrix.Translation((x, 0, 0)) @ Matrix.Rotation(
            math.radians(90 + turn_deg), 4, "Z"
        )
        x += wide / 2 + 0.16
    middle = (x - 0.16) / 2
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.65, 0.68, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    for at, energy, wide in (
        ((-2.2, -2.4, 3.0), 160, 1.6),
        ((2.8, -0.6, 2.4), 90, 0.8),
        ((0, 2.5, 3), 60, 2),
    ):
        data = bpy.data.lights.new("Area", "AREA")
        data.energy, data.size = energy, wide
        lamp = bpy.data.objects.new("Area", data)
        scene.collection.objects.link(lamp)
        lamp.location = np.add(at, (middle, 0, 0))
        way = lamp.location - type(lamp.location)((middle, 0, 0.3))
        lamp.rotation_euler = way.to_track_quat("Z", "Y").to_euler()
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    ground = bpy.context.object
    mat = bpy.data.materials.new("Ground")
    mat.diffuse_color = (0.3, 0.3, 0.3, 1)
    shader = mat.node_tree.nodes["Principled BSDF"] if mat.node_tree else None
    if shader:
        shader.inputs["Base Color"].default_value = (0.32, 0.31, 0.30, 1)
        shader.inputs["Roughness"].default_value = 0.35
    ground.data.materials.append(mat)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    setup(samples)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    aim = np.add(target, (middle, 0, 0))
    set_camera(scene, clip_camera.look_at(np.add(eye, (middle, 0, 0)), aim, fovy, size))
    scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)


# Left to right in the product picture: name, turn in degrees.
ROW = (
    ("backpack", 24),
    ("hard20", 30),
    ("soft20", -26),
    ("hard24", 28),
    ("trunk28", 32),
)
ROW_AT, ROW_GAP = (-75.55, 45.6), 0.20


def bystander(name, at, heading):
    """A passenger standing still, as a measure for the luggage beside them."""
    import passenger_tow
    import tow_motion as tow

    actor = passenger_tow.Actor(name)
    clips = np.load(passenger_tow.WORK / "clips.npz")
    turned = actor.clip(clips, f"{name[0]}_walk_stop")[-1:]
    turned = np.einsum("ij,tbjk->tbik", tow.about("z", math.radians(heading)), turned)
    points, floor = tow.soles(actor.body, turned)
    root = np.array([[*at, -(points[..., 2] - floor).min()]])
    actor.pose(turned[0], tow.forward(actor.body, turned, root)[0])
    return actor


def steer(col, seed):
    """Leave the castors of a parked case pointing any way they stopped."""
    rng = np.random.default_rng(seed)
    for obj in col.objects:
        if obj.name.split(".")[1] == "Castor":
            obj.rotation_euler.z = rng.uniform(-1, 1) * math.pi


def lineup(kit, out, samples, size, person):
    """All five side by side in the hall's light, next to a passenger."""
    import bpy
    import clip_camera
    from mathutils import Matrix
    from passenger_queue import setup_gpu
    from passenger_walk import set_camera
    from passenger_walk import split as worn_and_case

    scene = setup_gpu(samples)
    for part in worn_and_case(scene.objects["Traveller"]):
        for obj in part:
            bpy.data.objects.remove(obj)
    cases = load(kit)
    wide = sum(SPECS[n].size[1] for n, _ in ROW) + ROW_GAP * len(ROW) + 0.55
    x, y = ROW_AT[0] - wide / 2, ROW_AT[1]
    for name, degrees in ROW:
        half = SPECS[name].size[1] / 2
        x += half
        place = Matrix.Translation((x, y, 0))
        root_of(cases[name]).matrix_world = place @ Matrix.Rotation(
            math.radians(90 + degrees), 4, "Z"
        )
        x += half + ROW_GAP
        steer(cases[name], seed=len(name))
    bystander(person, (x + 0.20, y + 0.05), -8)
    eye = (ROW_AT[0] - 0.1, y - 4.1, 0.65)
    camera = clip_camera.look_at(eye, (ROW_AT[0] - 0.02, y, 0.85), 29.5, size)
    set_camera(scene, camera)
    scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("kit", "check", "studio", "lineup"):
        command = commands.add_parser(name)
        command.add_argument("kit", type=Path)
        if name != "lineup":
            command.add_argument(
                "--only", nargs="+", choices=SPECS, default=list(SPECS)
            )
        else:
            command.add_argument("out", type=Path)
            command.add_argument("--person", default="m01")
            command.add_argument("--samples", type=int, default=256)
            command.add_argument("--size", type=int, nargs=2, default=(1920, 960))
        if name == "studio":
            command.add_argument("out", type=Path)
            command.add_argument("--turn", dest="turn_deg", type=float, default=-28)
            command.add_argument("--eye", type=float, nargs=3, default=(0, -2.6, 0.65))
            command.add_argument("--target", type=float, nargs=3, default=(0, 0, 0.48))
            command.add_argument("--fovy", type=float, default=30)
            command.add_argument("--size", type=int, nargs=2, default=(900, 900))
            command.add_argument("--samples", type=int, default=48)
    args = vars(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
    command = args.pop("command")
    if command == "kit":
        make_kit(args["kit"].resolve(), args["only"])
    elif command == "check":
        check(**args)
    else:
        args["out"] = args["out"].resolve()
        dict(studio=studio, lineup=lineup)[command](**args)


if __name__ == "__main__":
    main()
