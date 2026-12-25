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
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from luggage_build import build
from luggage_spec import (
    CASTOR_SIDES,
    CASTOR_TRAIL,
    COLOURS,
    GRIP,
    INCH,
    SPECS,
    STOPS,
    parse,
)
from tow_motion import Case, Upright

KIT = Path(
    os.environ.get("LUGGAGE", "outputs/mujoco/assets/passenger-luggage/luggage.blend")
)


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
LOOSE = ("Rail", "Handle", "Tag", "Bag strip", "Strap", "Haul loop", "Sleeve")


def extent(col, names=None):
    """Lowest and highest corner of a kit's parts, in metres."""
    import bpy

    bpy.context.view_layer.update()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for obj in col.objects:
        part = part_of(obj)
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
                if part_of(o) == "Tyre"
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


# A bag on the rails leans away from them, or no hand could close around the bar.
PACK_LEAN = math.radians(8)


def handling(name, reach):
    """How a case is moved, with its handle locked `reach` above the floor."""
    spec = SPECS[name]
    x, z = spec.bar[0], reach - GRIP[1] / 2
    bar = (*GRIP, spec.rails + GRIP[1])
    deep, wide = spec.castor
    radius = spec.wheel / 2
    half = max(spec.size[1] - spec.body[1] / 2, spec.body[1] / 2)
    if not spec.spinner:
        return Case(x - deep, z - radius, radius, bar, half)
    spots = tuple((sx * deep, sy * wide) for sx, sy in CASTOR_SIDES)
    castors = Upright(spots, CASTOR_TRAIL, spec.body[0] / 2)
    return Case(x, z, radius, bar, half, castors)


def handle_for(name, elbow):
    """The stop of a pushed case's handle nearest to the elbow, or the usual one."""
    spec = SPECS[name]
    if not spec.spinner:
        return spec.reach
    fits = [s for s in STOPS if spec.size[2] + 0.12 < s <= max(spec.reach, 40 * INCH)]
    return min(fits, key=lambda s: abs(s - GRIP[1] / 2 - elbow))


class Rolling:
    """One passenger's luggage, ready to be posed by a solved take."""

    def __init__(self, text, reach, kit=KIT, tint=None):
        """`tint` is a linear RGB instead of one of the spec's colours."""
        from mathutils import Matrix

        (self.name, colour), *extra = parse(text)
        self.case = handling(self.name, reach)
        spec = SPECS[self.name]
        self.pivot = spec.pivot
        self.objects = self.bring(kit, self.name, colour, tint=tint)
        self.root = next(o for o in self.objects if part_of(o) == "Root")
        self.pull(reach - spec.reach)
        self.castors = [o for o in self.objects if part_of(o) == "Castor"]
        self.wheels = [o for o in self.objects if part_of(o) == "Wheel"]
        self.tyres = [o for o in self.objects if part_of(o) == "Tyre"]
        for name, shade in extra:
            bag = self.bring(kit, name, shade, without="Strap")
            root = next(o for o in bag if part_of(o) == "Root")
            root.parent = self.root
            back = spec.bar[0] - spec.rail[0] / 2 - SPECS[name].body[0] / 2
            # It pivots on the lower back edge, which stays against the rails.
            edge = Matrix.Translation((SPECS[name].body[0] / 2, 0, 0))
            root.matrix_basis = (
                Matrix.Translation((back, 0, spec.bottom + spec.body[2] + 0.006))
                @ edge
                @ Matrix.Rotation(-PACK_LEAN, 4, "Y")
                @ edge.inverted()
            )
            self.objects += bag
        self.parts = [o for o in self.objects if o.type == "MESH"]

    @staticmethod
    def bring(kit, name, colour, without="Sleeve", tint=None):
        """Append one piece and paint it. Colours share a single model."""
        import bpy
        from luggage_look import repaint

        col = load(kit, [name])[name]
        for obj in [o for o in col.objects if part_of(o).startswith(without)]:
            bpy.data.objects.remove(obj)
        rgb = COLOURS[name][colour] if tint is None else tint
        for mat in {
            m for o in col.objects if o.type == "MESH" for m in o.data.materials
        }:
            kind = mat.name.split(".")[1]
            if kind in ("shell", "cloth", "cloth2"):
                repaint(mat, [0.7 * c for c in rgb] if kind == "cloth2" else rgb)
        return list(col.objects)

    def pull(self, rise):
        """Lock the handle `rise` higher, or lower, than it was built."""
        inner = [o for o in self.objects if part_of(o) in ("Rail inner",)]
        outer = [o for o in self.objects if part_of(o) in ("Rail outer", "Rail collar")]
        if not inner:
            return
        shown = max(v.co.z for v in inner[0].data.vertices) - max(
            v.co.z for v in outer[0].data.vertices
        )
        for obj in self.objects:
            if part_of(obj) in ("Handle", "Handle button", "Rail inner"):
                obj.location.z += rise
        # The outer rails go in once the inner ones have.
        for obj in outer:
            obj.location.z += min(0.0, rise + shown - 0.04)

    def number(self, index):
        for part in self.parts:
            part.pass_index = index

    def place(self, frame, at):
        """Stand the case with its axes `frame` and its origin on `at`."""
        from mathutils import Matrix

        world = Matrix(np.asarray(frame).tolist()).to_4x4()
        world.translation = at
        self.root.matrix_world = world @ Matrix.Translation(self.pivot).inverted()

    def roll(self, rolled, castors=()):
        """Turn the wheels for the metres rolled, and steer their castors."""
        rolled = np.broadcast_to(rolled, len(self.wheels))
        for wheel, gone in zip(self.wheels, rolled, strict=True):
            wheel.rotation_euler.y = float(gone) / self.case.wheel
        for castor, angle in zip(self.castors, castors, strict=True):
            castor.rotation_euler.z = float(angle)

    def pose(self, take, i):
        import tow_motion as tow

        yaw = take["case_yaw"][i]
        self.place(tow.case_turn(yaw, take["tilt"][i]), take["axle"][i])
        steer = take["castor"][i] - yaw if "castor" in take else ()
        self.roll(take["rolled"][i], steer)


def part_of(obj):
    return obj.name.split(".")[1]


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
    x = 0.0
    for text in only:
        if text in SPECS and not SPECS[text].wheel:
            root, wide = root_of(load(kit, [text])[text]), SPECS[text].size[1]
        else:
            spec = SPECS[parse(text)[0][0]]
            root, wide = Rolling(text, spec.reach, kit).root, spec.size[1]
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
        if part_of(obj) == "Castor":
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
            # The studio also takes colours, as in hard20-ivory.
            known = None if name == "studio" else SPECS
            command.add_argument(
                "--only", nargs="+", choices=known, default=list(SPECS)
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
