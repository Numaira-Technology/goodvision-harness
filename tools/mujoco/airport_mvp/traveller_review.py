"""Re-light the same packed actors in an existing terminal, without editing its file."""

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from traveller_cast import CAST, point_bone

PLACES = [
    (-101.74, 38.13, 12),
    (-100.70, 37.85, -16),
    (-99.78, 37.68, 17),
    (-98.83, 37.93, -30),
]
ASSISTANCE = [
    (-101.60, 37.20, 4),
    (-100.62, 40.55, 138),
    (-100.03, 38.12, 58),
    (-98.80, 38.00, -55),
]
ASSISTANCE_VIEWS = {
    "help": ((-101.1, 31.50, 1.51), (-100.30, 37.92, 1.04), 45, 1040 / 1728),
    "helpdog": ((-101.9, 34.18, 0.66), (-100.29, 37.90, 0.92), 27, 1040 / 1728),
}
VIEWS = {
    **ASSISTANCE_VIEWS,
    "group": ((-100.56, 31.36, 1.39), (-100.42, 37.95, 0.91), 49, 0.50),
    "dog": ((-101.63, 34.36, 0.66), (-100.4, 37.9, 0.93), 27, 0.58),
    "oblique": ((-97.2, 34.02, 1.51), (-100.32, 37.91, 1.04), 29, 0.60),
    "rear": ((-99.94, 43.34, 1.42), (-100.37, 37.94, 0.95), 40, 0.53),
    "crowd": ((-102.3, 28.0, 0.97), (-100.31, 39.2, 1.12), 40, 0.52),
    "clay": ((-100.56, 31.36, 1.39), (-100.42, 37.95, 0.91), 49, 0.50),
    "rest": ((-100.56, 35.05, 1.29), (-100.36, 38, 0.91), 43, 0.95),
    "bend": ((-100.56, 35.05, 1.29), (-100.36, 38, 0.91), 43, 0.95),
}


def place(col, name, xyz):
    obj = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(obj)
    obj.instance_type = "COLLECTION"
    obj.instance_collection = col
    obj.location = (xyz[0], xyz[1], 0)
    obj.rotation_euler.z = math.radians(xyz[2])
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("views", nargs="+")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--traveller", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    assistance = bool(ASSISTANCE_VIEWS.keys() & set(args.views))
    if assistance and (not args.traveller or set(args.views) - ASSISTANCE_VIEWS.keys()):
        parser.error(
            "Render help or helpdog separately from the lineup with --traveller"
        )
    places = ASSISTANCE if assistance else PLACES
    if args.traveller and args.compare:
        parser.error("Use the MPFB reference for direct transfer, omit --traveller")
    if {"rest", "bend"}.intersection(args.views) and (
        args.views != ["rest", "bend"] or not args.compare
    ):
        parser.error("Pass rest bend together with --compare and no other views")
    if "clay" in args.views[:-1]:
        parser.error("Render clay last to preserve the other materials")
    s = bpy.context.scene
    c = s.camera
    c.rotation_mode = "QUATERNION"
    pref = bpy.context.preferences.addons["cycles"].preferences
    if sys.platform == "darwin":
        pref.compute_device_type = "METAL"
        pref.get_devices()
        for device in pref.devices:
            device.use = device.type == "METAL"
        s.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
    s.render.engine = "CYCLES"
    s.render.use_persistent_data = True
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.cycles.samples = args.samples
    s.cycles.use_denoising = True
    args.out.mkdir(parents=True, exist_ok=True)
    actors = []
    for i, k in enumerate(CAST):
        hybrid = k == "A" and args.traveller is not None
        source = args.traveller if hybrid else args.folder / (k + ".blend")
        with bpy.data.libraries.load(str(source)) as (_, dst):
            dst.collections = ["F traveller" if hybrid else "Passenger " + k]
        col = dst.collections[0]
        actors.append(place(col, k, places[i]))
        x, y, _ = places[i]
        z = 1.64 if hybrid else CAST[k].height
        VIEWS["face" + k] = ((x - 0.16, y - 1.33, z - 0.12), (x, y, z - 0.17), 81, 0.86)
        VIEWS["body" + k] = (
            (x - 0.21, y - 2.78, 1.29),
            (x - (0.09 if k == "A" else 0), y, 0.89),
            47,
            1.45,
        )
    if assistance:
        from passenger_fit import pose

        pose(actors[0].instance_collection.objects["Traveller"], "sign")
        bpy.context.view_layer.update()
    crowd = []
    for i, (x, y, theta) in enumerate(
        [
            (-2.94, 0.6, 105),
            (-2.0, 2.6, -29),
            (-0.92, 2.34, 176),
            (0.5, 3.45, 109),
            (1.93, 1.60, 135),
            (2.79, 0.4, -101),
            (3.69, 1.15, -75),
            (-3.54, 3.1, 74),
        ]
    ):
        crowd.append(
            place(
                actors[[1, 0, 2, 1, 0, 2, 1, 0][i]].instance_collection,
                "Extra",
                (-100.42 + x, 38 + y, theta),
            )
        )
    for obj in crowd:
        obj.hide_viewport = True
    if "rest" in args.views:
        from traveller_transfer import transfer

        col, other = transfer(actors[0].instance_collection, args.compare)
        second = place(col, "One piece", (-99.86, 38, 0))
        actors[0].location = (-100.87, 38, 0)
        actors[0].rotation_euler.z = 0
        reference = actors[0].instance_collection
        for obj in reference.objects:
            if obj.parent == reference.objects["A.accessories"]:
                obj.hide_render = True
        for obj in actors[1:]:
            obj.hide_render = True
    for key in args.views:
        if key == "bend":
            for arm in [reference.objects["A.rig"], other]:
                point_bone(arm, "upperarm_l", (0.89, -0.31, -0.62))
                point_bone(arm, "lowerarm_l", (0.50, -0.48, 0.79))
                point_bone(arm, "hand_l", (0.38, -0.33, 0.84))
            actors[0].rotation_euler.z = second.rotation_euler.z = -0.46
        if key == "clay":
            white = bpy.data.materials.new("Clay")
            white.diffuse_color = (0.65, 0.65, 0.65, 1)
            for actor in actors:
                for o in actor.instance_collection.objects:
                    for slot in o.material_slots:
                        slot.material = white
        for obj in crowd:
            obj.hide_render = key != "crowd"
        eye, target, lens, ratio = VIEWS[key]
        delta = Vector(target) - Vector(eye)
        c.location = eye
        c.rotation_quaternion = delta.to_track_quat("-Z", "Y")
        c.data.lens = lens
        c.data.dof.focus_distance = delta.length - 0.065
        s.render.resolution_x = args.width
        s.render.resolution_y = round(ratio * args.width)
        s.render.filepath = str(args.out / (key + ".png"))
        if args.save and key in ("group", "help"):
            out = (
                args.out
                / ("F-assistance.blend" if assistance else "F-island-four.blend")
            ).resolve()
            if out == Path(bpy.data.filepath).resolve():
                raise ValueError("Keep the terminal source separate")
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True, compress=True)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
