"""Render the fitted passenger with the same lenses as the previous reference."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from passenger_fit import pose


def setup(samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if sys.platform == "darwin":
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "METAL"
        scene.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    return scene


def shot(s, path, eye, target, lens, w, h):
    c = s.camera
    c.rotation_mode = "QUATERNION"
    d = Vector(target) - Vector(eye)
    c.location = eye
    c.rotation_quaternion = d.to_track_quat("-Z", "Y")
    c.data.lens = lens
    c.data.dof.focus_distance = d.length - 0.07
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def orbit(out, count):
    s = setup(5)
    s.world = bpy.data.worlds.new("Studio")
    s.world.color = (0.58, 0.6, 0.61)
    s.view_settings.look = "AgX - Medium High Contrast"
    for pos, w, size in [((-2, -3, 4), 240, 5), ((1, 2, 3), 265, 5)]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        light = bpy.context.object
        light.rotation_euler = (
            (Vector((0, 0, 1)) - light.location).to_track_quat("-Z", "Y").to_euler()
        )
        light.data.energy = w
        light.data.size = size
    bpy.ops.mesh.primitive_plane_add(size=160)
    bpy.ops.object.camera_add()
    s.camera = bpy.context.object
    for i in range(count):
        a = math.tau * i / count
        eye = (-0.11 + 3.15 * math.sin(a), -3.15 * math.cos(a), 1.22)
        path = out / f"{i:04d}.png"
        if not path.exists():
            shot(s, path, eye, (-0.11, 0, 0.86), 59, 680, 896)


def terminal(out, source, baseline, views):
    s = setup(16)
    with bpy.data.libraries.load(str(source)) as (_, dst):
        dst.collections = ["F traveller"]
    col = dst.collections[0]
    s.collection.children.link(col)
    rig = col.objects["Traveller"]
    place = Vector((-100.43, 37.90, 0))
    for o in col.objects:
        if not o.parent:
            o.location += place
    with bpy.data.libraries.load(str(baseline)) as (_, dst):
        dst.collections = ["Passenger A"]
    before = bpy.data.objects.new("Before", None)
    before.location = place
    before.instance_type = "COLLECTION"
    before.instance_collection = dst.collections[0]
    s.collection.objects.link(before)
    viewspec = {
        "face": ((0.22, -1.06, 1.51), (0, -0.026, 1.47), 72, 1280, 1160),
        "full": ((0.42, -2.74, 1.34), (-0.13, 0, 0.89), 47, 1056, 1440),
        "low": ((-0.79, -2.4, 0.66), (-0.11, 0, 0.93), 31, 1600, 1120),
        "hall": ((-1.45, -6.8, 1.49), (-0.12, 0, 1.08), 48, 1920, 1080),
        "side": ((2.56, -0.46, 1.42), (-0.03, 0, 0.89), 44, 1000, 1380),
        "rear": ((-0.64, 2.62, 1.47), (-0.11, 0, 0.89), 44, 1000, 1380),
        "flex": ((0.25, -2.85, 1.26), (0, 0, 0.89), 49, 1140, 1430),
    }
    variants = {
        "sign": ("full", "sign"),
        "sign-hall": ("hall", "sign"),
        "flex": ("flex", "flex"),
    }
    for key in views:
        old = key.startswith("old-")
        before.hide_render = old is False
        col.hide_render = old
        mode = key.removeprefix("old-")
        lens_key, stance = variants.get(mode, (mode, "stand"))
        pose(rig, stance)
        eye, target, lens, w, h = viewspec[lens_key]
        shot(
            s,
            out / (key + ".png"),
            place + Vector(eye),
            place + Vector(target),
            lens,
            w,
            h,
        )
        if key == "full":
            before.hide_viewport = True
            result = out / "F-traveller.blend"
            if result.resolve() == Path(bpy.data.filepath).resolve():
                raise ValueError("Choose a new destination")
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(result), copy=True, compress=True)


if __name__ == "__main__":
    folder, task, *args = sys.argv[sys.argv.index("--") + 1 :]
    out = Path(folder).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if task == "orbit":
        orbit(out, int(args[0]))
    elif task == "terminal":
        terminal(out, Path(args[0]), Path(args[1]), args[2:])
    else:
        raise ValueError(task)
