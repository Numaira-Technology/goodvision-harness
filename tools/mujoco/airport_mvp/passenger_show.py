"""Render draped travellers side by side in an empty room, to look at them.

    blender -b --python passenger_show.py -- REGISTER.csv KIT OUT.png DRAPED.npz...
        [--frame 20] [--size 1800x760] [--far 9.6] [--turn 0]

DRAPED.npz comes from `passenger_drape.py`, named after the row: d716.npz is id 716.
The camera is as low as the robot dog's.
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

APART = 0.95  # Metres between two people.
EYE = 0.65
# MakeHuman's old skins are painted orange beside its younger ones. Linear RGB.
SKIN = {"old_asian_male": (1.15, 1.48, 1.82), "old_asian_female": (1.1, 1.3, 1.45)}
# MakeHuman's hair comes in one colour each, one bob in white. Mean linear RGB.
HAIR = {"black": (0.02, 0.016, 0.014), "brown": (0.09, 0.05, 0.03)}
HAIR["grey"] = (0.28, 0.28, 0.28)
PARTS = ("skin", "hair", "shoes", "eyes", "brows", "low", "top")
CLOTH = ("top", "low")


def person(path):
    """The id of the register that a draped file belongs to."""
    return re.fullmatch(r"\D*(\d+)", Path(path).stem)[1]


def split(corners, counts):
    return [part.tolist() for part in np.split(corners, np.cumsum(counts)[:-1])]


def mean_colour(picture):
    """Linear RGB of what is not a hole."""
    import bpy

    image = bpy.data.images.load(str(picture), check_existing=True)
    at = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(at)
    some = at.reshape(-1, 4)[::97]
    seen = some[some[:, 3] > 0.5][:, :3]
    return np.where(
        seen <= 0.04045, seen / 12.92, ((seen + 0.055) / 1.055) ** 2.4
    ).mean(0)


def material(name, picture=None, colour=(1, 1, 1), rough=0.8, holes=False):
    """A surface coloured by `picture` times `colour`, or by `colour` alone."""
    import bpy

    made = bpy.data.materials.new(name)
    made.use_nodes = True
    tree = made.node_tree
    surface = tree.nodes["Principled BSDF"]
    surface.inputs["Roughness"].default_value = rough
    if picture is None:
        surface.inputs["Base Color"].default_value = (*colour, 1)
        return made
    image = tree.nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(picture), check_existing=True)
    tint = tree.nodes.new("ShaderNodeVectorMath")
    tint.operation = "MULTIPLY"
    tint.inputs[1].default_value = colour
    tree.links.new(image.outputs["Color"], tint.inputs[0])
    tree.links.new(tint.outputs["Vector"], surface.inputs["Base Color"])
    if holes:
        tree.links.new(image.outputs["Alpha"], surface.inputs["Alpha"])
    return made


def dressed(part, data, row, kit):
    if part == "skin":
        name = row["skin"]
        picture = next((kit / "skins" / name).glob("*diffuse*.png"))
        made = material(name, picture, SKIN.get(name, (1, 1, 1)), 0.5)
        surface = made.node_tree.nodes["Principled BSDF"]
        surface.inputs["Subsurface Weight"].default_value = 0.12
        surface.inputs["Subsurface Radius"].default_value = (0.01, 0.004, 0.002)
        return made
    if part == "eyes":
        return material(part, kit / "eyes/materials/brown_eye.png", rough=0.15)
    if part in CLOTH:
        rgb = [float(x) for x in row[f"{part}_rgb"].split()]
        return material(part, colour=rgb, rough=0.9)
    if f"{part}_rgb" in data:
        return material(part, colour=data[f"{part}_rgb"].tolist(), rough=0.6)
    picture, tint = kit / str(data[f"{part}_picture"]), (1, 1, 1)
    if part in ("hair", "brows") and row.get("hair_tone"):
        tint = HAIR[row["hair_tone"]] / np.maximum(mean_colour(picture), 1e-3)
    return material(part, picture, tint, rough=0.6, holes=part != "shoes")


def stand(data, row, kit, x, frame, turn=0.0):
    import bpy

    frame = min(frame, len(data["skin"]) - 1)
    middle = data["skin"][frame].mean(0)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    around = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    middle[2] = 0
    for part in (*PARTS, *(k.removesuffix("_rgb") for k in data if k.endswith("_rgb"))):
        if part not in data:
            continue
        mesh = bpy.data.meshes.new(part)
        faces = split(data[f"{part}_f"], data[f"{part}_n"])
        points = (data[part][frame] - middle) @ around + [x, 0, 0]
        mesh.from_pydata(points.tolist(), [], faces)
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        if f"{part}_uv" in data:
            layer = mesh.uv_layers.new(name="uv")
            layer.data.foreach_set("uv", data[f"{part}_uv"].astype(np.float32).ravel())
        mesh.materials.append(dressed(part, data, row, kit))
        thing = bpy.data.objects.new(part, mesh)
        bpy.context.scene.collection.objects.link(thing)
        if part in CLOTH:
            finer = thing.modifiers.new("finer", "SUBSURF")
            finer.levels = finer.render_levels = 1
            thick = thing.modifiers.new("thick", "SOLIDIFY")
            thick.thickness, thick.offset = 0.002, 1


def room(far):
    import bpy

    scene = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=60)
    floor = material("floor", colour=(0.5, 0.48, 0.45), rough=0.35)
    bpy.context.object.data.materials.append(floor)
    scene.world = bpy.data.worlds.new("world")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs[0].default_value, sky.inputs[1].default_value = (0.8, 0.85, 0.95, 1), 0.5
    lamp = bpy.data.lights.new("lamp", "AREA")
    lamp.energy, lamp.size = 420, 3.5
    light = bpy.data.objects.new("lamp", lamp)
    light.location = (-3, -3.5, 4.2)
    light.rotation_euler = (math.radians(43), 0, math.radians(-40))
    lens = bpy.data.cameras.new("camera")
    lens.lens = 50
    camera = bpy.data.objects.new("camera", lens)
    camera.location = (0, -far, EYE)
    camera.rotation_euler = (math.radians(92), 0, 0)
    for thing in (light, camera):
        scene.collection.objects.link(thing)
    scene.camera = camera


def main():
    import bpy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("draped", type=Path, nargs="+")
    parser.add_argument("--frame", type=int, default=20)
    parser.add_argument("--size", default="1800x760")
    parser.add_argument("--far", type=float, default=9.6)
    parser.add_argument("--turn", type=float, default=0.0, help="degrees")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    with args.register.open(newline="") as file:
        rows = {r["id"]: r for r in csv.DictReader(file)}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    room(args.far)
    for i, path in enumerate(args.draped):
        x = (i - (len(args.draped) - 1) / 2) * APART
        with np.load(path, allow_pickle=False) as data:
            stand(dict(data), rows[person(path)], args.kit, x, args.frame, args.turn)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising = 48, True
    scene.cycles.transparent_max_bounces = 16  # Hair is many sheets with holes.
    settings = bpy.context.preferences.addons["cycles"].preferences
    kind = "METAL" if sys.platform == "darwin" else "OPTIX"
    settings.compute_device_type = kind
    settings.get_devices()
    for device in settings.devices:
        device.use = device.type == kind
    scene.cycles.device = "GPU"
    wide, tall = map(int, args.size.split("x"))
    scene.render.resolution_x, scene.render.resolution_y = wide, tall
    scene.view_settings.view_transform = "AgX"
    scene.render.filepath = str(args.out.resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
