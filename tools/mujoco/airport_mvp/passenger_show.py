"""Render draped travellers side by side in an empty room, to look at them.

    blender -b --python passenger_show.py -- REGISTER.csv KIT OUT.png DRAPED.npz...
        [--frame 20] [--size 1800x760] [--far 9.6] [--turn 0] [--apart 0.95]
        [--cases LUGGAGE.blend] [--film] [--above 6]

DRAPED.npz comes from `passenger_drape.py`, named after the row: d716.npz is id 716.
The camera is as low as the robot dog's, or looks straight down on `above` metres.
A film goes to the folder OUT, one picture a frame, and people then get ahead.
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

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
        rough = 0.9 if part.startswith("hat") else 0.6
        made = material(part, colour=data[f"{part}_rgb"].tolist(), rough=rough)
        if data.get(f"{part}_metal"):
            surface = made.node_tree.nodes["Principled BSDF"]
            surface.inputs["Metallic"].default_value = 1.0
            surface.inputs["Roughness"].default_value = 0.35
        return made
    picture, tint = kit / str(data[f"{part}_picture"]), (1, 1, 1)
    if part in ("hair", "brows") and row.get("hair_tone"):
        tint = HAIR[row["hair_tone"]] / np.maximum(mean_colour(picture), 1e-3)
    return material(part, picture, tint, rough=0.6, holes=part != "shoes")


class Figure:
    """A draped traveller with their case, posed by frame of the file."""

    def __init__(self, data, row, kit, cases=None):
        import bpy
        import passenger_luggage
        from luggage_spec import SPECS

        self.data, self.meshes, self.cases = data, {}, {}
        coloured = [k.removesuffix("_rgb") for k in data if k.endswith("_rgb")]
        for part in [p for p in (*PARTS, *coloured) if p in data]:
            mesh = bpy.data.meshes.new(part)
            faces = split(data[f"{part}_f"], data[f"{part}_n"])
            mesh.from_pydata(data[part][0].tolist(), [], faces)
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
            if f"{part}_uv" in data:
                layer, uv = mesh.uv_layers.new(name="uv"), data[f"{part}_uv"]
                layer.data.foreach_set("uv", uv.astype(np.float32).ravel())
            mesh.materials.append(dressed(part, data, row, kit))
            thing = bpy.data.objects.new(part, mesh)
            bpy.context.scene.collection.objects.link(thing)
            self.meshes[part] = mesh
            if part in CLOTH:
                finer = thing.modifiers.new("finer", "SUBSURF")
                finer.levels = finer.render_levels = 1
                thick = thing.modifiers.new("thick", "SOLIDIFY")
                thick.thickness, thick.offset = 0.002, 1
            elif part.startswith("hat"):
                thick = thing.modifiers.new("thick", "SOLIDIFY")
                thick.thickness, thick.offset = 0.002, -1  # Away from the band.
        for key in [k.removesuffix("_tint") for k in data if k.endswith("_tint")]:
            name, reach = str(data[f"{key}_name"]), float(data[f"{key}_reach"])
            # A handle that is pushed in ends just above the case.
            pulled = reach or SPECS[name].size[2] + 0.012
            tint = data[f"{key}_tint"].tolist()
            self.cases[key] = passenger_luggage.Rolling(name, pulled, cases, tint)

    def pose(self, frame, around, shift):
        """Points of the file become `points @ around + shift`."""
        data = self.data
        for part, mesh in self.meshes.items():
            points = data[part][frame] @ around + shift
            mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
            mesh.update()
        for key, case in self.cases.items():
            at = data[f"{key}_at"][frame] @ around + shift
            case.place(around.T @ data[f"{key}_frame"][frame], at)
            if f"{key}_rolled" in data:
                steer = data.get(f"{key}_castor")
                steer = () if steer is None else steer[frame]
                rolled = data[f"{key}_rolled"][frame]
                case.roll(rolled if len(rolled) > 1 else rolled[0], steer)


def stand(data, row, kit, x, frame, turn=0.0, cases=None, since=None):
    """One traveller at x, or as far from there as they came since frame `since`."""
    frame = min(frame, len(data["skin"]) - 1)
    middle = data["skin"][frame if since is None else since].mean(0)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    around = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    middle[2] = 0
    shift = np.array([x, 0, 0]) - middle @ around
    Figure(data, row, kit, cases).pose(frame, around, shift)


def room(far, above=None):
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
    if above:
        lens.type, lens.ortho_scale = "ORTHO", above
        camera.location = (0, -1.2, 12)
        camera.rotation_euler = (0, 0, 0)
    for thing in (light, camera):
        scene.collection.objects.link(thing)
    scene.camera = camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("draped", type=Path, nargs="+")
    parser.add_argument("--frame", type=int, default=20)
    parser.add_argument("--size", default="1800x760")
    parser.add_argument("--far", type=float, default=9.6)
    parser.add_argument("--film", action="store_true")
    parser.add_argument("--above", type=float)
    parser.add_argument("--apart", type=float, default=APART)
    parser.add_argument("--cases", type=Path, help="luggage.blend")
    parser.add_argument("--turn", type=float, default=0.0, help="degrees")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    with args.register.open(newline="") as file:
        rows = {r["id"]: r for r in csv.DictReader(file)}
    people = []
    for path in args.draped:
        with np.load(path, allow_pickle=False) as data:
            people.append((dict(data), rows[person(path)]))
    if not args.film:
        shoot(args, people, args.frame, args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for frame in range(args.frame, max(len(data["skin"]) for data, _ in people)):
        shoot(args, people, frame, args.out / f"{frame:04d}.png", since=args.frame)


def shoot(args, people, frame, out, since=None):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    room(args.far, args.above)
    for i, (data, row) in enumerate(people):
        x = (i - (len(people) - 1) / 2) * args.apart
        stand(data, row, args.kit, x, frame, args.turn, args.cases, since)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising = 48, True
    scene.cycles.transparent_max_bounces = 16  # Hair is many sheets with holes.
    use_gpu(scene)
    wide, tall = map(int, args.size.split("x"))
    scene.render.resolution_x, scene.render.resolution_y = wide, tall
    scene.view_settings.view_transform = "AgX"
    scene.render.filepath = str(out.resolve())
    bpy.ops.render.render(write_still=True)


def use_gpu(scene):
    """Render on the graphics card where there is one."""
    import bpy

    settings = bpy.context.preferences.addons["cycles"].preferences
    kind = "METAL" if sys.platform == "darwin" else "OPTIX"
    try:
        settings.compute_device_type = kind
    except TypeError:  # This Blender was built without it.
        return
    settings.get_devices()
    for device in settings.devices:
        device.use = device.type == kind
    if any(device.use for device in settings.devices):
        scene.cycles.device = "GPU"


if __name__ == "__main__":
    main()
