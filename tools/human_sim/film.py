"""Film the actor in the hall from the robot dog.

    blender -b HALL.blend --python film.py -- \\
        ACTOR.blend OUT SAMPLES X,Y,HEADING FRAME...

Writes what passenger_repaint.py reads: PNG, EXR with depth, object index and
light, and joints.json. Finished frames are skipped, so a stopped run goes on.
"""

import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

actor, out, samples, start, *wanted = sys.argv[sys.argv.index("--") + 1 :]
# Blender reads a relative path from somewhere else.
actor, out = str(Path(actor).resolve()), Path(out).resolve()
out.mkdir(parents=True, exist_ok=True)
x, y, HEADING = map(float, start.split(","))  # Degrees from -Y towards +X.
SPOT = Vector((x, y, 0))
EYE, SPEED, PITCH, FOVY = Vector((-75.9, 37.9, 0.66)), 0.3, -3.0, 58
FPS, COUNT = 16, 65

scene = bpy.context.scene
scene.render.fps = FPS
with bpy.data.libraries.load(actor) as (source, target):
    target.objects = source.objects
for o in target.objects:
    scene.collection.objects.link(o)
walker = next(o for o in target.objects if o.name.startswith("walker"))
rig = next(o for o in target.objects if o.type == "ARMATURE")
body = next(o for o in target.objects if o.type == "MESH")
body.pass_index = 1
for mat in body.data.materials:
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and not node.image.packed_file:
            sys.exit(f"{node.image.name} is not packed: the person would be purple")
walker.location.x, walker.location.y = SPOT.x, SPOT.y
walker.rotation_euler.z = math.radians(HEADING)
for block in walker.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
    assert block.array_index == 2, "Only the height of the walker is keyed"

prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = int(samples)
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPTIX"
scene.render.use_persistent_data = True
scene.render.use_motion_blur = False
scene.render.use_compositing = scene.render.use_sequencer = False
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
scene.render.resolution_percentage = 100
layer = scene.view_layers[0]
layer.use_pass_z = layer.use_pass_object_index = True
layer.use_pass_diffuse_direct = layer.use_pass_diffuse_indirect = True

data = bpy.data.cameras.new("dog")
data.sensor_fit, data.sensor_height = "VERTICAL", 24
data.lens = 12 / math.tan(math.radians(FOVY) / 2)
cam = bpy.data.objects.new("dog", data)
scene.collection.objects.link(cam)
scene.camera = cam

BONES = {"neck": "Neck", "nose": "MNose", "r_eye": "REye", "l_eye": "LEye"}
for s in "RL":
    k = s.lower()
    BONES |= {
        f"{k}_shoulder": f"{s} UpperArm",
        f"{k}_elbow": f"{s} Forearm",
        f"{k}_wrist": f"{s} Hand",
        f"{k}_hip": f"{s} Thigh",
        f"{k}_knee": f"{s} Calf",
        f"{k}_ankle": f"{s} Foot",
    }


def place(i):
    scene.frame_set(i)
    t = i / FPS
    step = 2 * math.pi * 1.9 * t
    cam.location = EYE + Vector(
        (0.004 * math.sin(step / 2), SPEED * t, 0.006 * math.sin(step))
    )
    pitch = PITCH + 0.25 * math.sin(step + 0.8)
    roll = 0.3 * math.sin(step / 2)
    turn = Matrix.Rotation(math.radians(90 + pitch), 3, "X")
    cam.rotation_euler = (turn @ Matrix.Rotation(math.radians(roll), 3, "Z")).to_euler()
    bpy.context.view_layer.update()


def joints():
    m = rig.matrix_world
    at = {k: m @ rig.pose.bones[f"Bip01 {b}"].head for k, b in BONES.items()}
    middle, across = (at["l_eye"] + at["r_eye"]) / 2, at["l_eye"] - at["r_eye"]
    back = (middle - at["nose"]).cross(across).cross(across).normalized()
    if back.dot(middle - at["nose"]) < 0:
        back = -back
    for side, sign in ("l", 1), ("r", -1):
        at[f"{side}_ear"] = middle + sign * across.normalized() * 0.075 + back * 0.09
    f = 360 / math.tan(math.radians(FOVY) / 2)
    seen = cam.matrix_world.inverted()
    found = {}
    for k, p in at.items():
        x, y, z = seen @ p
        found[k] = [640 - f * x / z, 360 + f * y / z, -z]
    return found


tracks = {}
for i in range(COUNT):
    place(i)
    tracks[f"{i:04d}"] = joints()
names = list(tracks["0000"])
(out / "joints.json").write_text(
    json.dumps(
        {
            "size": [1280, 720],
            "fps": FPS,
            "names": names,
            "frames": {k: [v[n] for n in names] for k, v in tracks.items()},
        }
    )
)
settings = scene.render.image_settings
for i in map(int, wanted) if wanted else range(COUNT):
    if (out / f"{i:04d}.png").exists():
        continue
    start = time.time()
    place(i)
    settings.media_type = "MULTI_LAYER_IMAGE"
    settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.filepath = str(out / f"{i:04d}.exr")
    bpy.ops.render.render(write_still=True)
    settings.media_type = "IMAGE"
    settings.file_format = "PNG"
    bpy.data.images["Render Result"].save_render(str(out / f"{i:04d}.png"), scene=scene)
    print("SHOT", i, round(time.time() - start, 1), "s", flush=True)
