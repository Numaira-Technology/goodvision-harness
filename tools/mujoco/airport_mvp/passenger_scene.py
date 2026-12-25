"""Several passengers without luggage, each on their own way, filmed from the Go1.

    B="blender -b --factory-startup --python-exit-code 1"
    $B --python passenger_scene.py -- walk ada          # one passenger's feet
    $B F-phone.blend --python passenger_scene.py -- plan TRACE --out PLAN.json
    $B F-phone.blend --python passenger_scene.py -- film TRACE --out FRAMES \
        [--frames 0 80 160]

Three walkers with the same gait, one behind the other, looked like a queue on the
move. So everyone has their own body, gait, tempo, phase and way, and `plan` rejects
a scene in which people walk in file, touch each other or walk into the hall.
Bodies and motion are Microsoft Rocketbox (MIT); the repaint replaces the looks.
"""

# ruff: noqa: RUF001 - Chinese words for the map.
import argparse
import json
import math
import os
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import clip_camera
import passenger_gait as gait
import passenger_index
import tow_motion as tow
from camera_track import trace_poses
from passenger_repaint import passes
from passenger_tow import Actor, apart, tread
from passenger_walk import FPS, save_joints, set_camera, shoot, split

FRAMES = 161  # 4n + 1 frames, as video models require: ten seconds.
STEP = tow.RATE // FPS
WORK = Path(os.environ.get("F_TOW", "outputs/mujoco/assets/passenger-route/work"))


class Part(NamedTuple):
    """What one passenger does for ten seconds, whatever they wear."""

    tells: tuple  # (from s, words) for passenger_map.py.
    start: tuple
    heading: float  # Degrees; 0 walks towards -Y, 90 towards +X.
    speeds: tuple  # (at s, metres per second), eased in between. 0 stands.
    phase: float = 0.0  # Share of a stride already done.
    # Rocketbox's long legs take 0.79 m steps at 1.3 m/s, 100 a minute. The people
    # filmed in Chinese airports take 105 to 120, so theirs are shorter.
    brisk: float = 1.1
    bends: tuple = ()  # (from s, to s, degrees to the left)
    glances: tuple = ()  # (at s, degrees to the left), held in between.
    phone: tuple = ()  # (at s, 0 or 1): both hands and the eyes on a phone.
    touch: tuple = ()  # (x, y, z) in the hall, then (at s, 0 or 1).
    idle: str = "idle_neutral_01"


class Look(NamedTuple):
    """The body a passenger has, and the traveller they are painted as."""

    look: str  # In passenger_people.py.
    model: str
    texture: str  # Prefix of the model's texture files.


# Real passengers change their pace by about a third on the way and do something
# besides walking. A cast at one steady speed each was the first thing people saw.
# The robot walks north along x = -75 with the check-in machines on its right.
CAST = {
    # Comes towards the robot in a bit of a hurry, on the phone, looks up in time.
    "ada": Part(
        tells=((0, "边走边看手机"), (2.8, "抬头，加快"), (5.4, "放慢，走过")),
        start=(-76.6, 47.3),
        heading=-4,
        speeds=((0, 1.2), (1.6, 1.28), (3.4, 1.5), (4.8, 1.42), (6.4, 1.2)),
        phase=0.15,
        bends=((0.6, 2.2, -12), (3.0, 5.2, 30), (6.0, 8.5, -16)),
        glances=((2.6, 0), (3.2, 24), (4.0, 18), (4.8, -4)),
        phone=((0, 1), (2.4, 1), (3.3, 0)),
    ),
    # Crosses from the right, lets ada pass, goes on.
    "ben": Part(
        tells=((0, "横穿"), (2.2, "看见有人，放慢让路"), (4.6, "继续走")),
        start=(-69.8, 42.0),
        heading=-93,
        speeds=((0, 1.3), (1.9, 1.35), (3.5, 0.72), (4.3, 0.75), (5.9, 1.4), (9, 1.25)),
        phase=0.55,
        bends=((1.6, 3.4, 20), (3.8, 6.2, -38), (6.6, 9.0, 16)),
        glances=((1.4, 0), (2.2, -26), (3.9, -30), (5.0, 0)),
    ),
    # Ahead on the same way as the robot, slows down to read the machines.
    "cleo": Part(
        tells=((0, "往前走"), (1.8, "转头看机器，慢下来"), (5, "加快")),
        start=(-74.2, 35.6),
        heading=176,
        speeds=((0, 1.15), (1.6, 1.1), (3.2, 0.62), (4.6, 0.7), (6.4, 1.3), (9, 1.1)),
        phase=0.8,
        bends=((0.3, 1.8, 13), (2.0, 4.0, -30), (4.8, 6.6, 26)),
        glances=((1.2, 0), (2.2, -34), (4.4, -38), (5.4, 0)),
    ),
    # Walks up to a check-in machine, looks round for someone, then uses it.
    "dan": Part(
        tells=((0, "走向机器"), (3.2, "停下"), (4.4, "回头找人"), (7.2, "按屏幕")),
        start=(-75.9, 49.1),
        heading=46,
        speeds=((0, 1.2), (1.6, 1.1), (3.4, 0)),
        bends=((0.8, 3.0, 40),),
        glances=((4.2, 0), (5.0, -40), (6.2, -34), (7.0, 0)),
        touch=((-73.27, 47.32, 1.22), ((7.2, 0), (8.1, 1), (9.2, 1), (9.9, 0.55))),
        idle="idle_look_around_02",
    ),
    # Two who belong together. She sets off first and looks back for him.
    "eve": Part(
        tells=((0, "站着等"), (4.3, "先走"), (5.6, "回头看同伴")),
        start=(-78.9, 47.5),
        heading=30,
        speeds=((0, 0), (4.1, 0), (5.6, 1.05), (7.4, 1.15), (9.0, 1.35)),
        phase=0.4,
        bends=((4.1, 5.6, -22), (6.4, 8.4, -16)),
        glances=(
            (1.0, 26),
            (2.0, 4),
            (3.0, 30),
            (4.4, 0),
            (5.9, 34),
            (6.9, 26),
            (7.6, 0),
        ),
        idle="idle_waiting_01",
    ),
    # Still on his phone, notices, catches up.
    "finn": Part(
        tells=((0, "站着看手机"), (5, "抬头，跟上"), (6.6, "快走追上")),
        start=(-78.0, 47.2),
        heading=-28,
        speeds=((0, 0), (4.9, 0), (6.3, 1.25), (7.8, 1.55), (9.2, 1.3)),
        phase=0.95,
        bends=((4.8, 6.2, 36), (6.8, 8.6, -18)),
        glances=((4.7, 0), (5.3, -26), (6.6, -20), (7.4, 0)),
        phone=((0, 1), (4.8, 1), (5.7, 0)),
    ),
}
# Whoever wears short sleeves needs a body with short sleeves, because the repaint
# keeps every hem of the render. Same people and moves in both seasons.
WEAR = {
    "summer": {
        "ada": Look("qiu", "Female_Adult_05", "f005"),
        "ben": Look("wen", "Male_Adult_09", "m017"),
        "cleo": Look("mei", "Female_Adult_01", "f001"),
        "dan": Look("han", "Male_Adult_11", "m001"),
        "eve": Look("tang", "Female_Adult_08", "f008"),
        "finn": Look("gao", "Male_Adult_01", "m002"),
    },
    "winter": {
        "ada": Look("qiu", "Female_Adult_01", "f001"),
        "ben": Look("wen", "Male_Adult_12", "m007"),
        "cleo": Look("mei", "Female_Adult_09", "f009"),
        "dan": Look("han", "Male_Adult_03", "m004"),
        "eve": Look("tang", "Female_Adult_05", "f005"),
        "finn": Look("gao", "Male_Adult_06", "m011"),
    },
}
SEASON = os.environ.get("F_SEASON", "summer")
GAITS = ("walk_slow_01", "walk_neutral_02", "walk_fast_01")
# Where the robot starts, how it is headed and from which second of the recorded
# walk its bob and speed come.
ROBOT = dict(end=(-75.25, 43.4), course=88.5, since=35.0)
# Metres: between people, from the camera to anyone's middle, to the hall's things.
APART_M, LENS_M, HALL_M = 0.12, 0.75, 0.38
PHONE_M = (0.074, 0.155, 0.009)
# A pixel is 11 mm of floor at 4 m. Sliding shows sooner than a gap below a sole.
FEET_MM = dict(foot_drift=5, sole_above=10, sole_below=10)
# Of 28 real walkers, 80 % of the speeds of one person span a third of their median.
STEADY = 0.2
# Farther apart than this, no two people can touch.
ARMS_M = 1.4


def bearings(count, marks):
    """Radians per step through (at s, degrees) marks, eased, held at both ends."""
    return np.radians(gait.ramp(count, marks)) if marks else np.zeros(count)


def in_file(at, heading, *, width=0.45, turn=25, reach=9):
    """How many people walk behind each other, the longest such row.

    at and heading are one moment's positions and degrees of those who walk. A row
    follows one line, `width` to either side, in about the same or the opposite
    direction, and is no longer than `reach` metres.
    """
    best = 1
    for i, j in combinations(range(len(at)), 2):
        gap = np.linalg.norm(at[j] - at[i])
        if not 0.8 < gap < reach:
            continue
        way = (at[j] - at[i]) / gap
        off = np.abs((at - at[i]) @ np.array([-way[1], way[0]]))
        along = (at - at[i]) @ way
        ahead = np.stack([np.sin(heading), -np.cos(heading)], axis=1)
        same = np.abs(ahead @ way) > math.cos(math.radians(turn))
        row = (off < width) & (along > -0.1) & (along < gap + 0.1) & same
        if row[i] and row[j]:
            best = max(best, int(row.sum()))
    return best


def solve(actor, part, clips, gender):
    """The take of one passenger, tow.RATE steps per second."""

    def clip(name):
        return actor.clip(clips, f"{gender}_{name}")

    count = round((FRAMES - 1) / FPS * tow.RATE) + 1
    gaits = [gait.gait(actor.body, clip(name)) for name in GAITS]
    speed = gait.ramp(count, part.speeds)
    take = gait.stroll(gaits, clip(part.idle), speed, part.phase, part.brisk)
    if part.phone:
        held = gait.ramp(count, part.phone)
        take = gait.overlay(actor.body, take, clip("cell_phone_textmessage"), held)
    heading = math.radians(part.heading) + tow.headings(count, part.bends)
    gaze = bearings(count, part.glances)
    solved = tow.solve(actor.body, take, heading, None, origin=part.start, gaze=gaze)
    if part.touch:
        spot, marks = part.touch
        solved = gait.reach(actor.body, solved, spot, gait.ramp(count, marks))
    return solved | dict(heading=heading)


def hold(body, turn, head):
    """How a phone lies in the right hand: its turn and place in the hand's axes.

    Taken from a moment at which the eyes are on it, so the screen faces them.
    """
    at = {n: head[body.names.index(n)] for n in ("R Hand", "R Finger1", "Head")}
    ahead = tow.unit(at["R Finger1"] - at["R Hand"])
    middle = at["R Finger1"] + 0.035 * ahead
    screen = tow.unit(at["Head"] - middle)
    along = tow.unit(ahead - screen * (ahead @ screen))
    axes = np.stack([np.cross(along, screen), along, screen], 1)
    back = turn[body.names.index("R Hand")].T
    return back @ axes, back @ (middle + 0.02 * screen - at["R Hand"])


def slab(size, index):
    """A black box with one person's number, to be placed by `place`."""
    import bpy

    bpy.ops.mesh.primitive_cube_add(size=1)
    phone = bpy.context.object
    phone.data.transform(np.diag([*size, 1]).tolist())
    phone.pass_index = index
    skin = bpy.data.materials.new("Phone")
    shader = next(n for n in skin.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (0.01, 0.01, 0.012, 1)
    shader.inputs["Roughness"].default_value = 0.2
    phone.data.materials.append(skin)
    return phone


def place(thing, axes, middle):
    from mathutils import Matrix

    world = np.eye(4)
    world[:3, :3], world[:3, 3] = axes, middle
    thing.matrix_world = Matrix(world.tolist())


class Walker:
    """One passenger of the cast, posed by film frame."""

    def __init__(self, name, number, clips):
        self.name, self.look = name, WEAR[SEASON][name]
        self.actor = Actor(name, self.look.model, self.look.texture)
        gender = self.look.model[0].lower()
        self.solved = solve(self.actor, CAST[name], clips, gender)
        self.actor.mesh.pass_index, _ = passenger_index.numbers(number)
        self.phone = None
        if CAST[name].phone:
            self.phone = slab(PHONE_M, self.actor.mesh.pass_index)
            self.grip = hold(self.actor.body, *self.at(0))

    def at(self, i):
        return self.solved["turn"][i * STEP], self.solved["head"][i * STEP]

    def pose(self, i):
        turn, head = self.at(i)
        self.actor.pose(turn, head)
        if self.phone:
            hand = self.actor.body.names.index("R Hand")
            place(
                self.phone,
                turn[hand] @ self.grip[0],
                head[hand] + turn[hand] @ self.grip[1],
            )

    def marks(self, i):
        return self.actor.keypoints(*self.at(i))


def robot(trace, count=FRAMES, fps=FPS):
    """The robot's own recorded bob and speed, on this scene's way."""
    moves = clip_camera.ride(
        trace_poses(trace),
        ROBOT["since"],
        count,
        fps,
        np.array(ROBOT["end"]),
        ROBOT["course"],
    )
    lens = clip_camera.ROBOT_FOVY, clip_camera.ROBOT_SIZE
    return [clip_camera.mounted(*pose, *lens) for pose in zip(*moves, strict=True)]


def feet(walker):
    """Contact of the drawn soles with the floor over the whole take."""
    import bpy

    soles, lowest = {s: [] for s in "LR"}, []
    actor, solved = walker.actor, walker.solved
    for i in range(len(solved["turn"])):
        actor.pose(solved["turn"][i], solved["head"][i])
        bpy.context.view_layer.update()
        skin = actor.skin()
        for s, index in actor.sole.items():
            soles[s].append(skin[index])
        lowest.append(min(skin[j, 2].min() for j in actor.sole.values()))
    figures = {k: round(float(v), 2) for k, v in tread(soles, lowest).items()}
    speed = np.linalg.norm(np.diff(solved["path"][::STEP], axis=0), axis=1) * FPS
    figures["speed"] = np.round(speed[::16], 2).tolist()
    return figures | {"variety": round(gait.variety(solved["speed"]), 2)}


def things():
    """Footprints (x0, y0, x1, y1) of what stands in the hall, below head height."""
    import bpy
    from mathutils import Vector

    out = []
    for item in bpy.context.evaluated_depsgraph_get().object_instances:
        thing = item.object
        if thing.type != "MESH" or thing.hide_render:
            continue
        box = np.array([item.matrix_world @ Vector(v) for v in thing.bound_box])
        low, high = box.min(0), box.max(0)
        # Anything wider is the floor, the roof or a line of lamps.
        if low[2] < 1.8 and high[2] > 0.15 and np.prod((high - low)[:2]) < 100:
            out.append([*low[:2], *high[:2]])
    return np.array(out)


def nearest(points, boxes):
    """Smallest distance from any point (N, 2) to any footprint."""
    gap = np.maximum(boxes[None, :, :2] - points[:, None], 0)
    gap = np.maximum(gap, points[:, None] - boxes[None, :, 2:])
    return float(np.linalg.norm(gap, axis=2).min())


def review(paths, headings, eyes, boxes, speeds, names=None, fps=FPS):
    """Reasons to reject the scene. paths is (people, frames, 2), by film frame."""
    bad = []
    moving = speeds > 0.3
    names = names or [*CAST]
    for name, path in zip(names, paths, strict=True):
        gap = nearest(path, boxes)
        if gap < HALL_M:
            bad.append(f"{name} comes within {gap:.2f} m of something in the hall")
        gap = np.linalg.norm(path - eyes, axis=1).min()
        if gap < LENS_M:
            bad.append(f"{name} comes within {gap:.2f} m of the camera")
    for name, speed in zip(names, speeds, strict=True):
        if gait.variety(speed, rate=fps) < STEADY:
            bad.append(f"{name} walks at one steady speed")
    rows = [
        in_file(paths[go, i], headings[go, i])
        for i in range(paths.shape[1])
        for go in [moving[:, i]]
    ]
    long = sum(row >= 3 for row in rows)
    if long > fps // 2:
        bad.append(f"three or more walk in file for {long / fps:.1f} s")
    return bad


def seen(walkers, cameras, frames):
    """Pixel height of everyone at each frame, 0 out of the picture."""
    out = []
    for walker in walkers:
        row = []
        for i in frames:
            x, y, z = cameras[i].project(walker.marks(i)).T
            w, h = cameras[i].size
            visible = z.min() > 0.2 and x.max() > 0 and x.min() < w and y.min() < h
            row.append(round(float(np.ptp(y))) if visible else 0)
        out.append(row)
    return out


def plan(walkers, cameras, out):
    """Check the scene from its paths alone, and save it for a look from above."""
    import bpy

    step = slice(None, None, STEP)
    paths = np.array([w.solved["path"][step] for w in walkers])
    headings = np.array([w.solved["heading"][step] for w in walkers])
    speeds = np.array([w.solved["speed"][step] for w in walkers])
    boxes = things()
    eyes = np.array([c.eye[:2] for c in cameras])
    bad = review(paths, headings, eyes, boxes, speeds)
    gaps = [ARMS_M]
    for i in range(0, FRAMES, 4):
        spread = np.linalg.norm(paths[:, None, i] - paths[None, :, i], axis=2)
        close = np.flatnonzero((spread < ARMS_M).sum(1) > 1)
        for k in close:
            walkers[k].pose(i)
        if len(close):
            bpy.context.view_layer.update()
            gaps.append(apart([walkers[k].actor.skin()[::6] for k in close]))
    if min(gaps) < APART_M:
        bad.append(f"people come within {min(gaps):.2f} m of each other")
    tall = seen(walkers, cameras, range(0, FRAMES, 16))
    data = dict(names=[*CAST], paths=paths.round(3).tolist())
    data |= dict(speeds=speeds.round(2).tolist())
    data |= dict(tells=[CAST[name].tells for name in CAST])
    data |= dict(eyes=eyes.round(3).tolist(), boxes=boxes.round(2).tolist())
    out.write_text(json.dumps(data | dict(tall=tall, bad=bad)), encoding="utf-8")
    for name, row in zip(CAST, tall, strict=True):
        print("TALL", name, row)
    print("CLOSEST", round(min(gaps), 2), "m")
    print("FAIL " + "; ".join(bad) if bad else "PASS")
    return not bad


def surround(walkers, cameras, out, frames):
    """Bodies and depths of the wider view, for whoever is half out of the picture.

    passenger_repaint.py needs to know where the rest of them is.
    """
    import bpy
    from passenger_queue import setup_gpu

    out.mkdir(parents=True, exist_ok=True)
    scene = setup_gpu(1)
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    with tempfile.TemporaryDirectory(dir=out) as raw:
        for i in frames:
            set_camera(scene, cameras[i].wider())
            layer = scene.view_layers[0]
            layer.use_pass_diffuse_direct = layer.use_pass_diffuse_indirect = False
            for walker in walkers:
                walker.pose(i)
            settings = scene.render.image_settings
            settings.media_type = "MULTI_LAYER_IMAGE"
            settings.file_format = "OPEN_EXR_MULTILAYER"
            scene.render.filepath = str(Path(raw) / "all.exr")
            bpy.ops.render.render(write_still=True)
            index, depth = passes(Path(raw) / "all.exr")
            passenger_index.save_layers(out / f"{i:04d}.exr", index, depth)


def film(walkers, cameras, out, samples, frames):
    from passenger_light import save_view
    from passenger_queue import setup_gpu

    out.mkdir(parents=True, exist_ok=True)
    joints = [
        {
            f"{i:04d}": camera.project(walker.marks(i)).round(3).tolist()
            for i, camera in enumerate(cameras)
        }
        for walker in walkers
    ]
    save_joints(out, cameras[0].size, joints)
    clip_camera.save(out, cameras, FPS)
    scene = setup_gpu(samples)
    save_view(out)
    for i in frames:
        if (out / f"{i:04d}.png").is_file():
            continue
        set_camera(scene, cameras[i])
        for walker in walkers:
            walker.pose(i)
        shoot(scene, out, i)


def main():
    import bpy

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("walk").add_argument("name", choices=CAST)
    for name in ("plan", "film", "surround"):
        command = commands.add_parser(name)
        command.add_argument("trace", type=Path)
        command.add_argument("--out", type=Path, required=True)
        if name == "film":
            command.add_argument("--samples", type=int, default=12)
        if name != "plan":
            command.add_argument("--frames", type=int, nargs="*", default=range(FRAMES))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    clips = np.load(WORK / "clips.npz")
    if args.command == "walk":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        figures = feet(Walker(args.name, 1, clips))
        print("FEET", args.name, json.dumps(figures))
        if any(figures[k] > limit for k, limit in FEET_MM.items()):
            raise SystemExit(1)
        return
    if "Traveller" in bpy.context.scene.objects:
        worn, case = split(bpy.context.scene.objects["Traveller"])
        for obj in [*worn, *case]:
            bpy.data.objects.remove(obj)
    walkers = [Walker(name, n, clips) for n, name in enumerate(CAST, start=1)]
    cameras = robot(args.trace)
    if args.command == "plan":
        if not plan(walkers, cameras, args.out.resolve()):
            raise SystemExit(1)
    elif args.command == "surround":
        surround(walkers, cameras, args.out.resolve(), args.frames)
    else:
        film(walkers, cameras, args.out.resolve(), args.samples, args.frames)


if __name__ == "__main__":
    main()
