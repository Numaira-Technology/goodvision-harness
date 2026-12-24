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

import argparse
import json
import math
import os
import sys
import tempfile
from itertools import combinations, pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import clip_camera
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
    """One passenger: who they are and what they do for ten seconds."""

    look: str  # The traveller in passenger_people.py they are painted as.
    model: str
    texture: str  # Prefix of the model's texture files.
    start: tuple
    heading: float  # Degrees; 0 walks towards -Y, 90 towards +X.
    gait: str = "walk_neutral_01"
    pace: float = 1.0
    phase: float = 0.0
    bends: tuple = ()  # (from s, to s, degrees to the left)
    glances: tuple = ()  # (at s, degrees to the left), held in between.
    walks_s: float | None = None  # Then stops and stands.
    idle: str = "idle_look_around_01"


# The robot walks north along x = -75 with the check-in machines on its right.
# Not every body fits: of the 24 adults, 8 sink or slide by more than 5 mm in all or
# most of the clips (f002, f003, f004, f008, f012, m003, m017, m024). `walk` tells.
CAST = {
    # Comes towards the robot and passes on its left.
    "ada": Part(
        look="qiu",
        model="Female_Adult_01",
        texture="f001",
        start=(-77.35, 45.4),
        heading=3,
        pace=0.96,
        phase=0.15,
        bends=((1.0, 4.5, 7),),
        glances=((1.0, 0), (2.0, -22), (3.4, -18), (4.4, 4)),
    ),
    # Crosses in front from the right.
    "ben": Part(
        look="wen",
        model="Male_Adult_12",
        texture="m007",
        start=(-69.8, 42.0),
        heading=-93,
        gait="walk_neutral_02",
        pace=0.93,
        phase=0.55,
        bends=((3.0, 7.5, -16),),
        glances=((2.2, 0), (3.2, 26), (4.6, 24), (5.6, 0)),
    ),
    # Ahead on the same way as the robot, a little slower.
    "cleo": Part(
        look="mei",
        model="Female_Adult_09",
        texture="f009",
        start=(-74.1, 35.7),
        heading=176,
        gait="walk_neutral_02",
        pace=0.84,
        phase=0.8,
        bends=((2.5, 6.0, 9),),
        glances=((4.0, 0), (5.0, -30), (6.4, -26), (7.4, 0)),
    ),
    # Walks up to a check-in machine and stands in front of it.
    "dan": Part(
        look="han",
        model="Male_Adult_03",
        texture="m004",
        start=(-77.2, 50.6),
        heading=48,
        bends=((1.2, 3.4, 38),),
        walks_s=2.6,
    ),
    # Two who belong together, side by side but out of step.
    "eve": Part(
        look="tang",
        model="Female_Adult_05",
        texture="f005",
        start=(-78.6, 55.4),
        heading=-4,
        pace=1.02,
        phase=0.4,
        bends=((3.5, 7.0, 13),),
        glances=((2.0, 0), (2.8, 28), (4.8, 25), (5.6, 0)),
    ),
    "finn": Part(
        look="gao",
        model="Male_Adult_06",
        texture="m011",
        start=(-77.85, 55.7),
        heading=-4,
        pace=1.22,
        phase=0.95,
        bends=((3.5, 7.0, 13),),
        glances=((1.5, 0), (2.2, -30), (3.9, -28), (4.6, 0), (7.0, 0), (7.8, -20)),
    ),
}
# Where the robot starts, how it is headed and from which second of the recorded
# walk its bob and speed come.
ROBOT = dict(end=(-75.25, 43.4), course=88.5, since=35.0)
# Metres: between people, from the camera to anyone's middle, to the hall's things.
APART_M, LENS_M, HALL_M = 0.12, 0.75, 0.38
# Farther apart than this, no two people can touch.
ARMS_M = 1.4


def bearings(count, marks):
    """Radians per step through (at s, degrees) marks, eased, held at both ends."""
    out, t = np.zeros(count), np.arange(count) / tow.RATE
    for (a, here), (b, there) in pairwise(marks):
        out += math.radians(there - here) * tow.ease((t - a) / (b - a))
    return out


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


def solve(actor, part, clips):
    """The take of one passenger, tow.RATE steps per second."""
    gender = part.model[0].lower()

    def clip(name):
        return actor.clip(clips, f"{gender}_{name}")

    seconds = (FRAMES - 1) / FPS
    walk = clip(part.gait)
    if part.walks_s is None:
        take = tow.looped(walk, seconds, part.phase, part.pace)
    else:
        rest = clip("walk_stop"), clip(part.idle)
        times = dict(walk_s=part.walks_s, seconds=seconds, pace=part.pace)
        take = tow.settle(actor.body, walk, *rest, **times)
    heading = math.radians(part.heading) + tow.headings(len(take), part.bends)
    gaze = bearings(len(take), part.glances)
    solved = tow.solve(actor.body, take, heading, None, origin=part.start, gaze=gaze)
    return solved | dict(heading=heading)


class Walker:
    """One passenger of the cast, posed by film frame."""

    def __init__(self, name, number, clips):
        self.name, self.part = name, CAST[name]
        self.actor = Actor(name, self.part.model, self.part.texture)
        self.solved = solve(self.actor, self.part, clips)
        self.actor.mesh.pass_index, _ = passenger_index.numbers(number)

    def at(self, i):
        return self.solved["turn"][i * STEP], self.solved["head"][i * STEP]

    def pose(self, i):
        self.actor.pose(*self.at(i))

    def marks(self, i):
        return self.actor.keypoints(*self.at(i))


def robot(trace):
    """The robot's own recorded bob and speed, on this scene's way."""
    moves = clip_camera.ride(
        trace_poses(trace),
        ROBOT["since"],
        FRAMES,
        FPS,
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
    return figures | {"speed": np.round(speed[[4, 60, -4]], 2).tolist()}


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


def review(paths, headings, eyes, boxes, moving):
    """Reasons to reject the scene. paths is (people, frames, 2), by film frame."""
    bad = []
    names = [*CAST]
    for name, path in zip(names, paths, strict=True):
        gap = nearest(path, boxes)
        if gap < HALL_M:
            bad.append(f"{name} comes within {gap:.2f} m of something in the hall")
        gap = np.linalg.norm(path - eyes, axis=1).min()
        if gap < LENS_M:
            bad.append(f"{name} comes within {gap:.2f} m of the camera")
    rows = [
        in_file(paths[go, i], headings[go, i])
        for i in range(paths.shape[1])
        for go in [moving[:, i]]
    ]
    long = sum(row >= 3 for row in rows)
    if long > FPS // 2:
        bad.append(f"three or more walk in file for {long / FPS:.1f} s")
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
    moving = np.array([w.solved["speed"][step] > 0.3 for w in walkers])
    boxes = things()
    eyes = np.array([c.eye[:2] for c in cameras])
    bad = review(paths, headings, eyes, boxes, moving)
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
        if max(figures[k] for k in ("foot_drift", "sole_above", "sole_below")) > 5:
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
