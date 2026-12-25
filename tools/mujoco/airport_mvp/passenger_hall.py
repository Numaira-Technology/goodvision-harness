"""Travellers of the register on their ways through the F hall, filmed from the Go1.

    B="blender -b --factory-startup --python-exit-code 1"
    $B F-phone.blend --python passenger_hall.py -- things THINGS.json
    python passenger_hall.py plan REGISTER.csv KIT WAYS.json THINGS.json TRACE PLAN.json
    python passenger_batch.py REGISTER.csv DRAPED ID... --ways WAYS.json --kit KIT ...
    $B F-phone.blend --python passenger_hall.py -- film REGISTER.csv KIT WAYS.json \
        DRAPED TRACE FRAMES --cases LUGGAGE.blend [--frames 0 80]
    python passenger_map.py PLAN.json FRAMES OUT.mp4

`plan` walks everybody without clothes and rejects ways on which people touch each
other, walk in file or run into the hall, before the clothes cost any time. The robot's
way is the one of passenger_scene.py.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import passenger_drape
import passenger_scene
import passenger_ways

FPS = passenger_drape.FPS
FRAMES = round(passenger_ways.SECONDS * FPS)
# Metres between two people with all they carry. Who belongs together may be closer.
APART_M, TOGETHER_M = 0.12, 0.03
EVERY = 4  # Frames between two looks at who touches whom.
CELL = 0.03  # Metres: one point of each cell is enough to see that.


def rows_of(register, ways):
    with Path(register).open(newline="") as file:
        rows = {r["id"]: r for r in csv.DictReader(file)}
    return {who: rows[who] for who in ways}


def thin(points):
    _, kept = np.unique(np.floor(points / CELL), axis=0, return_index=True)
    return points[kept]


def outline(data, frame):
    """Points on the skin, garments, bags, hat and case of one frame of `person`."""
    settle = int(data["settle"])
    clouds = []
    for key, value in data.items():
        if value.ndim != 3 or key.endswith(("_frame", "_ends")):
            continue
        later = 0 if key.startswith("cart") else settle
        clouds.append(value[frame + later])
    for key in [k.removesuffix("_tint") for k in data if k.endswith("_tint")]:
        from luggage_spec import SPECS

        spec = SPECS[str(data[f"{key}_name"])]
        deep, wide, tall = spec.body
        line = [np.linspace(-0.5, 0.5, max(2, round(d / CELL))) for d in spec.body]
        box = np.stack(np.meshgrid(*line), -1).reshape(-1, 3)
        box = box[abs(box).max(1) > 0.499] * (deep, wide, tall)
        box += np.array([0, 0, spec.bottom + tall / 2]) - spec.pivot
        frame_of = np.asarray(data[f"{key}_frame"][frame])
        clouds.append(box @ frame_of.T + data[f"{key}_at"][frame])
    return thin(np.concatenate(clouds))


def walk(kit, ways, row):
    """One traveller's path, heading, speed, and outline every EVERY frames."""
    way = ways[row["id"]]
    data = passenger_drape.posed(row, kit, ways=ways)
    first = data["path"][0]
    clouds = [
        passenger_ways.placed(outline(data, i), way, first)
        for i in range(0, FRAMES, EVERY)
    ]
    path = passenger_ways.placed(data["path"], way, first)
    return path, data["heading"] + np.radians(way.heading), data["speed"], clouds


def gap(a, b, near=0.4):
    """Metres between two clouds; no more than `near`, beyond which nobody asks."""
    a = a[((a > b.min(0) - near) & (a < b.max(0) + near)).all(1)]
    if not len(a):
        return near
    b = b[((b > a.min(0) - near) & (b < a.max(0) + near)).all(1)]
    if not len(b):
        return near
    closest = [
        np.linalg.norm(p[:, None] - b, axis=2).min()
        for p in np.array_split(a, 1 + len(a) // 256)
    ]
    return min(near, float(min(closest)))


def plan(args):
    ways = passenger_ways.load(args.ways)
    rows = rows_of(args.register, ways)
    with ProcessPoolExecutor(5) as pool:
        took = list(pool.map(partial(walk, args.kit, ways), rows.values()))
    paths, headings, speeds = (np.array([t[k] for t in took]) for k in range(3))
    boxes = np.array(json.loads(args.things.read_text()))
    cameras = passenger_scene.robot(args.trace, FRAMES, FPS)
    eyes = np.array([c.eye[:2] for c in cameras])
    bad = passenger_scene.review(paths, headings, eyes, boxes, speeds, [*rows], FPS)
    # Whoever stands with a case stands, whatever their way says.
    bad = [
        b
        for b in bad
        if "steady" not in b or speeds[[*rows].index(b.split()[0])].max() > 0.3
    ]
    for (i, a), (j, b) in combinations(enumerate(rows.values()), 2):
        close = [gap(p, q) for p, q in zip(took[i][3], took[j][3], strict=True)]
        limit = TOGETHER_M if a["group"] == b["group"] else APART_M
        if min(close) < limit:
            at = int(np.argmin(close)) * EVERY / FPS
            bad.append(
                f"{a['id']} and {b['id']} come within {min(close):.2f} m at {at:.1f} s"
            )
    data = dict(names=[*rows], fps=FPS, paths=paths.round(3).tolist())
    data |= dict(speeds=speeds.round(2).tolist(), eyes=eyes.round(3).tolist())
    data |= dict(tells=[ways[who].tells for who in rows], boxes=boxes.tolist(), bad=bad)
    args.out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for who, path, speed in zip(rows, paths, speeds, strict=True):
        ends = " to ".join(str(p.round(1).tolist()) for p in (path[0], path[-1]))
        print("WAY", who, ends, f"{speed.min():.2f}-{speed.max():.2f} m/s")
    print("FAIL " + "\n     ".join(bad) if bad else "PASS")
    return not bad


def film(args):
    import bpy
    from passenger_queue import CARPET_Z, setup_gpu
    from passenger_show import Figure
    from passenger_walk import set_camera

    empty(bpy.context.scene)
    ways = passenger_ways.load(args.ways)
    people = []
    for who, row in rows_of(args.register, ways).items():
        with np.load(args.draped / f"d{who}.npz", allow_pickle=False) as data:
            data = dict(data)
        people.append((ways[who], Figure(data, row, args.kit, args.cases)))
    cameras = passenger_scene.robot(args.trace, FRAMES, FPS)
    scene = setup_gpu(args.samples)
    scene.cycles.transparent_max_bounces = 16  # Hair is many sheets with holes.
    args.out.mkdir(parents=True, exist_ok=True)
    for i in args.frames:
        path = args.out / f"{i:04d}.png"
        if path.is_file():
            continue
        for way, figure in people:
            around = passenger_ways.placed(np.eye(3), way._replace(start=(0, 0)), 0)
            first = np.append(figure.data["path"][0], 0)
            shift = np.array([*way.start, CARPET_Z]) - first @ around
            figure.pose(i, around, shift)
        set_camera(scene, cameras[i])
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)


def empty(scene):
    """Take the reader of an earlier study out of the hall."""
    import bpy
    from passenger_walk import split

    if "Traveller" in scene.objects:
        worn, case = split(scene.objects["Traveller"])
        for thing in [*worn, *case]:
            bpy.data.objects.remove(thing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("things").add_argument("out", type=Path)
    for name, places in (
        ("plan", ("register", "kit", "ways", "things", "trace", "out")),
        ("film", ("register", "kit", "ways", "draped", "trace", "out")),
    ):
        command = commands.add_parser(name)
        for place in places:
            command.add_argument(place, type=Path)
    command.add_argument("--cases", type=Path, required=True, help="luggage.blend")
    command.add_argument("--samples", type=int, default=16)
    command.add_argument("--frames", type=int, nargs="*", default=range(FRAMES))
    words = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(words)
    if args.command == "film":
        film(args)
    elif args.command == "plan":
        if not plan(args):
            raise SystemExit(1)
    else:
        import bpy

        empty(bpy.context.scene)
        found = passenger_scene.things().round(3).tolist()
        args.out.write_text(json.dumps(found), encoding="utf-8")


if __name__ == "__main__":
    main()
