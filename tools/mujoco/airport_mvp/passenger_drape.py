"""Walk one traveller of a register and let the clothes hang and swing on them.

    python passenger_drape.py REGISTER.csv ID KIT OUT.npz [--seconds 6] [--ways WAYS]
    blender -b --python passenger_drape.py -- OUT.npz DRAPED.npz [FRAME|cloth]

The first call poses body, shoes, hair and garments frame by frame. The second lets
Blender's cloth solver move the garments: lower one first, then the shirt over it. Skin
weights alone gave padded shoulders, and legs that came through skirts. About 25 s for
100 frames on one core, so many people run side by side.

WAYS is a file of `passenger_ways.py`. With "cloth" the second call only keeps the two
garments, a tenth of the size; `finished` puts them on the first call's result.

KIT is a folder with shapes.npz, rig.npz, clips.npz, base.obj and MakeHuman's system
assets in hair/, clothes/ and skins/.
"""

import argparse
import csv
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

FPS = 24
# Frames from the pose the clothes were cut in to the first of the walk. Arms that come
# down faster than in a second and a half drag the sleeves and the shirt with them.
SETTLE = 40
STAND_S = 0.5
# Whoever is on their way when the film begins has walked since this long before.
LEAD_S = 1.5
CLOTH = ("low", "top")
CLOTH_M = 5e-5  # Metres of a step when garments are stored in 16 bits.
FITTED = {"hair": "hair", "shoes": "clothes", "eyes": "eyes", "brows": "eyebrows"}
MOVING = ("skin", *FITTED, "low", "top")
PER_FRAME = [f"case{i}_{k}" for i in range(4) for k in ("at", "rolled", "castor")]
WALKS = ("walk_slow_01", "walk_neutral_01", "walk_fast_01")


def track(points, weights, body, turn, head):
    """Points under the skin weights for every frame."""
    move = turn @ np.swapaxes(body.turn, -1, -2)
    shift = head - np.einsum("tbij,bj->tbi", move, body.head)
    out = np.empty((len(turn), len(points), 3), np.float32)
    for t in range(len(turn)):
        blended = np.tensordot(weights, move[t], 1)
        out[t] = np.einsum("nij,nj->ni", blended, points) + weights @ shift[t]
    return out


def stride(body, clips, row, seconds, phase=0.0, sole=0.0, bend=0.0, way=None):
    """Stand, then walk along -Y with whatever the row rolls along, at tow.RATE.

    From the second second on the way bends by `bend` degrees, to the left if positive.
    With a `way` it takes LEAD_S to be on it.
    """
    import passenger_gait
    import passenger_rig
    import passenger_wheels
    import tow_motion as tow

    sex, thing = row["sex"], passenger_wheels.brought(row)

    gaits = [
        passenger_gait.gait(body, passenger_rig.clip(clips, f"{sex}_{name}"))
        for name in WALKS
    ]
    fastest = max(g.speed for g in gaits) * passenger_gait.FASTER
    begun = LEAD_S if way else STAND_S
    count = round((begun + seconds) * tow.RATE)
    pace = 0.0 if thing and thing.stands else float(row["pace"])
    idle = passenger_rig.clip(clips, f"{sex}_idle_neutral_01")
    still = thing and thing.stands
    turns = [] if still or not bend else [(STAND_S + 1, STAND_S + seconds, bend)]
    gaze = np.zeros(count)
    if way and not still:
        turns = [(a + begun, b + begun, by) for a, b, by in way.bends]
    if way and way.glances:
        looks = [(a + begun, to) for a, to in way.glances]
        gaze = np.radians(passenger_gait.ramp(count, looks))
    heading = tow.headings(count, turns)
    # Whose long steps would kick the cart or the case slows down.
    for slower in (1, 0.9, 0.8, 0.7, 0.6):
        marks = [(STAND_S, 0.0), (STAND_S + 1.0, 1.0)]
        if way:
            marks = [(0, 0.0), (0.5 * begun, way.speeds[0][1])]
            marks += [(a + begun, share) for a, share in way.speeds]
        speed = slower * pace * passenger_gait.ramp(count, marks)
        speed = np.minimum(speed, 0.98 * fastest)
        take = passenger_gait.stroll(gaits, idle, speed, phase)
        rng = np.random.default_rng([19, int(row["id"])])
        try:
            solved = passenger_wheels.solve(
                body, take, heading, thing, sole, rng, gaze=gaze
            )
            return solved | {"slower": slower}
        except ValueError as error:
            reason = error
    raise reason


def settled(body, solved):
    """World rotations and joints at FPS, after coming from the pose of the clothes."""
    import tow_motion as tow

    step = tow.RATE // FPS
    turn, head = solved["turn"][::step], solved["head"][::step]
    ease = tow.ease(np.arange(SETTLE) / SETTLE)
    rest = np.repeat(body.turn[None], SETTLE, 0)
    lead = tow.blend(rest, np.repeat(turn[:1], SETTLE, 0), ease)
    hips = body.head[0] + ease[:, None] * (head[0, 0] - body.head[0])
    first = tow.forward(body, lead, hips)
    return np.concatenate([lead, turn]), np.concatenate([first, head])


def flat(faces):
    return np.concatenate([np.array(f) for f in faces]), np.array([*map(len, faces)])


def faces_of(data, key):
    return np.split(data[f"{key}_f"], np.cumsum(data[f"{key}_n"])[:-1])


def shaped(row, kit):
    """The bodies, the rig, and the points of the one of this row."""
    import passenger_body
    import passenger_rig

    kit = Path(kit)
    shapes = passenger_body.Shapes(kit / "shapes.npz")
    rig = passenger_rig.Rig(kit / "rig.npz")
    sex, years = row["sex"], float(row["age"])
    wanted = [float(row[k]) for k in ("height_cm", "weight_kg", "waist_cm", "hip_cm")]
    x, _ = passenger_body.fit(shapes, sex, years, wanted)
    return shapes, rig, shapes.mesh(sex, years, x)


def sole_of(shoes):
    """Shoes lift their wearer by the thickness of the sole."""
    return -min(0.0, float(shoes[:, 2].min()))


def undressed(row, kit):
    """The body of a row with its skin and weights, and how far shoes lift it."""
    import passenger_fitted

    _, rig, points = shaped(row, kit)
    sole = 0.0
    if name := row.get("shoes"):
        path = Path(kit) / FITTED["shoes"] / name / f"{name}.mhclo"
        sole = sole_of(passenger_fitted.load(path).on(points, rig.weights).points)
    used = np.flatnonzero(rig.weights.sum(1) > 0)
    return rig.body(points, row["sex"]), points[used], rig.weights[used], sole


def person(row, kit, seconds, phase=0.0, bend=0.0, way=None):
    """Everything a renderer needs of one traveller, as arrays."""
    import passenger_bags
    import passenger_fitted
    import passenger_hats
    import passenger_rig
    import passenger_wardrobe
    import passenger_wheels
    import tow_motion as tow

    kit = Path(kit)
    shapes, rig, points = shaped(row, kit)
    body = rig.body(points, row["sex"])
    lead = round(LEAD_S * FPS) if way else 0
    out = {"settle": SETTLE + lead}
    uv, faces, seams = passenger_fitted.mesh(kit / "base.obj")
    inside = np.zeros(len(points), bool)
    inside[shapes.body] = True
    whole = inside.copy()
    fitted = {}
    for key, folder in FITTED.items():
        if name := row.get(key, "high-poly" if key == "eyes" else ""):
            model = passenger_fitted.load(kit / folder / name / f"{name}.mhclo")
            fitted[key] = model
            inside[model.hides] = False
    keep = [i for i, f in enumerate(faces) if inside[list(f)].all()]
    parts = {"skin": (points, rig.weights, [faces[i] for i in keep])}
    # Cloth creeps into an open mesh and stays there, so it meets the whole body.
    closed = [f for f in faces if whole[list(f)].all()]
    out["whole_f"], out["whole_n"] = flat(closed)
    out["skin_uv"] = uv[np.concatenate([seams[i] for i in keep])]
    for key, model in fitted.items():
        piece = model.on(points, rig.weights)
        parts[key] = (piece.points, piece.weights, piece.faces)
        out[f"{key}_uv"] = model.uv[np.concatenate(model.seams)]
        if model.texture:
            out[f"{key}_picture"] = str(model.texture.relative_to(kit))
    if hat := passenger_hats.worn(row, points, closed, parts["eyes"][0].mean(0)):
        if "hair" in parts:
            at, weights, some = parts["hair"]
            pressed = hat.press(at, passenger_hats.edges_of(some))
            parts["hair"] = (pressed, weights, some)
        for name, (at, some) in hat.parts.items():
            weights = np.zeros((len(at), len(passenger_rig.NAMES)))
            weights[:, passenger_rig.NAMES.index("Head")] = 1
            parts[f"hat_{name}"] = (at, weights, some)
            out[f"hat_{name}_rgb"] = np.array(hat.colours[name])
    pieces = passenger_wardrobe.wear(shapes, points, rig.weights, row)
    for key, piece in zip(("top", "low"), pieces, strict=True):
        parts[key] = (piece.points, piece.weights, piece.faces)
        out[f"{key}_pin"] = piece.pin
    joint = passenger_wardrobe.Suit(shapes, points, rig.weights).joint
    bags = passenger_bags.worn(row, joint, pieces[0])
    sole = sole_of(parts["shoes"][0]) if "shoes" in parts else 0.0
    clips = np.load(kit / "clips.npz")
    solved = stride(body, clips, row, seconds, phase, sole, bend, way)
    turn, head = settled(body, solved)
    thing, step = passenger_wheels.brought(row), tow.RATE // FPS
    for key in ("path", "heading", "speed"):
        out[key] = solved[key][::step][lead:]
    for key, value in passenger_wheels.rolling_arrays(thing, solved, step).items():
        by_frame = key in PER_FRAME or value.ndim == 3
        out[key] = value[lead:] if by_frame else value
    for key, (at, weights, some) in parts.items():
        moved = track(at, weights, body, turn, head)
        moved[..., 2] += sole
        out[key] = moved
        out[f"{key}_f"], out[f"{key}_n"] = flat(some)
    lift = np.array([0, 0, sole])
    for i, bag in enumerate(bags):
        ends = [strap.ends for strap in bag.straps]
        if bag.rides:
            held = [passenger_wheels.ride(bag, i, thing, solved, step, SETTLE) - lift]
        else:
            held = passenger_bags.carried(bag, body, turn, head, [bag.points, *ends])
        out[f"bag{i}"] = held[0] + lift
        out[f"bag{i}_f"], out[f"bag{i}_n"] = flat(bag.faces)
        out[f"bag{i}_rgb"] = np.array(bag.colour)
        for j, (strap, end) in enumerate(zip(bag.straps, held[1:], strict=True)):
            name = f"strap{i}{j}"
            out[f"{name}_rgb"], out[f"{name}_wide"] = out[f"bag{i}_rgb"], strap.width
            out[f"{name}_rows"], out[f"{name}_share"] = strap.rows, strap.share
            out[f"{name}_ends"] = end + lift
    return {key: np.asarray(value) for key, value in out.items()}


def posed(row, kit, seconds=6.0, bend=0.0, ways=None):
    """`person`, always in the same step for a row, on their way if `ways` has one."""
    import passenger_ways

    phase = np.random.default_rng(int(row["id"])).random()
    way = (ways or {}).get(row["id"])
    seconds = passenger_ways.SECONDS if way else seconds
    return person(row, kit, seconds, phase, bend, way)


def point_cache(path, frames):
    """Blender's Mesh Cache modifier reads this format."""
    count, points = frames.shape[:2]
    with open(path, "wb") as file:
        file.write(b"POINTCACHE2\0")
        file.write(struct.pack("<iiffi", 1, points, 0.0, 1.0, count))
        frames.astype("<f4").tofile(file)


def animated(name, frames, faces, folder):
    """An object whose vertices follow `frames`, one per scene frame from 1."""
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(frames[0].tolist(), [], [list(map(int, f)) for f in faces])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    thing = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(thing)
    path = Path(folder) / f"{name}.pc2"
    point_cache(path, frames)
    cache = thing.modifiers.new("cache", "MESH_CACHE")
    cache.cache_format, cache.filepath = "PC2", str(path)
    cache.frame_start, cache.forward_axis, cache.up_axis = 1, "POS_Y", "POS_Z"
    return thing


def collide(thing, outer=0.004, friction=2):
    thing.modifiers.new("hit", "COLLISION")
    hit = thing.collision
    hit.thickness_outer, hit.thickness_inner = outer, 0.02
    hit.cloth_friction = friction


def cloth(thing, pin, stiff):
    """Cotton jersey or twill at twice the density of the body's own mesh."""
    fine = thing.modifiers.new("fine", "SUBSURF")
    fine.subdivision_type, fine.levels, fine.render_levels = "SIMPLE", 1, 1
    group = thing.vertex_groups.new(name="pin")
    for i in np.flatnonzero(pin):
        group.add([int(i)], float(pin[i]), "REPLACE")
    solver = thing.modifiers.new("cloth", "CLOTH")
    s = solver.settings
    s.quality, s.mass, s.air_damping = 7, 0.25, 1
    s.tension_stiffness = s.compression_stiffness = stiff
    s.shear_stiffness, s.bending_stiffness = stiff / 2, 0.15
    s.tension_damping = s.compression_damping = s.shear_damping = 5
    s.bending_damping = 0.5
    if pin.any():
        s.vertex_group_mass, s.pin_stiffness = "pin", 1
    hits = solver.collision_settings
    hits.collision_quality, hits.distance_min = 3, 0.003
    hits.use_self_collision = False
    solver.point_cache.frame_start = 1
    solver.point_cache.frame_end = bpy_frames()


def bpy_frames():
    import bpy

    return bpy.context.scene.frame_end


def played(thing):
    """The solved vertices of every frame, and the faces."""
    import bpy

    scene, frames = bpy.context.scene, []
    for f in range(1, scene.frame_end + 1):
        scene.frame_set(f)
        mesh = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        at = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", at)
        frames.append(at.reshape(-1, 3))
    return np.array(frames), [list(p.vertices) for p in mesh.polygons]


def strapped(data):
    """Lay the straps over the solved shirt."""
    import passenger_bags

    for name in [k.removesuffix("_rows") for k in data if k.endswith("_rows")]:
        rows, share, ends, wide = (
            data.pop(f"{name}_{k}") for k in ("rows", "share", "ends", "wide")
        )
        strap = passenger_bags.Strap(rows, share, ends, float(wide))
        # Subdividing keeps the shirt's own vertices in front.
        data[name], faces = passenger_bags.follow(strap, data["top"], ends)
        data[f"{name}_f"], data[f"{name}_n"] = flat(faces)


def packed(cloth, settle):
    """Garments after `settle`, in 16 bits around everybody's middle, as changes."""
    out = {}
    for key in CLOTH:
        at = cloth[key][settle:]
        middle = at.mean(1, keepdims=True).astype(np.float32)
        steps = np.round((at - middle) / CLOTH_M)
        if abs(steps).max() > np.iinfo(np.int16).max:
            raise ValueError(f"{key} is wider than 16 bits can tell")
        steps = steps.astype(np.int16)
        out[f"{key}_middle"] = middle
        # Wraps around where a step is large, and back in `unpacked`.
        out[f"{key}_steps"] = np.diff(steps, axis=0, prepend=np.int16(0))
        out[f"{key}_f"], out[f"{key}_n"] = cloth[f"{key}_f"], cloth[f"{key}_n"]
    return out


def unpacked(data):
    out = {}
    for key in CLOTH:
        steps = np.cumsum(data[f"{key}_steps"], axis=0, dtype=np.int16)
        out[key] = steps * np.float32(CLOTH_M) + data[f"{key}_middle"]
        out[f"{key}_f"], out[f"{key}_n"] = data[f"{key}_f"], data[f"{key}_n"]
    return out


def finished(data, cloth, still=None):
    """What a renderer needs: `data` of `person` in the solved `cloth`, unsettled frames
    dropped from both, or all but the one called `still`."""
    data, settle = dict(data), int(data["settle"])
    for key, value in data.items():
        extra = key.startswith(("bag", "strap", "hat"))
        if key not in CLOTH and (key in MOVING or (extra and value.ndim == 3)):
            data[key] = value[settle:].astype(np.float32)
    data |= cloth
    strapped(data)
    del data["whole_f"], data["whole_n"]
    count = len(data["skin"])
    if still is not None:
        # Only what has a row for every frame. A colour or a list of faces has not.
        for key, value in data.items():
            if key in PER_FRAME or (value.ndim == 3 and len(value) == count):
                data[key] = value[int(still)][None]
    return data


def drape(source, dest, still=None):
    """Run in Blender: solve the garments and save them, on their wearer or, where
    `still` is "cloth", on their own."""
    import tempfile

    import bpy

    with np.load(source) as data:
        data = dict(data)
    settle, cloth_of = int(data["settle"]), {}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps, scene.frame_start = FPS, 1
    scene.frame_end = len(data["skin"])
    with tempfile.TemporaryDirectory() as folder:
        collide(animated("body", data["skin"], faces_of(data, "whole"), folder))
        if "shoes" in data:
            shoes = animated("shoes", data["shoes"], faces_of(data, "shoes"), folder)
            collide(shoes, 0.003, 2)
        for key, stiff in (("low", 15), ("top", 12)):
            piece = animated(key, data[key], faces_of(data, key), folder)
            cloth(piece, data[f"{key}_pin"], stiff)
            cloth_of[key], faces = played(piece)
            cloth_of[f"{key}_f"], cloth_of[f"{key}_n"] = flat(faces)
            bpy.data.objects.remove(piece)
            if key == "low":
                under = animated("under", cloth_of[key], faces, folder)
                collide(under, 0.003, 2)
    if still == "cloth":
        np.savez_compressed(dest, **packed(cloth_of, settle))
    else:
        for key in CLOTH:
            cloth_of[key] = cloth_of[key][settle:].astype(np.float32)
        np.savez(dest, **finished(data, cloth_of, still))
    print("DRAPED", dest, scene.frame_end - settle, "frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("id")
    parser.add_argument("kit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--bend", type=float, default=0.0, help="degrees")
    parser.add_argument("--ways", type=Path, help="replaces --seconds and --bend")
    args = parser.parse_args()
    import passenger_ways

    with args.register.open() as file:
        row = next(r for r in csv.DictReader(file) if r["id"] == args.id)
    ways = passenger_ways.load(args.ways) if args.ways else {}
    np.savez(args.out, **posed(row, args.kit, args.seconds, args.bend, ways))


if __name__ == "__main__":
    if "--" in sys.argv:
        drape(*sys.argv[sys.argv.index("--") + 1 :])
    else:
        main()
