"""Walk one traveller of a register and let the clothes hang and swing on them.

    python passenger_drape.py REGISTER.csv ID KIT OUT.npz [--seconds 6]
    blender -b --python passenger_drape.py -- OUT.npz DRAPED.npz

The first call poses body, shoes, hair and garments frame by frame. The second lets
Blender's cloth solver move the garments: lower one first, then the shirt over it. Skin
weights alone gave padded shoulders, and legs that came through skirts. About 25 s for
100 frames on one core, so many people run side by side.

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
FITTED = {"hair": "hair", "shoes": "clothes", "eyes": "eyes", "brows": "eyebrows"}
MOVING = ("skin", *FITTED, "low", "top")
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


def walk(body, clips, sex, pace, seconds, phase=0.0):
    """World rotations and joints at FPS: settle, stand, then walk along -Y."""
    import passenger_gait
    import passenger_rig
    import tow_motion as tow

    gaits = [
        passenger_gait.gait(body, passenger_rig.clip(clips, f"{sex}_{name}"))
        for name in WALKS
    ]
    fastest = max(g.speed for g in gaits) * passenger_gait.FASTER
    count = round((STAND_S + seconds) * tow.RATE)
    marks = [(STAND_S, 0.0), (STAND_S + 1.0, min(pace, 0.98 * fastest))]
    speed = passenger_gait.ramp(count, marks)
    idle = passenger_rig.clip(clips, f"{sex}_idle_neutral_01")
    take = passenger_gait.stroll(gaits, idle, speed, phase)
    solved = tow.solve(body, take, np.zeros(count), None)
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


def person(row, kit, seconds, phase=0.0):
    """Everything a renderer needs of one traveller, as arrays."""
    import passenger_bags
    import passenger_body
    import passenger_fitted
    import passenger_rig
    import passenger_wardrobe

    kit = Path(kit)
    shapes = passenger_body.Shapes(kit / "shapes.npz")
    rig = passenger_rig.Rig(kit / "rig.npz")
    clips = np.load(kit / "clips.npz")
    sex, years = row["sex"], float(row["age"])
    wanted = [float(row[k]) for k in ("height_cm", "weight_kg", "waist_cm", "hip_cm")]
    x, _ = passenger_body.fit(shapes, sex, years, wanted)
    points = shapes.mesh(sex, years, x)
    body = rig.body(points, sex)
    turn, head = walk(body, clips, sex, float(row["pace"]), seconds, phase)

    out = {"settle": SETTLE}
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
    out["whole_f"], out["whole_n"] = flat([f for f in faces if whole[list(f)].all()])
    out["skin_uv"] = uv[np.concatenate([seams[i] for i in keep])]
    for key, model in fitted.items():
        piece = model.on(points, rig.weights)
        parts[key] = (piece.points, piece.weights, piece.faces)
        out[f"{key}_uv"] = model.uv[np.concatenate(model.seams)]
        if model.texture:
            out[f"{key}_picture"] = str(model.texture.relative_to(kit))
    pieces = passenger_wardrobe.wear(shapes, points, rig.weights, row)
    for key, piece in zip(("top", "low"), pieces, strict=True):
        parts[key] = (piece.points, piece.weights, piece.faces)
        out[f"{key}_pin"] = piece.pin
    joint = passenger_wardrobe.Suit(shapes, points, rig.weights).joint
    bags = passenger_bags.worn(row, joint, pieces[0])
    # Shoes lift their wearer by the thickness of the sole.
    sole = -min(0.0, parts["shoes"][0][:, 2].min()) if "shoes" in parts else 0.0
    for key, (at, weights, some) in parts.items():
        moved = track(at, weights, body, turn, head)
        moved[..., 2] += sole
        out[key] = moved
        out[f"{key}_f"], out[f"{key}_n"] = flat(some)
    lift = np.array([0, 0, sole])
    for i, bag in enumerate(bags):
        ends = [strap.ends for strap in bag.straps]
        held = passenger_bags.carried(bag, body, turn, head, [bag.points, *ends])
        out[f"bag{i}"] = held[0] + lift
        out[f"bag{i}_f"], out[f"bag{i}_n"] = flat(bag.faces)
        out[f"bag{i}_rgb"] = np.array(bag.colour)
        for j, (strap, end) in enumerate(zip(bag.straps, held[1:], strict=True)):
            name = f"strap{i}{j}"
            out[f"{name}_rgb"], out[f"{name}_wide"] = out[f"bag{i}_rgb"], strap.width
            out[f"{name}_rows"], out[f"{name}_share"] = strap.rows, strap.share
            out[f"{name}_ends"] = end + lift
    return out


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


def drape(source, dest):
    """Run in Blender: solve the garments and drop the frames of settling."""
    import tempfile

    import bpy

    with np.load(source) as data:
        data = dict(data)
    settle = int(data["settle"])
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
            data[key], faces = played(piece)
            data[f"{key}_f"], data[f"{key}_n"] = flat(faces)
            bpy.data.objects.remove(piece)
            if key == "low":
                under = animated("under", data[key], faces, folder)
                collide(under, 0.003, 2)
    strapped(data)
    for key, value in data.items():
        if key in MOVING or (key.startswith(("bag", "strap")) and value.ndim == 3):
            data[key] = value[settle:].astype(np.float32)
    del data["whole_f"], data["whole_n"]
    np.savez(dest, **data)
    print("DRAPED", dest, len(data["skin"]), "frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("id")
    parser.add_argument("kit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float, default=6.0)
    args = parser.parse_args()
    with args.register.open() as file:
        row = next(r for r in csv.DictReader(file) if r["id"] == args.id)
    phase = np.random.default_rng(int(args.id)).random()
    np.savez(args.out, **person(row, args.kit, args.seconds, phase))


if __name__ == "__main__":
    if "--" in sys.argv:
        drape(*sys.argv[sys.argv.index("--") + 1 :])
    else:
        main()
