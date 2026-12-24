"""Build the bodies of a register: right height, weight, waist and hips for everybody.

    BLENDER_USER_RESOURCES=... blender -b --python passenger_body.py -- SHAPES.npz
    python passenger_body.py REGISTER.csv SHAPES.npz OUT.npz [--jobs 20]

The first call runs once in Blender with the MPFB add-on (extensions.blender.org,
2.0.18, shapes CC0) and writes its shapes at the corners of age, weight and height.
MPFB mixes them linearly, so everything between follows without Blender, a hundred
times faster and on any machine.

MPFB's weight slider ends at 69 kg for a man of 175 cm, below the Chinese average of 45
years. So weight may run past the last corner, and waist, hips, depth and limbs have a
knob each. The mesh keeps MPFB's helper layers: `passenger_wardrobe.py` grows clothes
from them.
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AGES = (0.0, 0.1875, 0.5, 1.0)  # MPFB's scale: 1, 10, 25 and 90 years.
YEARS = (1, 10, 25, 90)
WEIGHTS = (0.0, 0.5, 1.0)
HEIGHTS = (0.0, 0.5, 1.0)
KNOBS = {
    "waist": ["torso/measure-waist-circ"],
    "hips": ["torso/measure-hips-circ"],
    "bust": ["torso/measure-bust-circ"],
    "depth": ["torso/torso-scale-depth"],
    "limbs": [
        *("legs/l-upperleg-fat", "legs/r-upperleg-fat"),
        *("arms/l-upperarm-fat", "arms/r-upperarm-fat"),
    ],
}
DENSITY = 985  # kg/m3 with some air in the lungs.
WAIST_AT = 0.605  # Of the height, just above the navel, where the survey measures.
HIPS_AT = (0.47, 0.49, 0.51, 0.53)
ARMS = 0.175  # Of the height: hands of the A-pose hang farther out than this.
LOW = np.array([0, 0, -1, -1, -1, -1], float)  # height, weight, then the knobs.
HIGH = np.array([1, 2.2, 1.2, 1.2, 1.2, 1.2], float)
WITHIN = np.array([0.5, 1.5, 2.0, 2.0])  # cm, kg, cm, cm that weigh the same.


def spot(value, nodes):
    """Index and share of the interval of `nodes`; past the end it runs on."""
    i = int(np.clip(np.searchsorted(nodes, value) - 1, 0, len(nodes) - 2))
    return i, (value - nodes[i]) / (nodes[i + 1] - nodes[i])


class Shapes:
    def __init__(self, path):
        with np.load(path) as data:
            self.base, self.corners = data["base"], data["corners"]
            self.knobs, self.triangles = data["knobs"], data["triangles"]
            self.body, self.faces = data["body"], data["faces"]
            self.layers = {k: data[k] for k in ("tights", "skirt")}
            names = [str(n) for n in data["joint_names"]]
            self.joints = dict(zip(names, data["joint_rows"], strict=True))

    def mesh(self, sex, years, x):
        """Vertices in metres, feet on the floor, for the parameters `x`."""
        height, weight, waist, hips, depth, limbs = x
        a, at = spot(np.interp(years, YEARS, AGES), AGES)
        w, wt = spot(weight, WEIGHTS)
        h, ht = spot(height, HEIGHTS)
        out = self.base.copy()
        corners = self.corners["fm".index(sex)]
        for i, p in ((a, 1 - at), (a + 1, at)):
            for j, q in ((w, 1 - wt), (w + 1, wt)):
                for k, r in ((h, 1 - ht), (h + 1, ht)):
                    if abs(p * q * r) > 1e-6:
                        out += p * q * r * corners[i, j, k]
        turns = {"waist": waist, "hips": hips, "bust": 0.5 * waist}
        turns |= {"depth": depth, "limbs": limbs}
        for n, name in enumerate(KNOBS):
            if turns[name]:
                out += abs(turns[name]) * self.knobs[n, int(turns[name] > 0)]
        out[:, 2] -= out[self.body, 2].min()
        return out

    def measure(self, points):
        """Height, weight, waist and hips as the survey takes them."""
        body = points[self.body]
        tall = float(np.ptp(body[:, 2]))
        corner = (points - body.mean(0))[self.triangles]
        volume = np.einsum(
            "ij,ij->i", corner[:, 0], np.cross(corner[:, 1], corner[:, 2])
        ).sum()
        solid = points[self.triangles]
        hips = max(girth(solid, at * tall, ARMS * tall) for at in HIPS_AT)
        waist = girth(solid, WAIST_AT * tall, ARMS * tall)
        return np.array([tall * 100, abs(volume) / 6 * DENSITY, waist, hips])


def girth(triangles, height, arms):
    """A tape in cm around the trunk at `height`; nothing beyond `arms` is trunk."""
    z = triangles[:, :, 2]
    hit = (z.min(1) < height) & (z.max(1) > height)
    hit &= abs(triangles[:, :, 0]).max(1) < arms
    some, points = triangles[hit], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = some[:, i], some[:, j]
        cross = (p[:, 2] < height) != (q[:, 2] < height)
        p, q = p[cross], q[cross]
        t = (height - p[:, 2]) / (q[:, 2] - p[:, 2])
        points.append((p + t[:, None] * (q - p))[:, :2])
    ring = hull(np.concatenate(points))
    return float(np.linalg.norm(ring - np.roll(ring, 1, 0), axis=1).sum() * 100)


def hull(points):
    points = sorted(map(tuple, points))

    def half(row):
        out = []
        for p in row:
            while len(out) > 1 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                <= (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(points) + half(points[::-1]))


def fit(shapes, sex, years, wanted, rounds=8):
    """The parameters whose body measures `wanted`, turning the knobs least."""
    x, wanted = np.array([0.55, 0.7, 0, 0, 0, 0]), np.asarray(wanted, float)
    for _ in range(rounds):
        now = shapes.measure(shapes.mesh(sex, years, x))
        miss = (wanted - now) / WITHIN
        if abs(miss).max() < 0.15:
            break
        slope = np.empty((4, len(x)))
        for i in range(len(x)):
            step = 0.08 if x[i] + 0.08 <= HIGH[i] else -0.08
            tried = x.copy()
            tried[i] += step
            told = shapes.measure(shapes.mesh(sex, years, tried))
            slope[:, i] = (told - now) / step / WITHIN
        free = np.ones(len(x), bool)
        for _ in range(len(x)):
            part = slope[:, free]
            turn = np.zeros(len(x))
            turn[free] = part.T @ np.linalg.solve(
                part @ part.T + 0.05 * np.eye(4), miss
            )
            stuck = free & (
                (x + turn > HIGH) & (x >= HIGH) | (x + turn < LOW) & (x <= LOW)
            )
            if not stuck.any():
                break
            free &= ~stuck
        x = np.clip(x + turn, LOW, HIGH)
    return x, shapes.measure(shapes.mesh(sex, years, x))


_shapes = None


def _start(path):
    global _shapes
    _shapes = Shapes(path)


def _one(row):
    wanted = [float(row[k]) for k in ("height_cm", "weight_kg", "waist_cm", "hip_cm")]
    return fit(_shapes, row["sex"], float(row["age"]), wanted)


def export(path):
    """Run in Blender: MPFB's shapes at every corner, with their topology."""
    import importlib

    import bpy

    name = next(k for k in sys.modules if k.endswith(".mpfb"))
    human = importlib.import_module(name + ".services.humanservice").HumanService
    targets = importlib.import_module(name + ".services.targetservice").TargetService
    folder = Path(sys.modules[name].__file__).parent / "data/targets"

    def coordinates(o):
        keys = o.data.shape_keys.key_blocks
        out = []
        for k in keys:
            co = np.empty(len(o.data.vertices) * 3)
            k.data.foreach_get("co", co)
            out.append(co.reshape(-1, 3))
        turned = [k.value * (c - out[0]) for k, c in zip(keys, out, strict=True)]
        return out[0], sum(turned[1:], np.zeros_like(out[0]))

    def person(sex, age, weight, height):
        told = targets.get_default_macro_info_dict()
        told |= {"gender": float(sex == "m"), "age": age, "weight": weight}
        told |= {"height": height}
        told["race"] = {"asian": 1.0, "caucasian": 0.0, "african": 0.0}
        return human.create_human(macro_detail_dict=told, feet_on_ground=False)

    corners = None
    for s, sex in enumerate("fm"):
        for a, age in enumerate(AGES):
            for w, weight in enumerate(WEIGHTS):
                for h, height in enumerate(HEIGHTS):
                    o = person(sex, age, weight, height)
                    base, moved = coordinates(o)
                    if corners is None:
                        shape = (2, len(AGES), len(WEIGHTS), len(HEIGHTS), *base.shape)
                        corners = np.zeros(shape, np.float32)
                    corners[s, a, w, h] = moved
                    bpy.data.objects.remove(o)
    o = person("m", 0.5, 0.5, 0.5)
    base, before = coordinates(o)
    knobs = np.zeros((len(KNOBS), 2, *base.shape), np.float32)
    for k, files in enumerate(KNOBS.values()):
        for d, way in enumerate(("decr", "incr")):
            for file in files:
                targets.load_target(
                    o, str(folder / f"{file}-{way}.target.gz"), weight=1
                )
            knobs[k, d] = coordinates(o)[1] - before
            for key in list(o.data.shape_keys.key_blocks)[-len(files) :]:
                key.value = 0
    members = {g.index: (g.name, []) for g in o.vertex_groups}
    for v in o.data.vertices:
        for g in v.groups:
            members[g.group][1].append(v.index)
    groups = {name: np.array(rows) for name, rows in members.values()}
    inside = np.zeros(len(base), bool)
    inside[groups["body"]] = True
    o.data.calc_loop_triangles()
    triangles = np.array([t.vertices for t in o.data.loop_triangles])
    joints = {k[6:]: v for k, v in groups.items() if k.startswith("joint-")}
    np.savez_compressed(
        path,
        base=base.astype(np.float32),
        corners=corners,
        knobs=knobs,
        body=groups["body"],
        triangles=triangles[inside[triangles].all(1)],
        faces=np.array([f.vertices for f in o.data.polygons]),
        tights=groups["helper-tights"],
        skirt=groups["helper-skirt"],
        joint_names=np.array(list(joints)),
        joint_rows=np.array([v[:8] for v in joints.values()]),
    )
    print("SHAPES", corners.shape, knobs.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("shapes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with args.register.open() as file:
        rows = list(csv.DictReader(file))
    with ProcessPoolExecutor(
        args.jobs, initializer=_start, initargs=(args.shapes,)
    ) as pool:
        found = list(pool.map(_one, rows, chunksize=8))
    got = np.array([g for _, g in found])
    np.savez_compressed(args.out, x=np.array([x for x, _ in found]), got=got)
    asked = [
        [float(r[k]) for k in ("height_cm", "weight_kg", "waist_cm", "hip_cm")]
        for r in rows
    ]
    miss = abs(got - np.array(asked))
    print(len(rows), "bodies; 95% within", np.percentile(miss, 95, axis=0).round(1))
    print("worst", miss.max(0).round(1), "cm, kg, cm, cm")


if __name__ == "__main__":
    if "bpy" in sys.modules or "--" in sys.argv:
        export(sys.argv[sys.argv.index("--") + 1])
    else:
        main()
