"""Hats of a traveller of the register, cut to each head, and the hair under them.

    python passenger_hats.py REGISTER.csv KIT [ID...]    # checks every wearer

MakeHuman's system assets only have two fedoras, so the summer hats are made here. A hat
is a shell around the skull above its rim, which runs from the forehead down to the back
of the head and passes over the ears. Hair above the rim is pressed under the shell and
comes out below it, so any hair goes with any hat and a ponytail hangs from the rim.
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_bags import COLOURS, joined, meet, triangles

TURNS, RISES = 48, 12
PAD = 0.009  # Metres from skull to shell: pressed hair and the hat's lining.
UNDER = 0.004  # Hair stays this far inside the shell, which is 2 mm thick.
# Rim above the eyes, as shares of what is above the eyes. The ears end at 0.15.
FRONT, REAR = 0.38, 0.05
GROWN = 0.108  # Metres from the eyes to the top of an adult's head.
CLEAR_DEG = 10  # Nothing of a hat hangs into the view up to here.


@dataclass(frozen=True)
class Kind:
    square: float  # Exponent of the crown's outline: 2 is a dome, more a flat top.
    room: float  # Metres between skull and top.
    brim: float  # Metres.
    drop: float  # Metres the brim falls per metre.
    bill: bool = False  # Only a brim in front.
    band: bool = False
    panels: int = 0  # Seams from the rim to the top.


KINDS = {
    "cap": Kind(2.15, 0.006, 0.075, 0.38, bill=True, panels=6),
    "bucket": Kind(3.0, 0.004, 0.055, 0.6),
    "sun": Kind(2.8, 0.008, 0.085, 0.3, band=True),
}
# Estimates. The census only counted who wears a hat, and its pictures are deleted.
SHARES = {  # cap, bucket, sun
    "child": (0.6, 0.4, 0.0),
    "m": (0.82, 0.16, 0.02),
    "f": (0.5, 0.25, 0.25),
}
BAND = COLOURS["black"]
TONES = {
    "cap": ("black", "black", "navy", "grey", "white", "beige", "green", "red"),
    "bucket": ("black", "navy", "beige", "beige", "white", "green", "pink"),
    "sun": ("beige", "beige", "white", "brown", "black"),
}


@dataclass
class Hat:
    kind: str
    colours: dict  # Linear RGB of every part.
    axes: np.ndarray  # Rows: to the right, forward, up through the crown.
    middle: np.ndarray  # On the plane of the rim.
    shell: np.ndarray  # (TURNS, RISES + 1) metres from `middle`, rim to top.
    parts: dict  # Name to points and faces, normals outwards.

    def seen(self, points):
        """Turn, rise and distance of points from the middle, and them in `axes`."""
        at = (points - self.middle) @ self.axes.T
        far = np.linalg.norm(at, axis=1)
        turn = np.arctan2(at[:, 1], at[:, 0]) % (2 * np.pi)
        return turn, np.arcsin(at[:, 2] / np.maximum(far, 1e-9)), far, at

    def reach(self, turn, rise):
        """How far the shell is in those directions, from its vertices."""
        a = turn / (2 * np.pi) * TURNS
        b = np.clip(rise / (np.pi / 2), 0, 1) * RISES
        i, j = a.astype(int) % TURNS, np.minimum(b.astype(int), RISES - 1)
        a, b, k = a % 1, b - j, (i + 1) % TURNS
        low = self.shell[i, j] * (1 - a) + self.shell[k, j] * a
        return low * (1 - b) + b * (
            self.shell[i, j + 1] * (1 - a) + self.shell[k, j + 1] * a
        )

    def press(self, hair, edges):
        """The hair under the hat; below the rim it spreads again."""
        turn, rise, far, at = self.seen(hair)
        out = at.copy()
        limit = self.reach(turn, rise) - UNDER
        above = at[:, 2] >= 0
        out[above] *= np.minimum(1, limit / np.maximum(far, 1e-9))[above, None]
        wide = np.linalg.norm(at[:, :2], axis=1)
        # Less in front, where the edges of a bill bend down over the temples.
        spread = -np.where(at[:, 1] > 0, 0.4, 1.0) * at[:, 2]
        # An edge from under the shell must be past the rim before it may leave.
        spread[edges[above[edges].any(1)]] = 0
        limit = self.reach(turn, 0 * rise) - UNDER + spread
        less = np.minimum(1, limit / np.maximum(wide, 1e-9))
        out[~above, :2] *= less[~above, None]
        return self.middle + out @ self.axes


def look(row):
    """Kind and linear RGB, always the same for a traveller."""
    rng = np.random.default_rng([31, int(row["id"])])
    who = "child" if float(row["age"]) < 12 else row["sex"]
    kind = str(rng.choice(list(KINDS), p=SHARES[who]))
    rgb = np.array(COLOURS[str(rng.choice(TONES[kind]))])
    rgb = rgb * rng.uniform(0.7, 1.25) * rng.uniform(0.92, 1.08, 3)
    return kind, tuple(np.clip(rgb, 0.012, 0.6).tolist())


def ball():
    """Directions from the rim to the top: (TURNS, RISES + 1, 3)."""
    a = np.arange(TURNS) / TURNS * 2 * np.pi
    b = np.arange(RISES + 1) / RISES * np.pi / 2
    a, b = np.meshgrid(a, b, indexing="ij")
    return np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], 2)


def grid(rows, ring):
    """Quads over points numbered (row, column); a `ring` closes."""
    count, wide = rows
    return [
        (i * wide + j, k * wide + j, k * wide + j + 1, i * wide + j + 1)
        for i in range(count if ring else count - 1)
        for k in [(i + 1) % count]
        for j in range(wide - 1)
    ]


def distance(points, corners, start, way):
    """How far each ray runs to the first triangle, or infinity."""
    hit, share = meet(points, corners, start, way)
    at = (points[corners[hit]] * share[..., None]).sum(1)
    return np.where(hit < 0, np.inf, ((at - start) * way).sum(1))


def cut(points, faces, eye, kind, colour):
    """A hat for the head whose skin is `points` and `faces`; `eye` is between them."""
    corners = triangles(faces)
    top = points[corners].reshape(-1, 3)[:, 2].max() - eye[2]
    style = KINDS[kind]
    style = replace(style, brim=style.brim * min(1.0, top / GROWN))  # A child's hat.
    corners = corners[(points[corners][..., 2] > eye[2] - 0.05).all(1)]

    def skull(start, way):
        # Off the middle, where a ray would run along edges and slip between them.
        far = distance(points, corners, start + np.array([0.0004, 0, 0]), way)
        if np.isinf(far).any():
            raise ValueError("the head is open")
        return far

    # Along the forehead and the back of the head at the height of the rim.
    level = np.array([0, eye[1] + 0.09, eye[2]])
    start = level + np.outer([FRONT * top, REAR * top], [0, 0, 1])
    way = np.array([[0, -1.0, 0], [0, 1, 0]])
    fore, back = start + skull(start, way)[:, None] * way
    forward = (fore - back) / np.linalg.norm(fore - back)
    right = np.array([-1.0, 0, 0])  # People face -Y.
    axes = np.array([right, forward, np.cross(right, forward)])
    middle = (fore + back) / 2
    way = ball()
    flat = way.reshape(-1, 3) @ axes
    head = skull(np.tile(middle, (len(flat), 1)), flat).reshape(TURNS, RISES + 1)
    # A stiff rim does not follow every dent.
    rim = head[:, 0]
    rim = np.maximum(rim, sum(np.roll(rim, k) for k in range(-3, 4)) / 7) + PAD
    height = head[:, -1].max() + PAD + style.room
    rise = np.arange(RISES + 1) / RISES * np.pi / 2
    n = style.square
    round_ = (np.cos(rise) / rim[:, None]) ** n + (np.sin(rise) / height) ** n
    shell = np.maximum(round_ ** (-1 / n), head + PAD)
    shell[:, -1] = height

    def place(at):
        return middle + at.reshape(-1, 3) @ axes

    parts = {"crown": (place(way * shell[..., None]), grid(shell.shape, True))}
    edge = way[:, 0] * rim[:, None]
    parts["brim"] = brim(style, edge, place)
    if style.band:
        ring = way[:, :3] * (shell[:, :3, None] + 0.003)
        parts["band"] = (place(ring), grid((TURNS, 3), True))
    if style.panels:
        parts["seams"] = seams(style.panels, way * shell[..., None], place)
    colours = {name: colour for name in parts}
    if style.band:
        colours["band"] = BAND
    if style.panels:
        colours["seams"] = tuple(0.6 * c for c in colour)
    return Hat(kind, colours, axes, middle, shell, parts)


def seams(count, crown, place, wide=0.0025):
    """Narrow strips down the crown and a button on top."""
    pieces = []
    for i in range(0, TURNS, TURNS // count):
        line = crown[i]
        out = line / np.linalg.norm(line, axis=1, keepdims=True)
        side = np.cross([0, 0, 1.0], line[0])
        side *= wide / 2 / np.linalg.norm(side)
        strip = np.stack([line - side, line + side], 1) + 0.0008 * out[:, None]
        faces = [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(RISES)]
        pieces.append((place(strip), faces))
    disc = ball()[::4] * [0.008, 0.008, 0.004] + crown[0, -1]
    pieces.append((place(disc), grid(disc.shape[:2], True)))
    return joined(*pieces)


def brim(style, edge, place):
    steps = np.linspace(0, 1, 6)
    if not style.bill:
        out = edge / np.linalg.norm(edge, axis=1, keepdims=True)
        at = edge[:, None] + out[:, None] * (steps * style.brim)[:, None]
        at[..., 2] -= steps * style.brim * style.drop
        points, faces = place(at), grid(at.shape[:2], True)
    else:
        # From temple to temple; the bill goes straight ahead and bends over the face.
        angle = np.linspace(-1, 1, 25)
        turn = (np.pi / 2 + angle * np.radians(62)) / (2 * np.pi) * TURNS
        i, share = turn.astype(int), (turn % 1)[:, None]
        root = edge[i] * (1 - share) + edge[(i + 1) % TURNS] * share
        far = style.brim * np.sqrt(1 - angle**2)[:, None] * steps
        at = np.repeat(root[:, None], len(steps), 1)
        at[..., 1] += far
        bend = 2.6 * at[..., 0] ** 2 * far / style.brim
        at[..., 2] -= style.drop * far + bend
        points, faces = place(at), grid(at.shape[:2], False)
    return points, [f[::-1] for f in faces]


def worn(row, points, faces, eye):
    """The hat of this row, or None."""
    if row.get("hat") != "True":
        return None
    return cut(points, faces, eye, *look(row))


def crossings(points, edges, hat):
    """The edges that go through the hat: where they start and end."""
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    long = np.linalg.norm(b - a, axis=1)
    keep = long > 1e-6
    a, b, long = a[keep], b[keep], long[keep]
    bad = np.zeros(len(a), bool)
    for some, faces in hat.parts.values():
        corners = triangles(faces)
        low, high = some.min(0), some.max(0)
        near = (np.maximum(a, b) > low).all(1) & (np.minimum(a, b) < high).all(1)
        for part in np.array_split(np.flatnonzero(near), 1 + near.sum() // 500):
            if len(part):
                way = (b[part] - a[part]) / long[part, None]
                bad[part] |= distance(some, corners, a[part], way) < long[part]
    return a[bad], b[bad]


def edges_of(faces):
    both = np.array([e for f in faces for e in zip(f, (*f[1:], f[0]), strict=True)])
    return np.unique(np.sort(both, axis=1), axis=0)


def try_one(kit, row):
    """Who, the kind of hat, and what is wrong with it."""
    import passenger_drape
    import passenger_fitted

    kit = Path(kit)
    shapes, rig, points = passenger_drape.shaped(row, kit)
    _, faces, _ = passenger_fitted.mesh(kit / "base.obj")
    inside = set(shapes.body.tolist())
    faces = [f for f in faces if inside.issuperset(f)]

    def fitted(folder, name):
        return passenger_fitted.load(kit / folder / name / f"{name}.mhclo").on(
            points, rig.weights
        )

    eyes = fitted("eyes", "high-poly").points
    hat = worn(row, points, faces, eyes.mean(0))
    figures, bad = {}, []
    skin = edges_of([f for f in faces if points[list(f), 2].min() > eyes[:, 2].min()])
    things = {"skin": (points, skin)}
    if row["hair"]:
        hair = fitted("hair", row["hair"])
        edges = edges_of(hair.faces)
        things["hair"] = (hat.press(hair.points, edges), edges)
    for name, (at, edges) in things.items():
        a, _ = crossings(at, edges, hat)
        figures[name] = len(a)
        if len(a):
            bad.append(f"{len(a)} edges of the {name} go through the hat")
    rise = np.radians(CLEAR_DEG)
    for side in (-1, 1):
        eye = eyes[eyes[:, 0] * side > 0]
        start = np.array([[eye[:, 0].mean(), eye[:, 1].min(), eye[:, 2].mean()]])
        way = np.array([[0, -np.cos(rise), np.sin(rise)]])
        for some, corners in hat.parts.values():
            if np.isfinite(distance(some, triangles(corners), start, way))[0]:
                bad.append("the hat hangs over the eyes")
    return row["id"], hat.kind, figures, bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    with args.register.open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["hat"] == "True"]
    rows = [r for r in rows if not args.ids or r["id"] in args.ids]
    with ProcessPoolExecutor(args.jobs) as pool:
        told = list(pool.map(partial(try_one, args.kit), rows))
    for who, kind, figures, bad in told:
        if bad or args.ids:
            print(who, kind, "; ".join(bad) or "PASS", figures)
    for kind in KINDS:
        mine = [t for t in told if t[1] == kind]
        print("TOTAL", kind, len(mine), "failed", sum(bool(t[3]) for t in mine))
    if any(t[3] for t in told):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
