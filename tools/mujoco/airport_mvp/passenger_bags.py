"""Bags that a traveller of the register wears or carries: shape, place and straps.

A bag is stiff and follows one bone, or hangs from a hand. Its strap lies on the shirt:
rays from inside the chest find where it runs while the arms are still out, and it then
follows those spots of the shirt as the cloth solver moves them. A strap bound to the
body instead sank into the folds.

Cases and carts roll on the floor and pull at the arm: `passenger_wheels.py`.
"""

from dataclasses import dataclass, field
from itertools import zip_longest

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
BACK = np.array([0.0, 1.0, 0.0])  # People face -Y.
THICK = 0.004  # Metres of webbing.
COLOURS = {  # Linear RGB of the census's names.
    "black": (0.018, 0.018, 0.02),
    "grey": (0.13, 0.13, 0.14),
    "navy": (0.02, 0.03, 0.07),
    "blue": (0.06, 0.13, 0.3),
    "white": (0.6, 0.58, 0.54),
    "beige": (0.4, 0.31, 0.2),
    "brown": (0.13, 0.065, 0.03),
    "red": (0.25, 0.03, 0.03),
    "pink": (0.5, 0.24, 0.26),
    "green": (0.07, 0.11, 0.06),
    "yellow": (0.5, 0.32, 0.05),
    "purple": (0.13, 0.08, 0.2),
    "pattern": (0.22, 0.17, 0.13),
}
SIZES = {"small": 0.8, "medium": 1.0, "large": 1.2}


@dataclass
class Strap:
    """`rows` and `share` name spots of the shirt; `ends` are points of the bag."""

    rows: np.ndarray
    share: np.ndarray
    ends: np.ndarray
    width: float


@dataclass
class Bag:
    kind: str
    points: np.ndarray  # In the pose the clothes were cut in, or around the grip.
    faces: list
    bone: str
    colour: tuple
    straps: list = field(default_factory=list)
    hangs: bool = False
    side: str = "R"  # The hand it hangs from.
    rides: bool = False  # On the case or cart instead.


def block(size, rounded, cells=7):
    """A box of `size` with round edges around the origin: points and quads."""
    half, rounded = np.asarray(size, float) / 2, min(rounded, 0.49 * min(size))
    line = np.linspace(-1, 1, cells + 1)
    points, faces, at = [], [], {}

    def corner(p):
        key = tuple(np.round(p, 6))
        if key not in at:
            at[key] = len(points)
            whole = np.array(p) * half
            core = np.clip(whole, rounded - half, half - rounded)
            out = whole - core
            points.append(core + rounded * out / max(np.linalg.norm(out), 1e-9))
        return at[key]

    for axis in range(3):
        for side in (-1, 1):
            for i in range(cells):
                for j in range(cells):
                    four = []
                    for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        p = [0.0, 0.0, 0.0]
                        p[axis], p[axis - 2], p[axis - 1] = side, line[a], line[b]
                        four.append(corner(p))
                    faces.append(tuple(four if side > 0 else four[::-1]))
    return np.array(points), faces


def joined(*parts):
    points, faces, start = [], [], 0
    for some, corners in parts:
        points.append(some)
        faces += [tuple(i + start for i in f) for f in corners]
        start += len(some)
    return np.concatenate(points), faces


def tube(path, wide):
    """A band of webbing along `path`, for handles that keep their shape."""
    path = np.asarray(path, float)
    normal = np.tile([0.0, 1.0, 0.0], (len(path), 1))
    points, faces = band(path[None], normal[None], wide)
    return points[0], faces


def band(path, normal, wide):
    """Webbing along `path` (frames, points, 3), lying flat against `normal`."""
    along = np.gradient(path, axis=1)
    side = np.cross(along, normal)
    side /= np.linalg.norm(side, axis=-1, keepdims=True) + 1e-9
    low, high = path + normal * 0.003, path + normal * (0.003 + THICK)
    rows = [low - side * wide / 2, low + side * wide / 2]
    rows += [high + side * wide / 2, high - side * wide / 2]
    points = np.stack(rows, axis=2).reshape(len(path), -1, 3)
    faces = [
        (4 * k + a, 4 * k + (a + 1) % 4, 4 * k + 4 + (a + 1) % 4, 4 * k + 4 + a)
        for k in range(path.shape[1] - 1)
        for a in range(4)
    ]
    return points, faces


def triangles(faces):
    return np.array(
        [(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)]
    )


def meet(points, corners, start, way):
    """The first triangle each ray hits and where in it; -1 where none is hit."""
    a, b, c = (points[corners[:, i]] for i in range(3))
    e, f = b - a, c - a
    p = np.cross(way[:, None], f[None])
    det = (e[None] * p).sum(-1)
    safe = np.where(abs(det) < 1e-12, np.inf, det)
    s = start[:, None] - a[None]
    u = (s * p).sum(-1) / safe
    q = np.cross(s, e[None])
    v = (way[:, None] * q).sum(-1) / safe
    far = (f[None] * q).sum(-1) / safe
    hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (far > 1e-4) & (abs(det) >= 1e-12)
    far = np.where(hit, far, np.inf)
    best = far.argmin(1)
    row = np.arange(len(start))
    share = np.stack([1 - u - v, u, v], axis=-1)[row, best]
    return np.where(np.isfinite(far[row, best]), best, -1), share


def lay(shirt, start, way, ends, width):
    """A strap over the shirt where the rays `way` from `start` leave the chest."""
    corners = triangles(shirt.faces)
    way = way / np.linalg.norm(way, axis=1, keepdims=True)
    hit, share = meet(shirt.points, corners, start, way)
    kept = hit >= 0
    return Strap(corners[hit[kept]], share[kept], np.asarray(ends, float), width)


def follow(strap, shirt, ends):
    """The strap in every frame: `shirt` (frames, points, 3), `ends` (frames, 2, 3)."""
    three = shirt[:, strap.rows]
    path = (three * strap.share[None, :, :, None]).sum(2)
    out = np.cross(three[:, :, 1] - three[:, :, 0], three[:, :, 2] - three[:, :, 0])
    middle = path.mean(1, keepdims=True)
    out *= np.sign((out * (path - middle)).sum(-1, keepdims=True))
    out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-9
    first, last = out[:, :1], out[:, -1:]
    out = np.concatenate([first, out, last], axis=1)
    path = np.concatenate([ends[:, :1], path, ends[:, 1:]], axis=1)
    for _ in range(6):
        out[:, 1:-1] += out[:, :-2] + out[:, 2:]
        out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-9
    # Webbing is tight: it bridges a hollow and never dips into it.
    for _ in range(60):
        for odd in (1, 2):
            between = 0.5 * (path[:, odd - 1 : -2 : 2] + path[:, odd + 1 :: 2])
            here = path[:, odd:-1:2]
            lifts = ((between - here) * out[:, odd:-1:2]).sum(-1, keepdims=True) > 0
            path[:, odd:-1:2] = np.where(lifts, between, here)
    return band(path, out, strap.width)


def turned(angles, first, second):
    return np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second


def backpack(joint, shirt, size, colour, rng):
    wide, tall, deep = 0.3 * size, rng.uniform(0.42, 0.48) * size, 0.15 * size
    chest, neck = joint["spine-1"], joint["neck"]
    top = neck[2] - 0.05 * size
    near = (abs(shirt.points[:, 0]) < 0.08) & (
        abs(shirt.points[:, 2] - chest[2]) < 0.12
    )
    back = shirt.points[near, 1].max() + 0.004
    at = np.array([0, back + deep / 2, top - tall / 2])
    pocket = (0.8 * wide, 0.05 * size, 0.45 * tall)
    body = block((wide, deep, tall), 0.06 * size)
    front = block(pocket, 0.02 * size)
    lower = np.array([0, deep / 2 + 0.01, -0.2 * tall])
    points, faces = joined(body, (front[0] + lower, front[1]))
    straps = []
    for s in (1, -1):
        x = s * 0.55 * abs(joint["l-shoulder"][0])
        middle = np.array([x, chest[1], chest[2] + 0.02])
        over = turned(np.radians(np.linspace(50, 175, 22)), BACK, UP)
        around = np.radians(np.linspace(20, 120, 14))
        start = np.array([0, chest[1], chest[2] - 0.02])
        side = np.sin(around)[:, None] * [s, 0, 0] - np.cos(around)[:, None] * BACK
        drop = np.linspace(0, 0.12 * size, 14)[:, None] * -UP
        top_end = (s * 0.05 * size, -deep / 2, tall / 2 - 0.02)
        low_end = (s * 0.4 * wide, -deep / 2 + 0.01, -0.36 * tall)
        ends = at + np.array([top_end, low_end])
        strap = lay(
            shirt,
            np.concatenate([np.tile(middle, (22, 1)), start + drop]),
            np.concatenate([over, side]),
            ends,
            0.05 * size,
        )
        straps.append(strap)
    return Bag("backpack", points + at, faces, "Spine2", colour, straps)


def crossbody(joint, shirt, size, colour, rng):
    s = rng.choice((1, -1))  # The hip it rests on; the strap is on the other shoulder.
    wide, tall, deep = 0.22 * size, 0.16 * size, 0.07 * size
    hip = joint["l-upper-leg"] * [s, 1, 1] + 0.09 * size * UP
    over = np.array([-s * 0.5 * abs(joint["l-shoulder"][0]), joint["neck"][1], 0])
    over[2] = joint["l-shoulder"][2]
    # In front of the hip, where the arm does not swing through it.
    way = np.array([s * 0.62, -0.78, 0])
    middle = np.array([0, joint["pelvis"][1], hip[2]])
    corners = triangles(shirt.faces)
    hit, share = meet(shirt.points, corners, middle[None], way[None])
    edge = middle + 0.17 * size * way
    if hit[0] >= 0:
        edge = share[0] @ shirt.points[corners[hit[0]]]
    at = edge + (deep / 2 + 0.012) * way
    points, faces = block((wide, deep, tall), 0.02 * size)
    flap = block((1.01 * wide, 0.3 * deep, 0.6 * tall), 0.01)
    points, faces = joined(
        (points, faces), (flap[0] + [0, -0.42 * deep, 0.2 * tall], flap[1])
    )
    turn = np.array([[-way[1], -way[0], 0], [way[0], -way[1], 0], [0, 0, 1]])
    ends = np.array([[-s * wide / 2, 0, tall / 2], [s * wide / 2, 0, tall / 2]])
    center = (over + at) / 2
    center[:2] = 0.6 * center[:2] + 0.4 * joint["spine-2"][:2]
    up = (over - at) * [1, 0, 1]
    up /= np.linalg.norm(up)
    angles = np.radians(np.linspace(-118, 118, 44))
    strap = lay(
        shirt,
        np.tile(center, (44, 1)),
        turned(angles, up, BACK),
        ends @ turn.T + at,
        0.025 * size,
    )
    return Bag("crossbody", points @ turn.T + at, faces, "Pelvis", colour, [strap])


def tote(joint, shirt, size, colour, rng):
    """On one shoulder, behind the arm, against the ribs."""
    s = rng.choice((1, -1))
    wide, tall, deep = 0.34 * size, 0.3 * size, 0.08 * size
    shoulder = joint["l-shoulder"] * [s, 1, 1]
    waist = joint["spine-2"]
    way = np.array([s * 0.92, 0.39, 0])
    hit, share = meet(
        shirt.points,
        triangles(shirt.faces),
        waist[None] * [0, 1, 1],
        way[None],
    )
    edge = waist + 0.15 * size * way
    if hit[0] >= 0:
        edge = share[0] @ shirt.points[triangles(shirt.faces)[hit[0]]]
    at = edge + (deep / 2 + 0.01) * way
    at[2] = waist[2] - 0.04 * size
    points, faces = block((wide, deep, tall), 0.025 * size)
    points[:, 1] *= 1 - 0.35 * (points[:, 2] / tall + 0.5)  # Flat at the top.
    turn = np.array([[way[1], way[0], 0], [-way[0], way[1], 0], [0, 0, 1]])
    center = shoulder * [0.8, 1, 1] - 0.1 * size * UP
    ends = np.array([[-0.3 * wide, 0, tall / 2], [0.3 * wide, 0, tall / 2]])
    ends = ends @ turn.T + at
    if ends[0, 1] > ends[1, 1]:
        ends = ends[::-1]
    angles = np.radians(np.linspace(-60, 60, 18))
    strap = lay(
        shirt, np.tile(center, (18, 1)), turned(angles, UP, BACK), ends, 0.03 * size
    )
    return Bag("shoulder", points @ turn.T + at, faces, "Spine", colour, [strap])


def set_down(bag):
    """A worn bag off its wearer: around the origin, broad side to X, no straps."""
    points = bag.points - (bag.points.min(0) + bag.points.max(0)) / 2
    if bag.kind == "crossbody":  # It was turned to lie on the hip.
        way = points[np.linalg.norm(points[:, :2], axis=1).argmax(), :2]
        points[:, :2] = points[:, :2] @ np.array([[way[0], -way[1]], [way[1], way[0]]])
        points[:, :2] /= np.linalg.norm(way)
    if np.ptp(points[:, 0]) > np.ptp(points[:, 1]):
        points = points @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    return Bag(bag.kind, points, bag.faces, "", bag.colour, rides=True)


def in_hand(kind, size, colour, rng):
    """Around the grip at the origin, its broad side towards the leg."""
    if kind == "plastic":
        wide, tall, deep = 0.26 * size, 0.3 * size, 0.12 * size
        points, faces = block((deep, wide, tall), 0.05 * size, 10)
        up = np.clip(points[:, 2] / tall + 0.5, 0, 1)
        points[:, :2] *= (1 - 0.75 * up**3)[:, None]
        points += rng.normal(0, 0.005, points.shape)
        return Bag(kind, points - [0, 0, tall / 2], faces, "Hand", colour, hangs=True)
    wide, tall, deep = 0.3 * size, 0.22 * size, 0.12 * size
    points, faces = block((deep, wide, tall), 0.03 * size)
    reach = 0.12 * size
    angles = np.linspace(0, np.pi, 11)
    handle = np.stack(
        [
            0 * angles,
            0.3 * wide * np.cos(angles),
            reach * np.sin(angles) - reach,
        ],
        axis=1,
    )
    loop, some = tube(handle[:, [1, 0, 2]], 0.02)
    loop = loop[:, [1, 0, 2]]
    body = (points - [0, 0, reach + tall / 2], faces)
    points, faces = joined(body, (loop, some))
    return Bag(kind, points, faces, "Hand", colour, hangs=True)


def carried(bag, body, turn, head, groups):
    """`groups` of points of the bag in every frame, each (frames, points, 3)."""
    if not bag.hangs:
        b = body.names.index(bag.bone)
        move = turn[:, b] @ body.turn[b].T
        shift = head[:, b] - np.einsum("tij,j->ti", move, body.head[b])
        return [np.einsum("tij,nj->tni", move, g) + shift[:, None] for g in groups]
    # From the fingers straight down, broad side to the leg.
    grip = head[:, body.names.index(f"{bag.side} Finger21")]
    leg = head[:, body.names.index(f"{bag.side} Thigh")]
    out = (grip - leg) * [1, 0, 0]
    out = 0.035 * out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
    return [(grip + out)[:, None] + g[None] for g in groups]


def worn(row, joint, shirt):
    """The bags of one row of the register that are not on wheels."""
    rng = np.random.default_rng([7, int(row["id"])])
    person = float(np.clip(float(row["height_cm"]) / 165, 0.7, 1.05))
    kinds, looks = (row.get(k, "").split("+") for k in ("bags", "bag_looks"))
    out = []
    # A case takes the right hand and a cart both. Two bags go one in each hand.
    free = ["L", "L"] if "suitcase" in kinds else ["R", "L"]
    for kind, look in zip_longest(kinds, looks, fillvalue=""):
        tone, big, where = look.split(":") if look else ("", "", "")
        before = len(out)
        colour = COLOURS.get(tone, COLOURS["black"])
        size = person * SIZES.get(big, 1.0)
        if kind == "backpack":
            out.append(backpack(joint, shirt, size, colour, rng))
        elif kind == "crossbody":
            out.append(crossbody(joint, shirt, size, colour, rng))
        elif kind == "shoulder":
            out.append(tote(joint, shirt, size, colour, rng))
        elif kind in ("plastic", "handbag"):
            bag = in_hand(kind, size, colour, rng)
            bag.side, bag.rides = free.pop(0), "trolley" in kinds
            out.append(bag)
        if where == "on-suitcase" and "suitcase" in kinds:
            out[before:] = [set_down(bag) for bag in out[before:]]
    return out
