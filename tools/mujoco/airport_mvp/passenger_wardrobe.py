"""Grow summer clothes from the layer that MPFB keeps around every body.

The layer already fits whoever wears it, so nothing pokes through at any size, and no
garment has to be refitted. A garment is that layer moved outward and cut by planes.
Trousers take their width from the census ruler: across the shin above the ankle, per
length of the shin (`passenger_trousers.py`). Bare legs measure 0.23.

Ready-made CC0 clothes were tried first: four pairs of trousers in all, and those for
women bulged at the thighs of heavy bodies.
"""

from dataclasses import dataclass

import numpy as np

KNEE_LEAST = 0.8  # Of the thigh. Below this ratio trousers count as slim.
SLIM = 0.35
BAND = 0.035  # Metres of waistband or collar that stay where the body is.
COLLAR = 0.012  # Metres between the neck and a crew neck.
UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Garment:
    name: str
    points: np.ndarray
    faces: list
    weights: np.ndarray  # Of the bones on every point, for `passenger_rig.skin`.
    pin: np.ndarray | None = None  # Where the body holds it, for the cloth solver.

    def held(self, reach):
        """How firmly the body holds each point: 1 at `reach` 0, nothing from 1 on."""
        self.pin = np.clip(1.5 * (1 - reach), 0, 1)
        return self

    def cut(self, at, off, near=None):
        """Drop what lies beyond the plane at `at` towards `off`, among `near`."""
        return self.trim((self.points - at) @ np.asarray(off, float), near)

    def trim(self, side, near=None):
        """Drop what has a positive `side`, among `near`, with a clean edge."""
        near = np.ones(len(side), bool) if near is None else near(self.points)
        points, weights = list(self.points), list(self.weights)
        faces, made = [], {}

        def edge(a, b):
            key = (min(a, b), max(a, b))
            if key not in made:
                t = side[key[0]] / (side[key[0]] - side[key[1]])
                p, q = self.points[key[0]], self.points[key[1]]
                made[key] = len(points)
                points.append(p + t * (q - p))
                p, q = self.weights[key[0]], self.weights[key[1]]
                weights.append(p + t * (q - p))
            return made[key]

        for face in self.faces:
            if not all(near[i] for i in face):
                faces.append(face)
                continue
            kept = []
            for a, b in zip(face, (*face[1:], face[0]), strict=True):
                if side[a] <= 0:
                    kept.append(a)
                if (side[a] <= 0) != (side[b] <= 0):
                    kept.append(edge(a, b))
            if len(kept) > 2:
                faces.append(tuple(kept))
        used = sorted({i for f in faces for i in f})
        at_new = {old: new for new, old in enumerate(used)}
        self.points = np.array(points)[used]
        self.weights = np.array(weights)[used]
        self.faces = [tuple(at_new[i] for i in f) for f in faces]
        return self


class Suit:
    """One body's layer with its joints."""

    def __init__(self, shapes, points, weights, layer="tights"):
        self.points, self.weights = points, weights
        inside = np.zeros(len(points), bool)
        inside[shapes.layers[layer]] = True
        self.inside = inside
        self.faces = shapes.faces[inside[shapes.faces].all(1)]
        self.joint = {k: points[rows].mean(0) for k, rows in shapes.joints.items()}

    def piece(self, name, moved, keep):
        faces = self.faces[keep[self.faces].all(1)]
        used, where = np.unique(faces, return_inverse=True)
        rows = where.reshape(faces.shape).tolist()
        return Garment(name, moved[used], [tuple(f) for f in rows], self.weights[used])


def along(points, a, b):
    """How far along the bone from `a` to `b` each point is, and the bone there."""
    bone = b - a
    t = ((points - a) @ bone) / (bone @ bone)
    return t, a + t[:, None] * bone


def down_the_arm(points, shoulder, elbow, hand):
    """`along` the bent arm: 0 at the shoulder, 1 at the elbow, 2 at the wrist."""
    t, bone = along(points, shoulder, elbow)
    s, fore = along(points, elbow, hand)
    lower = (t > 1) & (s > 0)
    return np.where(lower, 1 + s, t), np.where(lower[:, None], fore, bone)


def outward(points, axis):
    away = points - axis
    away[:, 2] = 0
    far = np.linalg.norm(away, axis=1) + 1e-9
    return away / far[:, None], far


def trousers(suit, hem, length=1.0, ease=0.012, rise=0.03):
    """`length` 1 ends over the shoe, 0 at the knee, below 0 above the knee."""
    v, joint = suit.points, suit.joint
    waist = joint["spine-4"][2] + rise
    crotch = joint["l-upper-leg"][2] - 0.06
    moved, low = v.copy(), np.inf
    for side, sign in (("l", 1), ("r", -1)):
        hip, knee, ankle = (
            joint[f"{side}-{k}"] for k in ("upper-leg", "knee", "ankle")
        )
        t_thigh, on_thigh = along(v, hip, knee)
        t_shin, on_shin = along(v, knee, ankle)
        below = v[:, 2] < knee[2]
        axis = np.where(below[:, None], on_shin, on_thigh)
        t = np.where(below, 1 + t_shin, t_thigh)
        mine = (v[:, 0] * sign > -0.001) & (v[:, 2] < waist + 0.05)
        way, far = outward(v, axis)
        thigh = np.median(far[mine & (abs(t - 0.35) < 0.06)]) + ease
        end = hem * np.linalg.norm(ankle - knee) / 2
        middle = max(end, KNEE_LEAST * thigh) if hem > SLIM else end
        cloth = np.interp(t, (0.35, 1.0, 1.8), (thigh, middle, end))
        hangs = np.clip((crotch + 0.05 - v[:, 2]) / 0.12, 0, 1)
        loose = np.maximum(far + 0.6 * ease, cloth)
        wide = (1 - hangs) * (far + ease) + hangs * loose
        new = axis + way * wide[:, None]
        new[:, 2] = v[:, 2]
        # Two legs, not one skirt: neither crosses the middle below the crotch.
        apart = 0.003 * (v[:, 2] < crotch)
        new[:, 0] = sign * np.maximum(sign * new[:, 0], apart)
        moved[mine] = new[mine]
        end_z = ankle[2] - 0.03 if length >= 1 else knee[2] + (ankle - knee)[2] * length
        low = min(low, end_z)
    keep = (v[:, 2] < waist + 0.06) & (v[:, 2] > low - 0.06)
    keep &= abs(v[:, 0]) < 0.2 * np.ptp(v[:, 2])
    piece = suit.piece("trousers" if length > 0.5 else "shorts", moved, keep)
    return belted(piece.cut(waist * UP, UP).cut(low * UP, -UP))


def belted(piece):
    z = piece.points[:, 2]
    return piece.held((z.max() - z) / BAND)


def shirt(suit, sleeve=0.6, loose=1.05, ease=0.016, hem=-0.05, scoop=0.0):
    """`sleeve` 1 ends at the elbow, 2 at the wrist; `hem` is metres from the hip joint.

    `scoop` widens the round neckline by as many metres, twice that at the front.
    """
    v, joint = suit.points, suit.joint
    middle = joint["spine-2"][1] * np.array([0.0, 1.0, 0.0])
    # Metres are meant for an adult; a shirt that is short on a child shows the belly.
    low = joint["l-upper-leg"][2] + hem * min(1, joint["neck"][2] / 1.4)
    top = joint["neck"]
    chest = joint["spine-1"][2]
    moved, arms, keep = v.copy(), np.zeros(len(v), bool), np.ones(len(v), bool)
    cuts, arms_of = [], []
    for side in "lr":
        shoulder, elbow = joint[f"{side}-shoulder"], joint[f"{side}-elbow"]
        hand = joint[f"{side}-hand"]
        t, bone = down_the_arm(v, shoulder, elbow, hand)
        away = v - bone
        far = np.linalg.norm(away, axis=1) + 1e-9
        same = v[:, 0] * shoulder[0] > 0
        arm = same & (abs(v[:, 0]) > abs(shoulder[0]) - 0.01)
        arm &= ((t > 0.12) & (far < 0.1)) | (abs(v[:, 0]) > abs(elbow[0]))
        wide = far + ease * (0.8 + 0.8 * np.clip(t, 0, 1))
        worn = arm & (t < max(1.1, sleeve + 0.1))
        moved[worn] = (bone + away / far[:, None] * wide[:, None])[worn]
        arms |= arm
        keep &= ~(arm & (t > sleeve + 0.25))

        def around(points, a=shoulder, b=elbow, c=hand):
            t, bone = down_the_arm(points, a, b, c)
            far = np.linalg.norm(points - bone, axis=1)
            return (t > 0.2) & (far < 0.105 + 0.05 * np.clip(t - 0.8, 0, None))

        def reached(points, near=around, a=shoulder, b=elbow, c=hand):
            """How far down this arm each point is, 0 for those not on it."""
            return np.where(near(points), down_the_arm(points, a, b, c)[0], 0)

        arms_of.append(reached)
        start, bone = (
            (elbow, hand - elbow) if sleeve > 1 else (shoulder, elbow - shoulder)
        )
        cuts.append((start + (sleeve - (sleeve > 1)) * bone, bone, around))
    trunk = ~arms & (v[:, 2] < joint["neck"][2] + 0.05) & (v[:, 2] > low - 0.1)
    way, far = outward(v, middle)
    turn = np.arctan2(way[:, 1], way[:, 0])
    # Cloth hangs from the widest line of the chest instead of following the waist.
    line = trunk & (abs(v[:, 2] - chest + 0.04) < 0.035)
    steps = np.linspace(-np.pi, np.pi, 25)
    widest = np.array(
        [far[line & (np.cos(turn - s) > np.cos(0.28))].max(initial=0) for s in steps]
    )
    widest[widest == 0] = np.median(widest[widest > 0])
    hangs = np.clip((chest - 0.02 - v[:, 2]) / 0.1, 0, 1)
    falls = np.interp(turn, steps, widest) * loose
    wide = np.maximum(far + ease, hangs * falls + (1 - hangs) * (far + ease))
    over = v[:, 2] > chest
    wide = np.where(over, far + 0.7 * ease, wide)
    new = v + way * (wide - far)[:, None]
    new[over, 2] += 0.006
    moved[trunk] = new[trunk]
    keep &= (v[:, 2] > low - 0.06) & (v[:, 2] < top[2] + 0.08)
    piece = suit.piece("shirt", moved, keep)
    for at, off, around in cuts:
        piece.cut(at, off, around)
    piece.cut(low * UP, -UP, lambda p: p[:, 2] < low + 0.2)
    # At the joint itself the shoulders have begun; the neck is a little higher.
    above = (v[:, 2] - top[2]) / (joint["head"][2] - top[2])
    ring = v[suit.inside & (above > 0.15) & (above < 0.4)]
    middle = (ring[:, :2].max(0) + ring[:, :2].min(0)) / 2 - [0, 0.4 * scoop]
    size = np.ptp(ring[:, :2], axis=0) / 2 + COLLAR + [scoop, 1.4 * scoop]

    def beyond(p):
        """Metres outside the neckline, seen from above."""
        out = np.linalg.norm((p[:, :2] - middle) / size, axis=1) - 1
        return out * size.mean()

    piece.trim(-beyond(piece.points), lambda p: p[:, 2] > top[2] - 0.14)
    high = piece.points[:, 2] > top[2] - 0.09 - 2 * scoop
    reach = np.where(high, beyond(piece.points) / BAND, 1)
    if sleeve > 1.5:  # Without a cuff that grips, friction pushes the sleeve up.
        for reached in arms_of:
            down = reached(piece.points)
            reach = np.minimum(reach, np.where(down > 0, (sleeve - down) / 0.12, 1))
    return piece.held(reach)


def skirt(shapes, points, weights, length=0.55, flare=1.1, rise=0.03):
    """`length` 0 ends at the hip joint, 1 at the ankle."""
    suit = Suit(shapes, points, weights, "skirt")
    v, joint = suit.points, suit.joint
    waist, hip = joint["spine-4"][2] + rise, joint["l-upper-leg"][2]
    down = hip - joint["l-ankle"][2]
    middle = joint["pelvis"] * [0, 1, 0]
    way, far = outward(v, middle)
    t = np.clip((hip - v[:, 2]) / down, 0, 1)
    moved = v + way * (far * (0.03 + (flare - 1) * t))[:, None]
    piece = suit.piece("skirt", moved, v[:, 2] < waist + 0.05)
    return belted(piece.cut(waist * UP, UP).cut((hip - length * down) * UP, -UP))


def wear(shapes, points, weights, person):
    """The garments of one row of the register."""
    suit = Suit(shapes, points, weights)
    woman = person["sex"] == "f" and float(person.get("age", 30)) > 12
    sleeve = {"none": 0.12, "short": 0.45 if woman else 0.62}.get(
        person["sleeve"], 1.95
    )
    top = {"loose": 1.0, "ease": 0.012, "hem": 0.0, "scoop": 0.02}
    top = top if woman else {"scoop": 0.016, "hem": -0.07}
    out = [shirt(suit, sleeve=sleeve, **top)]
    if person["bottom"] in ("skirt", "dress"):
        length = 0.6 if person["bottom"] == "dress" else 0.5
        out.append(skirt(shapes, points, weights, length))
    elif person["bottom"] == "shorts":
        out.append(trousers(suit, 0.5, length=-0.06))
    else:
        out.append(trousers(suit, float(person.get("hem") or 0.42)))
    return out
