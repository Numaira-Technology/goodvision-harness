"""Cases and carts that travellers of the register roll along, and how they hold them.

    python passenger_wheels.py REGISTER.csv KIT [ID...] [--jobs 20] [--bend 40]

lets everybody with a case or a cart walk, without clothes, and names those whose hand
misses the bar, whose legs cross what they push or whose arm is wrung.

Of 72 counted cases 46 were pushed beside the traveller, 19 stood and 2 were pulled. A
pushed case is a spinner, a pulled one has two wheels, whatever its size in the
register. Who had a standing case stands. Guesses, as nobody counted them: half of those
keep a hand on the bar, and `LOADS`, how many cases lie on a cart.
"""

import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import passenger_bags
import passenger_cart
import tow_motion as tow
from luggage_spec import SPECS
from passenger_luggage import handle_for, handling

SPINNERS = {"small": "hard20", "medium": "hard24", "large": "trunk28"}
PULLED = "soft20"
LOADS = {1: 0.4, 2: 0.4, 3: 0.2}
OTHERS = {"black": 0.45, "grey": 0.3, "navy": 0.1, "white": 0.05, "red": 0.05}
OTHERS["green"] = 0.05
ROLLED = ("suitcase", "trolley")


class Piece(NamedTuple):
    name: str  # In luggage_spec.SPECS.
    tint: tuple


class Brought(NamedTuple):
    """What somebody rolls. A cart has no `case`, a case no `load`."""

    how: str  # pushed, pulled, held, beside or cart
    case: Piece | None = None
    load: tuple = ()
    paint: tuple = ()

    @property
    def stands(self):
        return self.how in ("held", "beside")


def looks(row):
    """(kind, colour, size, where) of every bag of a row."""
    kinds, told = (row.get(k, "").split("+") for k in ("bags", "bag_looks"))
    for kind, look in zip_longest(kinds, told, fillvalue=""):
        yield kind, *(look.split(":") if look else ("", "", ""))


def shade(tone, rng):
    """No two black cases are the same black."""
    rgb = np.array(passenger_bags.COLOURS.get(tone, passenger_bags.COLOURS["black"]))
    rgb = rgb * rng.uniform(0.75, 1.3) * rng.uniform(0.94, 1.06, 3)
    return tuple(np.clip(rgb, 0, 1))


def brought(row):
    """What this row of the register rolls along, or None."""
    rng = np.random.default_rng([17, int(row["id"])])
    found = {kind: look for kind, *look in looks(row) if kind in ROLLED}
    case = None
    if "suitcase" in found:
        tone, size, where = found["suitcase"]
        name = PULLED if where == "pulled-behind" else SPINNERS.get(size, "hard24")
        case = Piece(name, shade(tone, rng))
    if "trolley" in found:
        count = rng.choice(list(LOADS), p=list(LOADS.values()))
        load = [case] if case else []
        while len(load) < count:
            tone = rng.choice(list(OTHERS), p=list(OTHERS.values()))
            name = rng.choice([*SPINNERS.values(), PULLED])
            load.append(Piece(str(name), shade(tone, rng)))
        tone = found["trolley"][0]
        paint = passenger_cart.STEEL if tone in ("", "grey") else shade(tone, rng)
        return Brought("cart", load=tuple(load), paint=paint)
    if not case:
        return None
    if where == "standing":
        return Brought("held" if rng.random() < 0.5 else "beside", case)
    return Brought("pulled" if case.name == PULLED else "pushed", case)


def measure_of(body, thing, sole):
    """The case or cart as the solver wants it, and the height of the case's handle.

    The solver walks barefoot on the floor. In shoes everybody is `sole` higher, so
    for the solver the bar is that much lower.
    """
    if thing.how == "cart":
        cart = passenger_cart.CART
        walls = tuple((x, a - sole, b - sole) for x, a, b in cart.walls)
        return cart._replace(along=cart.along - sole, walls=walls), 0.0
    at = {n: body.head[i] for i, n in enumerate(body.names)}
    upper = np.linalg.norm(at["R Forearm"] - at["R UpperArm"])
    elbow = at["R UpperArm"][2] - upper + sole
    reach = handle_for(thing.case.name, elbow)
    case = handling(thing.case.name, reach)
    return case._replace(along=case.along - sole), reach


# Elbows further out than tow_motion.py's: sleeves caught between arm and ribs.
FLARE = 0.25
ASIDE = 0.05  # Metres that a case nobody holds stands further off.


def solve(body, take, heading, thing, sole, rng, gaze=0.0):
    """`tow.solve` with what is rolled, plus `reach`, `frame` and `gear`.

    `gear` is the case or cart at its true height; `axle` and `frame` place it on the
    real floor, for a body that `sole` lifts.
    """
    if thing is None:
        return tow.solve(body, take, heading, None, gaze=gaze)
    gear, reach = measure_of(body, thing, sole)
    out = tow.solve(body, take, heading, gear, flare=FLARE, gaze=gaze)
    true = gear._replace(along=gear.along + sole)
    if thing.how == "pulled":
        # Towing it again by the lifted hand leans it as much as that needs.
        grip = out["grip"] + (0, 0, sole)
        track = tow.tow(grip, heading, true)
        out |= dict(zip(("axle", "case_yaw", "tilt", "rolled"), track, strict=True))
    if thing.how == "beside":
        free = tow.solve(body, take, heading, None, gaze=gaze)
        right = -np.array([math.cos(heading[0]), math.sin(heading[0]), 0])
        still = dict(axle=out["axle"][:1] + ASIDE * right, tilt=out["tilt"][:1])
        still["case_yaw"] = out["case_yaw"][:1] + rng.uniform(-0.15, 0.15)
        still["rolled"] = out["rolled"][:1]
        still = {k: np.repeat(v, len(take), 0) for k, v in still.items()}
        out = free | still | dict(castor=out["castor"])
    if thing.stands:
        # They point wherever the case came from.
        ways = rng.uniform(-math.pi, math.pi, 4)
        out["castor"] = np.repeat(ways[None], len(take), 0)
    out["frame"] = tow.case_turn(out["case_yaw"], out["tilt"])
    return out | dict(gear=true, reach=reach)


def rolling_arrays(thing, solved, step):
    """What a renderer needs of the case or cart, every `step`-th step.

    case<N>_*: a kit of passenger_luggage.py by name with its colour, handle height
    (0 is pushed in), place, axes, and the turns of castors and wheels.
    cart<Part>: points of every frame, like any other mesh.
    """
    if thing is None:
        return {}
    out, axle, frame = {}, solved["axle"][::step], solved["frame"][::step]
    count = len(axle)

    def case(i, piece, reach, axes, at, **turns):
        for key, value in dict(
            name=piece.name, tint=piece.tint, reach=reach, frame=axes, at=at, **turns
        ).items():
            out[f"case{i}_{key}"] = np.asarray(value)

    if thing.how != "cart":
        rolled = solved["rolled"].reshape(len(solved["rolled"]), -1)[::step]
        turns = dict(rolled=rolled)
        if "castor" in solved:
            turns["castor"] = (solved["castor"] - solved["case_yaw"][:, None])[::step]
        case(0, thing.case, solved["reach"], frame, axle, **turns)
        return out
    moving = {k: solved[k][::step] for k in ("rear", "rolled", "castor", "case_yaw")}
    still = passenger_cart.body().items()
    parts = {k: (np.repeat(p[None], count, 0), f) for k, (p, f) in still}
    parts["tyres"] = passenger_cart.wheels(moving)
    colours = {"painted": thing.paint, "steel": passenger_cart.STEEL}
    for name, (points, faces) in parts.items():
        points = np.einsum("tij,tpj->tpi", frame, points) + axle[:, None]
        out[f"cart{name}"] = points.astype(np.float32)
        out[f"cart{name}_f"] = faces.ravel()
        out[f"cart{name}_n"] = np.full(len(faces), 4)
        rgb = colours.get(name, passenger_cart.RUBBER)
        out[f"cart{name}_rgb"] = np.array(rgb)
        out[f"cart{name}_metal"] = np.array(float(rgb == passenger_cart.STEEL))
    pieces = list(thing.load)
    lying = passenger_cart.stack([p.name for p in pieces])
    for i, (name, axes, at) in enumerate(lying):
        piece = pieces.pop(next(k for k, p in enumerate(pieces) if p.name == name))
        case(i, piece, 0.0, frame @ axes, axle + frame @ at)
    return out


def solids(thing, gear):
    """Boxes (low, high) in the case's or cart's frame that no leg may enter."""
    if thing.how != "cart":
        spec = SPECS[thing.case.name]
        deep, wide, _ = spec.body
        low = np.array([-deep / 2, -wide / 2, spec.bottom])
        return [(low - spec.pivot, low + np.array(spec.body) - spec.pivot)]
    half = passenger_cart.HALF
    rear = [
        ((-0.06, s * half - 0.018, 0), (0.075, s * half + 0.018, 0.95)) for s in (1, -1)
    ]
    walls = [((x, -half, a), (0.8, half, b)) for x, a, b in gear.walls]
    return [tuple(map(np.array, box)) for box in rear + walls]


def ride(bag, i, thing, solved, step, before):
    """The points of a bag in the cart's basket, or on the case before its handle.

    The first frame is held for `before` frames, in which the clothes settle.
    """
    points = bag.points - (0, 0, bag.points[:, 2].min())
    if thing.how == "cart":
        points = points + passenger_cart.basket(i)
    else:
        spec = SPECS[thing.case.name]
        x = spec.bar[0] - spec.rail[0] / 2 - points[:, 0].max()
        top = np.array([x, 0, spec.bottom + spec.body[2] + 0.01])
        points = points + top - spec.pivot
    frame, axle = solved["frame"][::step], solved["axle"][::step]
    out = np.einsum("tij,pj->tpi", frame, points) + axle[:, None]
    return np.concatenate([np.repeat(out[:1], before, 0), out])


# Fingertips that close around the bar end up to 11 mm in it, hidden by the fingers.
LIMITS = dict(hand_to_bar=12, hand_in_bar=12, bar_open=200, skid=5, inside=0)
ARM = dict(elbow_low=65, elbow_high=165, wrist=50)


def measure(body, points, weights, solved, thing, sole, step=6):
    """Contact figures of the bare skin: millimetres, mm/s, degrees, vertices.

    None of them sees cloth, which is a few millimetres thick.
    """
    names, gear = body.names, solved["gear"]
    owner = np.array(names)[weights.argmax(1)]
    turn, head = solved["turn"][::step], solved["head"][::step] + np.array([0, 0, sole])
    move = turn @ np.swapaxes(body.turn, -1, -2)
    shift = head - np.einsum("tbij,bj->tbi", move, body.head)
    frames, axle = solved["frame"][::step], solved["axle"][::step]
    hands = {"cart": "LR", "beside": ""}.get(thing.how, "R")
    of_arm = np.char.startswith(owner, "R ") | np.char.startswith(owner, "L ")
    of_arm &= ~np.isin(owner, [f"{s} {n}" for s in "LR" for n in tow.LEG])
    out = dict.fromkeys(("hand_to_bar", "hand_in_bar", "bar_open", "inside"), 0.0)
    boxes = solids(thing, gear)
    for t in range(len(turn)):
        blended = np.tensordot(weights, move[t], 1)
        skin = np.einsum("nij,nj->ni", blended, points) + weights @ shift[t]
        for s in hands:
            prefix = (f"{s} Hand", f"{s} Finger")
            hand = skin[[o.startswith(prefix) for o in owner]]
            gap = tow.bar_gap(hand, frames[t], axle[t], gear)
            opened = tow.bar_open(hand, frames[t], axle[t], gear)
            out["hand_to_bar"] = max(out["hand_to_bar"], 1000 * gap.min())
            out["hand_in_bar"] = max(out["hand_in_bar"], -1000 * gap.min())
            out["bar_open"] = max(out["bar_open"], opened)
        local = (skin[~of_arm] - axle[t]) @ frames[t]
        hit = np.zeros(len(local), bool)
        for low, high in boxes:
            hit |= ((local > low) & (local < high)).all(1)
        out["inside"] = max(out["inside"], int(hit.sum()))
    fixed = thing.how in ("pulled", "cart")
    out["skid"] = 1000 * tow.skid(solved["axle"], solved["case_yaw"]) if fixed else 0.0
    bends = {"elbow_low": 180.0, "elbow_high": 0.0, "wrist": 0.0}
    for s in hands:
        joint = [
            solved["head"][:, names.index(f"{s} {n}")]
            for n in ("UpperArm", "Forearm", "Hand", "Finger2")
        ]
        upper, fore = tow.unit(joint[0] - joint[1]), tow.unit(joint[2] - joint[1])
        bent = np.degrees(np.arccos(np.clip((upper * fore).sum(1), -1, 1)))
        along = tow.unit(joint[3] - joint[2])
        wrung = np.degrees(np.arccos(np.clip((along * fore).sum(1), -1, 1)))
        bends["elbow_low"] = min(bends["elbow_low"], bent.min())
        bends["elbow_high"] = max(bends["elbow_high"], bent.max())
        bends["wrist"] = max(bends["wrist"], wrung.max())
    return {k: round(float(v), 1) for k, v in (out | bends).items()}


def verdict(figures, how):
    """Reasons to reject, empty if there are none. A towing arm may be straight."""
    bad = [f"{k} {figures[k]} > {v}" for k, v in LIMITS.items() if figures[k] > v]
    if how in ("pushed", "held", "cart"):
        if figures["elbow_low"] < ARM["elbow_low"]:
            bad.append(f"elbow {figures['elbow_low']}")
        if figures["elbow_high"] > ARM["elbow_high"]:
            bad.append(f"elbow {figures['elbow_high']}")
        if figures["wrist"] > ARM["wrist"]:
            bad.append(f"wrist {figures['wrist']}")
    return bad


def try_one(kit, seconds, bend, row):
    """(id, how, figures or None, reasons) of one row."""
    import passenger_drape

    how = brought(row).how
    try:
        body, points, weights, sole = passenger_drape.undressed(row, kit)
        clips = np.load(Path(kit) / "clips.npz")
        solved = passenger_drape.stride(body, clips, row, seconds, 0.0, sole, bend)
        figures = measure(body, points, weights, solved, brought(row), sole)
        figures["slower"] = solved["slower"]
        return row["id"], how, figures, verdict(figures, how)
    except ValueError as error:
        return row["id"], how, None, [str(error)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--bend", type=float, default=0.0, help="degrees")
    args = parser.parse_args()
    with args.register.open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if brought(r)]
    rows = [r for r in rows if not args.ids or r["id"] in args.ids]
    with ProcessPoolExecutor(args.jobs) as pool:
        told = list(pool.map(partial(try_one, args.kit, args.seconds, args.bend), rows))
    for who, how, figures, bad in told:
        if bad or args.ids:
            print(who, how, "; ".join(bad) or "PASS", figures or "")
    for how in sorted({t[1] for t in told}):
        mine = [t for t in told if t[1] == how]
        print("TOTAL", how, len(mine), "failed", sum(bool(t[3]) for t in mine))
    if any(t[3] for t in told):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
