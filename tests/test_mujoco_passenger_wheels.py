"""Cases and carts of the register: who brings what, and how hands and wheels move."""

import math
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools/mujoco/airport_mvp"))
sys.path.insert(0, str(Path(__file__).parent))
import passenger_bags as bags
import passenger_cart as carts
import passenger_wheels as wheels
import tow_motion as tow
from luggage_spec import SPECS
from test_mujoco_passenger_tow import stick_figure, stride

SOLE = 0.02


def row(kinds, looks, who="5"):
    return {"id": who, "bags": kinds, "bag_looks": looks}


PUSHED = row("backpack+suitcase", "red:small:back+blue:large:pushed-beside")
PULLED = row("suitcase", "green:medium:pulled-behind")
CART = row("suitcase+trolley", "blue:small:pushed-beside+yellow:large:pushed")


def test_the_register_decides_what_is_rolled_and_how():
    pushed = wheels.brought(PUSHED)
    assert (pushed.how, pushed.case.name) == ("pushed", "trunk28")
    assert max(pushed.case.tint) == pushed.case.tint[2]  # Blue.
    pulled = wheels.brought(PULLED)
    assert pulled.how == "pulled" and not SPECS[pulled.case.name].spinner
    ways = {
        wheels.brought(row("suitcase", "black:small:standing", str(i))).how
        for i in range(20)
    }
    assert ways == {"held", "beside"}
    assert wheels.brought(row("backpack", "black:small:back")) is None
    assert wheels.brought(row("", "")) is None


def test_a_cart_carries_the_case_of_whoever_pushes_it():
    for i in range(10):
        cart = wheels.brought(CART | {"id": str(i)})
        assert cart.how == "cart" and 1 <= len(cart.load) <= 3
        assert cart.load[0].name == "hard20"
    assert wheels.brought(CART) == wheels.brought(CART)
    assert len({wheels.brought(CART | {"id": str(i)}).load for i in range(10)}) == 10


@pytest.fixture(scope="module")
def walk():
    body = stick_figure()
    take = tow.looped(stride(body), 4)
    return body, take, tow.headings(len(take), [(1, 3, 40)])


def solved(walk, what):
    thing = wheels.brought(what)
    rng = np.random.default_rng(0)
    return thing, wheels.solve(*walk, thing, SOLE, rng)


def test_a_cart_round_a_bend_neither_skids_nor_hits_the_legs(walk):
    body = walk[0]
    _, out = solved(walk, CART)
    assert tow.skid(out["axle"], out["case_yaw"]) < 0.005
    assert np.degrees(np.ptp(out["case_yaw"])) > 25
    left, right = out["rear"][-1]
    assert left < right  # A left turn: the right wheel goes further.
    for s in "LR":
        shin = out["head"][:, body.names.index(f"{s} Calf")] + (0, 0, SOLE)
        local = np.einsum("tji,tj->ti", out["frame"], shin - out["axle"])
        assert local[:, 0].max() < carts.CART.walls[1][0] - 0.05
        beside = local[:, 0] > -0.15  # Level with the uprights and wheels.
        assert np.abs(local[beside, 1]).max(initial=0) < carts.HALF - 0.05


@pytest.mark.parametrize("what, hands", [(PUSHED, "R"), (PULLED, "R"), (CART, "LR")])
def test_shod_hands_lie_on_the_bar_with_the_palm_down(walk, what, hands):
    body = walk[0]
    _, out = solved(walk, what)
    gear = out["gear"]
    for s in hands:
        joints = [body.names.index(f"{s} {n}") for n in ("Finger2", "Finger21")]
        points = out["head"][:, joints] + (0, 0, SOLE)
        gaps = [
            tow.bar_gap(p, f, a, gear)
            for p, f, a in zip(points, out["frame"], out["axle"], strict=True)
        ]
        assert np.abs(gaps).max() < 0.05
    # A mirror image of a rotation is none: the left hand would turn inside out.
    assert np.linalg.det(out["turn"]) == pytest.approx(1)


def test_a_case_nobody_holds_stays_where_it_is(walk):
    body, _, heading = walk
    still = np.repeat(np.eye(3)[None, None], len(body.names), 1).repeat(48, 0)
    look = row("suitcase", "black:small:standing")
    beside = next(
        look | {"id": str(i)}
        for i in range(20)
        if wheels.brought(look | {"id": str(i)}).how == "beside"
    )
    _, out = solved((body, still, heading[:48]), beside)
    assert np.ptp(out["axle"], axis=0) == pytest.approx(0)
    free = tow.solve(body, still, heading[:48], None)
    assert out["head"] == pytest.approx(free["head"])


def test_cases_on_a_cart_lie_on_each_other():
    names = ["hard20", "soft20", "trunk28"]
    (x, z), (x1, z1) = carts.DECK
    up = np.array([-(z1 - z), 0, x1 - x]) / math.hypot(x1 - x, z1 - z)
    layers = []
    for name, frame, pivot in carts.stack(names):
        spec = SPECS[name]
        deep, wide, tall = spec.size
        box = np.array(
            [
                (a * deep / 2, b * wide / 2, c * tall)
                for a in (1, -1)
                for b in (1, -1)
                for c in (0, 1)
            ]
        )
        points = (box - spec.pivot) @ frame.T + pivot
        assert points[:, 0].min() > carts.REST[0][0] - 0.05
        high = (points - (x, 0, z)) @ up
        layers.append((high.min(), high.max()))
    assert 0 <= layers[0][0] < 0.02
    for (_, top), (bottom, _) in pairwise(layers):
        assert 0 <= bottom - top < 0.02


def test_a_bag_rides_on_the_case_and_moves_with_it(walk):
    thing, out = solved(walk, PUSHED)
    points, faces = bags.block((0.12, 0.3, 0.22), 0.03)
    bag = bags.Bag("handbag", points, faces, "", (0, 0, 0), rides=True)
    frames = wheels.ride(bag, 0, thing, out, 2, 5)
    assert len(frames) == 5 + len(out["axle"][::2])
    spec = SPECS[thing.case.name]
    top = spec.bottom + spec.body[2]
    assert frames[..., 2].min() == pytest.approx(top, abs=0.02)
    gone = out["axle"][-1] - out["axle"][0]
    assert np.linalg.norm((frames[-1] - frames[0]).mean(0) - gone) < 0.15


def test_a_renderer_gets_a_place_for_every_frame(walk):
    for what, cases in ((PUSHED, 1), (PULLED, 1), (CART, None)):
        thing, out = solved(walk, what)
        arrays = wheels.rolling_arrays(thing, out, 2)
        count = len(out["axle"][::2])
        named = [k for k in arrays if k.endswith("_name")]
        assert len(named) == (cases or len(thing.load))
        for i in range(len(named)):
            assert arrays[f"case{i}_at"].shape == (count, 3)
            assert arrays[f"case{i}_frame"].shape == (count, 3, 3)
    assert arrays["carttyres"][..., 2].min() == pytest.approx(0, abs=0.002)
