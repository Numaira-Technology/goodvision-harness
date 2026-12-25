import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_bags as bags  # noqa: E402
import passenger_wardrobe as wardrobe  # noqa: E402


def barrel(radius=0.15):
    """A shirt like a barrel around the origin, from z -0.3 to 0.3, closed on top."""
    turns, rings = 24, 13
    angles = np.linspace(0, 2 * np.pi, turns, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1) * radius
    rows = [ring + np.array([0, 0, z]) for z in np.linspace(-0.3, 0.3, rings)]
    points = np.concatenate([*rows, [[0, 0, 0.32]]])
    faces = [
        (r * turns + a, r * turns + b, r * turns + b + turns, r * turns + a + turns)
        for r in range(rings - 1)
        for a in range(turns)
        for b in [(a + 1) % turns]
    ]
    last = (rings - 1) * turns
    faces += [(last + a, last + (a + 1) % turns, len(points) - 1) for a in range(turns)]
    weights = np.ones((len(points), 1))
    return wardrobe.Garment("shirt", points, faces, weights)


def sash(shirt, count=30):
    angles = np.radians(np.linspace(-80, 80, count))
    way = bags.turned(angles, -bags.BACK, np.array([1.0, 0, 0]))
    ends = np.array([[-0.2, 0, 0], [0.2, 0, 0]])
    return bags.lay(shirt, np.zeros((count, 3)), way, ends, 0.03)


def test_a_strap_lies_on_the_shirt_and_moves_with_it():
    shirt = barrel()
    strap = sash(shirt)
    moved = np.stack([shirt.points, shirt.points * 1.2 + [0, 0, 0.1]])
    points, faces = bags.follow(strap, moved, np.stack([strap.ends, strap.ends * 1.2]))
    middle = points.reshape(2, -1, 4, 3)[:, 5:-5]
    for t, (radius, height) in enumerate(((0.15, 0), (0.18, 0.1))):
        far = np.linalg.norm(middle[t][..., :2], axis=-1)
        assert far.min() > 0.985 * radius
        assert far.max() < radius + 0.02
        assert middle[t][..., 2].mean() == pytest.approx(height, abs=0.01)
    assert max(max(f) for f in faces) < points.shape[1]


def test_webbing_bridges_a_hollow():
    shirt = barrel()
    strap = sash(shirt)
    hollow = shirt.points.copy()
    front = (hollow[:, 1] < -0.13) & (abs(hollow[:, 2]) < 0.2)
    hollow[front, 1] += 0.06
    points, _ = bags.follow(strap, hollow[None], strap.ends[None])
    assert (
        points[0].reshape(-1, 4, 3)[13:18, :, 1].max() < hollow[front, 1].min() - 0.02
    )


@pytest.mark.parametrize("size", [(0.3, 0.15, 0.45), (0.1, 0.1, 0.1)])
def test_a_block_has_its_size_and_is_closed(size):
    points, faces = bags.block(size, 0.03)
    assert np.ptp(points, axis=0) == pytest.approx(size)
    edges = [frozenset(e) for f in faces for e in zip(f, (*f[1:], f[0]), strict=True)]
    assert all(edges.count(e) == 2 for e in set(edges))


def test_everybody_wears_what_the_register_says():
    shirt = barrel()
    joint = {
        **{"neck": np.array([0, 0, 0.36]), "l-shoulder": np.array([0.16, 0, 0.3])},
        **{"spine-1": np.array([0, 0, 0.15]), "spine-2": np.array([0, 0, 0.0])},
        **{"pelvis": np.array([0, 0, -0.35]), "l-upper-leg": np.array([0.1, 0, -0.4])},
    }
    row = {"id": "3", "height_cm": "165"}
    row["bags"] = "backpack+crossbody+handbag+plastic+shoulder+suitcase"
    found = bags.worn(row, joint, shirt)
    kinds = [b.kind for b in found]
    assert kinds == ["backpack", "crossbody", "handbag", "plastic", "shoulder"]
    looks = "red:large:back" + "+black:small:hip-front" * 4
    larger = bags.worn(row | {"bag_looks": looks}, joint, shirt)[0]
    assert larger.colour == bags.COLOURS["red"]
    assert np.ptp(larger.points[:, 0]) == pytest.approx(
        1.2 * np.ptp(found[0].points[:, 0])
    )
    back = found[0].points
    assert back[:, 1].min() > 0.14  # Behind the shirt, not in it.
    assert [b.points.tolist() for b in bags.worn(row, joint, shirt)] == [
        b.points.tolist() for b in found
    ]
    assert bags.worn(row | {"bags": ""}, joint, shirt) == []


def test_a_hand_that_holds_a_case_carries_no_bag():
    shirt = barrel()
    row = {"id": "3", "height_cm": "165"}
    alone = bags.worn(row | {"bags": "handbag+plastic"}, {}, shirt)
    assert [b.side for b in alone] == ["R", "L"]
    beside = bags.worn(row | {"bags": "handbag+suitcase"}, {}, shirt)
    assert [(b.side, b.rides) for b in beside] == [("L", False)]
    cart = bags.worn(row | {"bags": "handbag+trolley"}, {}, shirt)
    assert [b.rides for b in cart] == [True]
    looks = "black:medium:on-suitcase+grey:small:pushed-beside"
    row |= {"bags": "handbag+suitcase", "bag_looks": looks}
    assert [b.rides for b in bags.worn(row, {}, shirt)] == [True]
