import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_body as body  # noqa: E402
import passenger_wardrobe as wardrobe  # noqa: E402

SHAPES = Path(__file__).parents[3] / "outputs/mujoco/assets/passenger-body/shapes.npz"
BONES = np.ones((19158, 1))
SIZES = {
    "slight": ("f", 28, (0.62, 0.2, -0.5, -0.5, 0.5, 0.3)),
    "average": ("m", 42, (0.56, 1.0, 0.4, -0.2, 0.7, 0.5)),
    "heavy": ("m", 45, (0.6, 2.0, 1.1, 0.2, 1.1, 1.1)),
    "old": ("f", 72, (0.47, 0.6, 0.3, -0.6, 0.8, 0.5)),
    "child": ("m", 7, (0.6, 0.7, 0.0, 0.0, 0.0, 0.0)),
}


def sheet():
    """A square of 10 x 10 faces in the plane y = 0."""
    x, z = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
    points = np.column_stack([x.ravel(), np.zeros(121), z.ravel()])
    rows = [11 * j + i for j in range(10) for i in range(10)]
    faces = [(r, r + 1, r + 12, r + 11) for r in rows]
    return wardrobe.Garment("sheet", points, faces, points[:, [0, 2]])


def area(piece):
    total = 0.0
    for f in piece.faces:
        p = piece.points[list(f)]
        total += 0.5 * np.linalg.norm(
            np.cross(p - p[0], np.roll(p, -1, 0) - p[0]).sum(0)
        )
    return total


def test_a_cut_is_straight_and_leaves_no_loose_points():
    piece = sheet().cut((0, 0, 0.43), (0, 0, 1))
    assert piece.points[:, 2].max() == pytest.approx(0.43)
    assert area(piece) == pytest.approx(0.43)
    assert piece.weights == pytest.approx(piece.points[:, [0, 2]])
    assert {i for f in piece.faces for i in f} == set(range(len(piece.points)))


def test_a_cut_spares_what_is_not_near():
    piece = sheet().cut((0, 0, 0.5), (0, 0, 1), near=lambda p: p[:, 0] < 0.45)
    assert 0.5 < area(piece) < 0.9


needs_shapes = pytest.mark.skipif(
    not SHAPES.exists(), reason="needs the shapes exported from MPFB"
)


@pytest.fixture(scope="module")
def shapes():
    return body.Shapes(SHAPES)


@needs_shapes
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("hem", [0.3, 0.42, 0.56])
def test_trousers_measure_what_was_asked(shapes, size, hem):
    points = shapes.mesh(*SIZES[size])
    suit = wardrobe.Suit(shapes, points, BONES)
    piece = wardrobe.trousers(suit, hem)
    knee, ankle = suit.joint["l-knee"], suit.joint["l-ankle"]
    at = knee + 0.8 * (ankle - knee)
    near = (piece.points[:, 0] > 0) & (abs(piece.points[:, 2] - at[2]) < 0.03)
    wide = np.ptp(piece.points[near, 0]) / np.linalg.norm(ankle - knee)
    bare = np.ptp(
        points[shapes.layers["tights"]][:, 0][
            (points[shapes.layers["tights"], 0] > 0)
            & (abs(points[shapes.layers["tights"], 2] - at[2]) < 0.03)
        ]
    ) / np.linalg.norm(ankle - knee)
    assert wide == pytest.approx(max(hem, bare), abs=0.06)


@needs_shapes
@pytest.mark.parametrize("size", SIZES)
def test_everybody_is_covered_and_nothing_pokes_through(shapes, size):
    sex, years, x = SIZES[size]
    points = shapes.mesh(sex, years, x)
    person = {"sex": sex, "sleeve": "short", "bottom": "trousers", "hem": 0.42}
    top, low = wardrobe.wear(shapes, points, BONES, person)
    assert top.points[:, 2].min() < low.points[:, 2].max() - 0.03
    skin = points[shapes.body]
    for piece in (top, low):
        for z in np.linspace(piece.points[:, 2].min(), piece.points[:, 2].max(), 9)[
            1:-1
        ]:
            cloth = piece.points[abs(piece.points[:, 2] - z) < 0.03]
            trunk = skin[(abs(skin[:, 2] - z) < 0.01) & (abs(skin[:, 0]) < 0.08)]
            if len(trunk) and len(cloth) and abs(cloth[:, 0]).min() < 0.05:
                assert cloth[:, 1].min() < trunk[:, 1].min() + 0.004


@needs_shapes
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    "sleeve, reach", [("short", (0.4, 0.75)), ("long", (1.8, 2.1))]
)
def test_sleeves_end_where_the_register_says(shapes, size, sleeve, reach):
    sex, years, x = SIZES[size]
    points = shapes.mesh(sex, years, x)
    person = {"sex": sex, "sleeve": sleeve, "bottom": "trousers", "hem": 0.42}
    top = wardrobe.wear(shapes, points, BONES, person)[0]
    joint = wardrobe.Suit(shapes, points, BONES).joint
    arm = [joint[f"l-{k}"] for k in ("shoulder", "elbow", "hand")]
    t, bone = wardrobe.down_the_arm(top.points, *arm)
    # The side of a loose shirt hangs almost as near to the arm as a sleeve.
    sleeves = np.linalg.norm(top.points - bone, axis=1) < 0.09
    sleeves &= top.points[:, 2] > np.interp(t, [0, 1, 2], [p[2] for p in arm]) - 0.09
    assert reach[0] < t[sleeves].max() < reach[1]
    cuff = sleeves & (t > t[sleeves].max() - 0.03)
    assert (top.pin[cuff].min() > 0.9) == (sleeve == "long")


@needs_shapes
@pytest.mark.parametrize("size", SIZES)
def test_a_shirt_has_a_round_neck_that_the_body_holds(shapes, size):
    points = shapes.mesh(*SIZES[size])
    suit = wardrobe.Suit(shapes, points, BONES)
    piece = wardrobe.shirt(suit)
    held = piece.points[piece.pin > 0.95]
    neck = suit.joint["neck"]
    assert len(held) > 15
    assert abs(held[:, 0]).max() < 0.12  # Not a boat neck.
    assert abs(held[:, 2] - neck[2]).max() < 0.1
    assert (piece.pin[piece.points[:, 2] < neck[2] - 0.2] == 0).all()


@needs_shapes
def test_shorts_and_skirts_end_where_they_should(shapes):
    points = shapes.mesh("f", 30, (0.6, 0.6, 0, 0, 0, 0))
    suit = wardrobe.Suit(shapes, points, BONES)
    knee = suit.joint["l-knee"][2]
    assert wardrobe.trousers(suit, 0.5, length=-0.06).points[:, 2].min() > knee
    assert wardrobe.skirt(shapes, points, BONES, 1.0).points[:, 2].min() < knee - 0.2
