import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_hats as hats  # noqa: E402

EYE = np.array([0.0, -0.09, 1.5])


def head(size=1.0):
    """An egg as large as a head, its eyes at EYE and its top 11 cm above them."""
    turn = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rise = np.linspace(-1.5, 1.5, 24)
    a, b = np.meshgrid(turn, rise, indexing="ij")
    ball = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], 2)
    faces = hats.grid(ball.shape[:2], True)
    row = np.arange(40) * 24
    faces += [tuple(row[::-1].tolist()), tuple((row + 23).tolist())]
    points = ball.reshape(-1, 3) * [0.075, 0.095, 0.12] + [0, 0, 1.49]
    return EYE + (points - EYE) * size, faces


def locks():
    """Hair as rays that stand 1 to 12 cm off the head, all the way down."""
    points, _ = head()
    middle = points.mean(0)
    layers = [middle + (points - middle) * k for k in (1.02, 1.2, 1.6, 2.2)]
    count = len(points)
    edges = [(i, i + count) for i in range(3 * count)]
    down = [(i, i + 1) for i in range(4 * count - 1) if (i + 1) % 24]
    return np.concatenate(layers), np.array(edges + down)


@pytest.mark.parametrize("kind", hats.KINDS)
def test_a_hat_goes_over_the_head_and_leaves_the_eyes_free(kind):
    points, faces = head()
    hat = hats.cut(points, faces, EYE, kind, (0.1, 0.1, 0.1))
    a, _ = hats.crossings(points, hats.edges_of(faces), hat)
    assert len(a) == 0
    crown = hat.parts["crown"][0]
    assert points[:, 2].max() < crown[:, 2].max() < points[:, 2].max() + 0.03
    way = np.array([[0, -np.cos(0.17), np.sin(0.17)]])
    for some, corners in hat.parts.values():
        far = hats.distance(some, hats.triangles(corners), EYE[None], way)
        assert np.isinf(far).all()


@pytest.mark.parametrize("kind", hats.KINDS)
def test_any_hair_goes_under_the_hat_and_comes_out_below(kind):
    points, faces = head()
    hat = hats.cut(points, faces, EYE, kind, (0.1, 0.1, 0.1))
    hair, edges = locks()
    assert len(hats.crossings(hair, edges, hat)[0]) > 100
    pressed = hat.press(hair, edges)
    assert len(hats.crossings(pressed, edges, hat)[0]) == 0
    low = hair[:, 2] < 1.39
    assert np.linalg.norm(pressed - hair, axis=1)[low].min() == pytest.approx(0)


@pytest.mark.parametrize("kind", hats.KINDS)
def test_the_crown_and_the_brim_face_outwards_and_up(kind):
    points, faces = head()
    hat = hats.cut(points, faces, EYE, kind, (0.1, 0.1, 0.1))
    for name in ("crown", "brim"):
        some, corners = hat.parts[name]
        a, b, c, d = (some[[f[i] for f in corners]] for i in range(4))
        normal = np.cross(c - a, d - b)
        out = (a + c) / 2 - hat.middle if name == "crown" else hat.axes[2]
        large = np.linalg.norm(normal, axis=1) > 1e-7
        assert ((normal * out).sum(1)[large] > 0).all()


def test_a_child_gets_a_smaller_brim():
    wide = []
    for size in (1.0, 0.8):
        points, faces = head(size)
        hat = hats.cut(points, faces, EYE, "sun", (0.1, 0.1, 0.1))
        rim, brim = hat.parts["crown"][0], hat.parts["brim"][0]
        wide.append(np.ptp(brim[:, 0]) - np.ptp(rim[:, 0]))
    assert wide[1] < 0.85 * wide[0]


def test_looks_stay_the_same_and_only_wearers_get_a_hat():
    rows = [{"id": str(i), "age": "30", "sex": "fm"[i % 2]} for i in range(200)]
    looks = [hats.look(r) for r in rows]
    assert looks == [hats.look(r) for r in rows]
    assert {k for k, _ in looks} == set(hats.KINDS)
    assert len({c for _, c in looks}) > 190
    points, faces = head()
    assert hats.worn(rows[0] | {"hat": "False"}, points, faces, EYE) is None
    assert hats.worn(rows[0] | {"hat": "True"}, points, faces, EYE)
