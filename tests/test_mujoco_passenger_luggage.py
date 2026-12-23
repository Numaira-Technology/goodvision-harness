import importlib
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(SOURCE))
luggage = importlib.import_module("passenger_luggage")
build = importlib.import_module("luggage_build")
shape = importlib.import_module("luggage_shape")

SPECS = luggage.SPECS
IATA_CABIN = (0.25, 0.45, 0.56)  # Depth, width, height with wheels and handles.
CHECKED = 1.58  # Sum of the three sides.


def volume(points, faces):
    """Signed volume; negative if the faces point inwards."""
    a, b, c, d = (points[faces[:, i]] for i in range(4))
    return float((np.cross(a, b) * c + np.cross(a, c) * d).sum() / 6)


def open_edges(faces):
    """Edges that are not walked once in each direction."""
    walked = Counter()
    for face in faces.tolist():
        for a, b in zip(face, face[1:] + face[:1], strict=True):
            if a != b:
                walked[a, b] += 1
    return [e for e, n in walked.items() if n != 1 or walked[e[::-1]] != 1]


STRAIGHT = np.array([[0, 0, z] for z in np.linspace(0, 1, 5)])
SIDE = np.tile((1.0, 0, 0), (5, 1))


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (shape.moulded((0.2, 0.3, 0.5), 0.05, 0.03)[:2], None),
        (shape.pebble((0.2, 0.3, 0.5), power=40, count=64), 0.03),
        (shape.turned([(1, 0), (1, 2)], count=200), 2 * np.pi),
        (shape.tube(STRAIGHT, SIDE, shape.oval(0.2, 0.1, count=80)), 0.005 * np.pi),
        (shape.tube(STRAIGHT, SIDE, build.band(0.2, 0.1)), 0.02),
    ],
    ids=["moulded", "pebble", "turned", "tube", "band"],
)
def test_parts_are_closed_and_face_outwards(part, expected):
    points, faces = part
    assert open_edges(faces) == []
    assert volume(points, faces) > 0
    if expected:
        assert volume(points, faces) == pytest.approx(expected, rel=0.03)


def test_a_path_around_a_case_closes_and_faces_outwards():
    path, normals = build.loop(SPECS["hard20"], 0.0)
    points, faces = shape.tube(path, normals, build.band(0.02, 0.004), closed=True)
    assert open_edges(faces) == []
    assert volume(points, faces) > 0
    step = np.linalg.norm(np.roll(path, -1, 0) - path, axis=1)
    assert step.max() < 0.02


def test_a_shell_has_the_size_it_was_asked_for():
    size = (0.23, 0.35, 0.515)
    skin = shape.moulded(size, 0.05, 0.03)
    np.testing.assert_allclose(np.ptp(skin.points, axis=0), size, atol=1e-6)
    with pytest.raises(ValueError, match="do not fit"):
        shape.moulded(size, 0.02, 0.03)


def test_grooves_lie_where_they_are_asked_for():
    at = np.array([-0.02, -0.01, 0, 0.01, 0.02, 0.05])
    depth = shape.groove(at, 0.02, 3, 0.008)
    np.testing.assert_allclose(depth, [1, 0, 1, 0, 1, 0], atol=1e-9)
    assert shape.groove(np.zeros(1), 0.02, 3, 0.008, past=np.array([0.01])) == 0


@pytest.mark.parametrize("name", SPECS)
def test_every_piece_may_fly(name):
    spec = SPECS[name]
    assert spec.source.startswith("https://")
    if name in ("hard24", "trunk28"):
        assert sum(spec.size) <= CHECKED
    else:
        over = np.subtract(sorted(spec.size), sorted(IATA_CABIN))
        # The published two-wheeled 22 inch case is 2 cm taller than the guideline.
        assert over.max() <= (0.025 if name == "soft20" else 0)


@pytest.mark.parametrize("name", [n for n, s in SPECS.items() if s.wheel])
def test_wheels_and_rails_fit_their_case(name):
    spec = SPECS[name]
    assert spec.bottom > 0.02
    assert spec.rails + 0.05 < spec.body[1]
    assert spec.reach > spec.size[2] + 0.2
    depth, width = spec.castor
    assert depth + spec.wheel / 2 <= spec.size[0] / 2 + 0.001
    assert width < spec.body[1] / 2


@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        ({}, None),
        # The first shells bulged past their published depth by 9 mm.
        ({"high": (0.124, 0.185, 0.56)}, "depth"),
        ({"high": (0.115, 0.150, 0.56)}, "width"),
        ({"high": (0.115, 0.185, 0.60)}, "height"),
        ({"low": (-0.115, -0.185, 0.004)}, "above the floor"),
        ({"wheels": [0, 0, 0, 0.003]}, "wheels"),
        ({"bar": 0.90}, "handle"),
    ],
    ids=["sound", "deep", "narrow", "tall", "floating", "one wheel up", "short"],
)
def test_a_wrong_size_is_named(spoil, named):
    spec = SPECS["hard20"]
    half = np.array(spec.size) / 2
    sound = {"low": (-half[0], -half[1], 0), "high": (half[0], half[1], spec.size[2])}
    sound |= {"wheels": [0.0] * 4, "bar": spec.reach} | spoil
    bad = luggage.misfits(
        spec,
        *map(np.array, (sound["low"], sound["high"], sound["wheels"])),
        sound["bar"],
    )
    assert bool(bad) == bool(named), bad
    assert named is None or any(named in reason for reason in bad)


BLENDER, KIT = os.environ.get("BLENDER"), os.environ.get("LUGGAGE")


@pytest.mark.skipif(not (BLENDER and KIT), reason="Set BLENDER and LUGGAGE (the kit)")
def test_the_built_kit_has_the_published_sizes():
    command = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"]
    command += ["--python", str(SOURCE / "passenger_luggage.py"), "--", "check", KIT]
    done = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", timeout=120
    )
    assert done.returncode == 0, done.stdout[-800:]
    assert done.stdout.count("PASS") == len(SPECS)
