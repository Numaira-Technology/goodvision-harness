import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_fitted as fitted  # noqa: E402

MHCLO = """# A comment
name cap
obj_file cap.obj
x_scale 0 1 1.0
z_scale 0 2 1.0
y_scale 0 3 1.0
verts 0
material cap.mhmat
3
0 1 2 0.5 0.5 0.0 0.0 0.1 0.2
1 2 3 1.2 -0.1 -0.1 0.0 0.0 0.0

delete_verts
0 2 - 3
"""
BODY = np.array([[0, 0, 0], [2.0, 0, 0], [0, 3.0, 0], [0, 0, 4.0]])


@pytest.fixture
def cap(tmp_path):
    (tmp_path / "cap.mhclo").write_text(MHCLO)
    (tmp_path / "cap.obj").write_text("vt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n")
    (tmp_path / "cap.mhmat").write_text("diffuseTexture cap.png\n")
    return fitted.load(tmp_path / "cap.mhclo")


def test_offsets_grow_with_the_body_and_the_file_has_y_up(cap):
    points = cap.on(BODY, np.eye(4)).points
    assert points[0] == pytest.approx(BODY[3])
    # Up by 0.1 of 4 and to the front, which is -Y, by 0.2 of 3.
    assert points[1] == pytest.approx([1.0, -0.6, 0.4])


def test_bones_move_a_vertex_like_what_it_is_tied_to(cap):
    bones = cap.on(BODY, np.eye(4)).weights
    assert bones[1] == pytest.approx([0.5, 0.5, 0, 0])
    assert bones[2] == pytest.approx([0, 1, 0, 0])


def test_it_knows_what_it_hides_and_its_picture(cap):
    assert cap.hides.tolist() == [0, 2, 3]
    assert cap.texture.name == "cap.png"
    assert cap.faces == [(0, 1, 2)]
