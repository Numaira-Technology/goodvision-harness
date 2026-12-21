"""Check the saved, reopenable Blender asset, not an in-memory preview."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

CHECK = """
import bmesh
import bpy
import numpy as np
expected = {"chinese-woman-in-casual-clothes": 1.64, "realistic-young-asian-man": 1.78}
for name, height in expected.items():
    obj = bpy.data.objects[name]
    mesh = obj.data
    assert abs(obj.dimensions.z - height) < 0.002, name
    assert abs(min((obj.matrix_world @ v.co).z for v in mesh.vertices)) < 0.001
    edit = bmesh.new()
    edit.from_mesh(mesh)
    assert not any(edge.is_boundary for edge in edit.edges), name
    edit.free()
    assert any(child.type == 'CURVE' and child.data.splines for child in obj.children)
    for layer in ('Clothes', 'Portrait'):
        weights = np.array([v.value for v in mesh.attributes[layer+' mix'].data])
        assert 0 <= weights.min() < 0.01 and 0.99 < weights.max() <= 1
        assert np.isfinite([loop.uv[:] for loop in mesh.uv_layers[layer].data]).all()
    nodes = mesh.materials[0].node_tree.nodes
    images = [node.image for node in nodes if node.type == 'TEX_IMAGE']
    assert {'textile.png', 'portrait.png'} <= {im.name for im in images}
    assert all(image.packed_file and min(image.size) > 0 for image in images)
print('Passenger materials OK')
"""


def test_reopen_passengers():
    asset = os.getenv("PASSENGER_BLEND")
    if not asset:
        pytest.skip("Set PASSENGER_BLEND to appearance_study.py --save output")
    blender = os.getenv("BLENDER") or shutil.which("blender")
    assert blender, "Set BLENDER to the executable used for the look development"
    result = subprocess.run(
        [
            blender,
            "--background",
            "--disable-autoexec",
            str(Path(asset).resolve(strict=True)),
            "--python-exit-code",
            "1",
            "--python-expr",
            CHECK,
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert "Passenger materials OK" in result.stdout
