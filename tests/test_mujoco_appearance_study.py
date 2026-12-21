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


def test_offline_turntable():
    review = os.getenv("PASSENGER_REVIEW")
    if not review:
        pytest.skip(
            "Set PASSENGER_REVIEW to the local index.html from passenger_assets"
        )
    from playwright.sync_api import sync_playwright

    with sync_playwright() as api:
        browser = api.chromium.launch(channel=os.getenv("CHROME_CHANNEL", "chrome"))
        page = browser.new_page(offline=True, viewport={"width": 1380, "height": 870})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(Path(review).resolve(strict=True).as_uri())
        page.wait_for_function("window.ready")
        for button in page.locator("#gallery button").all():
            button.click()
            page.wait_for_function(
                "document.querySelector('figure img').naturalWidth>0"
            )
        if page.locator("#modes button").count():
            page.get_by_role("button", name="旋转 3D 模型").click()
        assert page.locator("canvas").is_visible()
        for label in ["男旅客", "背面", "女旅客", "侧面", "双人", "全身", "转头检查"]:
            page.get_by_role("button", name=label, exact=True).click()
        stats = page.evaluate("""() => {
            draw(2.2)
            return cast.map(a=>{
                let lo=Infinity,hi=-Infinity,pinned=0, moved=0
                const point=V()
                const unique=new Map(a.d.tri.flat().map((v,i)=>[v,i]))
                for(const [j,k] of unique){
                    const v=a.d.bind_xyz[j]
                    lo=Math.min(lo,v[2])
                    hi=Math.max(hi,v[2])
                    a.mesh.getVertexPosition(k,point)
                    const error=point.distanceTo(V(...v))
                    if(v[2]<.45)pinned=Math.max(pinned,error)
                    if(v[2]>1.5)moved=Math.max(moved,error)
                }
                return {lo,hi,pinned,moved,texture:a.mesh.material[0].map.image.width}
            })
        }""")
        browser.close()
        assert not errors
        for row, height in zip(stats, [1.64, 1.78], strict=True):
            assert row["lo"] == pytest.approx(0, abs=0.001)
            assert row["hi"] == pytest.approx(height, abs=0.002)
            assert row["texture"] >= 2048
            assert row["pinned"] < 0.001
            assert 0.01 < row["moved"] < 0.2
