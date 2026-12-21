"""Check the same mesh samples in a real browser and in headless Blender."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest


def test_airport_passenger_replay(tmp_path, monkeypatch):
    if not all(
        os.getenv(variable)
        for variable in ("PASSENGER_REVIEW", "PASSENGER_WORLD", "BLENDER")
    ):
        pytest.skip("Set PASSENGER_REVIEW, PASSENGER_WORLD and BLENDER to test replay")
    from playwright.sync_api import sync_playwright

    folder = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
    monkeypatch.syspath_prepend(str(folder))
    import passenger_route as route

    stage = route.world.open_world(Path(os.environ["PASSENGER_WORLD"]))
    cameras, fovy = route.camera_samples(stage, [0, 13, 30])
    assert cameras[-1, 1, 3] - cameras[0, 1, 3] == pytest.approx(30, abs=0.1)
    assert np.allclose(cameras[:, 2, 3], 0.66, atol=0.06)
    with pytest.raises(ValueError, match="camera times"):
        route.camera_samples(stage, [31])
    with sync_playwright() as api:
        browser = api.chromium.launch(channel=os.getenv("CHROME_CHANNEL", "chrome"))
        page = browser.new_page(offline=True)
        page.goto(Path(os.environ["PASSENGER_REVIEW"]).resolve().as_uri())
        page.wait_for_function("window.ready")
        (tmp_path / "cast.json").write_text(page.evaluate("JSON.stringify(clips)"))
        names = page.evaluate("Object.keys(clips)")
        placement = [[-79.2, 53.45, 0, 0.45], [-76.94, 53, 0, -0.35]]
        frames = page.evaluate(
            """place => [0,2,7].map(t=>cast.map((a,i)=>{
            a.sample(0)
            if(t)lookAround(a,t,i ? -1 : 1)
            a.group.position.fromArray(place[i])
            a.group.rotation.z=place[i][3]
            a.group.updateMatrixWorld(true)
            const tri=a.d.tri.flat()
            return {
                bones:a.mesh.skeleton.bones.map(b=>[...b.position.toArray(),...b.quaternion.toArray()]),
                vertices:[0,1,2].map(j=>a.mesh.localToWorld(a.mesh.getVertexPosition(tri.indexOf(j),V())).toArray())
            }
        }))""",
            placement,
        )
        browser.close()
    np.savez(
        tmp_path / "take.npz",
        fps=25,
        names=names,
        styles=names,
        kinds=["none"] * 2,
        placement=[placement] * 3,
        motion=[[person["bones"] for person in frame] for frame in frames],
        camera=cameras,
        fovy=fovy,
        events="[]",
        props=np.zeros((3, 2, 7)),
    )
    subprocess.run(
        [
            os.environ["BLENDER"],
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "-P",
            str(folder / "passenger_replay.py"),
            "--",
            str(tmp_path),
            "--check-only",
        ],
        check=True,
    )
    for j, frame in enumerate(frames):
        result = json.loads((tmp_path / f"cycles/{j:04}.json").read_text())
        np.testing.assert_allclose(result["camera"], cameras[j], atol=1e-5)
        for name, person in zip(names, frame, strict=True):
            np.testing.assert_allclose(
                result["actors"][name]["vertices"], person["vertices"], atol=1e-5
            )
