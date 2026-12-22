import os
import runpy
import subprocess
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
scan = runpy.run_path(str(SOURCE / "passenger_scan.py"))


def test_scan_influences():
    points = np.random.default_rng(25).uniform(
        [-0.25, -0.3, 0], [0.25, 0.2, 1.7], (50000, 3)
    )
    weights = scan["reading_weights"](points)
    all_weights = np.array(list(weights.values()))
    assert all_weights.min() >= 0
    np.testing.assert_allclose(all_weights.sum(axis=0), 1)
    assert np.all(weights["feet"][points[:, 2] < 0.07] == 1)
    assert np.all(weights["head"][points[:, 2] > 1.45] == 1)
    assert np.all(
        weights["forearm"][
            (points[:, 0] < -0.02)
            & (points[:, 1] < -0.20)
            & (abs(points[:, 2] - 1.15) < 0.05)
        ]
        == 1
    )


@pytest.mark.parametrize(
    "param", [{"turn": 23}, {"raise_arm": -1}, {"bend": 45}, {"bend": float("nan")}]
)
def test_reject_unvalidated_poses(param):
    with pytest.raises(ValueError, match="Standing pose"):
        scan["reading_pose"](None, **param)


CHECK = """
import os,sys,bpy
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[-1])
from passenger_scan import replace_reader,key_reading_checks
scene=bpy.context.scene
obj,rig=replace_reader(Path(os.environ["HSR_READER"]),bind=True)
assert scene.objects["Traveller"].hide_render
parts=scene.objects["Traveller"].users_collection[0].objects
for part in parts:
    if part.name.startswith(("Traveller","Hand_","Phone")):
        assert part.hide_render,part.name
assert not obj.hide_render
handles=[o for o in parts if o.name.split(".")[0]=="Handle"]
assert len(handles)==1 and not handles[0].hide_render
key_reading_checks(scene,rig)
def mesh(frame):
    scene.frame_set(frame)
    ob=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([v.co[:] for v in ob.data.vertices])
v=mesh(1)
assert len(v)>40000
shoe=v[:,2]<.055
screen=v[:,1]<-.22
assert shoe.sum()>100 and screen.sum()>10
for f in (22,39,62,80,105,125):
    delta=mesh(f)-v
    assert np.abs(delta[shoe]).max()<1e-5
    if f==22: assert np.max(abs(delta[v[:,2]>1.5,0]))>.02
    elif f==62: assert delta[screen,2].mean()>.04
    elif f==105: assert delta[v[:,2]>.95,2].mean()<-.01
    else: assert np.abs(delta).max()<1e-5
from passenger_scan import place_carry_on,hide_reader
from mathutils import Vector
case=hide_reader(scene.objects["Traveller"])
grip=Vector((.3,.4,1.1))
scale=place_carry_on(case,grip,.3,yaw=-.21,tilt=.28)
bpy.context.view_layer.update()
assert .85<scale<1.3
assert (handles[0].matrix_world.translation-grip).length<1e-5
wheels=[o for o in case if o.name.startswith("Tyre")]
bottom=min((o.matrix_world@v.co).z for o in wheels for v in o.data.vertices)
assert abs(bottom-.3)<1e-5
print("scan poses OK")
"""


def test_blender_scan(tmp_path):
    if not os.getenv("HSR_READER") or not os.getenv("F_PHONE"):
        pytest.skip(
            "Set HSR_READER to the 052 scan directory and F_PHONE to F-phone.blend"
        )
    script = tmp_path / "check.py"
    script.write_text(CHECK)
    result = subprocess.run(
        [
            os.getenv("BLENDER", "blender"),
            "-b",
            os.environ["F_PHONE"],
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "-P",
            str(script),
            "--",
            str(SOURCE),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and "scan poses OK" in result.stdout, (
        result.stdout[-1100:] + result.stderr[-1100:]
    )
