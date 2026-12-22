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


PORTRAIT = """
import bpy,os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[-1])
from passenger_portrait import fit_portrait,key_checks,HEAD_PIECES
s=bpy.context.scene
head,rig=fit_portrait(Path(os.environ["HSR_READER"]))
assert head.find_armature()==rig and not head.hide_render
assert all(s.objects[n].hide_render for n in HEAD_PIECES)
assert s.objects["Traveller.fibres"].hide_render
assert s.objects["Traveller.lashes"].hide_render
assert len(head.data.vertices)>1000 and head.data.uv_layers.active
assert all(abs(sum(g.weight for g in v.groups)-1)<1e-5 for v in head.data.vertices)
key_checks(s,rig)
def pose(frame):
    s.frame_set(frame)
    obj=head.evaluated_get(bpy.context.evaluated_depsgraph_get())
    peak=max(obj.data.vertices,key=lambda v:v.co.z)
    return [s.objects[n].matrix_world.translation.copy()
            for n in ("Phone","Traveller.shoe_l","Traveller.shoe_r")]+[peak.co.copy()]
rest=pose(1)
for frame in (10,28):
    assert (pose(frame)[3]-rest[3]).length>.001
assert pose(49)[0].z-rest[0].z>.04
for frame,side in ((73,1),(97,2)):
    points=pose(frame)
    assert points[side].z-rest[side].z>.008
    assert (points[3-side]-rest[3-side]).length<1e-4
assert all((a-b).length<1e-4 for a,b in zip(rest,pose(109)))
print("scan poses OK")
"""


CLOTHES = r"""
import os
import sys
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0, sys.argv[-1])
from passenger_outfit import fit_outfit
from passenger_portrait import key_checks

from passenger_groom import groom_reader, reader_strands

wardrobe = None if casual else Path(os.environ["F_WARDROBE"])
top, pants, rig = fit_outfit(
    Path(os.environ["HSR_READER"]), wardrobe, separate_phone=grip
)
guides = groom_reader(top,rig)
assert guides.find_armature()==rig
assert any(o.type=="CURVES" and not o.hide_render for o in guides.children)
expected=reader_strands()
assert len(guides.data.edges)==expected.shape[0]*(expected.shape[1]-1)
r=guides.data.attributes["Fibre radius"]
assert all(x.value>0 for x in r.data)
try:
    groom_reader(top,rig)
except ValueError as error:
    assert "already groomed" in str(error)
else:
    raise AssertionError("Duplicate groom accepted")
scene = bpy.context.scene
key_checks(scene, rig)

def coords(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    co = np.empty(len(ev.data.vertices) * 3, np.float32)
    ev.data.vertices.foreach_get("co", co)
    v=co.reshape(-1, 3).astype(float)
    if obj==pants:
        trans=np.array(rig.matrix_world.inverted()@ev.matrix_world)
        v=v@trans[:3,:3].T+trans[:3,3]
    return v


shell = scene.objects["Traveller.sleeve" if grip else "Traveller.handset"]
guarded = scene.objects["Traveller.inset"] if casual else pants
for obj in (top, shell, guides, guarded):
    assert obj.find_armature() == rig and not obj.hide_render
    assert all(abs(sum(g.weight for g in v.groups)-1)<1e-5
               for v in obj.data.vertices)
for obj in (top, pants):
    assert obj.find_armature()==rig and not obj.hide_render
    assert len(obj.data.polygons)>1000 and obj.data.uv_layers.active
assert casual == (pants==scene.objects["Traveller.surface"])
if casual:
    assert scene.objects["Traveller.inset"].find_armature()==rig
    assert pants.data.shape_keys
else:
    assert scene.objects["Traveller.surface"].hide_render
assert scene.objects["Traveller.fibres"].hide_render
for name in ("Hand_l", "Phone"):
    assert scene.objects[name].hide_render != grip, name
assert not scene.objects["Hand_r"].hide_render

def pose(frame):
    scene.frame_set(frame)
    return coords(top),coords(pants),coords(shell)

def strands(frame):
    scene.frame_set(frame)
    return coords(guides).reshape(expected.shape)
np.testing.assert_allclose(strands(1),expected,atol=1e-5)
for f in (10,28):
    roots=strands(f)[:,0]-expected[:,0]
    assert np.median(np.linalg.norm(roots,axis=1))>.005
np.testing.assert_allclose(strands(109),expected,atol=1e-5)

t,p,h = pose(1)
head = t[:,2]>1.48
phone = (t[:,1]<-.23)&(t[:,2]>1.05)&(t[:,0]>-.05)
left = (p[:,2]<.145)&(p[:,0]>0)
right = (p[:,2]<.145)&(p[:,0]<-.052)
for mask in (head, left, right):
    assert mask.sum()>10
for f in (10,28):
    assert np.median(np.linalg.norm((pose(f)[0]-t)[head],axis=1))>.005
a,_,b=pose(49)
assert (b-h)[:,2].mean()>.005
if grip:
    assert not phone.any() and "Traveller.handset" not in scene.objects
    hand = scene.objects["Hand_l"]
    prop = scene.objects["Phone"]
    for obj in (hand, prop):
        assert obj.parent == rig and obj.parent_bone == "hand_l"
    def transform(obj, frame):
        scene.frame_set(frame)
        # Measure in rig-local metres. Inverting a scaled hand matrix far
        # from the world origin in float32 amplifies translation errors.
        return np.linalg.solve(np.array(rig.matrix_world,float),
                               np.array(obj.matrix_world,float))
    palm = transform(hand, 1)
    start = transform(prop, 1)
    cuff = h[:,1] < -.22
    elbow = h[:,1] > .01
    assert cuff.sum()>100 and elbow.sum()>100
    assert transform(prop,49)[2,3] - start[2,3] > .04
    for f in (10,28,39,49,55,73,97,109):
        _,_,vertices = pose(f)
        delta = transform(hand, f) @ np.linalg.inv(palm)
        np.testing.assert_allclose(transform(prop, f),delta @ start,atol=1e-5)
        np.testing.assert_allclose(vertices[cuff],h[cuff]@delta[:3,:3].T+delta[:3,3],atol=1e-5)
        np.testing.assert_allclose(vertices[elbow],h[elbow],atol=1e-5)
else:
    assert phone.sum() > 10
    assert (a-t)[phone,2].mean()>.005
for f,lift,planted in ((73,left,right),(97,right,left)):
    delta=pose(f)[1]-p
    assert delta[lift,2].mean()>.005
    assert abs(delta[planted]).max()<1e-4
for rest, end in zip((t,p,h),pose(109)):
    np.testing.assert_allclose(end,rest,atol=1e-5)
print("scan poses OK")

"""


OUTFIT = "grip = False\ncasual = False\n" + CLOTHES
GRIP = "grip = True\ncasual = True\n" + CLOTHES
CASUAL = "grip = False\ncasual = True\n" + CLOTHES


@pytest.mark.parametrize(
    "source",
    [CHECK, PORTRAIT, OUTFIT, CASUAL, GRIP],
    ids=["scan", "portrait", "outfit", "casual", "grip"],
)
def test_blender_scan(tmp_path, source):
    if not os.getenv("HSR_READER") or not os.getenv("F_PHONE"):
        pytest.skip(
            "Set HSR_READER to the 052 scan directory and F_PHONE to F-phone.blend"
        )
    if source == OUTFIT and not os.getenv("F_WARDROBE"):
        pytest.skip("Set F_WARDROBE to Passenger A.blend")
    script = tmp_path / "check.py"
    script.write_text(source)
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
