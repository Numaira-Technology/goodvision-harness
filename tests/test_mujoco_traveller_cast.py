"""Render-independent checks and an opt-in Blender integration test for local assets."""

import os
import runpy
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
CAST = runpy.run_path(str(SOURCE / "traveller_cast.py"))["CAST"]


def test_cast():
    assert list(CAST) == list("ABCD")
    assert len({entry.costume for entry in CAST.values()}) == 4
    assert len({entry.height for entry in CAST.values()}) == 4
    for look in CAST.values():
        assert 1.4 < look.height < 2
        assert len(look.costume) in (2, 3)
        assert all(0 <= m <= 1 for m in look[1:6])


CHECK = """
import bpy
import bmesh
import sys
import math
sys.path.insert(0,sys.argv[-1])
from traveller_cast import CAST,points,point_bone
from mathutils.bvhtree import BVHTree

def surface(obj):
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    verts=[ev.matrix_world@v.co for v in ev.data.vertices]
    return BVHTree.FromPolygons(verts,
                                [p.vertices[:] for p in ev.data.polygons])

def gaps(source,target,predicate):
    graph=bpy.context.evaluated_depsgraph_get()
    ev=target.evaluated_get(graph)
    mesh=ev.to_mesh()
    bvh=BVHTree.FromPolygons([ev.matrix_world@v.co for v in mesh.vertices],
                             [p.vertices[:] for p in mesh.polygons])
    ev.to_mesh_clear()
    result=[]
    for v in points(source):
        if predicate(*v):
            p,n,_,distance=bvh.find_nearest(v)
            result.append(math.copysign(distance,(v-p).dot(n)))
    return sorted(result)

def check_straps(col,body,top):
    # Limit the bend in this fitted pose. The first grip seated all fingertips
    # but made a 69 degree angle in the arm silhouette.
    bones=body.find_armature().pose.bones
    wrist=bones["hand_l"].head
    bend=(wrist-bones["lowerarm_l"].head).angle(bones["middle_01_l"].head-wrist)
    assert math.degrees(bend)<55, "Bring the wrist back toward the chest"

    skin,shirt=surface(body),surface(top)
    for side in ("R","L"):
        strap=col.objects["Webbing "+side]
        pad=surface(strap)
        assert not skin.overlap(pad), (side,"Move the strap clear of the skin")
        assert not shirt.overlap(pad), (side,"Fit the pad over the polo")
        shoulder=[shirt.find_nearest(p)[3] for p in points(strap) if p.z>1.45]
        assert min(shoulder)<.003, (side,"Rest the pad on the shoulder")
    # An aggregate distance allowed one finger to touch while the other
    # three hovered up to 55 mm away when viewed from the side.
    left=surface(col.objects["Webbing L"])
    posed=body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    tips={body.vertex_groups[d+"_03_l"].index: d
          for d in ("thumb","index","middle","ring","pinky")}
    nearest={name:math.inf for name in tips.values()}
    for vert in posed.data.vertices:
        for g in vert.groups:
            if g.group in tips and g.weight>.5:
                name=tips[g.group]
                p=posed.matrix_world@vert.co
                nearest[name]=min(nearest[name],left.find_nearest(p)[3])
    assert max(nearest.values())<.001, ("Seat all five fingertips on the strap",nearest)
    contact=gaps(body,col.objects["Webbing L"],
                 lambda x,y,z: .083<x<.23 and y<-.08 and 1.30<z<1.46)
    assert -.004<contact[0]<.003 and contact[50]<.004

def check_groom(col,k,rig):
    from mathutils import Matrix
    scalp=col.objects[k+".hair"]
    # Loose cards over the skull are conspicuous when seen edge-on.
    mesh=bmesh.new()
    mesh.from_mesh(scalp.data)
    stack=[next(iter(mesh.verts))]
    seen=set(stack)
    while stack:
        v=stack.pop()
        for e in v.link_edges:
            u=e.other_vert(v)
            if u not in seen:
                seen.add(u)
                stack.append(u)
    assert len(seen)==len(mesh.verts), (k,"Remove loose cards from the scalp")
    mesh.free()
    locks=col.objects[k+".locks"]
    hair=col.objects[k+".fibres"]
    assert locks.find_armature()==rig and hair.parent==locks
    assert hair.type=="CURVES" and not hair.hide_render
    bone=rig.pose.bones["head"]
    rest=bone.matrix_basis.copy()

    def sample():
        bpy.context.view_layer.update()
        graph=bpy.context.evaluated_depsgraph_get()
        guides=locks.evaluated_get(graph)
        drawn=hair.evaluated_get(graph)
        # Keep the geometry set alive while reading the evaluated curves.
        geometry=drawn.evaluated_geometry()
        strands=geometry.curves
        verts=guides.data.vertices
        count=len(verts)
        assert count and strands and len(strands.points)==count
        assert len(strands.curves)==count-len(guides.data.edges)>15000
        wanted=locks.data.attributes["Fibre radius"].data
        radii=strands.attributes["radius"].data
        result=[]
        for i in range(0,count,max(1,count//500)):
            p=drawn.matrix_world@strands.points[i].position
            assert (p-guides.matrix_world@verts[i].co).length<1e-5, (
                k,i,"Read the deformed guides of this passenger")
            r=radii[i].value
            assert 0<r<.00008 and abs(r-wanted[i].value)<1e-7, (
                k,i,"Link Fibre radius to Set Curve Radius")
            result.append(p)
        return result,rig.matrix_world@bone.matrix

    before,old=sample()
    try:
        bone.matrix_basis=rest@Matrix.Rotation(.35,4,"X")
        after,new=sample()
    finally:
        bone.matrix_basis=rest
        bpy.context.view_layer.update()
    turn=new@old.inverted()
    assert max((a-b).length for a,b in zip(before,after))>.02, (
        k,"Bind the locks to the head bone")
    assert max((turn@a-b).length for a,b in zip(before,after))<1e-4, (
        k,"Give every lock vertex full head weight")

hybrid=bpy.data.collections.get("F traveller")
for k,look in CAST.items():
    if hybrid and k=="A":
        armature=hybrid.objects["Traveller.surface"].find_armature()
        assert armature==hybrid.objects["Traveller"]
        assert any(o.instance_collection==hybrid and not o.hide_render
                   for o in bpy.context.scene.objects)
        continue
    col=bpy.data.collections["Passenger "+k]
    bpy.context.scene.collection.children.link(col)
    bpy.context.view_layer.update()
    rig=col.objects[k+'.rig']
    assert rig.type=='ARMATURE'
    assert col.objects[k+'.accessories'].children
    body=col.objects[k+'.skin']
    assert body.active_material_index==0
    by_name={o.get('asset'):o for o in col.objects if o.get('asset')}
    assert set(look.costume)<=set(by_name)
    floor=min(v.z for v in points(by_name[look.costume[-1]]))
    top=max(v.z for v in points(body)+points(col.objects[k+'.hair']))
    print(k,'floor',floor,'top',top,flush=True)
    assert abs(floor)<.003 and abs(top-look.height)<.012
    for o in [body,*(by_name[name] for name in look.costume)]:
        label='Portrait' if o==body else 'Fabric'
        assert o.parent==rig and o.data.uv_layers.get(label)
        assert all(math.isfinite(x) for v in o.data.uv_layers[label].data for x in v.uv)
        alpha=[v.value for v in o.data.attributes[label+' mix'].data]
        assert 0<=min(alpha)<.03 and .35<max(alpha)<=1
        nodes=o.active_material.node_tree.nodes
        images=[n.image for n in nodes if n.type=='TEX_IMAGE' and n.image]
        prefix='faces.png' if o==body else 'fabric.png'
        assert any(i.name.startswith(prefix) for i in images)
        assert all(i.packed_file for i in images)
    top=by_name[look.costume[-2]]
    if k=="C":
        folded=top.data.shape_keys.key_blocks["Pullover folds"]
        assert folded.value==1
        relief=[(p.co-v.co).length for p,v in zip(folded.data,top.data.vertices)]
        assert sum(d>.003 for d in relief)>100 and max(relief)<.045
        assert top.data.uv_layers["Fabric strip"]
        assert any(m.type=="SOLIDIFY" and .002<m.thickness<.005 for m in top.modifiers)
        shell=bmesh.new()
        shell.from_mesh(top.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
        assert all(e.is_manifold for e in shell.edges), "Close cuffs, hem and collar"
        shell.free()
        # Stop the portrait background from landing on the side of the neck.
        portrait=body.data.attributes["Portrait mix"].data
        assert not any(w.value>.001 and (body.matrix_world@v.co).z<1.323
                       for w,v in zip(portrait,body.data.vertices))
        ev=body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        hits=surface(body).overlap(surface(top))
        contacts=[ev.matrix_world@ev.data.polygons[i].center for i,_ in hits]
        assert not any(p.x<-.14 and .55<p.z<.80 for p in contacts), (
            "Move the right forearm clear of the long sweater hem"
        )
        # Both hands are visible on the fitting plate over the burgundy hem.
        # Neither should remain on the garment when the rig raises an arm.
        fabric=top.data.uv_layers["Fabric"].data
        weights=top.data.attributes["Fabric mix"].data
        for side in (-1,1):
            hem=[weights[l.vertex_index].value for l in top.data.loops
                 for u,v in [fabric[l.index].uv]
                 if .14<side*(4*u-2.5)<.25 and .36<v<.46]
            assert hem and max(hem)<.01, "Mask the hands on the sweater plate"
    if k=="B":
        shoes=by_name[look.costume[-1]]
        pants=by_name[look.costume[0]]
        assert max(v.z for v in points(shoes)) > min(v.z for v in points(pants))+.01
        assert not surface(shoes).overlap(surface(pants)), "Fit socks inside cuffs"
        check_straps(col,body,top)
        if hybrid:
            back=gaps(top,col.objects["Backpack"],lambda x,y,z: abs(x)<.12
                      and y>.055 and 1<z<1.38)
            assert -.004<back[0]<.003 and back[10]<.005
    if k=="D":
        knot=surface(col.objects["Scarf knot"])
        shirt=surface(top)
        assert knot.overlap(surface(col.objects["Scarf band"]))
        tails=[]
        for side in ("over","under"):
            tail=col.objects["Scarf "+side+" tail"]
            assert any(m.type=="SOLIDIFY" and 0<m.thickness<.002
                       for m in tail.modifiers), "Use thin cloth for the scarf tails"
            cloth=surface(tail)
            assert knot.overlap(cloth), "Tuck the loose end into the knot"
            assert not shirt.overlap(cloth), "Keep the scarf tails above the blouse"
            tails.append(cloth)
        assert not tails[0].overlap(tails[1]), "Separate the tails below the knot"
    if k!="A":
        check_groom(col,k,rig)
    before=points(top)
    point_bone(rig,'upperarm_l',(.99,-.2,.05))
    after=points(top)
    assert len(before)==len(after)
    assert max((a-b).length for a,b in zip(before,after))>.06
    bpy.context.scene.collection.children.unlink(col)
print('Four rigs OK')
"""


def test_packed_cast(tmp_path):
    file = os.getenv("CAST_BLEND")
    if not file:
        pytest.skip("Set CAST_BLEND to the saved comparison scene")
    # Blender echoes failed --python-expr scripts, burying the traceback.
    check = tmp_path / "check.py"
    check.write_text(CHECK, encoding="utf-8")
    result = subprocess.run(
        [
            os.getenv("BLENDER", "blender"),
            "-b",
            file,
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(check),
            "--",
            str(SOURCE),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert result.returncode == 0 and "Four rigs OK" in result.stdout, result.stdout[
        -1500:
    ]
