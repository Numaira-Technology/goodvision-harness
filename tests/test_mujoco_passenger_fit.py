"""Check the local rig after a save/reload, across the review poses."""

import os
import runpy
import subprocess
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"


diffuse = runpy.run_path(str(SOURCE / "passenger_weights.py"))["diffuse"]


def test_carry_on_is_closed_and_fluted_on_both_faces():
    shell = runpy.run_path(str(SOURCE / "passenger_shell.py"))
    vertices, faces = shell["panels"]()
    points = np.asarray(vertices)
    quads = np.asarray(faces)
    # A single outward skin has two opposite incidences per edge.
    edges = np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()]
    code = edges @ [len(points), 1]
    assert np.unique(code).size == len(code)
    assert np.array_equal(np.sort(code), np.sort(edges @ [1, len(points)]))
    assert len(points) - len(edges) // 2 + len(faces) == 2
    # The channels are concave. Check against the nearest point on the
    # inner box, since a groove wall can face away from the box centre.
    core = np.asarray(shell["SIZE"]) / 2 - shell["RADIUS"]
    a, b, c, d = points[quads.T]
    for u, v, w in ((a, b, c), (c, d, a)):
        normal = np.cross(v - u, w - u)
        assert np.all((normal * (u - np.clip(u, -core, core))).sum(axis=1) > 0)
    x, y, z = points.T
    for side in [-1, 1]:
        mid = (z == 0) & (abs(x) < 0.12) & (y * side > 0)
        profile = side * y[mid][x[mid].argsort()]
        troughs = (
            np.flatnonzero((np.diff(profile)[:-1] < 0) & (np.diff(profile)[1:] > 0)) + 1
        )
        assert len(troughs) == 11
        assert np.all(profile[troughs + 5] - profile[troughs] > 0.003)
    np.testing.assert_allclose(np.ptp(points[:, [0, 2]], axis=0), [0.33, 0.49])


def test_mirrored_coincident_legs_do_not_mix():
    leg = np.array([[0, 0, 0], [0.1, 0, -1], [0.3, 0, -3]], dtype=float)
    left = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
    co = np.vstack([leg, leg * [-1, 1, 1]])
    weights = np.vstack([left, left[:, [1, 0, 2]]])
    out = diffuse(
        co, np.array([[0, 1], [1, 2], [3, 4], [4, 5]]), weights, np.full(6, 0.5), 5
    )
    assert not np.allclose(out, weights)
    assert np.all(out[:3, 1] == 0) and np.all(out[3:, 0] == 0)
    np.testing.assert_allclose(out[3:], out[:3][:, [1, 0, 2]])
    np.testing.assert_allclose(out.sum(axis=1), 1)


def test_pinned_ring_converges_between_pins():
    i = np.arange(8)
    co = np.c_[np.cos(i * np.pi / 4), np.sin(i * np.pi / 4), np.zeros(8)]
    a = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    weights, gain = np.c_[a, 1 - a], np.where(i % 4 == 0, 0.0, 0.5)
    out = diffuse(co, np.c_[i, (i + 1) % 8], weights, gain, 300)
    np.testing.assert_array_equal(out[[0, 4]], weights[[0, 4]])
    np.testing.assert_allclose(
        out[:, 0], [1, 0.75, 0.5, 0.25, 0, 0.25, 0.5, 0.75], atol=1e-9
    )


def test_isolated_vertex_keeps_bind_weights():
    co = np.zeros((3, 3))
    w = np.eye(3)
    out = diffuse(co, np.array([[0, 1]]), w, np.full(3, 0.5), 1)
    np.testing.assert_allclose(out, [[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])
    np.testing.assert_array_equal(w, np.eye(3))


CHECK = """
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import area_tri,barycentric_transform,intersect_point_tri_2d
import numpy as np
import sys
sys.path.insert(0,sys.argv[-1])
from passenger_fit import pose


def triangles_world(obj, graph):
    ev=obj.evaluated_get(graph)
    mesh=ev.data
    mesh.calc_loop_triangles()
    points=[ev.matrix_world@v.co for v in mesh.vertices]
    faces=[tuple(t.vertices) for t in mesh.loop_triangles]
    tree=BVHTree.FromPolygons(points,faces,all_triangles=True)
    return mesh,points,faces,tree

def check_grip(hand, handle, graph, name):
    # Vertex distances alone missed crossings at the bevel. Use the
    # rendered triangles for both the contact and the folded finger pads.
    m,points,faces,skin=triangles_world(hand,graph)
    grip=triangles_world(handle,graph)[-1]
    assert not skin.overlap(grip), (name,"Open the fingers around the carry-on grip")
    for i,j in skin.overlap(skin):
        if i<j:
            assert set(faces[i]).intersection(faces[j]), (name,"Fix knuckle folds")
    nearest={d:float("inf") for d in ("thumb","index","middle","ring","pinky")}
    groups={g.index:d for g in hand.vertex_groups for d in nearest
            if g.name.startswith(d+"_")}
    for v,p in zip(m.vertices,points,strict=True):
        hit,normal,_,dist=grip.find_nearest(p)
        assert (p-hit).dot(normal)>-1e-5, (name,"Finger inside grip")
        for g in v.groups:
            if g.group in groups and g.weight>.4:
                d=groups[g.group]
                nearest[d]=min(nearest[d],dist)
    assert max(nearest.values())<.001, (name,"Seat all five fingers",nearest)
    return np.array(points)

def check_fixation(eye,lids,phone,glass):
    # Reconstruct both sightlines from the actual UV triangles, independent
    # of the rig's aiming function. Matching vergence alone can miss the screen.
    m=eye.data
    uv=m.uv_layers["Gaze"].data
    pupil=Vector((724/1024,719/1024,0))
    local=phone.matrix_world.inverted() @ eye.matrix_world
    m.calc_loop_triangles()
    for side in range(2):
        mid=m.vertices[348+side*697].co
        # In the flat projection the nasal corner protruded past the
        # pupil. Measure both flanks, since averaging hides that defect.
        for column in (4,36):
            flank=m.vertices[side*697+column*17+8].co
            assert .0025<flank.y-mid.y<.0055, (
                side,column,"Refit the socket curvature before fitting the lids"
            )
        origin=local @ (mid+Vector((0,.012,.0012)))
        hits=[]
        for t in m.loop_triangles:
            if t.vertices[0]//697!=side:continue
            u=[uv[i].uv.to_3d() for i in t.loops]
            if area_tri(*u)<1e-12:continue
            if intersect_point_tri_2d(pupil.xy,*(p.xy for p in u)):
                xyz=[m.vertices[i].co for i in t.vertices]
                hits.append(barycentric_transform(pupil,*u,*xyz))
        assert hits and all((p-hits[0]).length<1e-5 for p in hits),side
        # Aiming at the display is necessary but the original phone was
        # so low that both pupils sat within 1 mm of the lower eyelid.
        # Interpolate at each pupil's x since the eyes converge.
        rim=sorted((m.vertices[i].co.x,m.vertices[i].co.z)
                   for i in range(side*697+16,(side+1)*697,17))
        hit=hits[0]
        gap=hit.z-np.interp(hit.x,*zip(*rim))
        assert gap>.0017, (side,gap,"Raise the phone or adjust the neck pitch")
        upper=sorted((v.co.x,v.co.z)
                     for v in lids.data.vertices[:][side*779+18:(side+1)*779:19])
        margin=np.interp(hit.x,*zip(*upper))-hit.z
        assert .0032<margin<.0044, (side,margin,"Refit the upper eyelid")
        ok,point,_,index=phone.ray_cast(origin,local @ hit-origin)
        assert ok and index==glass.index and (point-glass.center).length<.003,side

def clearance(surface,p):
    point,normal,_,_=surface.find_nearest(p)
    return (p-point).dot(normal)

def check_temple(strands,locks,graph,scalp,roots,tips):
    group=locks.vertex_groups.get("Temple locks")
    assert group, "Rebuild the rig with the editable temple guides"
    ear=scene.objects["Traveller.ear"]
    pinna=BVHTree.FromObject(ear,graph)
    to_ear=ear.matrix_world.inverted() @ locks.matrix_world
    to_body=o.matrix_world.inverted() @ locks.matrix_world
    points=strands.points
    front=back=0
    for start,end in zip(roots,tips):
        if not any(g.group==group.index for g in locks.data.vertices[start].groups):
            continue
        root=points[start].position
        assert clearance(scalp,to_body @ root)<0, (start,"Sink roots into the scalp")
        a=to_ear @ root
        for k in range(start+1,end+1):
            b=to_ear @ points[k].position
            delta=b-a
            assert not pinna.ray_cast(a,delta,delta.length)[0], (
                start,"Route temple hair around the exposed ear"
            )
            a=b
        front+=int(a.y<-.03 and a.z<1.48)
        back+=int(a.y>0 and a.z<1.43)
    assert front>50 and back>200, (front,back,"Keep strands on both sides of the ear")

def check_ear(ear, graph, scalp):
    assert ear.parent==r and ear.parent_type=="BONE" and ear.parent_bone=="head"
    assert not ear.hide_render and ear.data.uv_layers.active
    # Check the subdivided edge too. The base mesh may be tucked in while
    # the smoothed surface pulls away during a turn.
    ev=ear.evaluated_get(graph)
    local=o.matrix_world.inverted() @ ev.matrix_world
    for mesh in (ear.data, ev.data):
        bm=bmesh.new()
        bm.from_mesh(mesh)
        rim=[v.index for v in bm.verts if v.is_boundary]
        bm.free()
        gaps=np.array([clearance(scalp,local @ v.co) for v in mesh.vertices])
        assert rim and gaps[rim].max()<-.0005, "Bury the open ear edge in the head"
        assert .003<np.median(gaps)<.014 and gaps.max()<.019, (
            "Fit the MPFB base mesh before applying stature keys"
        )

def check_collar(band,graph,surface):
    ev=band.evaluated_get(graph)
    local=o.matrix_world.inverted() @ ev.matrix_world
    # Only the outward-facing front is exposed. The inside and ends
    # tuck into the underlying mesh, which includes the hair.
    ids=set()
    rib=ev.data.uv_layers['Rib'].data
    for loop in ev.data.loops:
        u,v=rib[loop.index].uv
        vertex=ev.data.vertices[loop.vertex_index]
        if -.016<u<.04 and .005<v<.026 and vertex.normal.y<-.35:
            ids.add(vertex.index)
    gaps=[clearance(surface,local @ ev.data.vertices[i].co) for i in ids]
    assert len(gaps)>500
    assert .001<min(gaps) and max(gaps)<.007,(min(gaps),max(gaps))

scene=bpy.context.scene
o=scene.objects["Traveller.surface"]
r=scene.objects["Traveller"]
band=scene.objects["Traveller.collar"]
assert band.find_armature()==r
bm=bmesh.new()
bm.from_mesh(band.data)
assert all(e.is_contiguous for e in bm.edges)
bm.clear()
bm.from_mesh(o.data)
assert all(e.is_manifold for e in bm.edges)
for e in bm.edges:
    if all(.12<abs(v.co.x)<.19 and .65<v.co.z<.8 for v in e.verts):
        assert e.calc_face_angle()<np.pi/2, "Remove folded remnants of the fused hands"
# A painted mouth can look plausible head-on even when the skin is flat.
# Cast across the fitted lip seam and sample the profile on both sides.
profile=BVHTree.FromBMesh(bm)
def depth(z):
    return profile.ray_cast((0,-.2,z),(0,1,0))[0].y
line=depth(1.451)
for z in (1.449,1.454):
    assert .00035<line-depth(z)<.004, "Fit both closed lips to the portrait seam"
bm.free()
for v in o.data.vertices:
    bones=[g for g in v.groups if o.vertex_groups[g.group].name in r.data.bones]
    assert abs(sum(g.weight for g in bones)-1)<1e-5
assert o.modifiers[0].type=="ARMATURE" and o.modifiers[1].type=="CORRECTIVE_SMOOTH"
assert o.modifiers[1].vertex_group=="Underarm seam"
drape=o.data.shape_keys.key_blocks["Knit drape"]
assert drape.value==1
fold=np.array([(a.co-v.co).length for a,v in zip(drape.data,o.data.vertices)])
z=np.array([v.co.z for v in o.data.vertices])
assert .007<fold.max()<.035 and np.count_nonzero(fold>.003)>120
mask=np.array([a.value for a in o.data.attributes["Wool"].data])
outside=(z<.79)|(z>1.31)
assert np.all(mask[outside]==0) and np.all(fold[outside]==0)
assert np.count_nonzero(mask>.95)>120
assert o.data.uv_layers['Stitches'] and o.data.uv_layers.active.name!='Stitches'
# Faces closing the two sleeve cuts once had an untextured material.
assert all(p.material_index==0 for p in o.data.polygons if .86<p.center.z<1.18)
coverage=np.array([a.value for a in o.data.attributes["Knit coverage"].data])
panel=np.array([a.value for a in o.data.attributes["panel"].data])
patched=(abs(panel)==1)&(z>.86)&(z<1.16)
assert patched.sum()>100 and coverage[patched].min()>.99
denim=np.array([a.value for a in o.data.attributes["Hip"].data])
x,y,_=np.array([v.co[:] for v in o.data.vertices]).T
inner=(abs(x)<.032)&(z>.12)&(z<.70)
assert inner.sum()>100 and denim[inner].min()>.99, "Cover the inseam up to the thigh"
hem=(abs(x)<.09)&(y<-.074)&(z>.838)&(z<.862)
assert hem.sum()>10 and coverage[hem].min()>.99, "Keep denim off the front hem"
strip=o.data.uv_layers["Fabric strip"]
coords=np.array([l.uv[:] for l in strip.data])
assert np.isfinite(coords).all() and np.ptp(coords[:,0])>5
assert np.all((coords[:,1]>.5)&(coords[:,1]<.75))
assert any(n.type=="MATH" and n.operation=="PINGPONG"
           for n in o.data.materials[0].node_tree.nodes)
# The lower half of this garment atlas is denim. Both sleeves used
# to pick it up when the wrists were cut free of the hip.
for sign in (-1,1):
    cuffs=[loop for loop in o.data.loops
           if .80 <= o.data.vertices[loop.vertex_index].co.z < .819
           and sign*o.data.vertices[loop.vertex_index].co.x > .20]
    assert cuffs
    for loop in cuffs:
        assert o.data.uv_layers["Side knit"].data[loop.index].uv.y > .5
        assert o.data.attributes["Side hem"].data[loop.vertex_index].value > .95
# The thinnest principal axis of each fingertip used to collapse to
# 2 mm RMS under a world-space squeeze. Measure it in the donor mesh.
for side in ("l","r"):
    palm=scene.objects["Hand_"+side].data
    rest=np.array([p.vector[:] for p in palm.attributes["hand_rest"].data])
    assert np.allclose(rest,[p.co[:] for p in palm.vertices])
    for name in ("hand_tip","hand_knuckle"):
        mask=np.array([v.value for v in palm.attributes[name].data])
        assert mask.min()>=0 and .8<mask.max()<=1
        assert 10<(mask>.4).sum()<len(mask)/2
    nails=[v.vector.z for v in palm.attributes["hand_nail"].data]
    assert len(set(nails)-{0.0})==5
    for slot in (0,3):
        shader=palm.materials[slot].node_tree.nodes["Principled BSDF"]
        assert shader.inputs["Normal"].links[0].from_node.type=="BUMP"
hand=scene.objects["Hand_l"]
for digit in ("index_03_l", "middle_03_l"):
    index=hand.vertex_groups[digit].index
    pad=np.array([v.co[:] for v in hand.data.vertices
                  if any(g.group==index and g.weight>.4 for g in v.groups)])
    assert len(pad)>20
    rms=np.linalg.svd(pad-pad.mean(axis=0),compute_uv=False)/np.sqrt(len(pad))
    assert rms.min()>.003, "Pose the donor finger joints instead of scaling the palm"
for m in o.modifiers:
    if m.type=='SUBSURF':m.show_viewport=False
edges=np.array([e.vertices[:] for e in o.data.edges])
rest=np.array([v.co for v in o.data.vertices])
expression=o.data.shape_keys.key_blocks["Lip corner depressor"]
offset=np.array([v.co for v in expression.data])-rest
x,y,z=rest.T
assert np.linalg.norm(offset,axis=1).max()<.004
assert not offset[(abs(x)>.05)|(y>-.07)|(abs(z-1.45)>.04)].any()
for side in (-1,1):
    corner=(abs(x-side*.021)<.003)&(abs(z-1.452)<.003)&(y<-.084)
    assert corner.any() and offset[corner,2].min()<-.002
o.data.calc_loop_triangles()
triangles=np.array([t.vertices[:] for t in o.data.loop_triangles])
def check_skin():
    x,y,z=rest.T
    i,j=edges.T
    face=o.data.attributes["Facial skin"]
    assert face.domain=="POINT" and face.data_type=="FLOAT"
    mask=np.array([v.value for v in face.data])
    assert np.all((mask>=0)&(mask<=1))
    outside=(x<-.052)|(x>.065)|(y>-.04)|(z<1.433)|(z>1.565)
    assert not mask[outside].any(), "Exclude hair, jaw and clothing from facial SSS"
    for centre in (-.029,0,.029):
        patch=(abs(x-centre)<.008)&(y<-.079)&(z>1.47)&(z<1.49)
        assert patch.any() and np.min(mask[patch])>.9, centre
    bs=o.data.materials[0].node_tree.nodes["Principled BSDF"]
    assert bs.subsurface_method=="RANDOM_WALK"
    assert 0<bs.inputs["Subsurface Scale"].default_value<.003
    for key,baseline,sign in (("Subsurface Weight",0,1),("Roughness",.64,-1),
                              ("Specular IOR Level",.24,1)):
        mapping=bs.inputs[key].links[0].from_node
        assert mapping.inputs["Value"].links[0].from_node.attribute_name==face.name
        assert np.isclose(mapping.inputs["To Min"].default_value,baseline)
        assert (mapping.inputs["To Max"].default_value-baseline)*sign>0
    orbital=o.data.attributes["Orbital blend"]
    weights=np.array([v.value for v in orbital.data])
    assert np.all((weights>=0)&(weights<=1))
    assert not weights[(abs(x)>.065)|(y>-.055)|(z<1.485)|(z>1.52)].any()
    for side in (-1,1):
        assert np.count_nonzero((x*side>0)&(weights>.6))>5
    regions={
        "Under jaw": ((abs(x)<.030)&(y<-.047)&(y>-.088)&(z<1.422)&(z>1.411),
                      (x<-.044)|(abs(x)>.06)|(z>1.46)|(z<1.36)|(y>.001), .8),
        "Cheek tone": ((x>.047)&(x<.067)&(y<-.026)&(y>-.068)&(z<1.50)&(z>1.447),
                       (x<.026)|(x>.079)|(z>1.535)|(z<1.42)|(y>-.003), .4),
    }
    for name,(region,excluded,minimum) in regions.items():
        uvw=np.array([v.vector[:] for v in o.data.attributes[name].data])
        assert np.isfinite(uvw).all() and uvw.min()>=0 and uvw.max()<=1
        u,v,w=uvw.T
        assert np.all(w[excluded]==0),name
        assert region.sum()>3 and w[region].min()>minimum,name
        # The front projection compressed the entire underside into a
        # narrow strip. Require variation across both dimensions of the swatch.
        assert np.ptp(u[region])*1536>30 and np.ptp(v[region])*1024>22,name
        nearest=np.full(len(w),np.inf)
        for a,b in [(i,j),(j,i)]:
            np.minimum.at(nearest,a,np.abs(w[a]-w[b]))
        assert not np.any((nearest>.65)&np.isfinite(nearest)),name

check_skin()

waistband=scene.objects.get("Traveller.hem")
assert waistband and waistband.find_armature()==r, "Rebuild the ribbed sweater hem"
sleeve=np.array([any(o.vertex_groups[g.group].name.startswith(("lowerarm_","hand_"))
                     for g in v.groups) for v in o.data.vertices])
arms=triangles[sleeve[triangles].all(axis=1)]
# A flat cap used to hide the wrist boundary while leaving a sawtooth
# line on the visible hand. Probe the recess from below on both sides.
rib=np.array([a.value for a in o.data.attributes["Ribbing"].data])
def check_ribbing():
    knit=BVHTree.FromPolygons(rest,arms,all_triangles=True)
    for side in "lr":
        wrist=r.data.bones["hand_"+side].head_local
        centre=knit.ray_cast(wrist-Vector((0,0,.04)),(0,0,1),.07)[0]
        assert centre and centre.z>wrist.z+.005, "Turn the sleeve edge back inside"
        for a in np.arange(16)*np.pi/8:
            origin=wrist+Vector((.029*np.cos(a),.034*np.sin(a),-.04))
            hit,_,i,_=knit.ray_cast(origin,(0,0,1),.07)
            assert hit and hit.z<centre.z-.004 and min(rib[arms[i]])>.95, (
                side,"Carry the ribbed lip around the wrist")
    torso=triangles[~sleeve[triangles].any(axis=1)]
    base=BVHTree.FromPolygons(rest,torso,all_triangles=True)
    hem=BVHTree.FromPolygons([v.co for v in waistband.data.vertices],
                             [p.vertices[:] for p in waistband.data.polygons])
    # The first band sat behind the front of the sweater and emerged
    # through the sides, exposing two different lower edges.
    for a in np.arange(96)*np.pi/48:
        ray=Vector((np.cos(a),np.sin(a),0))
        for height in (.843,.855,.865):
            p=ray*.3+Vector((0,0,height))
            inner,outer=base.ray_cast(p,-ray)[3],hem.ray_cast(p,-ray)[3]
            assert None not in (inner,outer), "Close the entire band around the waist"
            gap=inner-outer
            assert .0005<gap<.017,(a,height,gap,"Wrap the hem around the knit")
check_ribbing()

def check_waiting_pose(points,soles):
    # The staggered legs overlap in front projection. Compare triangle
    # surfaces below the crotch rather than axis-aligned bounding boxes.
    def surface(mask):
        faces=triangles[mask[triangles].all(axis=1)]
        assert len(faces)>100
        return BVHTree.FromPolygons(points,faces,all_triangles=True)
    x,_,z=rest.T
    left=surface((z<.69)&(x>0))
    right=surface((z<.69)&(x<0))
    a,b=[BVHTree.FromPolygons(pts,[p.vertices[:] for p in shoe.data.polygons])
         for pts,shoe in zip(soles,shoes)]
    assert not left.overlap(right), "Separate the trouser legs"
    assert not a.overlap(b), "Separate the shoes"
    assert not a.overlap(right) and not b.overlap(left), "Check opposite cuffs"
    cuff=(z>.81)&(z<1.13)
    sleeve=surface(cuff&(x>.178))
    torso=surface(cuff&(abs(x)<.136))
    assert not sleeve.overlap(torso), "Move the elbow out of the sweater"

def length(a):
    return np.linalg.norm(a[edges[:,0]]-a[edges[:,1]],axis=1)
def mesh(obj):
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([ev.matrix_world@v.co for v in ev.data.vertices])
shoes=[scene.objects["Traveller.shoe_"+side] for side in ("l","r")]
assert shoes[0].data==shoes[1].data
for shoe,side in zip(shoes,("l","r")):
    assert shoe.parent==r and shoe.parent_type=="BONE"
    assert shoe.parent_bone=="foot_"+side
    assert {"Tread","Cord"}.issubset({m.name for m in shoe.data.materials})
trainer=shoes[0].data
def roughness(name):
    material=trainer.materials[name]
    return material.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value
assert roughness("Eyelet")<roughness("Leather")<roughness("Canvas")
assert roughness("Midsole")<roughness("Suede")
cord=trainer.materials.find("Cord")
laces=[p.vertices[:] for p in trainer.polygons if p.material_index==cord]
bow=np.array([trainer.vertices[i].co[:] for i in {i for f in laces for i in f}])
# The original cross-lacing stopped at the eyelets. A tied loop must
# extend past the stays on both sides of the tongue.
loops=bow[(bow[:,1]>-.055)&(bow[:,1]<-.038)&(bow[:,2]>.07)]
assert np.ptp(loops[:,0])>.06, "Tie both loops over the tongue"
cuffs=triangles[(rest[triangles,2]<.24).all(axis=1)]
assert rest[:,2].min()>.02, "Remove the original baked shoes below the cuffs"
x,y,z=rest.T
for patch in [(y<-.10)&(x<-.05)&(z>1.14)&(z<1.18),
             (y>.11)&(abs(x)<.08)&(z>1.19)&(z<1.23)]:
    assert patch.any() and coverage[patch].min()>.95, "Cover painted hair with knit"
# Keep an independent swatch and fade its colour into the inseam.
# Interpolating atlas coordinates leaves a jagged stripe around each calf.
hem=np.array([v.vector[:] for v in o.data.attributes["Rolled denim"].data])
u,v,w=hem[rest[:,2]<.12].T
assert w.min()>.99 and u.min()>.145 and u.max()<.24
assert v.min()>.071 and v.max()<.25
assert np.all(hem[rest[:,2]>.19,2]==0)
# A later sleeve patch once disconnected the entire ankle shader.
nodes=o.data.materials[0].node_tree.nodes
pending=[nodes["Principled BSDF"].inputs["Base Color"].links[0].from_node]
seen=set()
while pending:
    node=pending.pop()
    if node not in seen:
        seen.add(node)
        pending.extend(l.from_node for s in node.inputs for l in s.links)
assert any(n.type=="ATTRIBUTE" and n.attribute_name=="Rolled denim" for n in seen)
assert np.count_nonzero((hem[:,2]>.01)&(hem[:,2]<.99))>30
case,=[obj for obj in scene.objects if obj.name.split(".")[0]=="Carry-on"]
assert not any(obj.name.split(".")[0]=="Flute" for obj in scene.objects)
from passenger_shell import panels
expected,quads=panels()
np.testing.assert_allclose([v.co[:] for v in case.data.vertices],expected,atol=1e-6)
assert len(case.data.polygons)==len(quads) and not case.modifiers
wheels=[o for o in scene.objects if o.name.split(".")[0]=="Tyre"]
assert len(wheels)==8
for w in wheels:
    assert abs(mesh(w)[:,2].min())<.0005
assert not any(p.material_index == 1 and p.center.z<.21
               for p in o.data.polygons), "Missing ankle texture"
handle=next(a for a in scene.objects if a.name.startswith("Handle"))
fixed_grip=None
right_hand=scene.objects["Hand_r"]
for mod in right_hand.modifiers:
    if mod.type=="SUBSURF":
        mod.levels=mod.render_levels
        mod.show_viewport=mod.show_render
initial=None
phone=scene.objects["Phone"]
assert phone.parent==r and phone.parent_bone=="hand_l"
display=phone.data.materials["Flight display"]
glass=[p for p in phone.data.polygons
       if phone.data.materials[p.material_index]==display]
assert len(glass)==1 and glass[0].normal.z>.999
bs=display.node_tree.nodes["Principled BSDF"]
display_tex=bs.inputs["Emission Color"].links[0].from_node
assert display_tex.extension=="CLIP", "Keep the display off the bezel"
image=display_tex.image
assert image.packed_file and phone.data.uv_layers.active.name=="Display"
pixels=np.array(image.pixels[:]).reshape(-1,4)
assert (pixels[:,0]>.45).sum()>2000, "Check Blender CJK glyphs and image packing"
for name in ('stand','sign','glance','phone','gesture','flex','stand'):
    pose(r,name)
    assert phone.hide_render==phone.hide_viewport==(name!="phone")
    if name=="phone":
        assert .5<expression.value<1
    else:
        assert expression.value==0
    assert hand.data.shape_keys.key_blocks["Phone grip"].value==float(name=="phone")
    assert o.data.shape_keys.key_blocks["Sleeve ease"].value==float(name=="phone")
    locks=scene.objects["Traveller.locks"]
    assert locks.find_armature() == r
    if name=="stand":
        # Front and rear fringes alone leave both temples on the smooth shell.
        locks_xyz=np.array([v.co[:] for v in locks.data.vertices])
        x,y,z=locks_xyz.T
        # Cycles did not render curve geometry returned by a modifier
        # on a mesh. The guides deform first, a Curves object draws them.
        hair=scene.objects["Traveller.fibres"]
        assert hair.type=="CURVES" and hair.parent==locks and not hair.hide_render
        assert not locks.data.polygons and hair.modifiers[0].show_render
        assert len(locks.data.vertices)-len(locks.data.edges)>6000
        # The lock crosses the shoulder before it reaches the shirt.
        assert np.count_nonzero((x<-.12)&(z<1.27)&(z>1.20)&(y<-.066))>1500
        # Temple strands alone leave a painted band along the part.
        assert np.count_nonzero((abs(x)<.018)&(y<0)&(z>1.62))>1000
        for sign in (-1,1):
            assert np.count_nonzero((x*sign>.09)&(abs(y)<.035)&(z>1.44))>500
    graph=bpy.context.evaluated_depsgraph_get()
    fibres=locks.evaluated_get(graph)
    drawn=hair.evaluated_get(graph)
    # Keep the geometry set alive while reading the evaluated curves.
    geometry=drawn.evaluated_geometry()
    strands=geometry.curves
    assert len(strands.curves)==len(locks.data.vertices)-len(locks.data.edges)
    assert len(strands.points)==len(fibres.data.vertices)
    assert np.allclose(drawn.matrix_world,fibres.matrix_world,atol=1e-6)
    # Check the actual posed control points in case the node graph reads
    # rest coordinates or a different actor's guides.
    for i in range(0,len(strands.points),521):
        assert (strands.points[i].position-fibres.data.vertices[i].co).length<1e-5
    if name=="stand":
        tree=strands.materials[0].node_tree
        output=next(n for n in tree.nodes if n.type=="OUTPUT_MATERIAL")
        shader=output.inputs["Surface"].links[0].from_node
        assert shader.type=="BSDF_HAIR_PRINCIPLED"
        assert shader.parametrization=="COLOR", "Use direct hair reflectance"
        tint=shader.inputs["Color"].links[0].from_node
        pigment=tint.inputs[0].links[0].from_node.attribute_name
        tones=np.empty(len(strands.points),np.float32)
        strands.attributes[pigment].data.foreach_get("value",tones)
        radii=np.empty(len(strands.points),np.float32)
        strands.attributes["radius"].data.foreach_get("value",radii)
        offsets=np.array([a.value for a in strands.curve_offset_data])
        assert np.all(np.diff(offsets)>=12)
        # The atlas can show long dark ends even when no fibres reach
        # the knit. Check continuous curves, not isolated points at each end.
        roots,tips=offsets[:-1],offsets[1:]-1
        # Uniformly thick guides obscured the part even in daylight.
        assert .000025<np.median(radii[roots])<.000060
        mask=np.empty(len(strands.points),np.float32)
        strands.attributes["Shoulder locks"].data.foreach_get("value",mask)
        shoulder=mask[roots]>.5
        assert shoulder.sum()>500 and np.ptp(x[tips[shoulder]])>.060
        assert np.array_equal(tones[roots],tones[tips]), "Keep one tone per strand"
        assert np.ptp(tones[roots[shoulder]])>.015, "Vary reflectance across the locks"
        for side,height,span in [(-1,1.145,.04),(1,1.19,.115)]:
            falls=(z[roots]>1.35)&(side*y[tips]>.09)&(z[tips]<height)
            ends=x[tips[falls]]
            assert len(ends)>150 and np.ptp(np.percentile(ends,[10,90]))>span, (
                side,"Spread the long ends across the sweater"
            )
        assert radii.min()>0 and radii.max()<.00018
        assert np.all(radii[offsets[1:]-1]<.05*radii[offsets[:-1]])
    scalp=BVHTree.FromObject(o,graph)
    check_temple(strands,locks,graph,scalp,roots,tips)
    # Sampling every 67th guide point missed individual tips inside
    # the pullover when the traveller leaned into the phone pose.
    local=o.matrix_world.inverted() @ drawn.matrix_world
    ends=[clearance(scalp,local @ strands.points[i].position) for i in tips[shoulder]]
    assert min(ends)>0 and max(ends)<.022, (
        name,min(ends),max(ends),"Drape the loose ends just outside the knit"
    )
    # A side view hid a small patch of the wrist above the cuff. Verify
    # the entire open rim on the deformed hand in every pose.
    for palm_mesh in (right_hand,hand):
        wrist=palm_mesh.evaluated_get(graph)
        local=o.matrix_world.inverted() @ wrist.matrix_world
        rim=bmesh.new()
        rim.from_mesh(wrist.data)
        distances=[clearance(scalp,local @ v.co) for v in rim.verts if v.is_boundary]
        rim.free()
        assert distances and max(distances)<-.001, (
            name,palm_mesh.name,"Tuck the wrist into the sleeve"
        )
    check_collar(band,graph,scalp)
    check_ear(scene.objects["Traveller.ear"], graph, scalp)
    transform=o.matrix_world.inverted() @ fibres.matrix_world
    gaps=[scalp.find_nearest(transform @ v.co)[3]
          for v in fibres.data.vertices[:][::67]]
    # A previous suitcase alignment offset every unparented mesh,
    # including the fibres. Check in world space after each change of pose.
    assert len(gaps)>0 and np.percentile(gaps,99)<.014 and max(gaps)<.022
    eye=scene.objects["Traveller.eyes"]
    lids=scene.objects["Traveller.lids"]
    lashes=scene.objects["Traveller.lashes"]
    assert lids.hide_render==lids.hide_viewport==(name!="phone")
    downward=lashes.data.shape_keys.key_blocks["Downward gaze"]
    assert downward.value==float(name=="phone")
    assert lids.parent==eye.parent and lids.parent_bone==eye.parent_bone
    assert np.allclose(lids.matrix_parent_inverse,eye.matrix_parent_inverse)
    if name=="phone":
        assert np.allclose(lids.matrix_world,eye.matrix_world)
        local=o.matrix_world.inverted() @ lids.matrix_world
        blend=lids.data.attributes["Lid blend"].data
        for mid in (20*19,61*19):
            # A recessed fold exposes the original painted lash line.
            assert blend[mid].value==0 and blend[mid+8].value==1
            gaps=[clearance(scalp,local @ lids.data.vertices[mid+j].co)
                  for j in range(4,9)]
            assert min(gaps)>.0001 and max(gaps)<.0006, gaps
    gaze=eye.data.uv_layers["Gaze"]
    assert gaze and eye.data.uv_layers["Portrait"]
    assert any(n.type=="TEX_IMAGE" and n.image.name.startswith("brown_eye")
               and n.image.packed_file for n in eye.active_material.node_tree.nodes)
    uv=np.array([v.uv[:] for v in gaze.data])
    assert np.isfinite(uv).all()
    cornea=eye.active_material.node_tree.nodes["Principled BSDF"].inputs
    assert cornea["Emission Strength"].default_value==0
    transform=cornea["Coat Normal"].links[0].from_node
    assert transform.vector_type=="NORMAL" and transform.convert_from=="OBJECT"
    assert transform.convert_to=="WORLD"
    assert transform.inputs[0].links[0].from_node.attribute_name=="Cornea normal"
    assert cornea["Coat Weight"].default_value>0
    assert cornea["Coat IOR"].default_value>1.5
    assert 0<cornea["Coat Roughness"].default_value<.05
    normals=np.array([v.vector[:] for v in eye.data.attributes["Cornea normal"].data])
    assert np.allclose(np.linalg.norm(normals,axis=1),1,atol=1e-5)
    if name=="stand":
        if initial is not None: assert np.allclose(uv,straight,atol=1e-6)
        if initial is not None:assert np.allclose(normals,rest_normals,atol=1e-6)
        straight=uv
        rest_normals=normals
    if name=="phone":
        check_fixation(eye,lids,phone,glass[0])
        # The drawn lash line used to slide through the cornea. Inspect
        # the roots of the actual lowered shape against the moving lid.
        edge_points=[v.co for v in lids.data.vertices[:][18::19]]
        root=0
        drops=[]
        for spline in lashes.data.splines:
            point=downward.data[root].co
            assert min((p-point).length for p in edge_points)<.0005
            end=root+len(spline.points)
            z=[(lashes.matrix_world @ v.co).z for v in downward.data[root:end]]
            drops.append((point.x,z[0]-min(z)))
            root=end
        assert np.median(np.linalg.norm(normals-rest_normals,axis=1))>.02
        # At the centre of each eye the lid previously covered most of
        # the iris. Check the aperture relative to the fitted eye height.
        for side in range(2):
            column=41*side+20
            top=eye.data.vertices[column*17].co
            bottom=eye.data.vertices[column*17+16].co
            edge=lids.data.vertices[column*19+18].co
            # At eye level, the old lashes reached halfway across the
            # opening even when the pupil cleared both eyelids.
            gap=(lids.matrix_world @ edge).z-(eye.matrix_world @ bottom).z
            central=[d for x,d in drops if abs(x-edge.x)<.003]
            assert central and gap>0
            cover=np.median(central)/gap
            assert .08<cover<.32, (side,cover,"Check the curl of the reading lashes")
            assert .18 < (top.z-edge.z)/(top.z-bottom.z) < .30, (
                "Lower the reading lid without hiding the pupil at eye height"
            )
            # Test in bind space. Lower rims recessed by over 4 mm
            # occluded the iris once the passenger tilted her head.
            assert abs(bottom.y-top.y)<.003, "Refit the socket before projection"
            inner=eye.data.vertices[side*697+8].co
            outer=eye.data.vertices[side*697+688].co
            assert abs(outer.z-inner.z)<.002, "Align both corners to the portrait"
        # Opposite horizontal offsets converge on the phone. A single
        # offset for both pupils sends the eyes toward a distant target.
        dx=(uv-straight)[:,0].reshape(2,-1).mean(axis=1)
        assert dx[0]<-.002 and dx[1]>.002, dx
    assert eye.parent_bone==scene.objects["Traveller.lashes"].parent_bone=="head"
    to_local=o.matrix_world.inverted() @ eye.matrix_world
    offsets=[scalp.find_nearest(to_local @ v.co)[3] for v in eye.data.vertices]
    assert .0005<max(offsets)<.002, "Corneal shells must follow the head"
    points=mesh(o)
    hem_surface=triangles_world(waistband,graph)[-1]
    sleeves=BVHTree.FromPolygons(points,arms,all_triangles=True)
    assert not sleeves.overlap(hem_surface), (name,"Move the sleeves clear of the hem")
    for palm in (hand,right_hand):
        assert not triangles_world(palm,graph)[-1].overlap(hem_surface), (
            name,palm.name,"Move the free hand clear of the hem")
    stretch=length(points)-length(rest)
    print(name,stretch.max(),flush=True)
    assert np.isfinite(points).all()
    # The original weight transfer pulled hip vertices over half a metre
    # towards the raised wrist. Fail that regression even without rendering.
    assert stretch.max()<.065
    x,_,z=rest.T
    # Crotch and pocket vertices previously pulled 54 mm under hip flexion.
    hip=(abs(x)<.10)&(z>.61)&(z<.797)
    peak=stretch[hip[edges].all(axis=1)].max()
    assert peak<.015, (name,peak)
    # The underarm previously lengthened 54 mm while gripping the phone.
    seam=(abs(abs(x)-.143)<.05)&(abs(z-1.16)<.08)
    assert stretch[seam[edges].all(axis=1)].max()<.020, name
    soles=[mesh(shoe) for shoe in shoes]
    cloth=BVHTree.FromPolygons(points,cuffs,all_triangles=True)
    for pts in soles:
        assert not cloth.overlap(BVHTree.FromPolygons(pts,laces)), (
            name,"Weight the front of the hem to follow the laces when bending")
    floors=[pts[:,2].min() for pts in soles]
    if name in ("stand","sign","glance","phone"):
        assert max(map(abs,floors))<.0005,(name,floors)
        for shoe,pts in zip(shoes,soles):
            base=np.array([v.co.z<.0001 for v in shoe.data.vertices])
            assert np.ptp(pts[base,2])<.0005, "Plant the full sole, not one edge"
    if name=="flex":
        assert floors[0]>.07 and abs(floors[1])<.0005, floors
    if name=="stand":
        a=points.copy()
        if initial is not None:assert np.allclose(a,initial,atol=1e-5)
        initial=a
    elif name in ("glance","phone"):
        check_waiting_pose(points,soles)
        if name=="glance":
            feet=[r.pose.bones["foot_"+side].matrix.copy() for side in ("l","r")]
        else:
            for side,base in zip(("l","r"),feet):
                assert np.allclose(base,r.pose.bones["foot_"+side].matrix,atol=1e-5)
            palm=hand.evaluated_get(graph)
            local=phone.matrix_world.inverted() @ palm.matrix_world
            screen=np.array([local@v.co for v in palm.data.vertices])
            x,y,z=screen.T
            # Signed distance to a 75 x 155 x 9 mm slab with 10 mm corner radii.
            edge=np.hypot(np.maximum(abs(x)-.0275,0),np.maximum(abs(y)-.0675,0))
            gap=np.maximum(edge-.010,abs(z)-.0045)
            assert gap.min()>-.0015, "Fit the grip without clipping the phone"
            for digit,side in [("thumb",1),("index",-1),("ring",-1)]:
                ids=[v.index for v in palm.data.vertices if any(
                    g.weight>.45 and palm.vertex_groups[g.group].name.startswith(digit)
                    for g in v.groups)]
                assert np.any((gap[ids]<.0015)&(z[ids]*side>.002))
            screen_normal=np.array(phone.matrix_world.to_3x3())[:,2]
            direction=mesh(eye).mean(axis=0)-np.array(phone.matrix_world.translation)
            assert direction @ screen_normal > .9*np.linalg.norm(direction)
            # Pulling only the elbow in made the profile worse (54 degrees).
            # Check the hand and forearm together, independent of the camera.
            forearm=r.pose.bones["lowerarm_l"]
            bend=np.degrees(forearm.vector.angle(r.pose.bones["hand_l"].vector))
            assert bend<25, (bend,"Roll the screen to align hand and forearm")
            assert forearm.head.x<.19, "Relax the elbow while holding the phone"
            distance=np.linalg.norm(direction)
            assert .27<distance<.42, (distance,"Move the screen along the gaze line")
    elif name=="sign":
        check_waiting_pose(points,soles)
        bones=r.pose.bones
        assert bones["foot_l"].head.y < bones["foot_r"].head.y - .08
        assert bones["foot_r"].head.x < bones["pelvis"].head.x < 0, (
            "Shift the pelvis toward the suitcase while looking up"
        )
        # The hand hangs just in front of the jeans. A narrower wrist
        # target looked plausible from the front but put fingers in the leg.
        local=o.matrix_world.inverted() @ hand.matrix_world
        free=hand.evaluated_get(graph).data
        verts=[local@v.co for v in free.vertices]
        fingers=[p.vertices[:] for p in free.polygons
                 if all(verts[i].z<.77 for i in p.vertices)]
        assert fingers and not scalp.overlap(BVHTree.FromPolygons(verts,fingers)), (
            "Move the free fingers clear of the jeans"
        )
    else:
        assert r.pose.bones["hand_l"].head.z>1.15
        if name=="flex":assert r.pose.bones["foot_l"].head.z>.17
    p=check_grip(right_hand,handle,graph,name)
    if fixed_grip is None:
        fixed_grip=p
    else:
        assert np.max(abs(p-fixed_grip))<.0001, "Anchor the hand to the luggage"
# The first turntable clipped the wheels on the quarter turn. Project
# the real ground contacts at every azimuth without invoking Cycles.
import passenger_views
from pathlib import Path
from tempfile import TemporaryDirectory
from mathutils import Vector
bottom=np.concatenate([mesh(w) for w in wheels+shoes])
checked=[]
def frame(scene,path,eye,target,lens,width,height):
    rot=(Vector(target)-Vector(eye)).to_track_quat("-Z","Y").to_matrix()
    x,y,z=((bottom-np.array(eye))@np.array(rot)).T
    assert np.all(z<0)
    assert np.max(np.abs(y*lens/(36*z)))<.49
    assert np.max(np.abs(x*lens*height/(36*z*width)))<.49
    checked.append(path)
passenger_views.shot=frame
passenger_views.studio=lambda samples: scene
with TemporaryDirectory() as folder:
    passenger_views.orbit(Path(folder),144,"A","phone")
    assert not phone.hide_render and hand.data.shape_keys.key_blocks["Phone grip"].value
    assert len(set(checked))==144
    checked[0].touch()
    try:
        passenger_views.orbit(Path(folder),144)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Never mix frames rendered from different rigs")
    details={}
    def crop(scene,path,eye,target,lens,width,height):
        details[path.stem]=(Vector(eye),Vector(target))
    passenger_views.shot=crop
    passenger_views.phone_details(Path(folder))
    assert set(details)=={"side","left","back","hand","right","chest","screen"}
    camera,center=details["screen"]
    assert (center-phone.matrix_world.translation).length<.001
    assert (camera-center).normalized().dot(phone.matrix_world.col[2].xyz)>.95
print("Fitted rig OK")
"""


def test_fitted_rig(tmp_path):
    scene = os.environ.get("FITTED_RIG")
    if not scene:
        pytest.skip("Set FITTED_RIG to the standalone rig.blend file")
    # Blender echoes failed --python-expr scripts, burying the traceback.
    check = tmp_path / "check.py"
    check.write_text(CHECK, encoding="utf-8")
    p = subprocess.run(
        [
            os.getenv("BLENDER", "blender"),
            "-b",
            scene,
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(check),
            "--",
            str(SOURCE),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0 and "Fitted rig OK" in p.stdout, (
        p.stdout[-700:] + p.stderr[:1100]
    )
