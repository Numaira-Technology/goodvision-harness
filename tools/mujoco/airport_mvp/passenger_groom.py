"""Optional face-framing hair for the mirrored HSR0028-Body-052 reader.

Preserve the crown and back of the scan. Extending free strands over
the whole head produced a second silhouette visible in profile.
"""

import bpy
import numpy as np
from passenger_hair import render_fibres
from passenger_outfit import attach_posed
from passenger_scan import smooth

ROOT_RADIUS = 3.4e-5
TIP_RATIO = 0.35


def build_hair(strands, rig, seed=24):
    pts = np.ascontiguousarray(strands, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[0] < 1 or pts.shape[1] < 2 or pts.shape[2] != 3:
        raise ValueError(f"Expected strands (n, m>=2, 3), got {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("Non-finite strand coordinates")
    if rig is None or rig.type != "ARMATURE":
        raise TypeError("Expected an armature")
    if missing := {"head", "spine_03"} - set(rig.data.bones.keys()):
        raise KeyError(f"Missing bones {sorted(missing)}")
    n, m, _ = pts.shape
    arc = np.zeros((n, m), dtype=np.float32)
    np.cumsum(np.linalg.norm(np.diff(pts, axis=1), axis=2), axis=1, out=arc[:, 1:])
    if (arc[:, -1] <= 1e-6).any():
        raise ValueError(f"{int((arc[:, -1] <= 1e-6).sum())} zero length strands")
    t = arc / arc[:, -1:]
    vary = np.random.default_rng(seed).normal(1.0, 0.1, (n, 1)).clip(0.75, 1.25)
    radius = (ROOT_RADIUS * vary * (1.0 - (1.0 - TIP_RATIO) * t**2)).astype(np.float32)
    index = np.arange(n * m, dtype=np.int32).reshape(n, m)
    edges = np.stack((index[:, :-1], index[:, 1:]), axis=-1)
    mesh = bpy.data.meshes.new("Reader hair guides")
    mesh.vertices.add(n * m)
    mesh.vertices.foreach_set("co", pts.ravel())
    mesh.edges.add(n * (m - 1))
    mesh.edges.foreach_set("vertices", edges.ravel())
    mesh.attributes.new("Fibre radius", "FLOAT", "POINT").data.foreach_set(
        "value", radius.ravel()
    )
    mesh.update()
    guides = bpy.data.objects.new("Reader hair guides", mesh)
    (rig.users_collection or (bpy.context.scene.collection,))[0].objects.link(guides)
    head = np.clip(smooth(pts[..., 2].ravel(), 1.315, 1.449), 0.0, 1.0).astype(
        np.float32
    )
    attach_posed(guides, rig, {"head": head, "spine_03": 1.0 - head})
    mat = render_fibres(guides, name="Reader hair")
    bs = next(n for n in mat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    bs.parametrization = "COLOR"
    bs.inputs["Color"].default_value = (0.017, 0.011, 0.009, 1)
    bs.inputs["Roughness"].default_value = 0.295
    bs.inputs["Random Roughness"].default_value = 0.19
    return guides


def reader_strands(seed=37):
    """Catmull-Rom centre lines in metres. Controls were picked on the posed
    scan in millimetres from the front and three-quarter views.
    """
    rng = np.random.default_rng(seed)
    locks = []

    def ribbon(bundles, start, end, loose=1.0):
        a, b = np.array(start), np.array(end)
        steps = 32
        u = ((np.arange(bundles) + rng.random(bundles)) / bundles)[:, None, None]
        roots = a + (b - a) * u
        shape = rng.normal(0, [1.9, 2.1, 1.7], roots.shape)
        shape[:, 0, :] *= 0.25
        shape[:, -1, :] *= 3.9
        pts = (roots + shape * loose).repeat(9, axis=0)
        n = len(pts)
        amount = rng.exponential(0.9, (n, 1, 1)) + 0.35
        pts += rng.normal(size=pts.shape) * amount * loose
        pts += rng.normal(0, 0.027, (n, 1, 1)) * (b - a)
        tip = pts[:, -1, :] - pts[:, -2, :]
        pts[:, -1, :] += tip * rng.normal(0, 0.23, (n, 1))
        pts = np.concatenate((pts[:, :1], pts, pts[:, -1:]), axis=1)
        k = np.linspace(0, len(a) - 1, steps)
        i = np.minimum(k.astype(int), len(a) - 2)
        f = (k - i)[:, None]
        p, q, r, s = [pts[:, i + j] for j in range(4)]
        locks.append(
            (
                q
                + 0.5
                * f
                * (
                    r
                    - p
                    + f * (2 * p - 5 * q + 4 * r - s + f * (3 * q - p - 3 * r + s))
                )
            )
            * 0.001
        )

    near_left = [
        [-61, -120, 1552],
        [-82, -133, 1543],
        [-111, -126, 1527],
        [-134, -101, 1506],
        [-143, -75, 1483],
        [-157, -32, 1441],
        [-168, -22, 1401],
        [-170, -11, 1352],
    ]
    far_left = [
        [-78, -76, 1605],
        [-99, -86, 1605],
        [-132, -78, 1574],
        [-150, -56, 1539],
        [-162, -43, 1502],
        [-170, -8, 1443],
        [-178, 6, 1388],
        [-187, 32, 1329],
    ]
    near_right = [
        [-62, -120, 1551],
        [-38, -132, 1550],
        [-11, -126, 1534],
        [12, -98, 1512],
        [15, -65, 1489],
        [14, -32, 1450],
        [12, -1, 1408],
        [31, 14, 1362],
    ]
    far_right = [
        [-76, -77, 1605],
        [-46, -96, 1614],
        [-6, -78, 1582],
        [18, -49, 1540],
        [22, -18, 1492],
        [22, 18, 1444],
        [27, 39, 1384],
        [51, 61, 1329],
    ]
    for a, b in [(near_left, far_left), (near_right, far_right)]:
        mid = (np.array(a) + np.array(b)) * 0.5
        mid[0] += [0, -7, 1]
        mid[1] += [0, -10, 3]
        mid[2] += [0, -4, 3]
        ribbon(56, a, mid)
        ribbon(56, mid, b)
        ribbon(10, a, b, 2.4)
    # The original scan already preserves the crown and back volume.
    ribbon(
        96,
        [
            [-84, -89, 1591],
            [-106, -98, 1551],
            [-129, -103, 1512],
            [-134, -95, 1479],
            [-136, -85, 1440],
            [-136, -70, 1409],
            [-147, -43, 1379],
            [-159, -48, 1336],
        ],
        [
            [-101, -67, 1593],
            [-125, -78, 1555],
            [-150, -71, 1512],
            [-162, -57, 1479],
            [-166, -38, 1446],
            [-168, -27, 1410],
            [-176, -9, 1378],
            [-176, 0, 1342],
        ],
    )
    return np.concatenate(locks)


def groom_reader(top, rig):
    if (
        top.get("source_pose") != "HSR0028-Body-052"
        or top.find_armature() != rig
        or rig.name != "Traveller"
        or (rig.animation_data
        and rig.animation_data.action)
    ):
        raise ValueError("Groom the posed F reader before adding animation")
    if top.get("groomed"):
        raise ValueError("Reader already groomed")
    # The forehead has raised shards even at LOD0. Select in the posed
    # frame, then relax the rest mesh without changing UVs or weights.
    ev = top.evaluated_get(bpy.context.evaluated_depsgraph_get())
    _, y, z = np.array([v.co[:] for v in ev.data.vertices]).T
    mask = smooth(z, 1.49, 1.517) * smooth(z, 1.601, 1.554) * smooth(y, -0.062, -0.105)
    mesh = top.data
    v = np.array([p.co[:] for p in mesh.vertices])
    ij = np.array([e.vertices[:] for e in mesh.edges])
    i, j = np.vstack((ij, ij[:, ::-1])).T
    n = np.maximum(1, np.bincount(i, minlength=len(v)))
    for _ in range(6):
        avg = np.column_stack(
            [np.bincount(i, col[j], minlength=len(v)) / n for col in v.T]
        )
        v += mask[:, None] * 0.53 * (avg - v)
    mesh.vertices.foreach_set("co", v.astype("f").ravel())
    mesh.update()
    guides = build_hair(reader_strands(), rig)
    top["groomed"] = True
    return guides
