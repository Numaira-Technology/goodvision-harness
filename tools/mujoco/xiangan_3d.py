"""Assemble the public terminal study. Run from repository root after xiangan_cad.

script=tools/mujoco/xiangan_3d.py
uv run --extra sim --with ezdxf==1.4.5 --with shapely==2.2.0 python "$script"
The CAD package, its current hall stage and the replay's pinned Three archive
are inputs. Keep the linked USD in place. GLB and HTML are portable previews.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import struct
import tarfile
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import ezdxf
import numpy as np
import shapely as sh
import xiangan_cad as cad
import xiangan_walk as walk
from layouts import xiangan_t1 as design
from pxr import Gf, Usd, UsdGeom, Vt
from shapely import Polygon, box

THREE = "ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144"
# Vertical grouping lets the viewer isolate the atrium without altering the model.
LIFT = {
    **walk.LEVELS,
    "Context": 0,
    "Ground": 0,
    "Rail": -2,
    "Taxi": -1,
    "Bus": 0,
    "Arrivals": 0,
    "Transfer": 1,
    "Concourse": 1,
    "Link": 1,
    "Curb": 2,
    "Hall": 2,
    "Facade": 2,
    "Canopy": 3,
    "Roof": 3,
    "TransitRoof": 2,
}
COLORS = dict(
    **walk.COLORS,
    porcelain="d6dee1",
    stone="b1c0c7",
    rim="f9faf7",
    steel="6d838c",
    fin="cedbe1",
    glazing="457487",
    window="325964",
    slate="294457",
    sky="74bdd0",
    copper="bd854d",
    warm="eec794",
    teal="168e97",
    strip="387184",
    paving="a6afb0",
    grass="6d997c",
    mint="609b89",
    amber="eea052",
    blue="2789d5",
    ink="123153",
    island="caa57f",
    runway="91a4ac",
    sand="d6dcd5",
    basement="6990aa",
    rail="406483",
)


def linear(key):
    c = np.array(list(bytes.fromhex(COLORS[key]))) / 255.0
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).tolist()


def xyz(p, z):
    return (*p, z)


def quad(a, b, c, d):
    return [a, b, c, a, c, d]


class Meshes:
    def __init__(self):
        self.tri = defaultdict(list)

    def add(self, group, mat, pts):
        self.tri[group, mat].extend(pts)

    def slab(self, g, m, poly, z, t):
        for shape in sh.get_parts(poly):
            if shape.is_empty or shape.area < 1.0e-5:
                continue
            pieces = sh.get_parts(sh.constrained_delaunay_triangles(shape))
            a = sh.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3]
            reverse = ~sh.is_ccw(sh.get_exterior_ring(pieces))
            a[reverse] = a[reverse, ::-1]
            for arr, h in [(a, z + t), (a[:, ::-1], z)]:
                self.add(
                    g,
                    m,
                    np.column_stack([arr.reshape(-1, 2), np.full(arr.size // 2, h)]),
                )
            for ring in sh.get_rings(sh.orient_polygons(shape)):
                coords = list(ring.coords)
                for a, b in pairwise(coords):
                    self.add(
                        g, m, quad(xyz(a, z), xyz(b, z), xyz(b, z + t), xyz(a, z + t))
                    )

    def bar(self, g, m, a, b, width, z, t):
        x, y = a
        u, v = b
        mag = math.hypot(u - x, v - y)
        if mag < 0.0001:
            return
        dx, dy = (v - y) * width / (2 * mag), (x - u) * width / (2 * mag)
        pts = [(x + dx, y + dy), (u + dx, v + dy), (u - dx, v - dy), (x - dx, y - dy)]
        base = [xyz(p, z) for p in pts]
        top = [xyz(p, z + t) for p in pts]
        self.add(g, m, quad(*base[::-1]) + quad(*top))
        for i in range(4):
            self.add(g, m, quad(base[i - 1], base[i], top[i], top[i - 1]))

    def curtain(self, g, p, z, h, spacing=6):
        for edge in (q.exterior for q in sh.get_parts(p)):
            arr = np.array(edge.coords)
            for a, b in pairwise(arr):
                self.bar(g, "glazing", a, b, 0.33, z, h)
                self.bar(g, "slate", a, b, 0.55, z + h * 0.48, 0.20)
                for pt in np.linspace(
                    a, b, max(1, round(np.linalg.norm(a - b) / spacing)), endpoint=False
                ):
                    self.bar(g, "fin", pt - 0.22, pt + 0.22, 0.44, z, h)


def read_site(folder):
    drawing = ezdxf.readfile(folder / "site.dxf")
    context = []
    data = {}
    for e in drawing.modelspace():
        if e.dxftype() != "LWPOLYLINE" or e.dxf.layer == "NORTH":
            continue
        src = e.get_xdata("SOURCE")[0].value
        pts = list(e.get_points("xy"))
        if e.dxf.layer == "RUNWAY_AXIS":
            context.append(("runway", sh.LineString(pts).buffer(22, cap_style="flat")))
        elif e.dxf.layer == "WORKS":
            data["site"] = Polygon(pts)
        elif src == "OSM way/522139996 v6":
            data["terminal"] = Polygon(pts)
        elif src == "OSM way/1456198967 v1":
            data["gtc"] = Polygon(pts)
        else:
            context.append(("stone", Polygon(pts)))
    for k in ("terminal", "site", "gtc"):
        if not data[k].is_valid:
            raise ValueError(k)
    return data, context


def canopy(mesh, cx, axis):
    """Folded eaves and the lens share the original hall's oar spacing."""
    boat = design.BOAT

    def roof(x, y, rise=0):
        return (
            cx + x,
            axis + y,
            39.3
            + 3.2 * math.sin(math.pi * x / 300) ** 4
            - 5.2 * (y / 144) ** 2
            + 1.1 * math.cos(y / 43)
            + rise,
        )

    def tile(x0, x1, y0, y1, material, rise=0):
        mesh.add(
            "Roof",
            material,
            quad(
                *[roof(x, y, rise) for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
            ),
        )

    # Use the very same surface grid for the roof and the glazed inserts.
    for x in range(-150, 150, 3):
        for y in range(-129, 141, 3):
            tile(x, x + 3, y, y + 3, "sky" if -108 <= y < -102 else "porcelain")
            if x % 6 == 0:
                tile(x, x + 0.17, y, y + 3, "stone", 0.055)
        for y in [-129, 141]:
            a, b = roof(x, y), roof(x + 3, y)
            mesh.add(
                "Roof", "rim", quad(a, b, (*b[:2], b[2] - 1.9), (*a[:2], a[2] - 1.9))
            )
    # Close the clerestory between the glazing and the roof eaves.
    for x in [-150, 150]:
        for y in range(-105, 141, 3):
            a, b = roof(x, y), roof(x, y + 3)
            mesh.add(
                "Roof", "rim", quad(a, b, (*b[:2], b[2] - 1.8), (*a[:2], a[2] - 1.8))
            )
            mesh.add("Facade", "window", quad(a, b, (*b[:2], 32.8), (*a[:2], 32.8)))
    for y in (-104, 140):
        for x in range(-150, 150, 3):
            a, b = roof(x, y), roof(x + 3, y)
            mesh.add("Facade", "window", quad(a, b, (*b[:2], 32.8), (*a[:2], 32.8)))
    for side in [-1, 1]:
        for i in range(-6, 7):
            x = design.OAR_PITCH_M * i
            begin, end = design.OAR_BLADES_M[abs(i)]
            for y in range(0, end):
                w = design.OAR.blade_width / 2 if y >= begin else 0.55
                tile(x - w, x + w, side * y, side * (y + 1), "strip", 0.23)
        for x in range(-int(boat.half_length), int(boat.half_length)):
            a, b = side * boat.half(x), side * boat.half(x + 1)
            for j in range(4):
                mesh.add(
                    "Roof",
                    "sky" if (x % 6) else "strip",
                    quad(
                        *[
                            roof(
                                px,
                                y * k / 4,
                                0.48
                                + 1.9 * (1 - (k / 4) ** 2) * abs(y) / boat.half_width,
                            )
                            for px, y, k in [
                                (x, a, j),
                                (x + 1, b, j),
                                (x + 1, b, j + 1),
                                (x, a, j + 1),
                            ]
                        ]
                    ),
                )
            mesh.add(
                "Roof",
                "copper",
                quad(
                    roof(x, a, 0.5),
                    roof(x + 1, b, 0.5),
                    roof(x + 1, b + 0.95 * side, 0.5),
                    roof(x, a + 0.95 * side, 0.5),
                ),
            )


def campus(data, context, levels):
    mesh = Meshes()
    t, g = data["terminal"], data["gtc"]
    # The straight frontage on way v6 gives a provisional axis and curb offset.
    a, b = list(t.exterior.coords)[32:34]
    cx = (a[0] + b[0]) / 2
    front = (a[1] + b[1]) / 2 + 24
    axis = front + design.BOAT_AXIS_Y
    z = levels["F3_CURB"]  # proximity hypothesis, not a measured hall elevation
    f = levels["T1_F2"]
    mesh.slab("Context", "sand", data["site"], -1.4, 0.5)
    for mat, p in context:
        mesh.slab("Context", mat, p, -0.88, 0.22 if mat == "runway" else 9)
    mesh.slab("Ground", "paving", t.buffer(32, join_style="mitre"), -0.8, 0.47)
    mesh.slab("Arrivals", "stone", t, -0.32, 0.32)
    mesh.curtain("Arrivals", t, 0, f - 0.6, 8)
    mesh.slab("Concourse", "porcelain", t.buffer(0.9), f - 0.6, 0.6)
    mesh.curtain("Concourse", t, f, z - f - 0.6)
    core = box(cx - 150, front, cx + 150, axis + 140)
    wings = t.difference(core.union(box(cx - 155, front - 35, cx + 155, front + 1)))
    mesh.slab("Canopy", "rim", wings.buffer(2, join_style="mitre"), z - 0.6, 1.2)
    # Skylight bands follow the wing envelopes; their widths are illustrative.
    inset = wings.buffer(-8, join_style="mitre")
    mesh.slab("Canopy", "sky", inset, z + 0.62, 0.16)
    mesh.slab(
        "Canopy", "porcelain", wings.buffer(-11, join_style="mitre"), z + 0.81, 0.43
    )
    mesh.slab("Facade", "stone", core, z - 0.6, 0.55)
    for part in sh.get_parts(inset):
        pts = list(part.exterior.coords)
        for a, b in pairwise(pts):
            length = math.dist(a, b)
            if length < 25:
                continue
            vec = (np.array(b) - a) / length
            across = np.array([-vec[1], vec[0]])
            for pt in np.linspace(a, b, round(length / 8), endpoint=False):
                mesh.bar(
                    "Canopy",
                    "fin",
                    pt - 3.1 * across,
                    pt + 3.1 * across,
                    0.45,
                    z + 0.79,
                    0.08,
                )
    mesh.curtain("Facade", core, z, 18, 5)
    for level in (z + 5, z + 11, z + 17):
        mesh.bar(
            "Facade", "fin", (cx - 150, front), (cx + 150, front), 1.6, level, 0.32
        )
    for i in range(-7, 8):
        x = cx + i * 19.6
        mesh.bar("Facade", "rim", (x, front - 2), (x, front - 3), 1.2, z, 18)
    canopy(mesh, cx, axis)
    # The landside candidate is never merged into the terminal footprint.
    for group, key, col in [
        ("Rail", "GTC_B2", "rail"),
        ("Taxi", "B1", "basement"),
        ("Bus", "F1", "fin"),
        ("Transfer", "GTC_F2", "porcelain"),
    ]:
        h = levels[key]
        mesh.slab(group, col, g, h - 0.58, 0.58)
        if group in ("Bus", "Transfer"):
            mesh.curtain(group, g, h, 7.35, 8)
    mesh.slab("TransitRoof", "rim", g.buffer(1.5), levels["GTC_F2"] + 7.35, 0.65)
    # 01:27 in BV1bBsw6HE96 shows planted terraces flanking the centre.
    # This is a massing study. No surveyed setbacks or individual room outlines.
    for side in [-1, 1]:
        for row in range(2):
            mid = cx + side * 120
            back = -472 + row * 91
            for level in range(3):
                x = mid + side * level * 4
                w = 65 - level * 9
                y = back + level * 8
                footprint = box(x - w, y, x + w, back + 79 - level * 3)
                h = 16 + level * 3.85
                mesh.slab("TransitRoof", "window", footprint, h, 3.15)
                mesh.slab("TransitRoof", "rim", footprint.buffer(1.6), h + 3.15, 0.52)
                mesh.slab(
                    "TransitRoof", "grass", footprint.buffer(-1.3), h + 3.67, 0.18
                )
                for dx in (-35, -20, 10):
                    mesh.bar(
                        "TransitRoof",
                        "mint",
                        (x + dx, y + 4),
                        (x + dx, y + 10),
                        10,
                        h + 3.85,
                        0.28,
                    )
            for i in range(-3, 4):
                mesh.bar(
                    "TransitRoof",
                    "fin",
                    (x - 31, y + 21 + i * 2.8),
                    (x + 31, y + 21 + i * 2.8),
                    1.5,
                    h + 3.87,
                    0.46,
                )
    for dx in [-37, 37]:
        mesh.slab(
            "TransitRoof",
            "sky",
            box(cx + dx - 10, -391, cx + dx + 10, -302),
            16.03,
            0.55,
        )
        for y in range(-390, -302, 7):
            mesh.bar(
                "TransitRoof",
                "rim",
                (cx + dx - 10, y),
                (cx + dx + 10, y),
                0.55,
                16.6,
                0.24,
            )
    mesh.slab(
        "Curb", "steel", box(cx - 210, front - 32, cx + 210, front - 2), z - 0.9, 0.9
    )
    for y in (front - 29,):
        mesh.bar("Curb", "rim", (cx - 210, y), (cx + 210, y), 0.35, z, 0.75)
    for y in (front - 13, front - 21):
        for x in np.arange(cx - 207, cx + 202, 11):
            mesh.bar("Curb", "rim", (x, y), (x + 6, y), 0.33, z + 0.04, 0.06)
    for x in np.arange(cx - 192, cx + 194, 24):
        mesh.bar("Curb", "stone", (x, front - 25), (x, front - 10), 1.6, 0, z - 0.9)
    # A visual placeholder on the assumed centreline, never a path for simulation.
    # Intersect both actual plan edges instead of guessing the endpoint Y values.
    centreline = sh.LineString([(cx, -900), (cx, 0)])
    y0 = centreline.intersection(g).bounds[3]
    y1 = centreline.intersection(t).bounds[1]
    if not y0 < y1:
        raise ValueError("Check the landside candidate and the T1 frontage")
    z0, z1 = levels["GTC_F2"], levels["T1_F2"]
    for dx in (-11, 11):
        mesh.bar("Link", "glazing", (cx + dx, y0), (cx + dx, y1), 0.32, z1, 5.6)
        for y in np.linspace(y0, y1, 13):
            mesh.bar(
                "Link", "warm", (cx + dx - 0.3, y), (cx + dx + 0.3, y), 0.43, z1, 5.9
            )
        mesh.bar("Link", "amber", (cx + dx, y0), (cx + dx, y1), 1.35, z1 + 5.6, 0.5)
    for dz, mat in [(0, "warm"), (5.65, "sky")]:
        mesh.add(
            "Link",
            mat,
            quad(
                (cx - 11, y0, z0 + dz),
                (cx + 11, y0, z0 + dz),
                (cx + 11, y1, z1 + dz),
                (cx - 11, y1, z1 + dz),
            ),
        )
    for y in np.linspace(y0, y1, 13):
        mesh.bar("Link", "amber", (cx - 11, y), (cx + 11, y), 0.42, z1 + 5.9, 0.22)
    views = walk.add_details(mesh, t, cx, front, z, f)
    return mesh, (cx, front, z), views


def array(pts):
    a = np.asarray(pts, dtype="f").reshape(-1, 3, 3)
    if not np.isfinite(a).all():
        raise ValueError("Invalid point")
    n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    return np.ascontiguousarray(a[np.linalg.norm(n, axis=1) > 1.0e-6].reshape(-1, 3))


def compose(mesh, hall, offset, out, sha):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/XMN").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root.SetCustomDataByKey("study", "Visual only. Estimates, not surveyed.")
    root.SetCustomDataByKey("map", cad.OSM_NOTICE)
    for (key, mat), points in mesh.tri.items():
        parent = UsdGeom.Xform.Define(stage, f"/XMN/{key}").GetPrim()
        parent.SetCustomDataByKey("explodeLevel", LIFT[key])
        if key in walk.LEVELS:
            parent.SetCustomDataByKey("placement", "Illustrative only / BV1bBsw6HE96")

        path = f"/XMN/{key}/{mat}"
        geom = UsdGeom.Mesh.Define(stage, path)
        a = array(points)
        geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(a))
        geom.CreateFaceVertexCountsAttr(
            Vt.IntArray.FromNumpy(np.full(len(a) // 3, 3, dtype=np.int32))
        )
        geom.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.arange(len(a), dtype=np.int32))
        )
        geom.CreateDoubleSidedAttr(True)
        geom.CreateSubdivisionSchemeAttr("none")
        geom.CreateDisplayColorAttr([Gf.Vec3f(*linear(mat))])
        geom.CreateExtentAttr(
            [Gf.Vec3f(*a.min(0).tolist()), Gf.Vec3f(*a.max(0).tolist())]
        )
    # Reference the authored asset. No second authored copy of 25k prims.
    xform = UsdGeom.Xform.Define(stage, "/XMN/Hall")
    xform.AddTranslateOp().Set(Gf.Vec3d(*offset))
    xform.GetPrim().SetCustomDataByKey("hallSHA256", sha)
    xform.GetPrim().SetCustomDataByKey("estimatedPlacement", True)
    stage.GetPrimAtPath("/XMN/Link").SetCustomDataByKey(
        "study", "Hypothetical envelope only. No surveyed span, gradient or clearance."
    )
    filename = out / "xiangan.usdc"
    stage.GetRootLayer().Export(str(filename))
    stage = Usd.Stage.Open(str(filename))
    ref = stage.GetPrimAtPath("/XMN/Hall")
    ref.GetReferences().AddReference(os.path.relpath(hall, out), "/World")
    for name in ("Lights", "Motions", "People", "Events", "Robot"):
        stage.OverridePrim(f"/XMN/Hall/{name}").SetActive(False)
    if not stage.GetPrimAtPath("/XMN/Hall/Layout/floor"):
        raise ValueError("Hall reference unresolved")
    stage.GetRootLayer().Save()
    return stage


def hall_preview(scene, offset):
    # Lightweight cutaway: static furnishings, no ceiling or actors.
    names = {
        "floor": "porcelain",
        "column": "fin",
        "checkin_counter": "warm",
        "information_desk": "island",
        "led_screen": "blue",
        "kiosk": "teal",
        "stanchion": "steel",
        "queue_belt": "ink",
        "baggage_belt": "slate",
        "display": "ink",
        "elevator": "steel",
        "door": "sky",
        "monitor": "ink",
        "baggage_scale": "fin",
        "sign": "slate",
    }
    mesh = Meshes()
    for _, p in cad.layout_bridge.parts(scene):
        key = p["class"]
        if key not in names or p["pos"][2] > 10:
            continue
        if key == "floor" and p["name"] != "floor":
            continue
        if key == "column" and not p["obstacle"]:
            continue
        if key == "led_screen" and "_ring_" not in p["name"]:
            continue
        w, i, j, k = p["quat"]
        if abs(i) + abs(j) > 0.001:
            continue
        x, y, z = np.add(p["pos"], offset)
        if p["shape"] == "box":
            a, b, h = p["size"]
        elif p["shape"] == "cylinder":
            a, h = p["size"]
            b = a
        else:
            continue
        if key == "column":
            h = 3.25
            z = offset[2] + h
        dx, dy = a * (1 - 2 * k * k), a * 2 * w * k
        mesh.bar(
            "Hall", names[key], (x - dx, y - dy), (x + dx, y + dy), 2 * b, z - h, 2 * h
        )
    return mesh


def glb(stage, hall_mesh):
    """Pack nonindexed, flat-shaded triangles, converting Z-up to glTF Y-up."""
    doc = {
        "asset": {
            "version": "2.0",
            "copyright": cad.OSM_NOTICE,
            "generator": "XMN study",
        },
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "bufferViews": [],
        "accessors": [],
    }
    blob = bytearray()

    def emit(group, mat, a):
        if len(a) == 0:
            return
        idx = len(doc["nodes"])
        attrs = {"POSITION": idx}
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=34962)
        )
        a = a[:, [0, 2, 1]].copy()
        a[:, 2] *= -1
        blob.extend(a.astype("<f4").tobytes())
        doc["accessors"].append(
            dict(
                bufferView=idx,
                componentType=5126,
                count=len(a),
                type="VEC3",
                min=a.min(0).tolist(),
                max=a.max(0).tolist(),
            )
        )
        doc["materials"].append(
            dict(
                name=mat,
                doubleSided=True,
                pbrMetallicRoughness={
                    "baseColorFactor": [*linear(mat), 1],
                    "metallicFactor": 0.08,
                    "roughnessFactor": 0.61,
                },
            )
        )
        doc["meshes"].append({"primitives": [dict(attributes=attrs, material=idx)]})
        doc["nodes"].append(
            {
                "name": group + "_" + mat,
                "mesh": idx,
                "extras": {"layer": group, "level": LIFT[group]},
            }
        )
        doc["scenes"][0]["nodes"].append(idx)

    for group in stage.GetDefaultPrim().GetChildren():
        if group.GetName() == "Hall":
            continue
        for prim in group.GetChildren():
            emit(
                group.GetName(),
                prim.GetName(),
                np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()),
            )
    for (group, mat), pts in hall_mesh.tri.items():
        emit(group, mat, array(pts))
    doc["buffers"] = [{"byteLength": len(blob)}]
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    return (
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(head) + len(blob), len(head), b"JSON"
        )
        + head
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.cad / "manifest.json").read_text(encoding="utf-8"))
    hall = args.scene / "world.usdc"
    replay = args.scene / "web/replay.html"
    sha = hashlib.sha256(hall.read_bytes()).hexdigest()
    track = json.loads((args.scene / "web/track.json").read_text(encoding="utf-8"))
    if sha != manifest["usd_sha256"] or sha != track["world_sha256"]:
        raise ValueError("Regenerate CAD for current hall")
    if hashlib.sha256(args.three.read_bytes()).hexdigest() != THREE:
        raise ValueError("Three.js mismatch")
    with tarfile.open(args.three) as archive:
        license_text = archive.extractfile("package/LICENSE").read().decode()
        three = archive.extractfile("package/build/three.cjs").read().decode()
    data, context = read_site(args.cad)
    mesh, offset, near = campus(
        data, context, manifest["section"]["design_elevations_m"]
    )
    stage = compose(mesh, hall, offset, out, sha)
    hall_mesh = hall_preview(cad.world.open_world(hall), offset)
    payload = glb(stage, hall_mesh)
    (out / "xiangan.glb").write_bytes(payload)
    report = {
        "source": manifest,
        "hall_offset_estimate_m": offset,
        "units": "m",
        "source_dxf_sha256": hashlib.sha256(
            (args.cad / "site.dxf").read_bytes()
        ).hexdigest(),
        "link": {
            "status": "visual hypothesis only",
            "measured_profile": False,
            "navigable": False,
            "length_m": None,
            "gradient": None,
        },
        "gtc_candidate": "OSM way/1456198967 v1",
        "groups": LIFT,
        "view_frames": near,
        "detail_source": "https://www.bilibili.com/video/BV1bBsw6HE96/",
        "detail_times": {"curb": [90, 96], "pier": [157, 170]},
        "limitations": [
            "B pier and curb are samples. Signs are not georeferenced.",
            "OSM outlines. Facade, roof and building heights are estimates.",
            "GTC, hall placement and curb unverified. Link is symbolic.",
            "GLB simplifies the USD hall. No actors, collisions or navigation.",
        ],
    }
    (out / "study.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    html = html.replace(
        "@@WALKJS@@",
        Path(__file__).with_name("xiangan_walk.js").read_text(encoding="utf-8"),
    )
    html = html.replace("@@NEAR@@", json.dumps(near))
    html = html.replace("@@DATA@@", base64.b64encode(payload).decode()).replace(
        "@@OFFSET@@", json.dumps(offset)
    )
    html = html.replace(
        "@@THREE@@", f"/* {license_text} */\n(function(exports){{{three}}})(THREE);"
    )
    (out / "index.html").write_text(html, encoding="utf-8")
    for key, origin in [("hall.html", replay), ("cad", args.cad)]:
        dest = out / key
        if dest.is_symlink() and dest.resolve() == origin.resolve():
            continue
        dest.symlink_to(
            os.path.relpath(origin, out), target_is_directory=origin.is_dir()
        )
    with ZipFile(out / "xiangan-3d.zip", "w", ZIP_DEFLATED) as z:
        for f in ("index.html", "xiangan.glb", "study.json", "hall.html"):
            z.write(out / f, f)
        for f in (
            "subset.osm",
            "site.dxf",
            "hall.dxf",
            "t1.dxf",
            "section.dxf",
            "index.html",
            "manifest.json",
        ):
            z.write(args.cad / f, "cad/" + f)
    print(f"Exported {len(payload):,} GLB bytes, estimated transform {offset}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("outputs/mujoco")
    parser.add_argument("--cad", type=Path, default=root / "reports/xiangan-cad")
    parser.add_argument("--scene", type=Path, default=root / "current/xiangan-t1-0")
    parser.add_argument("--out", type=Path, default=root / "reports/xiangan-3d")
    parser.add_argument("--three", type=Path, default=root / "assets/three-0.180.0.tgz")
    run(parser.parse_args())
