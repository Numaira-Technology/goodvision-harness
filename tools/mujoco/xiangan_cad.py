"""Export reference drawings for Xiang'an. Run from the repository root.

api=https://api.openstreetmap.org/api/0.6/map
curl -fsSL --compressed "$api?bbox=118.32,24.52,118.38,24.57" -o /tmp/x.osm
uv run --extra sim --with ezdxf==1.4.5 python tools/mujoco/xiangan_cad.py /tmp/x.osm

The packaged subset.osm also works offline. Map drawings and the local USD
drawing have separate coordinate frames. Never use the maps as collision data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import pairwise
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import ezdxf
from ezdxf import units, zoom
from ezdxf.enums import TextEntityAlignment

sys.path.insert(0, str(Path(__file__).parent / "airport_mvp"))
import layout_bridge
import world

ANGLE = 58.2
ORIGIN = (118.359, 24.545)
OSM_NOTICE = "© OpenStreetMap contributors | ODbL 1.0 | openstreetmap.org/copyright"
SITE, TERMINAL = "522140030", "522139996"


def project(lon, lat):
    """WGS84 geodetic to local tangent plane, then rotate to face the piers."""

    def xyz(a, b):
        e2 = 0.00669437999014
        n = 6378137 / math.sqrt(1 - e2 * math.sin(b) ** 2)
        return (
            n * math.cos(b) * math.cos(a),
            n * math.cos(b) * math.sin(a),
            n * (1 - e2) * math.sin(b),
        )

    a, b = map(math.radians, ORIGIN)
    x, y, z = [
        q - p
        for p, q in zip(
            xyz(a, b), xyz(math.radians(lon), math.radians(lat)), strict=True
        )
    ]
    east = -x * math.sin(a) + y * math.cos(a)
    north = -(x * math.cos(a) + y * math.sin(a)) * math.sin(b) + z * math.cos(b)
    t = math.radians(ANGLE)
    return east * math.cos(t) - north * math.sin(t), east * math.sin(
        t
    ) + north * math.cos(t)


def inside(point, polygon):
    x, y = point
    return (
        sum(
            (b > y) != (d > y) and x < a + (y - b) * (c - a) / (d - b)
            for (a, b), (c, d) in pairwise(polygon)
        )
        % 2
        == 1
    )


def new_doc():
    doc = ezdxf.new("R2010", units=units.M)
    doc.header["$MEASUREMENT"] = 1
    doc.appids.add("SOURCE")
    return doc


def layer(doc, key, color=7):
    if key not in doc.layers:
        doc.layers.add(key, color=color)
    return {"layer": key}


def label(doc, pos, value, h, key="NOTE"):
    doc.modelspace().add_text(
        value, height=h, dxfattribs=layer(doc, key, 7)
    ).set_placement(pos, align=TextEntityAlignment.MIDDLE_CENTER)


def path(doc, key, color, pts, source, closed=True):
    entity = doc.modelspace().add_lwpolyline(
        pts, close=closed, dxfattribs=layer(doc, key, color)
    )
    entity.set_xdata("SOURCE", [(1000, source)])


def maps(xml, out):
    root = ET.parse(xml).getroot()
    nodes = {n.attrib["id"]: n for n in root.findall("node")}
    ways = {w.attrib["id"]: w for w in root.findall("way")}

    def points(w):
        return [
            project(float(n.get("lon")), float(n.get("lat")))
            for n in (nodes[i.get("ref")] for i in w.findall("nd"))
        ]

    boundary = points(ways[SITE])
    if boundary[0] != boundary[-1]:
        raise ValueError("Expected a closed site boundary")
    docs = [new_doc(), new_doc()]
    used = set()
    subset = ET.Element(
        "osm", version="0.6", generator="xiangan_cad", attribution=OSM_NOTICE
    )
    for wid, w in ways.items():
        tags = {k.get("k"): k.get("v") for k in w.findall("tag")}
        if wid == TERMINAL:
            key, color = "T1", 4
        elif wid == SITE:
            key, color = "WORKS", 7
        elif tags.get("aeroway") == "runway":
            key, color = "RUNWAY_AXIS", 8
        elif tags.get("building"):
            key, color = "BUILDING", 8
        else:
            continue
        pts = points(w)
        closed = pts[0] == pts[-1]
        if key == "BUILDING" and (
            not closed or not all(inside(p, boundary) for p in pts[:-1])
        ):
            continue
        if key == "T1" and not closed:
            raise ValueError("Expected a closed terminal outline")
        if key == "RUNWAY_AXIS" and not any(inside(p, boundary) for p in pts):
            continue
        source = f"OSM way/{wid} v{w.get('version')}"
        for doc in docs if key == "T1" else docs[:1]:
            path(doc, key, color, pts[:-1] if closed else pts, source, closed)
        way = ET.SubElement(
            subset, "way", {k: w.attrib[k] for k in ("id", "timestamp", "version")}
        )
        for nd in w.findall("nd"):
            used.add(nd.get("ref"))
            ET.SubElement(way, "nd", ref=nd.get("ref"))
        for k in ("building", "construction:aeroway", "aeroway"):
            if k in tags:
                ET.SubElement(way, "tag", k=k, v=tags[k])
    for nid in sorted(used, reverse=True):
        subset.insert(
            0,
            ET.Element("node", {k: nodes[nid].attrib[k] for k in ("id", "lon", "lat")}),
        )
    ET.ElementTree(subset).write(
        out / "subset.osm", encoding="utf-8", xml_declaration=True
    )
    # Text offsets only. These are wayfinding regions read from the 02:16 board.
    if ways[TERMINAL].get("version") != "6":
        raise ValueError(
            "Recheck wayfinding labels against the changed terminal outline"
        )
    for ch, pos in zip(
        "ABCDEF",
        [(244, -437), (533, -132), (268, 353), (-216, 353), (-477, -132), (-415, -437)],
        strict=True,
    ):
        label(docs[1], pos, ch, 45, "DOMESTIC_GUIDE")
    label(docs[0], (0, 755), "T1", 160, "GUIDE")
    for doc, origin, h in zip(docs, [(-950, -4110), (15, -668)], [82, 17], strict=True):
        x, y = origin
        label(doc, (x, y), OSM_NOTICE, h)
        label(
            doc,
            (x, y + h * 2),
            "PRELIMINARY   /   CONSTRUCTION MAP   /   METRES   /   NOT SURVEYED",
            h,
        )
        t = math.radians(ANGLE)
        x, y = (-2690, 1990) if doc is docs[0] else (-587, 350)
        tip = (x - 3 * h * math.sin(t), y + 3 * h * math.cos(t))
        path(doc, "NORTH", 7, [(x, y), tip], "True north at origin", False)
        label(
            doc,
            (x - 4.5 * h * math.sin(t), y + 4.5 * h * math.cos(t)),
            "N",
            1.6 * h,
            "NORTH",
        )
    return docs


# Coordinates on the section's X axis are typographic spacing only.
# The six Y values were transcribed from the figure, not the video.
SECTION_SOURCE = (
    "https://www.icao.int/sites/default/files/APAC/Meetings/2025/"
    "2025%20AOP%20SG9/3-Working%20Papers/WP20-PRACTICAL-EXPLORATION-OF-"
    "INTEGRATED-CONSTRUCTION-AND-OPERATION-MODEL-IN-THE-NEW-AIRPORT-"
    "CONSTRUCTION-PROJECT.pdf#page=11"
)
DATUM = {
    "GTC_B2": -10.0,
    "B1": -4.6,
    "F1": 0.0,
    "GTC_F2": 8.0,
    "T1_F2": 7.8,
    "F3_CURB": 14.8,
}


def section():
    """Draw the published heights without asserting a length or a gradient."""
    doc = new_doc()
    source = "ICAO AOP/SG9 WP20 p11, planning section / schematic X"
    positions = {
        "GTC_B2": (0, 22, "GTC B2   RAIL"),
        "B1": (0, 22, "B1   TAXI"),
        "F1": (0, 22, "F1   BUS"),
        "GTC_F2": (0, 22, "GTC F2"),
        "T1_F2": (39, 61, "T1 F2"),
        "F3_CURB": (39, 61, "F3   CURB"),
    }
    for key, (x0, x1, caption) in positions.items():
        y = DATUM[key]
        group = "TRANSFER" if key.endswith("_F2") else "LEVELS"
        path(
            doc,
            group,
            4 if group == "TRANSFER" else 8,
            [(x0, y), (x1, y)],
            source,
            False,
        )
        label(doc, ((x0 + x1) / 2, y + 1.42), f"{caption}   {y:+.1f} m", 1.0, "DATUM")
    # Keep the gap open. The intermediate floor profile is unknown.
    label(doc, (30.5, 9.35), "LINK", 0.94, "LINK")
    label(doc, (30.5, 5.8), "PROFILE ?", 0.75, "LINK")
    for x, sign, key in [(23, 1, "GTC_F2"), (38, -1, "T1_F2")]:
        y = DATUM[key]
        path(doc, "LINK", 2, [(x, y), (x + sign * 4, y)], source, False)
        path(
            doc,
            "LINK",
            2,
            [(x + sign * 3, y + 0.55), (x + sign * 4, y), (x + sign * 3, y - 0.55)],
            source,
            False,
        )
    label(doc, (45, -3), "Y   /   DESIGN LEVEL (m)", 1.04, "KEY")
    label(doc, (45, -6), "X   /   NOT TO SCALE", 1.04, "KEY")
    label(doc, (45, -9), "2025   /   WP20   /   P.11", 0.89, "KEY")
    label(
        doc, (30, -14), "PLANNING ONLY   /   NO HALL DATUM   /   NO RAMP PROFILE", 0.95
    )
    return doc


def hall(folder):
    usd = folder / "world.usdc"
    sha = hashlib.sha256(usd.read_bytes()).hexdigest()
    stage = world.open_world(usd)
    if (
        world.metadata(stage)["goodvision:layoutSHA256"]
        != hashlib.sha256((folder / "layout.json").read_bytes()).hexdigest()
    ):
        raise ValueError("USD and recorded layout disagree")
    track = folder / "web/track.json"
    if (
        track.exists()
        and json.loads(track.read_text(encoding="utf-8"))["world_sha256"] != sha
    ):
        raise ValueError("Web replay is from another stage")
    doc = new_doc()
    rings = {}
    for _, p in layout_bridge.parts(stage):
        name = p["name"]
        x, y, _ = p["pos"]
        match = re.fullmatch(r"island_(\d+)_ring_(\d+)", name)
        if match:
            island, index = map(int, match.groups())
            rings.setdefault(island, {})[index] = (x, y)
            continue
        if name == "floor":
            key, color = "HALL", 7
            width, depth = [2 * s for s in p["size"][:2]]
        elif p["class"] == "column" and p["obstacle"]:
            key, color = "COLUMN", 7
        elif p["class"] == "checkin_counter":
            key, color = "DESK", 4
        elif p["class"] == "door":
            key, color = "DOOR_PROXY", 6
        elif p["class"] == "queue_belt" or (
            "_foot_" in name and p["class"] == "stanchion"
        ):
            key, color = "QUEUE", 8
        elif "_kiosk_base_" in name:
            key, color = "KIOSK", 3
        elif "_pod_panel_" in name:
            key, color = "POD", 3
        elif re.fullmatch(r"island_\d+_belt", name):
            key, color = "BAG_BELT", 8
        else:
            continue
        w, i, j, k = p["quat"]
        if abs(i) + abs(j) > 1e-5:
            raise ValueError(f"Unexpected tilt on {name}")
        if p["shape"] == "cylinder":
            ent = doc.modelspace().add_circle(
                (x, y), p["size"][0], dxfattribs=layer(doc, key, color)
            )
            ent.set_xdata("SOURCE", [(1000, name)])
        elif p["shape"] == "box":
            a, b = p["size"][:2]
            c, s = 1 - 2 * k * k, 2 * w * k
            path(
                doc,
                key,
                color,
                [
                    (x + u * c - v * s, y + u * s + v * c)
                    for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))
                ],
                name,
            )
        else:
            raise ValueError(name)
    if not rings:
        raise ValueError("No LED islands in stage")
    for island, group in sorted(rings.items()):
        pts = [group[n] for n in range(len(group))]
        path(doc, "LED_ABOVE", 2, pts, f"island_{island}_ring_* (panel centres)")
        xx, yy = zip(*pts, strict=True)
        label(
            doc,
            ((min(xx) + max(xx)) / 2, min(yy) - 6),
            f"I{island + 1:02}",
            2.7,
            "INDEX",
        )
    label(
        doc,
        (0, -11),
        f"3F   /   USD {sha[:12]}   /   MODEL ONLY   /   {width:g} x {depth:g} m",
        3.2,
    )
    return doc, sha


def preview(doc):
    # Reuse only entities read back from DXF, including their layer names.
    from html import escape

    groups = {}
    for e in doc.modelspace():
        key = e.dxf.layer
        if key == "NOTE":
            continue
        group = groups.setdefault(key, [])
        if e.dxftype() == "LWPOLYLINE":
            pts = " ".join(f"{x:.4f},{-y:.4f}" for x, y in e.get_points("xy"))
            tag = "polygon" if e.closed else "polyline"
            group.append(f'<{tag} points="{pts}"/>')
        elif e.dxftype() == "CIRCLE":
            x, y, _ = e.dxf.center
            group.append(f'<circle cx="{x:.4f}" cy="{-y:.4f}" r="{e.dxf.radius:.4f}"/>')
        elif e.dxftype() == "TEXT":
            x, y, _ = e.dxf.align_point
            group.append(
                f'<text x="{x:.3f}" y="{-y:.3f}" font-size="{e.dxf.height * 1.26}">'
                f"{escape(e.dxf.text)}</text>"
            )
        else:
            raise ValueError(e.dxftype())
    return "".join(
        f'<g class="{key}">{"".join(group)}</g>' for key, group in groups.items()
    )


def deliver(out, data, sha):
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    for name, content in data.items():
        page = page.replace(f"@@{name}@@", content)
    page = page.replace("@@hash@@", sha[:12]).replace("@@wp20@@", SECTION_SOURCE)
    page = page.replace("@@delta@@", f"{DATUM['GTC_F2'] - DATUM['T1_F2']:.1f}")
    (out / "index.html").write_text(page, encoding="utf-8")
    with ZipFile(out / "xiangan-cad.zip", "w", ZIP_DEFLATED) as archive:
        for file in [
            "index.html",
            "manifest.json",
            "subset.osm",
            *(f"{key}.dxf" for key in data),
        ]:
            archive.write(out / file, file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("osm", type=Path)
    parser.add_argument(
        "--scene", type=Path, default=Path("outputs/mujoco/current/xiangan-t1-0")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/mujoco/reports/xiangan-cad")
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    floor, sha = hall(args.scene)
    manifest = {
        "usd_sha256": sha,
        "map_origin_lon_lat": ORIGIN,
        "map_ccw_deg": ANGLE,
        "units": "m",
        "map_license": OSM_NOTICE,
        "section": {
            "source": SECTION_SOURCE,
            "axes": {"x": "schematic spacing only", "y": "planning elevation (m)"},
            "design_elevations_m": DATUM,
            "hall_elevation_m": None,
            "horizontal_length_m": None,
        },
        "drawings": {},
    }
    pages = {}
    for name, doc in zip(
        ("site", "t1", "hall", "section"),
        [*maps(args.osm, out), floor, section()],
        strict=True,
    ):
        zoom.extents(doc.modelspace(), factor=1.12)
        filename = out / f"{name}.dxf"
        doc.saveas(filename)
        read = ezdxf.readfile(filename)
        audit = read.audit()
        if (
            audit.errors
            or audit.fixes
            or read.units != units.M
            or len(read.modelspace()) != len(doc.modelspace())
        ):
            raise ValueError(f"DXF round trip failed on {filename}")
        pages[name] = preview(read)
        manifest["drawings"][name] = dict(
            Counter(e.dxf.layer for e in read.modelspace())
        )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    deliver(out, pages, sha)
    print(manifest)


if __name__ == "__main__":
    main()
