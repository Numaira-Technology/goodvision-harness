"""Compare a scene's layout with dimensions measured on the real building.

The measurements live in references/<scene>/landmarks.json, each with its
source, method and uncertainty. Each names a measure: a function here
that reads the same quantity off layout.json. A landmark agrees when the
model is within the measurement's uncertainty.

    python tools/mujoco/airport_mvp/landmarks.py outputs/mujoco/xiangan-7/layout.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from collections.abc import Callable
from pathlib import Path

REFERENCES = Path(__file__).resolve().parent / "references"
# The LED band of an island's ring, without its fascia or back.
RING_SCREEN = re.compile(r"island_(\d+)_ring_\d+")
# An oar skylight is open where its grille's cross slats are; its blade is
# where they are wider than the shaft (a thin slot).
OAR_PART = re.compile(r"ceiling_oar_\d+")
SHAFT_HALF_M = 0.55


def _corners(obj: dict) -> list[tuple[float, float, float]]:
    """Use the same fixed-axis XYZ rotation as the USD writer."""
    if obj["shape"] != "box":
        raise ValueError(f"{obj['name']}: corners of a {obj['shape']}, only boxes")
    (x, y, z), (hx, hy, hz) = obj["pos"], obj["size"]
    angles = obj.get("euler_deg", (0, 0, obj.get("yaw_deg", 0)))
    (cx, sx), (cy, sy), (cz, sz) = [
        (math.cos(a), math.sin(a)) for a in map(math.radians, angles)
    ]
    corners = []
    for dx, dy, dz in itertools.product((-hx, hx), (-hy, hy), (-hz, hz)):
        dy, dz = cx * dy - sx * dz, sx * dy + cx * dz
        dx, dz = cy * dx + sy * dz, -sy * dx + cy * dz
        corners.append((x + cz * dx - sz * dy, y + sz * dx + cz * dy, z + dz))
    return corners


def _ring_corners(objects: list[dict]) -> list[tuple[float, float, float]]:
    """Corners of the first island's ring screen; every island's is alike."""
    rings: dict[int, list] = {}
    for obj in objects:
        match = RING_SCREEN.fullmatch(obj["name"])
        if match:
            rings.setdefault(int(match.group(1)), []).extend(_corners(obj))
    if not rings:
        raise ValueError(
            f"no ring screen in the layout: no object matches {RING_SCREEN.pattern}"
        )
    return rings[min(rings)]


def ring_head_width(objects: list[dict]) -> float:
    """Islands run along y, so the ring's width across one is its x extent."""
    xs = [c[0] for c in _ring_corners(objects)]
    return max(xs) - min(xs)


def ring_screen_bottom(objects: list[dict]) -> float:
    return min(c[2] for c in _ring_corners(objects))


def ring_screen_top(objects: list[dict]) -> float:
    return max(c[2] for c in _ring_corners(objects))


def ring_width_over_screen_bottom(objects: list[dict]) -> float:
    return ring_head_width(objects) / ring_screen_bottom(objects)


def facade_to_ring_front(objects: list[dict]) -> float:
    """The landside facade is y = 0; the ring's landside edge its least y."""
    return min(c[1] for c in _ring_corners(objects))


def _oar_blades(objects: list[dict]) -> dict[float, list[dict]]:
    """The blades' cross slats, by the oar's x."""
    blades: dict[float, list[dict]] = {}
    for obj in objects:
        across = obj["shape"] == "box" and obj["size"][0] > obj["size"][1]
        if (
            OAR_PART.fullmatch(obj["name"])
            and obj["class"] == "ceiling_slat"
            and across
            and obj["size"][0] > SHAFT_HALF_M
        ):
            blades.setdefault(round(obj["pos"][0], 1), []).append(obj)
    if not blades:
        raise ValueError("no oar skylight in this layout")
    return blades


def _blade_length(slats: list[dict]) -> float:
    ys = [s["pos"][1] for s in slats]
    return max(ys) - min(ys)


def oar_blade_width(objects: list[dict]) -> float:
    return max(2 * s["size"][0] for b in _oar_blades(objects).values() for s in b)


def oar_blade_evenness(objects: list[dict]) -> float:
    """The narrowest cross slat over the widest, along each blade clear of
    its round ends; the least over the oars. 1 for a blade as wide all along."""
    out = 1.0
    for slats in _oar_blades(objects).values():
        ys = [s["pos"][1] for s in slats]
        width = max(2 * s["size"][0] for s in slats)
        inner = [
            2 * s["size"][0]
            for s in slats
            if min(ys) + width <= s["pos"][1] <= max(ys) - width
        ]
        if inner:
            out = min(out, min(inner) / max(inner))
    return out


def middle_oar_blade_length(objects: list[dict]) -> float:
    blades = _oar_blades(objects)
    return _blade_length(blades[min(blades, key=abs)])


def end_oar_blade_length(objects: list[dict]) -> float:
    blades = _oar_blades(objects)
    return _blade_length(blades[max(blades, key=abs)])


MEASURES: dict[str, Callable[[list[dict]], float]] = {
    "ring_head_width": ring_head_width,
    "ring_screen_bottom": ring_screen_bottom,
    "ring_screen_top": ring_screen_top,
    "ring_width_over_screen_bottom": ring_width_over_screen_bottom,
    "facade_to_ring_front": facade_to_ring_front,
    "oar_blade_width": oar_blade_width,
    "oar_blade_evenness": oar_blade_evenness,
    "middle_oar_blade_length": middle_oar_blade_length,
    "end_oar_blade_length": end_oar_blade_length,
}


def load(scene: str) -> list[dict]:
    path = REFERENCES / scene.replace("-", "_") / "landmarks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "goodvision.landmarks" or data.get("version") != 1:
        raise ValueError(f"{path}: not goodvision.landmarks version 1")
    for landmark in data["landmarks"]:
        if landmark["measure"] not in MEASURES:
            raise ValueError(
                f"{path}: {landmark['name']} names measure {landmark['measure']!r}; "
                f"add a function reading it off layout.json to landmarks.MEASURES "
                f"(known: {', '.join(sorted(MEASURES))})"
            )
        for key in ("value", "uncertainty", "unit", "source", "method"):
            if key not in landmark:
                raise ValueError(f"{path}: {landmark['name']} has no {key}")
    return data["landmarks"]


def compare(objects: list[dict], landmarks: list[dict]) -> list[dict]:
    rows = []
    for landmark in landmarks:
        model = MEASURES[landmark["measure"]](objects)
        error = model - landmark["value"]
        rows.append(
            {
                "name": landmark["name"],
                "measured": landmark["value"],
                "uncertainty": landmark["uncertainty"],
                "model": round(model, 3),
                "error": round(error, 3),
                "agrees": abs(error) <= landmark["uncertainty"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layout", type=Path, help="the scene generator's layout.json")
    parser.add_argument("--scene", default="xiangan-t1")
    args = parser.parse_args()
    objects = json.loads(args.layout.read_text(encoding="utf-8"))["objects"]
    for row in compare(objects, load(args.scene)):
        mark = "ok " if row["agrees"] else "OFF"
        print(
            f"{mark} {row['name']:32s} measured {row['measured']:7.2f} "
            f"+-{row['uncertainty']:<5.2f} model {row['model']:7.2f} "
            f"error {row['error']:+.2f}"
        )


if __name__ == "__main__":
    main()
