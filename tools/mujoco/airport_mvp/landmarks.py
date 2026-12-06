"""Compare a scene's layout with dimensions measured on the real building.

The measurements live in references/<scene>/landmarks.json, each with its
source, method and uncertainty (see docs/architecture/
sim-realism-verification-20261206.md). Each names a measure: a function here
that reads the same quantity off layout.json. A landmark agrees when the
model is within the measurement's uncertainty.

    python tools/mujoco/airport_mvp/landmarks.py outputs/mujoco/xiangan-7/layout.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Callable
from pathlib import Path

REFERENCES = Path(__file__).resolve().parent / "references"
# The LED band of an island's ring, without its fascia or back.
RING_SCREEN = re.compile(r"island_(\d+)_ring_\d+")


def _corners(obj: dict) -> list[tuple[float, float, float]]:
    """The 8 corners of a box, turned by its yaw about z."""
    if obj["shape"] != "box":
        raise ValueError(f"{obj['name']}: corners of a {obj['shape']}, only boxes")
    (x, y, z), (hx, hy, hz) = obj["pos"], obj["size"]
    yaw = math.radians(obj.get("yaw_deg") or 0.0)
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + c * dx - s * dy, y + s * dx + c * dy, z + dz)
        for dx in (-hx, hx)
        for dy in (-hy, hy)
        for dz in (-hz, hz)
    ]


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


MEASURES: dict[str, Callable[[list[dict]], float]] = {
    "ring_head_width": ring_head_width,
    "ring_screen_bottom": ring_screen_bottom,
    "ring_screen_top": ring_screen_top,
    "ring_width_over_screen_bottom": ring_width_over_screen_bottom,
    "facade_to_ring_front": facade_to_ring_front,
}


def load(scene: str) -> list[dict]:
    path = REFERENCES / scene.replace("-", "_") / "landmarks.json"
    data = json.loads(path.read_text())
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
    objects = json.loads(args.layout.read_text())["objects"]
    for row in compare(objects, load(args.scene)):
        mark = "ok " if row["agrees"] else "OFF"
        print(
            f"{mark} {row['name']:32s} measured {row['measured']:7.2f} "
            f"+-{row['uncertainty']:<5.2f} model {row['model']:7.2f} "
            f"error {row['error']:+.2f}"
        )


if __name__ == "__main__":
    main()
