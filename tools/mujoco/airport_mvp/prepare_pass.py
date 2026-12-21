"""Stage matched actions at one mark on an existing Go1 walk.

Use a single-fall scenario and a 12 s stretch of the +Y aisle. All scenes
reuse the recorded camera, cast, clock and background traffic. Use --occlusion
for three actions with the same approach and heading. After recording, run
clear_view.py on each world to generate the corresponding control.
Use --keyframes for the braced stumble and the one-knee shoe tie.
Add --fall-seed N to vary just the stumble while preserving its onset.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

from travelers.assets import seeded_cast


def prepare(
    scene: Path,
    out: Path,
    start: float,
    x: float,
    y: float,
    *,
    occlusion: bool = False,
    keyframes: bool = False,
    fall_seed: int | None = None,
) -> None:
    if fall_seed is not None and not keyframes:
        raise ValueError("A fall seed requires --keyframes")
    with (scene / "go1/robot-trace.csv").open(newline="", encoding="utf-8") as file:
        trace = csv.DictReader(file)
        rows = [r for r in trace if start <= float(r["t_s"]) < start + 12]
    if len(rows) != 600 or any(
        abs(float(row["t_s"]) - start - i / 50) > 1e-5 for i, row in enumerate(rows)
    ):
        raise ValueError("Expected 12 seconds of the 50 Hz Go1 trace")
    if not math.isfinite(x) or not float(rows[0]["y"]) < y < float(rows[-1]["y"]):
        raise ValueError("The robot must pass the mark on a +Y aisle")
    closest = min(rows, key=lambda r: math.hypot(float(r["x"]) - x, float(r["y"]) - y))
    info = json.loads((scene / "scene.json").read_text(encoding="utf-8"))
    events = json.loads((scene / "events.json").read_text(encoding="utf-8"))
    if [e["type"] for e in events["events"]] != ["fall"]:
        raise ValueError("Generate a single-fall scene with --events fall")
    event = events["events"][0]
    (name,) = event["actors"]
    actors = json.loads((scene / "people.json").read_text(encoding="utf-8"))
    lead = next(a for a in actors["actors"] if a["name"] == name)
    onset = start + (2.4 if keyframes else 1.6)
    lead.update(x=x, y=y, yaw_deg=-90 if occlusion else 10)
    lead["event"]["start_s"] = onset
    event.update(
        x=x,
        y=y,
        start_s=onset,
        end_s=float(rows[-1]["t_s"]),
        robot_passes_s=float(closest["t_s"]),
    )
    cast = seeded_cast(actors["actors"], info["seed"])
    role = dict(model="Male_Adult_10", height_m=1.86, build=1.015, walk_in_s=1.6)

    if keyframes:
        lead["yaw_deg"] = -19
        role = dict(model="Male_Adult_10", height_m=1.76, build=1.015, keyframes=True)

    out.mkdir(parents=True)
    with (out / "shot.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    actions = ("fall", "laces", "bend") if occlusion else ("fall", "laces")
    for action in actions:
        target = out / action
        target.mkdir()
        if action == "fall":
            cast[name] = role.copy() if keyframes else dict(role, fall_style="side")
            if fall_seed is not None:
                cast[name]["fall_seed"] = fall_seed
        else:
            lead.pop("event", None)
            lead["yaw_deg"] = -51 if keyframes else -90
            kind = "kneeling_laces" if action == "laces" else action
            cast[name] = dict(role, action=dict(type=kind, start_s=onset))
            events["events"] = []
            info["events"] = []
        for filename in ("layout.json", "route.json"):
            shutil.copyfile(scene / filename, target / filename)
        for key, data in (("scene", info), ("events", events), ("people", actors)):
            (target / f"{key}.json").write_text(
                json.dumps(data, indent=2), encoding="utf-8"
            )
        (out / f"{action}.json").write_text(
            json.dumps(cast, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", required=True, type=float)
    parser.add_argument(
        "--mark", nargs=2, type=float, required=True, metavar=("X", "Y")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--occlusion",
        action="store_true",
        help="Stage a fall, waist bend and shoe tie with the same approach and heading",
    )
    mode.add_argument(
        "--keyframes",
        action="store_true",
        help="Play two hand-keyed motions with the approach and recovery included",
    )
    parser.add_argument(
        "--fall-seed", type=int, help="Vary the fall in a --keyframes pass"
    )
    args = parser.parse_args()
    if args.fall_seed is not None and not args.keyframes:
        parser.error("--fall-seed requires --keyframes")
    prepare(
        args.scene,
        args.out,
        args.start,
        *args.mark,
        occlusion=args.occlusion,
        keyframes=args.keyframes,
        fall_seed=args.fall_seed,
    )
