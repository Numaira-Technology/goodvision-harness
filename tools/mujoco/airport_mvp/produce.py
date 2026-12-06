"""Produce clips: the whole pipeline for many seeds, one command.

    python tools/mujoco/airport_mvp/produce.py --out outputs/mujoco/dataset \
        --layouts xiangan-t1,generated --seeds 0-19 --mode train --jobs 4

For each layout and seed it plays the scenario (scenario.py), walks the
Go1 along the route (walk_robot.py), records the world (record_world.py)
and renders the robot camera through the clip's camera model with its
labels (render_route.py). Each clip lands in <out>/<layout>-<seed>/ and
gets one line in <out>/manifest.jsonl: its video, labels, events and the
variation it was drawn with, so a training set can be filtered by any of
them (a background or people ablation, say).

--mode train draws colours, light, crowd, camera and sensor per seed
(variation.sample); --mode demo keeps the site as it looks and the camera
ideal (variation.DEMO). A clip whose result.json exists is kept, so an
interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOL = Path(__file__).resolve().parent


def seeds(spec: str) -> list[int]:
    """'0-3,7' -> [0, 1, 2, 3, 7]."""
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def _run(step: str, *args) -> None:
    command = [sys.executable, str(TOOL / step), *map(str, args)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{step} failed:\n{done.stderr[-2000:]}")


def clip(out: Path, layout: str, seed: int, mode: str, labels_only: bool) -> dict:
    """Run one clip's pipeline; return its manifest entry."""
    folder = out / f"{layout}-{seed}"
    run = folder / "run"
    if not (run / "result.json").exists():
        vary = ["--vary"] if mode == "train" else []
        _run("scenario.py", "--layout", layout, "--seed", seed, "--out", folder, *vary)
        _run("walk_robot.py", folder / "route.json", "--out", folder / "go1")
        _run("record_world.py", folder, "--trace", folder / "go1/robot-trace.csv")
        only = ["--labels-only"] if labels_only else []
        _run("render_route.py", folder / "world.usdc", "--out", run,
             "--sensor", folder / "scene.json", *only)  # fmt: skip
    scene = json.loads((folder / "scene.json").read_text())
    result = json.loads((run / "result.json").read_text())
    return {
        "clip": f"{folder.name}/run/walk.mp4",
        "labels": f"{folder.name}/run/labels.json",
        "layout": layout,
        "seed": seed,
        "mode": mode,
        "events": scene["events"],
        "variation": scene["variation"],
        "frames": result.get("frames"),
        "render_ms_per_frame": result.get("render_ms_per_frame"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layouts", default="xiangan-t1,generated")
    parser.add_argument("--seeds", default="0", help="e.g. 0-19 or 0,3,7")
    parser.add_argument("--mode", choices=("train", "demo"), default="train")
    parser.add_argument("--jobs", type=int, default=1, help="clips in parallel")
    parser.add_argument(
        "--labels-only", action="store_true", help="labels without video (fast)"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    work = [(lay, s) for lay in args.layouts.split(",") for s in seeds(args.seeds)]
    with ThreadPoolExecutor(args.jobs) as pool:
        entries = list(
            pool.map(
                lambda w: clip(args.out, w[0], w[1], args.mode, args.labels_only),
                work,
            )
        )
    lines = [json.dumps(e, ensure_ascii=False) for e in entries]
    (args.out / "manifest.jsonl").write_text("\n".join(lines) + "\n")
    print(f"{len(entries)} clips; manifest at {args.out / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
