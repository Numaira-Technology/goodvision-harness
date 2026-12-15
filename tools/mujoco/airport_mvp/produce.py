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
ideal (variation.DEMO). Resume only matching builds.
--web adds the interactive Xiang'an viewer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from review_views import PRESETS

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
        raise RuntimeError(f"{step} failed:\n{(done.stdout + done.stderr)[-2000:]}")


def build_key(layout, seed, mode, labels_only, web, stills=False):
    """Fingerprint authoring inputs, including uncommitted changes."""
    digest = hashlib.sha256(
        json.dumps([layout, seed, mode, labels_only, web, stills]).encode()
    )
    for source in sorted(TOOL.rglob("*")):
        if (
            source.suffix in {".py", ".usda", ".js", ".html", ".json"}
            and source.is_file()
        ):
            if "references" in source.parts:
                continue
            digest.update(source.relative_to(TOOL).as_posix().encode())
            digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def clip(
    out: Path,
    layout: str,
    seed: int,
    mode: str,
    labels_only: bool,
    web: bool = False,
    stills: bool = False,
) -> dict:
    """Run one clip's pipeline; return its manifest entry."""
    folder = out / f"{layout}-{seed}"
    run = folder / "run"
    marker = folder / "build.sha256"
    key = build_key(layout, seed, mode, labels_only, web, stills)
    required = [
        folder / "world.usdc",
        folder / "scene.json",
        folder / "layout.json",
        folder / "go1/robot-trace.csv",
        folder / "go1/walk.json",
        run / "labels.json",
        run / "result.json",
    ]
    photos = folder / "stills"
    renders = [
        photos / f"{name}.{suffix}" for name in PRESETS for suffix in ("png", "sha256")
    ]
    if stills:
        required.extend(renders)
    if not labels_only:
        required.append(run / "walk.mp4")
    if web:
        required.extend(
            folder / "web" / name
            for name in ("replay.html", "track.json", "layout.json")
        )
    if not (
        marker.exists()
        and marker.read_text().strip() == key
        and all(p.is_file() for p in required)
    ):
        # Never let an interrupted build pass as complete on the next run.
        previous_build = marker.is_file()
        marker.unlink(missing_ok=True)
        vary = ["--vary"] if mode == "train" else []
        _run("scenario.py", "--layout", layout, "--seed", seed, "--out", folder, *vary)
        _run("record_world.py", folder, "--go1")

        def viewer(*extra):
            _run(
                "preview_fall.py",
                folder / "world.usdc",
                "--ground-arms",
                "--out",
                folder / "web",
                *extra,
            )

        if web:
            viewer()
        only = ["--labels-only"] if labels_only else []
        _run(
            "render_route.py",
            folder / "world.usdc",
            "--out",
            run,
            "--sensor",
            folder / "scene.json",
            *only,
        )
        if stills:
            _run("render_stills.py", folder / "world.usdc", "--views", *PRESETS)
            viewer("--stills", photos)
        elif previous_build:
            for photo in renders:
                if photo.with_suffix(".sha256").is_file():
                    photo.unlink(missing_ok=True)
        if build_key(layout, seed, mode, labels_only, web, stills) != key:
            raise RuntimeError(
                "Scene sources changed during production. Rebuild before reuse."
            )
        # Do not leave a previous build's optional output in the active slot.
        if previous_build and not web:
            for name in ("replay.html", "track.json", "layout.json"):
                (folder / "web" / name).unlink(missing_ok=True)
        if previous_build and labels_only:
            (run / "walk.mp4").unlink(missing_ok=True)
        marker.write_text(key + "\n")
    scene = json.loads((folder / "scene.json").read_text())
    result = json.loads((run / "result.json").read_text())
    return {
        "clip": None if labels_only else f"{folder.name}/run/walk.mp4",
        "viewer": f"{folder.name}/web/replay.html" if web else None,
        "build_sha256": key,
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
    parser.add_argument(
        "--web",
        action="store_true",
        help="Add the Xiang'an interactive viewer and Go1 replay",
    )
    parser.add_argument(
        "--stills",
        action="store_true",
        help="Render all seven Cycles cameras and embed them in the viewer",
    )
    args = parser.parse_args()
    if args.stills:
        args.web = True
    if args.web and args.layouts != "xiangan-t1":
        parser.error("--web requires --layouts xiangan-t1")
    args.out.mkdir(parents=True, exist_ok=True)
    work = [(lay, s) for lay in args.layouts.split(",") for s in seeds(args.seeds)]
    with ThreadPoolExecutor(args.jobs) as pool:
        entries = list(
            pool.map(
                lambda w: clip(
                    args.out,
                    w[0],
                    w[1],
                    args.mode,
                    args.labels_only,
                    args.web,
                    args.stills,
                ),
                work,
            )
        )
    lines = [json.dumps(e, ensure_ascii=False) for e in entries]
    (args.out / "manifest.jsonl").write_text("\n".join(lines) + "\n")
    print(f"{len(entries)} clips; manifest at {args.out / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
