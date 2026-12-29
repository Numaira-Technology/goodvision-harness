"""Produce clips: the whole pipeline for many seeds, one command.

    python tools/mujoco/airport_mvp/produce.py --out outputs/mujoco/dataset \
        --layouts xiangan-t1,generated --seeds 0-19 --mode train --jobs 4

For each layout and seed it plays the scenario (scenario.py), records the
world while the Go1 walks that same stage (record_world.py --go1)
and renders the robot camera through the clip's camera model with its
labels (render_route.py). Each clip lands in <out>/<layout>-<seed>/ and
gets one line in <out>/manifest.jsonl: its video, labels, events and the
variation it was drawn with, so a training set can be filtered by any of
them (a background or people ablation, say).

--mode train draws colours, light, crowd, camera and sensor per seed
(variation.sample); --mode demo keeps the site as it looks and the camera
ideal (variation.DEMO). A clip is reused only when its saved request and
source fingerprint match and all requested artifacts still exist.
--web adds the interactive Xiang'an viewer; --stills also renders its Cycles views.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from review_views import PRESETS

TOOL = Path(__file__).resolve().parent
SOURCE_GLOBS = (
    "*.py",
    "assets/*.py",
    "layouts/*.py",
    "mjcf/*.py",
    "travelers/*.py",
    "travelers/*.csv",
    "travelers/roster.json",
    "usd_schema/plugInfo.json",
    "usd_schema/generatedSchema.usda",
    "xiangan_web/*.js",
    "xiangan_web/*.html",
)
MARKER = "pipeline-request.json"
REQUIRED_OUTPUTS = (
    "scene.json",
    "layout.json",
    "people.json",
    "events.json",
    "route.json",
    "go1/robot-trace.csv",
    "world.usdc",
    "run/result.json",
    "run/labels.json",
)
OTHER_OUTPUTS = (
    "go1/walk.json",
    "run/camera-trace.csv",
    "run/event-visibility.csv",
    "run/scene.xml",
)
VIDEO = "run/walk.mp4"
WEB = ("web/replay.html", "web/track.json", "web/layout.json")
STILLS = tuple(
    f"stills/{view}.{suffix}" for view in PRESETS for suffix in ("png", "sha256")
)


def seeds(spec: str) -> list[int]:
    """'0-3,7' -> [0, 1, 2, 3, 7]."""
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def _run(step: str, *args) -> None:
    command = [sys.executable, str(TOOL / step), *map(str, args)]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(f"{step} failed:\n{(done.stdout + done.stderr)[-2000:]}")


def _source_digest() -> str:
    """Fingerprint source/schema, never a caller's generated output tree."""
    digest = hashlib.sha256()
    sources = {path for pattern in SOURCE_GLOBS for path in TOOL.glob(pattern)}
    for path in sorted(sources):
        if path.is_file():
            digest.update(path.relative_to(TOOL).as_posix().encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _required_outputs(request: dict) -> tuple[str, ...]:
    video = () if request["labels_only"] else (VIDEO,)
    web = WEB if request["web"] else ()
    return (*REQUIRED_OUTPUTS, *video, *web, *(STILLS if request["stills"] else ()))


def _unrequested_outputs(folder: Path, request: dict) -> list[str]:
    names = [VIDEO] if request["labels_only"] else []
    if not request["web"]:
        names += WEB
    if not request["stills"]:
        # Only a still this pipeline rendered has a digest beside it.
        for view in PRESETS:
            if (folder / f"stills/{view}.sha256").is_file():
                names += [f"stills/{view}.png", f"stills/{view}.sha256"]
    return names


def _assets(folder: Path) -> list[str]:
    return sorted(p.name for p in (folder / "avatars").glob("*") if p.is_file())


def _cache_matches(folder: Path, request: dict) -> bool:
    try:
        saved = json.loads((folder / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if "cast" in request:
        if not isinstance(saved, dict):
            return False
        files = saved.pop("avatar_files", None)
        available = set(_assets(folder))
        if not isinstance(files, list) or not all(
            isinstance(name, str) and name in available for name in files
        ):
            return False
    return saved == request and all(
        (folder / name).is_file() for name in _required_outputs(request)
    )


def _rebuild(out: Path, folder: Path, request: dict, cast: Path | None = None) -> None:
    """Build from scratch, then publish only this pipeline's named outputs."""
    out.mkdir(parents=True, exist_ok=True)
    # A sibling preserves the recorded paths to shared assets outside the clip.
    with tempfile.TemporaryDirectory(prefix=".clip-build-", dir=out) as temp:
        build = Path(temp)
        run = build / "run"
        vary = ["--vary"] if request["mode"] == "train" else []
        _run("scenario.py", "--layout", request["layout"], "--seed", request["seed"],
             "--out", build, *vary)  # fmt: skip
        dress = ["--cast", cast] if cast else []
        _run("record_world.py", build, "--go1", *dress)

        def viewer(*extra):
            _run("preview_fall.py", build / "world.usdc", "--ground-arms",
                 "--out", build / "web", *extra)  # fmt: skip

        if request["web"]:
            viewer()
        only = ["--labels-only"] if request["labels_only"] else []
        _run("render_route.py", build / "world.usdc", "--out", run,
             "--sensor", build / "scene.json", *only)  # fmt: skip
        if request["stills"]:
            _run("render_stills.py", build / "world.usdc", "--views", *PRESETS)
            viewer("--stills", build / "stills")
        required = _required_outputs(request)
        missing = [name for name in required if not (build / name).is_file()]
        if missing:
            raise RuntimeError(f"pipeline finished without: {', '.join(missing)}")
        # Exported skins reference adjacent textures, not the offline FBX cache.
        marker = request.copy()
        if cast:
            marker["avatar_files"] = _assets(build)
        if _source_digest() != request["source_digest"]:
            raise RuntimeError(
                "Scene sources changed during production. Rebuild before reuse."
            )
        (build / MARKER).write_text(
            json.dumps(marker, sort_keys=True) + "\n", encoding="utf-8"
        )
        for parent in (
            folder,
            *(folder / n for n in ("run", "go1", "web", "stills", "avatars")),
        ):
            if parent.is_symlink():
                raise ValueError(f"refusing to publish through a symlink: {parent}")
        # Invalidate just before publication, not during an unsuccessful build.
        (folder / MARKER).unlink(missing_ok=True)
        images = [f"avatars/{f}" for f in marker.get("avatar_files", [])]
        for name in (*required, *OTHER_OUTPUTS, *images, MARKER):
            source, target = build / name, folder / name
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
        # Do not leave a previous build's optional output in the active slot.
        for name in _unrequested_outputs(folder, request):
            (folder / name).unlink(missing_ok=True)


def clip(
    out: Path,
    layout: str,
    seed: int,
    mode: str,
    labels_only: bool,
    web: bool = False,
    stills: bool = False,
    *,
    cast: Path | None = None,
) -> dict:
    """Run one clip's pipeline; return its manifest entry."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", layout):
        raise ValueError(f"invalid layout name: {layout!r}")
    folder = out / f"{layout}-{seed}"
    run = folder / "run"
    request = {
        "schema": 2,
        "layout": layout,
        "seed": seed,
        "mode": mode,
        "labels_only": labels_only,
        "web": web,
        "stills": stills,
        "source_digest": _source_digest(),
    }
    if cast:
        # Pinned models and the seeded roster are part of the source digest.
        request["cast"] = (
            "seeded" if cast.is_dir() else hashlib.sha256(cast.read_bytes()).hexdigest()
        )
    if not _cache_matches(folder, request):
        _rebuild(out, folder, request, cast)
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8"))
    scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    return {
        "clip": None if labels_only else f"{folder.name}/run/walk.mp4",
        "viewer": f"{folder.name}/web/replay.html" if web else None,
        "build_sha256": key.hexdigest(),
        "labels": f"{folder.name}/run/labels.json",
        **({"cast": request["cast"]} if cast else {}),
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
        "--cast", type=Path, help="assignments JSON or a prepared avatars directory"
    )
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
    work = dict.fromkeys(
        (lay, s) for lay in args.layouts.split(",") for s in seeds(args.seeds)
    )
    options = {"cast": args.cast} if args.cast else {}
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
                    **options,
                ),
                work,
            )
        )
    lines = [json.dumps(e, ensure_ascii=False) for e in entries]
    (args.out / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(entries)} clips; manifest at {args.out / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
