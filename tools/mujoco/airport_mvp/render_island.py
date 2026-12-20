"""Render a ten-second low-camera review shot, anchored to the recorded F island.

Usage from the repo root, in the sim environment with Blender and FFmpeg:
    python tools/mujoco/airport_mvp/render_island.py --fetch
    python tools/mujoco/xiangan_atlas.py

--fetch downloads the pinned Rocketbox subset (~1.1 GiB, MIT) into the ignored
asset cache. A normal render checks the cache and makes no network requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import layout_bridge
import world
from render_stills import BLENDER

HERE = Path(__file__).resolve().parent
BASE = Path("outputs/mujoco")
ASSETS = BASE / "assets/rocketbox"
SOURCE = BASE / "current/xiangan-t1-0/world.usdc"
OUT = BASE / "reports/xiangan-island"
FPS = 24
COUNT = 10 * FPS
ROCKETBOX = json.loads((HERE / "references/rocketbox.json").read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets(fetch):
    ASSETS.mkdir(exist_ok=True, parents=True)
    rev = ROCKETBOX["revision"]

    def ensure(item):
        path, expected = item
        dest = ASSETS / Path(path).name
        if dest.is_file() and digest(dest) == expected:
            return
        if not fetch:
            raise FileNotFoundError(f"Missing or changed {dest}. Run with --fetch.")
        url = f"https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/{rev}/{path}"
        with tempfile.TemporaryDirectory(dir=ASSETS) as tmp:
            copy = Path(tmp) / dest.name
            with (
                urllib.request.urlopen(url, timeout=90) as stream,
                copy.open("wb") as f,
            ):
                shutil.copyfileobj(stream, f)
            if digest(copy) != expected:
                raise ValueError(f"Rocketbox checksum mismatch for {path}")
            copy.replace(dest)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(ensure, ROCKETBOX["files"].items()))


def job_data(stage, frames, width, samples):
    data, images = layout_bridge.web_layout(stage)
    # Exclude distant detail and lamps at the opposite end of the terminal.
    # Keep the roof and long spans that affect daylight and shadows.
    anchor = next(p for p in data["parts"] if p["name"] == "island_5_pod_wall")
    x = anchor["pos"][0]
    data["parts"] = [
        p
        for p in data["parts"]
        if p["pos"][0] > x - 110 or p["size"][0] > 10 or p["pos"][2] > 8
    ]
    data["spots"] = [s for s in data["spots"] if s["pos"][0] > x - 85]
    data.update(
        views=[],
        frames=frames,
        images=[str(Path(p).resolve()) for p in images],
        width=width,
        samples=samples,
        cpu=False,
    )
    return data


def encoder():
    command = shutil.which("ffmpeg")
    if command:
        return command
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def encode(folder, dest, frames):
    # Mild temporal noise reduction on static finishes. Keep real motion samples.
    subprocess.run(
        [
            encoder(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(folder / "%04d.png"),
            "-frames:v",
            str(frames),
            "-an",
            "-vf",
            "hqdn3d=0.65:0.5:1.65:1.15,scale=out_color_matrix=bt709",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-g",
            str(FPS),
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )


def publish(folder, out, sha, width, samples):
    poses = [
        json.loads((folder / f"{i:04}.json").read_text(encoding="utf-8"))
        for i in range(COUNT)
    ]
    people = len(poses[0]["people"])
    if any(
        len(f["people"]) != people or not (folder / f"{i:04}.png").is_file()
        for i, f in enumerate(poses)
    ):
        raise ValueError("Incomplete take")
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as name:
        tmp = Path(name)
        movie = tmp / "island.mp4"
        encode(folder, movie, COUNT)
        if digest(SOURCE) != sha:
            raise RuntimeError("World changed while rendering")
        manifest = dict(
            world_sha256=sha,
            video_sha256=digest(movie),
            camera="staged",
            crowd="staged",
            people=people,
            rocketbox=ROCKETBOX["revision"],
            width=width,
            samples=samples,
            fps=FPS,
            frames=COUNT,
        )
        (tmp / "island.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (tmp / "track.json").write_text(
            json.dumps(poses, separators=(",", ":")), encoding="utf-8"
        )
        shutil.copyfile(ASSETS / "LICENSE.md", tmp / "Rocketbox-LICENSE.md")
        for item in tmp.iterdir():
            item.replace(out / item.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--blender", default=shutil.which("blender") or BLENDER)
    parser.add_argument("--proof", action="store_true", help="Just three preview PNGs")
    args = parser.parse_args()
    assets(args.fetch)
    if not args.proof:
        encoder()
    sha = digest(SOURCE)
    OUT.mkdir(exist_ok=True, parents=True)
    cmd = [
        args.blender,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
    ]
    with tempfile.TemporaryDirectory(dir=OUT) as name:
        tmp = Path(name).resolve()
        folder = tmp / "frames"
        folder.mkdir()
        ids = [0, COUNT // 2, COUNT - 1] if args.proof else list(range(COUNT))
        width, samples = (960, 5) if args.proof else (1280, 8)
        job = tmp / "take.json"
        job.write_text(
            json.dumps(job_data(world.open_world(SOURCE), ids, width, samples)),
            encoding="utf-8",
        )
        subprocess.run(
            [*cmd, str(HERE / "terminal_people.py"), "--", str(tmp / "baked")],
            check=True,
        )
        subprocess.run([*cmd, str(HERE / "island_take.py"), "--", str(job)], check=True)
        if args.proof:
            for i in ids:
                (folder / f"{i:04}.png").replace(OUT / f"proof-{i:04}.png")
        else:
            publish(folder, OUT, sha, width, samples)


if __name__ == "__main__":
    main()
