"""A page with the finished scene, the render it came from and every passenger's light.

    python page.py SCENE LAST OUT

SCENE is the folder person.sh ran in, LAST the one in it with everyone pasted in, such
as done-cleo. FFMPEG names the program when it is not on the PATH.
"""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from sensor import Camera, Sensor

FPS = 16


def encode(frames, path, crf=17):
    height, width = frames[0].shape[:2]
    options = (
        f"-v error -y -f rawvideo -pix_fmt rgb24 -s {width}x{height} -r {FPS} -i - "
        f"-c:v libx264 -crf {crf} -pix_fmt yuv420p -movflags +faststart"
    )
    subprocess.run(
        [os.environ.get("FFMPEG", "ffmpeg"), *options.split(), str(path)],
        input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames),
        check=True,
    )


def pictures(folder):
    files = sorted(folder.glob("[0-9]*.png"))
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda f: np.asarray(Image.open(f).convert("RGB")), files))


def light(raw, lit):
    """As painted and with the hall's light, next to each other."""
    gap = np.full((lit.shape[1], 8, 3), 255, "u1")
    return [np.concatenate([a, gap, b], 1) for a, b in zip(raw, lit, strict=True)]


def main(scene, last, out, group="v5"):
    media = out / "media"
    media.mkdir(parents=True, exist_ok=True)
    final = pictures(scene / last)
    # A small robot camera: soft, a little noisy, and compressed.
    sensor = Sensor(blur_px=0.5, motion_blur=0.12, noise=2.0, vignette=0.08, crf=25)
    camera = Camera(sensor, 1)
    encode(final, media / "scene.mp4")
    encode(pictures(scene / group), media / "scene-3d.mp4")
    encode([camera(f) for f in final], media / "scene-camera.mp4", sensor.crf)
    for lit in sorted(scene.glob("lit-*/painted.npz")):
        name = lit.parent.name.removeprefix("lit-")
        raw = scene / f"raw-{name}/painted.npz"
        pair = light(np.load(raw)["frames"], np.load(lit)["frames"])
        encode(pair, media / f"light-{name}.mp4", 18)
    for file in (Path(__file__).parent / "page").iterdir():
        shutil.copy(file, out)
    print("BUILT", out / "index.html")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
