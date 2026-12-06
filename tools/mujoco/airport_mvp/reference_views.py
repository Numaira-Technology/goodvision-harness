"""Reference views: real frames with solved cameras and element labels.

references/<scene>/views.json lists frames of public videos, each with its
camera (solved by structure from motion), a label image naming the element
under every pixel, and the SHA-256 of the frame as extracted. The footage is
internal reference only and stays out of the repo; this module re-extracts a
frame from a local copy of the video, checks it is the same frame, and
undistorts it to the pinhole camera the labels and the pose are for.

    python tools/mujoco/airport_mvp/reference_views.py --video BV16Y8C6eEWG=path.mp4 \\
        --out outputs/mujoco/reference/xiangan_t1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REFERENCES = Path(__file__).resolve().parent / "references"


def load(scene: str) -> dict:
    """views.json for a scene, checked; paths in it resolve against its folder."""
    folder = REFERENCES / scene.replace("-", "_")
    path = folder / "views.json"
    doc = json.loads(path.read_text())
    if doc.get("schema") != "goodvision.reference_views" or doc.get("version") != 1:
        raise ValueError(f"{path}: not goodvision.reference_views version 1")
    classes = doc["classes"]
    for name in doc["class_to_scene"]:
        if name not in classes:
            raise ValueError(f"{path}: class_to_scene names {name!r}, not in classes")
    for view in doc["views"]:
        if view["video"] not in doc["videos"]:
            raise ValueError(
                f"{path}: {view['name']} cites video {view['video']!r}, not in videos"
            )
        rotation = np.array(view["camera_from_frame_rotation"])
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4):
            raise ValueError(f"{path}: {view['name']}'s rotation is not orthonormal")
        if not (folder / view["label"]).exists():
            raise ValueError(
                f"{path}: {view['name']}'s label {view['label']} is missing"
            )
    doc["folder"] = folder
    return doc


def label(doc: dict, view: dict) -> np.ndarray:
    """The view's label image: each pixel an index into doc['classes']."""
    image = np.asarray(Image.open(doc["folder"] / view["label"]))
    size = doc["camera"]["undistorted"]
    if image.shape != (size["height"], size["width"]):
        raise ValueError(
            f"{view['name']}: label is {image.shape}, the camera is {size}"
        )
    if image.max() >= len(doc["classes"]):
        raise ValueError(f"{view['name']}: label value {image.max()} names no class")
    return image


def intrinsics(doc: dict) -> np.ndarray:
    """K of the undistorted pinhole camera, in pixels."""
    pinhole = doc["camera"]["undistorted"]
    f, cx, cy = pinhole["f_px"], pinhole["cx_px"], pinhole["cy_px"]
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def undistort(image: np.ndarray, doc: dict) -> np.ndarray:
    """Resample an OPENCV-distorted crop onto the undistorted pinhole camera.

    For every output pixel, its ray through the pinhole camera is distorted
    by the solved OPENCV model to find where it fell in the frame; the frame
    is sampled there bilinearly.
    """
    fx, fy, cx, cy, k1, k2, p1, p2 = doc["camera"]["distorted"]["params"]
    pinhole = doc["camera"]["undistorted"]
    width, height = pinhole["width"], pinhole["height"]
    f, pcx, pcy = pinhole["f_px"], pinhole["cx_px"], pinhole["cy_px"]
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    x, y = (u - pcx) / f, (v - pcy) / f
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    su, sv = xd * fx + cx - 0.5, yd * fy + cy - 0.5
    h, w = image.shape[:2]
    i0 = np.clip(np.floor(sv).astype(int), 0, h - 2)
    j0 = np.clip(np.floor(su).astype(int), 0, w - 2)
    di, dj = (sv - i0)[..., None], (su - j0)[..., None]
    src = image.astype(np.float32)
    out = (
        src[i0, j0] * (1 - di) * (1 - dj)
        + src[i0, j0 + 1] * (1 - di) * dj
        + src[i0 + 1, j0] * di * (1 - dj)
        + src[i0 + 1, j0 + 1] * di * dj
    )
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def extract(doc: dict, videos: dict[str, Path], out: Path) -> list[Path]:
    """Each view's undistorted frame from local videos, checked by SHA-256."""
    out.mkdir(parents=True, exist_ok=True)
    recipe = doc["extraction"]
    x0, y0, x1, y1 = recipe["crop"]
    written = []
    for name in sorted({v["video"] for v in doc["views"]}):
        if name not in videos:
            raise ValueError(f"no local copy of video {name}: pass --video {name}=path")
        with tempfile.TemporaryDirectory() as tmp:
            command = recipe["command"].replace("<video>", str(videos[name]))
            command = command.replace("<dir>", tmp)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", *shlex.split(command)[1:]], check=True
            )
            for view in (v for v in doc["views"] if v["video"] == name):
                frame = Path(tmp) / f"{view['frame']:04d}.png"
                digest = hashlib.sha256(frame.read_bytes()).hexdigest()
                if digest != view["raw_sha256"]:
                    raise ValueError(
                        f"{view['name']}: frame {view['frame']} of {name} has SHA-256 "
                        f"{digest}, views.json expects {view['raw_sha256']}; the video "
                        f"or ffmpeg ({recipe['ffmpeg']} was used) differs"
                    )
                crop = np.asarray(Image.open(frame).convert("RGB"))[y0:y1, x0:x1]
                path = out / f"{view['name']}.png"
                Image.fromarray(undistort(crop, doc)).save(path)
                written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", default="xiangan-t1")
    parser.add_argument(
        "--video", action="append", default=[], help="ID=path of a local copy"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    videos = {}
    for item in args.video:
        key, _, path = item.partition("=")
        videos[key] = Path(path)
    doc = load(args.scene)
    for path in extract(doc, videos, args.out):
        print(path)


if __name__ == "__main__":
    sys.exit(main())
