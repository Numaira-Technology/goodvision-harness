"""Render a world from where each reference photo was taken, beside the photo.

The views are references/<scene>/photo_views.json: the photo's note and
image, and a camera pose set by eye. The photos are internal reference only
and stay outside the repo; give their folder with --photos (one folder per
note, as downloaded). People are left out of the comparison by recording the
world with record_world.py --no-people.

    compare_photos.py out/xiangan-0/world.usdc --photos ~/xiangan/xhs \\
        --out outputs/mujoco/lighting/photo-compare-v4.jpg
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REFERENCES = Path(__file__).resolve().parent / "references"
ROW_HEIGHT_PX = 420


@dataclass(frozen=True)
class PhotoView:
    photo: str
    note: str
    image: str
    eye: tuple[float, float, float]
    heading_deg: float  # clockwise from +y
    pitch_deg: float  # up
    fovy_deg: float
    size: tuple[int, int]
    checks: str

    def path(self, photos: Path) -> Path:
        return photos / self.note / f"{self.image}.jpg"

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(right, up, forward) of the camera, unit vectors in the world."""
        h, p = math.radians(self.heading_deg), math.radians(self.pitch_deg)
        forward = np.array(
            [math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)]
        )
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        return right, np.cross(right, forward), forward


def photo_views(scene: str = "xiangan_t1") -> list[PhotoView]:
    data = json.loads(
        (REFERENCES / scene / "photo_views.json").read_text(encoding="utf-8")
    )
    if data.get("schema") != "goodvision.photo_views" or data.get("version") != 1:
        raise ValueError(f"{scene}/photo_views.json: not goodvision.photo_views v1")
    return [
        PhotoView(
            photo=v["photo"],
            note=v["note"],
            image=v["image"],
            eye=(v["pose"]["x"], v["pose"]["y"], v["pose"]["z"]),
            heading_deg=v["pose"]["heading_deg"],
            pitch_deg=v["pose"]["pitch_deg"],
            fovy_deg=v["pose"]["fovy_deg"],
            size=tuple(v["size"]),
            checks=v["checks"],
        )
        for v in data["views"]
    ]


def render_views(world_path: Path, views: list[PhotoView]) -> list[Image.Image]:
    """Each view through Filament, with the world's own exposure."""
    import mjcf
    import mujoco
    import render_route

    _, model = mjcf.load(world_path, batch=True)
    camera = model.camera(mjcf.CAMERA_NAME).id
    model.cam_bodyid[camera] = 0  # a fixed camera, not the robot's
    data = mujoco.MjData(model)
    renderers: dict[tuple[int, int], render_route.FilamentRenderer] = {}
    out = []
    for view in views:
        if view.size not in renderers:
            renderers[view.size] = render_route.FilamentRenderer(model, *view.size)
        renderer = renderers[view.size]
        right, up, forward = view.axes()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([right, up, -forward]).ravel())
        model.cam_pos[camera] = view.eye
        model.cam_quat[camera] = quat
        model.cam_fovy[camera] = view.fovy_deg
        mujoco.mj_forward(model, data)
        renderer.render(data)  # the first frame after a move can lag
        out.append(Image.fromarray(renderer.render(data)))
    return out


def sheet(pairs: list[tuple[str, Image.Image, Image.Image]]) -> Image.Image:
    """One row per view: the photo, then the render, at the same height."""
    rows = []
    for label, photo, render in pairs:
        a, b = (
            im.convert("RGB").resize(
                (round(im.width * ROW_HEIGHT_PX / im.height), ROW_HEIGHT_PX),
                Image.LANCZOS,
            )
            for im in (photo, render)
        )
        row = Image.new("RGB", (a.width + b.width + 10, ROW_HEIGHT_PX), "white")
        row.paste(a, (0, 0))
        row.paste(b, (a.width + 10, 0))
        draw = ImageDraw.Draw(row)
        for x, text in ((0, f"photo {label}"), (a.width + 10, "render")):
            draw.rectangle((x, 0, x + 110, 20), fill="black")
            draw.text((x + 5, 4), text, fill="white")
        rows.append(row)
    out = Image.new(
        "RGB",
        (max(r.width for r in rows), sum(r.height + 8 for r in rows)),
        "white",
    )
    y = 0
    for row in rows:
        out.paste(row, (0, y))
        y += row.height + 8
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", type=Path, help="world.usdc")
    parser.add_argument(
        "--photos", type=Path, required=True, help="folder of notes' images"
    )
    parser.add_argument("--out", type=Path, required=True, help="sheet (.jpg)")
    parser.add_argument("--scene", default="xiangan_t1")
    parser.add_argument("--only", help="photo numbers, comma-separated")
    args = parser.parse_args()
    views = photo_views(args.scene)
    if args.only:
        wanted = args.only.split(",")
        views = [v for v in views if v.photo in wanted]
    missing = [
        str(v.path(args.photos)) for v in views if not v.path(args.photos).exists()
    ]
    if missing:
        raise SystemExit("photos not found: " + ", ".join(missing))
    renders = render_views(args.world, views)
    pairs = [
        (v.photo, Image.open(v.path(args.photos)), r)
        for v, r in zip(views, renders, strict=True)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(pairs).save(args.out, quality=88)
    print(args.out)


if __name__ == "__main__":
    main()
