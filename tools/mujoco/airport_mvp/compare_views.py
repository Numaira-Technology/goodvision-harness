"""Layer 1 of the realism verifier: the scene seen from the reference cameras.

Registers the reference views' frame to the scene's (views.json's
registration anchors against the same island in the scene), renders the
world's class image from each solved camera with Blender, and compares it
with the view's label: per element class, the intersection over union of
where the photo and the render see it. Pixels the reference leaves out
(unlabelled, exclude) and pixels where the render sees a person are not
compared. See docs/architecture/sim-realism-verification-20261206.md.

    python tools/mujoco/airport_mvp/compare_views.py \\
        outputs/mujoco/xiangan-ref/world.usdc --out outputs/mujoco/xiangan-ref/layer1 \\
        --frames outputs/mujoco/reference/xiangan_t1  # the real frames, for the sheet
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import reference_views
import xiangan_t1
from PIL import Image, ImageDraw

TOOL = Path(__file__).resolve().parent
IGNORED_SCENE_CLASSES = {"person"}
# Class colours for the sheet; one per reference class, in views.json order.
PALETTE = {
    "ceiling": (200, 200, 200),
    "floor": (120, 90, 60),
    "wall": (150, 150, 220),
    "ceiling_slat": (230, 160, 60),
    "skylight": (255, 255, 120),
    "glass": (80, 200, 230),
    "column": (230, 60, 230),
    "led_screen": (240, 60, 60),
    "information_desk": (60, 200, 90),
    "monitor": (40, 70, 200),
    "sign": (20, 120, 60),
    "plant": (100, 220, 100),
}


def registration(doc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rotation about z and shift taking the reference frame to the scene's.

    The anchors are an island's head centre and its axis, away from the
    facade; in the scene that island's pod is at (island x, POD_Y) and its
    axis is +y.
    """
    anchors = doc["registration"]
    k = xiangan_t1.ISLAND_LETTERS.index(anchors["island"])
    model_head = np.array([xiangan_t1.island_positions()[k], xiangan_t1.POD_Y])
    ax, ay = anchors["axis"]
    yaw = math.pi / 2 - math.atan2(ay, ax)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    shift = np.zeros(3)
    shift[:2] = model_head - rotation[:2, :2] @ np.array(anchors["head_centre_m"])
    return rotation, shift


def scene_camera(
    doc: dict, view: dict, rotation: np.ndarray, shift: np.ndarray
) -> dict:
    """The view's camera in the scene's frame, as world_blender.py --camera reads."""
    pinhole = doc["camera"]["undistorted"]
    centre = rotation @ np.array(view["camera_centre_m"]) + shift
    camera_from_world = np.array(view["camera_from_frame_rotation"]) @ rotation.T
    return {
        "width": pinhole["width"],
        "height": pinhole["height"],
        "f_px": pinhole["f_px"],
        "cx_px": pinhole["cx_px"],
        "cy_px": pinhole["cy_px"],
        "centre": centre.round(4).tolist(),
        "camera_from_world": camera_from_world.round(6).tolist(),
    }


def walk_in_scene(doc: dict) -> np.ndarray:
    """The walk's camera centres in the scene's frame."""
    rotation, shift = registration(doc)
    return np.array(doc["walk"]["camera_centres_m"]) @ rotation.T + shift


def obstructions(
    objects: list[dict], points: np.ndarray, band_m=(0.3, 1.7), margin_m=0.1
) -> list[tuple[int, str]]:
    """(point, object) pairs where a solid object stands within margin_m of a
    point of the walk, at the heights of a walker's body (band_m).

    Boxes turn by their yaw (or their euler's z; kiosks' tilt is ignored),
    cylinders are discs, ellipsoids their bounding boxes.
    """
    hits = []
    for obj in objects:
        (x, y, z), size = obj["pos"], obj["size"]
        half_z = size[1] if obj["shape"] == "cylinder" else size[2]
        if z + half_z < band_m[0] or z - half_z > band_m[1]:
            continue
        dx, dy = points[:, 0] - x, points[:, 1] - y
        if obj["shape"] == "cylinder":
            inside = np.hypot(dx, dy) < size[0] + margin_m
        else:
            yaw = obj.get("yaw_deg") or (obj.get("euler_deg") or [0, 0, 0])[2]
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            u, v = c * dx + s * dy, -s * dx + c * dy
            inside = (np.abs(u) < size[0] + margin_m) & (np.abs(v) < size[1] + margin_m)
        hits += [(int(i), obj["name"]) for i in np.where(inside)[0]]
    return hits


def blender() -> str:
    return subprocess.run(
        [sys.executable, str(TOOL / "fetch_blender.py")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def render_classes(
    world: Path, camera: dict, out: Path, binary: str, samples: int | None = None
) -> Path:
    """The class image from the camera; with samples, the path-traced image
    from it too (t0000.000.png)."""
    out.mkdir(parents=True, exist_ok=True)
    what = (
        ["--classes-only"]
        if samples is None
        else ["--classes", "--samples", str(samples)]
    )
    spec = out / "camera.json"
    spec.write_text(json.dumps(camera, indent=2) + "\n")
    subprocess.run(
        [
            binary, "-b", "--factory-startup",
            "-P", str(TOOL / "world_blender.py"), "--",
            str(world), "--out", str(out), "--camera", str(spec),
            *what, "--times", "0",
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    return out


def to_reference(doc: dict, render: Path) -> np.ndarray:
    """The class image in reference classes; -1 is a scene class with no
    reference counterpart, -2 is not compared (a person)."""
    legend = json.loads((render / "classes.json").read_text())
    ids = np.asarray(Image.open(render / "t0000.000_classes.png"))
    index = {name: i for i, name in enumerate(doc["classes"])}
    lookup = np.full(256, -1, np.int16)
    lookup[0] = -1
    for key, name in legend.items():
        if name in IGNORED_SCENE_CLASSES:
            lookup[int(key)] = -2
        for ref, targets in doc["class_to_scene"].items():
            if name in targets:
                lookup[int(key)] = index[ref]
    return lookup[ids]


def scores(doc: dict, reference: np.ndarray, render: np.ndarray) -> dict:
    exclude = doc["classes"].index("exclude")
    valid = (reference != 0) & (reference != exclude) & (render != -2)
    result = {}
    for i, name in enumerate(doc["classes"]):
        if name in ("unlabelled", "exclude"):
            continue
        real, sim = valid & (reference == i), valid & (render == i)
        union = int((real | sim).sum())
        if union == 0:
            continue
        result[name] = {
            "iou": round(float((real & sim).sum()) / union, 3),
            "real_share": round(float(real.sum()) / float(valid.sum()), 4),
            "render_share": round(float(sim.sum()) / float(valid.sum()), 4),
        }
    return result


def _colour(doc: dict, classes: np.ndarray) -> Image.Image:
    image = np.full((*classes.shape, 3), 255, np.uint8)
    for i, name in enumerate(doc["classes"]):
        if name in PALETTE:
            image[classes == i] = PALETTE[name]
    image[classes == -1] = (60, 60, 60)
    image[classes == -2] = (255, 255, 255)
    return Image.fromarray(image)


TILES = (
    "photo",
    "reference labels (reviewed)",
    "render: class per pixel",
    "render's classes, reference outlines in black",
)
BEAUTY = "render: Cycles, same camera"


def sheet(doc: dict, rows: list, report: dict) -> Image.Image:
    """Per view: the photo, its labels, the render's classes, and the
    reference's outlines over the render's classes; each tile titled, each
    view with its IoU per class, and a colour legend at the foot."""
    h, w = rows[0][2].shape
    beauty = any(row[4] is not None for row in rows)
    scale = 0.5
    tw, th = int(w * scale), int(h * scale)
    title, caption, legend = 22, 18, 30
    block = title + 2 * (caption + th)
    out = Image.new("RGB", (2 * tw, len(rows) * block + legend), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    for r, (name, photo, reference, render, cycles) in enumerate(rows):
        y = r * block
        ious = report["views"][name]["classes"]
        line = "  ".join(f"{c} {v['iou']:.2f}" for c, v in ious.items())
        draw.text((4, y + 4), f"{name}   IoU: {line}", fill=(0, 0, 0))
        y += title
        edges = np.zeros_like(reference, bool)
        edges[:-1] |= reference[:-1] != reference[1:]
        edges[:, :-1] |= reference[:, :-1] != reference[:, 1:]
        overlay = np.asarray(_colour(doc, render)).copy()
        overlay[edges] = (0, 0, 0)
        tiles = [
            Image.fromarray(photo) if photo is not None else _colour(doc, reference),
            _colour(doc, reference),
            _colour(doc, render),
            Image.fromarray(overlay),
        ]
        names = list(TILES)
        if beauty:  # the photo beside the render; the labels beside the classes
            tiles[1:3] = [Image.open(cycles).convert("RGB"), tiles[1]]
            names[1:3] = [BEAUTY, names[1]]
        for k, tile in enumerate(tiles):
            x0, y0 = (k % 2) * tw, y + (k // 2) * (caption + th)
            draw.text((x0 + 4, y0 + 3), names[k], fill=(0, 0, 0))
            out.paste(tile.resize((tw, th)), (x0, y0 + caption))
    x, y = 4, len(rows) * block + 8
    keys = [*PALETTE.items(), ("not in the reference", (60, 60, 60))]
    keys.append(("not compared", (255, 255, 255)))
    for name, colour in keys:
        draw.rectangle([x, y, x + 14, y + 14], fill=colour, outline=(0, 0, 0))
        draw.text((x + 18, y + 2), name, fill=(0, 0, 0))
        x += 18 + 7 * len(name) + 14
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", type=Path)
    parser.add_argument("--scene", default="xiangan-t1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=Path, help="reference_views.py --out")
    parser.add_argument(
        "--cycles",
        type=int,
        metavar="SAMPLES",
        help="also path-trace each view with Cycles, to set beside the photo",
    )
    args = parser.parse_args()
    doc = reference_views.load(args.scene)
    rotation, shift = registration(doc)
    binary = blender()
    yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    report = {
        "registration": {"yaw_deg": round(yaw, 2), "shift_m": shift.round(3).tolist()},
        "views": {},
    }
    rows = []
    for view in doc["views"]:
        camera = scene_camera(doc, view, rotation, shift)
        folder = render_classes(
            args.world.resolve(), camera, args.out / view["name"], binary, args.cycles
        )
        render = to_reference(doc, folder)
        reference = reference_views.label(doc, view).astype(np.int16)
        report["views"][view["name"]] = {
            "camera_centre_m": camera["centre"],
            "classes": scores(doc, reference, render),
        }
        photo = None
        if args.frames is not None and (args.frames / f"{view['name']}.png").exists():
            frame = Image.open(args.frames / f"{view['name']}.png").convert("RGB")
            photo = np.asarray(frame)
        cycles = folder / "t0000.000.png" if args.cycles else None
        rows.append((view["name"], photo, reference, render, cycles))
    (args.out / "layer1.json").write_text(json.dumps(report, indent=2) + "\n")
    sheet(doc, rows, report).save(args.out / "layer1.jpg", quality=88)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
