"""Check a repainted walk against the render it came from.

    python passenger_repaint_check.py FRAMES WORK OUT POSE.onnx

Fails when the painted passenger turns round, looks aside or swaps legs, when a
pixel outside the generated area or on something in front of the passenger
changed, or when the clothes flicker far more than rendered ones. FRAMES, WORK
and OUT belong to passenger_repaint.py.

POSE is RTMPose-m trained on body7 with Halpe-26 points (Apache-2.0). It judges
both videos, so its own bias cancels out.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

HALPE = (
    "nose l_eye r_eye l_ear r_ear l_shoulder r_shoulder l_elbow r_elbow l_wrist "
    "r_wrist l_hip r_hip l_knee r_knee l_ankle r_ankle head neck hip l_toe r_toe "
    "l_small_toe r_small_toe l_heel r_heel"
).split()
GROUPS = {
    "arms": ("shoulder", "elbow", "wrist"),
    "legs": ("hip", "knee", "ankle"),
    "feet": ("toe", "heel"),
}
SURE = 0.4  # Detector confidence below which a point says nothing.
CLOSE = 0.05  # Of the body height: about 8 cm on a 1.65 m passenger.
# Nose against the middle of the ears, per body height. The nose is about 0.06
# from that axis, so this is a turn of the head by roughly 15 degrees.
HEAD_TURN = 0.015
WHOLE = 150  # Pixels. A body of fewer is 30 pixels tall, too small for a pose.
FLICKER = 2.0  # Times the render's own frame-to-frame change.


def height_of(points):
    return np.ptp(points[:, 1])


def head_turn(points):
    nose, left, right = (
        points[:, HALPE.index(k), 0] for k in ("nose", "l_ear", "r_ear")
    )
    return (nose - (left + right) / 2) / np.ptp(points[:, :, 1], axis=1)


def compare(rendered, painted):
    """Share of joints in place, and the frames whose left and right swapped.

    Both arrays are frames x 26 x (x, y, confidence). A swap counts only if the
    exchanged labels fit clearly better: legs that cross look alike either way.
    """
    offsets, swaps = [], {}
    for name, joints in GROUPS.items():
        left = [HALPE.index(f"l_{j}") for j in joints]
        right = [HALPE.index(f"r_{j}") for j in joints]
        swaps[name] = []
        for i, (a, b) in enumerate(zip(rendered, painted, strict=True)):
            pick, other = left + right, right + left
            size = height_of(a)
            sure = (a[pick, 2] > SURE) & (b[pick, 2] > SURE) & (b[other, 2] > SURE)
            if sure.sum() < len(pick) / 2:
                continue
            straight = np.linalg.norm(a[pick, :2] - b[pick, :2], axis=1)[sure] / size
            crossed = np.linalg.norm(a[pick, :2] - b[other, :2], axis=1)[sure] / size
            offsets.extend(straight)
            if straight.mean() > 0.03 and crossed.mean() < 0.5 * straight.mean():
                swaps[name].append(i)
    offsets = np.array(offsets)
    return {
        "joints": len(offsets),
        "in_place": round(float((offsets < CLOSE).mean()), 4),
        "median_offset": round(float(np.median(offsets)), 4),
        "p95_offset": round(float(np.percentile(offsets, 95)), 4),
        "swapped_frames": swaps,
        "head_turn": round(
            float(np.median(np.abs(head_turn(painted) - head_turn(rendered)))), 4
        ),
    }


def torso_patch(image, points, size=48):
    """The chest as a small square, so that only its colour can change."""
    corner = [
        points[HALPE.index(k), :2]
        for k in ("r_shoulder", "l_shoulder", "r_hip", "l_hip")
    ]
    u, v = np.meshgrid(np.linspace(0.2, 0.8, size), np.linspace(0.15, 0.85, size))
    top = corner[0] + u[..., None] * (corner[1] - corner[0])
    low = corner[2] + u[..., None] * (corner[3] - corner[2])
    at = top + v[..., None] * (low - top)
    x = np.clip(at[..., 0].round().astype(int), 0, image.shape[1] - 1)
    y = np.clip(at[..., 1].round().astype(int), 0, image.shape[0] - 1)
    return image[y, x].astype(float)


def flicker(images, points):
    """Mean brightness step of the chest from one frame to the next."""
    patches = [
        torso_patch(a, b).mean(axis=(0, 1)) for a, b in zip(images, points, strict=True)
    ]
    return float(np.abs(np.diff(patches, axis=0)).mean())


def stray(render, painted, allowed):
    """Pixels that changed although the model had no business there."""
    return int((np.any(render != painted, axis=-1) & ~allowed).sum())


def detect(model, images, boxes):
    from rtmlib import RTMPose

    pose = RTMPose(str(model), model_input_size=(192, 256), backend="onnxruntime")
    out = []
    for image, box in zip(images, boxes, strict=True):
        points, sure = pose(image[..., ::-1], bboxes=[box])
        out.append(np.concatenate([points[0], sure[0][:, None]], axis=1))
    return np.array(out)


def check(frames, work, out, pose):
    from passenger_repaint import PERSON, kept, layers, resample, rim

    data = np.load(work / "control.npz")
    folder = out / "full"
    count = len(list(folder.glob("*.png")))
    import OpenImageIO as oiio

    renders, results, boxes, strays = [], [], [], 0
    for i in range(count):
        colour, index, depth = layers(frames, i)
        path = str(folder / f"{i:04d}.png")
        painted = oiio.ImageBuf(path).get_pixels(oiio.UINT8)[..., :3]
        h, w = index.shape
        x0, y0, x1, y1 = data["windows"][i]
        tall, wide = data["mask"][i].shape
        sx, sy = wide / (x1 - x0), tall / (y1 - y0)
        area = np.pad(data["mask"][i].astype(np.float32), 1)
        back = (-x0 * sx + 1, -y0 * sy + 1, (w - x0) * sx + 1, (h - y0) * sy + 1)
        allowed = resample(area, back, (w, h)) > 0
        still = kept(index, depth, data["windows"][i])
        allowed &= ~still | rim(index, still)
        strays += stray(colour, painted, allowed)
        ys, xs = np.nonzero(index == PERSON)
        # Someone half out of the picture or hidden has no pose to compare.
        if len(ys) < WHOLE or xs.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1:
            continue
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
        renders.append(colour)
        results.append(painted)
    before, after = (detect(pose, v, boxes) for v in (renders, results))
    report = compare(before, after)
    report["stray_pixels"] = strays
    steady = flicker(renders, before), flicker(results, before)
    report["chest_flicker"] = {
        "render": round(steady[0], 3),
        "painted": round(steady[1], 3),
    }
    report["failures"] = [
        name
        for name, bad in {
            "a pixel outside the mask changed": strays > 0,
            "left and right swapped": any(report["swapped_frames"].values()),
            "head turned": report["head_turn"] > HEAD_TURN,
            "joints moved": report["in_place"] < 0.95,
            "clothes flicker": steady[1] > FLICKER * steady[0] + 0.2,
        }.items()
        if bad
    ]
    (out / "check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CHECK", json.dumps(report))
    return report["failures"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for place in ("frames", "work", "out", "pose"):
        parser.add_argument(place, type=Path)
    sys.exit(1 if check(**vars(parser.parse_args())) else 0)


if __name__ == "__main__":
    main()
