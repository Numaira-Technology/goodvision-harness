"""Check that a rendered passenger clip is complete and usable for repainting.

    BLENDER_PYTHON passenger_clip.py CLIP --frames 65

Needs OpenImageIO, which Blender's own Python has. Run it with that Python and
-I: the clip folders are data. The repaint reads four things that can drift
apart without an error: the picture, the object index, the 2D joints and the
camera. Clips from before camera.json are checked without it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import clip_camera
import passenger_index
from passenger_queue import CARPET_Z

PERSON, CASE = passenger_index.numbers(1)
BODY = 14  # the first OpenPose joints: nose to ankles


def layers(path):
    """Every part of a Blender multilayer EXR as {"Depth": array, ...}."""
    import OpenImageIO as oiio

    found, part = {}, 0
    file = oiio.ImageInput.open(str(path))
    if file is None:
        raise ValueError(f"Cannot read {path}")
    while file.seek_subimage(part, 0):
        pixels = file.read_image(part, 0, 0, file.spec().nchannels, oiio.FLOAT)
        for c, name in enumerate(file.spec().channelnames):
            found[name.removeprefix("ViewLayer.")] = pixels[..., c]
        part += 1
    file.close()
    return found


def on_mask(joints, mask, depth, reach=6):
    """Share of the joints inside the picture that lie on the mask.

    A joint may be `reach` pixels off: wrists and ankles are thin. One behind
    something else in the hall says nothing either way.
    """
    h, w = mask.shape
    hits = []
    for x, y, far in joints:
        if 0 <= x < w and 0 <= y < h:
            x, y = int(x), int(y)
            rows = slice(max(y - reach, 0), y + reach + 1)
            near = mask[rows, max(x - reach, 0) : x + reach + 1].any()
            if near or depth[y, x] > far - 0.15:
                hits.append(bool(near))
    return float(np.mean(hits)) if hits else 0.0


def floor_gap(index, depth, camera, *, reach=6.0):
    """How far from its place the camera puts the floor it sees, in metres.

    A pose from another frame tilts or lifts the floor. Only what lies near the
    floor counts, because counters and kiosks stand on it. The queue has a carpet.
    """
    points = camera.eye + depth[..., None] * camera.rays()
    near = (index == 0) & (depth < reach) & (np.abs(points[..., 2]) < 0.3)
    if near.sum() < 500:
        return None
    height = points[..., 2][near]
    off = np.minimum(np.abs(height), np.abs(height - CARPET_Z))
    return float(np.percentile(off, 75))


def faults(index, depth, joints, size):
    """What is wrong with one passenger in one frame."""
    wrong = []
    if index.shape != (size[1], size[0]):
        wrong.append(f"EXR is {index.shape[::-1]}, joints are for {tuple(size)}")
        return wrong
    if (index == PERSON).sum() < 200:
        wrong.append(f"person covers {(index == PERSON).sum()} pixels")
    seen = np.isin(index, (PERSON, CASE))
    if seen.any() and not (0.3 < depth[seen].min() and depth[seen].max() < 40):
        wrong.append("depth on the passenger is out of range")
    # The case may stand in front of a leg, so it counts as cover.
    share = on_mask(joints[:BODY], seen, depth)
    if share < 0.9:
        wrong.append(f"{share:.0%} of the joints lie on the passenger")
    return wrong


def lost_case(indices):
    """A case may pass behind something, but not be gone for half of the clip.

    From the robot, ten metres away, it is 100 pixels or a tenth of the body.
    """
    seen = [(i == CASE).sum() > 0.01 * (i == PERSON).sum() for i in indices]
    if np.mean(seen) < 0.5:
        return [f"the case shows in {np.mean(seen):.0%} of the frames"]
    return []


def check(folder, frames, step=1):
    folder = Path(folder)
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for n in range(1, 1 + len(list(folder.glob("joints*.json"))))
        if (path := folder / passenger_index.joints_name(n)).is_file()
    ]
    people = range(1, 1 + len(records))
    keys = [f"{i:04d}" for i in range(frames)]
    wrong = []
    for kind in ("png", "exr"):
        have = sorted(p.stem for p in folder.glob(f"*.{kind}"))
        if have != keys:
            wrong.append(f"{len(have)} {kind} files, expected {frames}")
    for record in records:
        count = len(record["frames"])
        if sorted(record["frames"]) != keys:
            wrong.append(f"joints for {count} frames, expected {frames}")
    if wrong:
        return wrong
    cameras, indices = {}, {n: [] for n in people}
    known = {0}.union(*map(passenger_index.numbers, people))
    if (folder / clip_camera.NAME).is_file():
        cameras = clip_camera.load(folder)
        if sorted(cameras) != keys:
            return [f"cameras for {len(cameras)} frames, expected {frames}"]
    for key in keys[::step]:
        got = layers(folder / f"{key}.exr")
        missing = {"Depth.Z", "Object Index.X"} - set(got)
        if missing:
            return [f"{key}: no {sorted(missing)} among {sorted(got)}"]
        index = got["Object Index.X"]
        if not set(np.unique(index)) <= known:
            wrong.append(f"{key}: object index holds {np.unique(index)[:9].tolist()}")
        for n, record in zip(people, records, strict=True):
            own = passenger_index.alone(index, n)
            indices[n].append(own)
            bad = faults(own, got["Depth.Z"], record["frames"][key], record["size"])
            wrong += [f"{key}: passenger {n}: {b}" for b in bad]
        if key in cameras:
            gap = floor_gap(index, got["Depth.Z"], cameras[key])
            if gap is not None and gap > 0.002:
                wrong.append(f"{key}: the camera puts the floor {gap:.3f} m off")
    for n in people:
        wrong += [f"passenger {n}: {b}" for b in lost_case(indices[n])]
    return wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("clip", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    wrong = check(args.clip, args.frames, args.step)
    print("CLIP", args.clip.name, "PASS" if not wrong else f"FAIL {len(wrong)}")
    for line in wrong[:8]:
        print("  ", line)
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
