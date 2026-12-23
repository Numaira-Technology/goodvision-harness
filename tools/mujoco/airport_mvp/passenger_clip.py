"""Check that a rendered passenger clip is complete and usable for repainting.

    BLENDER_PYTHON passenger_clip.py CLIP --frames 65

Needs OpenImageIO, which Blender's own Python has. Run it with that Python and
-I: the clip folders are data. The repaint reads three things that can drift
apart without an error: the picture, the object index and the 2D joints.
"""

import argparse
import json
from pathlib import Path

import numpy as np

PERSON, CASE = 1, 2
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


def on_mask(joints, mask, reach=6):
    """Share of the joints inside the picture that lie on the mask.

    A joint may be `reach` pixels off: wrists and ankles are thin.
    """
    h, w = mask.shape
    hits = []
    for x, y, _ in joints:
        if 0 <= x < w and 0 <= y < h:
            x, y = int(x), int(y)
            near = mask[max(y - reach, 0) : y + reach + 1, max(x - reach, 0) :]
            hits.append(bool(near[:, : min(x, reach) + reach + 1].any()))
    return float(np.mean(hits)) if hits else 0.0


def faults(index, depth, joints, size):
    """What is wrong with one frame."""
    wrong = []
    if index.shape != (size[1], size[0]):
        wrong.append(f"EXR is {index.shape[::-1]}, joints are for {tuple(size)}")
        return wrong
    if not set(np.unique(index)) <= {0, PERSON, CASE}:
        wrong.append(f"object index holds {np.unique(index)[:6].tolist()}")
    for name, key in (("person", PERSON), ("case", CASE)):
        if (index == key).sum() < 200:
            wrong.append(f"{name} covers {(index == key).sum()} pixels")
    seen = np.isin(index, (PERSON, CASE))
    if seen.any() and not (0.3 < depth[seen].min() and depth[seen].max() < 40):
        wrong.append("depth on the passenger is out of range")
    # The case may stand in front of a leg, so it counts as cover.
    share = on_mask(joints[:BODY], seen)
    if share < 0.9:
        wrong.append(f"{share:.0%} of the joints lie on the passenger")
    return wrong


def check(folder, frames, step=1):
    folder = Path(folder)
    record = json.loads((folder / "joints.json").read_text(encoding="utf-8"))
    keys = [f"{i:04d}" for i in range(frames)]
    wrong = []
    for kind in ("png", "exr"):
        have = sorted(p.stem for p in folder.glob(f"*.{kind}"))
        if have != keys:
            wrong.append(f"{len(have)} {kind} files, expected {frames}")
    if sorted(record["frames"]) != keys:
        wrong.append(f"joints for {len(record['frames'])} frames, expected {frames}")
    if wrong:
        return wrong
    for key in keys[::step]:
        got = layers(folder / f"{key}.exr")
        missing = {"Depth.Z", "Object Index.X"} - set(got)
        if missing:
            return [f"{key}: no {sorted(missing)} among {sorted(got)}"]
        joints = record["frames"][key]
        bad = faults(got["Object Index.X"], got["Depth.Z"], joints, record["size"])
        wrong += [f"{key}: {b}" for b in bad]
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
