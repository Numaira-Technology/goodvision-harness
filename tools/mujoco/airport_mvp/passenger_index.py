"""Which pixels of a clip belong to whom, and one passenger's clip out of a group.

    BLENDER_PYTHON -I passenger_index.py GROUP NUMBER ALONE [--over PAINTED]

Passenger n has object index 2n - 1 and the case 2n, so every case has an owner.
The repaint knows one passenger, 1 with case 2. ALONE gets such a clip: the others
turn into hall, with their depth, so whoever walks in front stays in front. Paint
the farthest passenger first and pass the result as --over for the next one. The
band around a body then shows the new person behind it, not the rendered one.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import clip_camera


def numbers(passenger):
    """Object index of a passenger and of the case."""
    return 2 * passenger - 1, 2 * passenger


def joints_name(passenger):
    return "joints.json" if passenger == 1 else f"joints-{passenger}.json"


def alone(index, passenger):
    """The object index as if this passenger were the only one."""
    person, case = numbers(passenger)
    out = np.zeros_like(index)
    out[index == person], out[index == case] = numbers(1)
    return out


def save_layers(path, index, depth):
    import OpenImageIO as oiio

    h, w = index.shape
    spec = oiio.ImageSpec(w, h, 2, oiio.FLOAT)
    spec.channelnames = ("ViewLayer.Depth.Z", "ViewLayer.Object Index.X")
    spec.attribute("compression", "zip")
    image = oiio.ImageBuf(spec)
    both = np.stack([depth, index], axis=-1).astype(np.float32)
    image.set_pixels(oiio.ROI(), np.ascontiguousarray(both))
    if not image.write(str(path)):
        raise OSError(image.geterror())


def extract(group, passenger, out, over):
    from passenger_repaint import layers

    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in group.glob("*.exr"))
    for name in names:
        _, index, depth = layers(group, int(name))
        save_layers(out / f"{name}.exr", alone(index, passenger), depth)
        shutil.copy((over or group) / f"{name}.png", out / f"{name}.png")
    shutil.copy(group / joints_name(passenger), out / joints_name(1))
    shutil.copy(group / clip_camera.NAME, out)
    print("ALONE", passenger, len(names), "frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("group", type=Path)
    parser.add_argument("passenger", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--over", type=Path, help="Frames with the others repainted")
    extract(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
