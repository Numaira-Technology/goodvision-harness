"""Which pixels of a clip belong to whom, and one passenger's clip out of a group.

    BLENDER_PYTHON -I passenger_index.py GROUP NUMBER ALONE [--over PAINTED] \
        [--frames 0 137] [--around WIDER]

Passenger n has object index 2n - 1 and the case 2n, so every case has an owner.
The repaint knows one passenger, 1 with case 2. ALONE gets such a clip: the others
turn into hall, with their depth, so whoever walks in front stays in front. Paint
the farthest passenger first and pass the result as --over for the next one. The
band around a body then shows the new person behind it, not the rendered one.

People come and go, but the repaint needs a body in every frame. --frames takes the
part of the clip, up to but without the second number, in which this one is in view.
"""

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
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


def save_layers(path, index, depth, light=None):
    import OpenImageIO as oiio

    h, w = index.shape
    names, parts = ["ViewLayer.Depth.Z", "ViewLayer.Object Index.X"], [depth, index]
    if light is not None:
        names += [f"ViewLayer.Light.{c}" for c in "RGB"]
        parts += [*np.moveaxis(light, -1, 0)]
    spec = oiio.ImageSpec(w, h, len(names), oiio.FLOAT)
    spec.channelnames = tuple(names)
    spec.attribute("compression", "zip")
    image = oiio.ImageBuf(spec)
    whole = np.stack(parts, axis=-1).astype(np.float32)
    image.set_pixels(oiio.ROI(), np.ascontiguousarray(whole))
    if not image.write(str(path)):
        raise OSError(image.geterror())


def renumbered(path, first, last):
    """A per-frame JSON file with only some of its frames, counted from 0 again."""
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = [data["frames"][f"{i:04d}"] for i in range(first, last)]
    return data | {"frames": {f"{i:04d}": f for i, f in enumerate(frames)}}


def extract(group, passenger, out, over, frames, around):
    from passenger_light import VIEW
    from passenger_repaint import AROUND, layers, light_on, passes

    (out / AROUND if around else out).mkdir(parents=True, exist_ok=True)
    first, last = frames or (0, len(list(group.glob("*.exr"))))
    person, _ = numbers(passenger)

    def one(i):
        _, index, depth = layers(group, i)
        light = light_on(group, i)
        if light is not None:
            # Nobody else's light is needed, and black packs well.
            light = light * (index == person)[..., None]
        name = f"{i - first:04d}"
        save_layers(out / f"{name}.exr", alone(index, passenger), depth, light)
        shutil.copy((over or group) / f"{i:04d}.png", out / f"{name}.png")
        if around and (around / f"{i:04d}.exr").is_file():
            index, depth = passes(around / f"{i:04d}.exr")
            save_layers(out / AROUND / f"{name}.exr", alone(index, passenger), depth)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, range(first, last)))
    for source, name in (
        (joints_name(passenger), joints_name(1)),
        (clip_camera.NAME, clip_camera.NAME),
    ):
        data = renumbered(group / source, first, last)
        (out / name).write_text(json.dumps(data), encoding="utf-8")
    if (group / VIEW).is_file():
        shutil.copy(group / VIEW, out)
    print("ALONE", passenger, "frames", first, "to", last)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("group", type=Path)
    parser.add_argument("passenger", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--over", type=Path, help="Frames with the others repainted")
    parser.add_argument(
        "--around", type=Path, help="Folder of passenger_scene surround"
    )
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "END"))
    extract(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
