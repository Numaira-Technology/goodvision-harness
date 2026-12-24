"""Cut the repainted passenger out of each crop.

    python passenger_matte.py WORK OUT MODEL.onnx [--cpu]

MODEL is onnx/model_fp16.onnx of onnx-community/BiRefNet_lite-ONNX (MIT). The new
person has another outline than the rendered one: where long hair used to hang, the
model paints hall. Lit with the light on the body, that hall stood as a grey fringe
around the neck. OUT/painted.npz is read and OUT/matte.npz is written. A Mac's CPU
takes five seconds per frame and CoreML splits the model in 47 parts, so run it with
onnxruntime-gpu, right after the repaint.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_repaint import grow

SIDE = 1024
MEAN, SPREAD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
# A crop from less than this many pixels of the frame says too little about an edge.
SMALL = 150


def inset(h, w):
    """Where a crop of this size lies in its square."""
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return slice(top, top + h), slice(left, left + w)


def squared(image):
    """The crop between two grey bars, so that nobody gets fat."""
    side = max(image.shape[:2])
    out = np.full((side, side, 3), 128, np.uint8)
    out[inset(*image.shape[:2])] = image
    return out


def cut(session, image):
    from PIL import Image

    h, w = image.shape[:2]
    wide = Image.fromarray(squared(image)).resize((SIDE, SIDE), Image.BILINEAR)
    x = (np.asarray(wide, np.float32) / 255 - MEAN) / SPREAD
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    seen = session.run(None, {session.get_inputs()[0].name: x})[-1][0, 0]
    seen = Image.fromarray((np.clip(seen, 0, 1) * 255).astype("u1"))
    seen = np.asarray(seen.resize((max(h, w),) * 2, Image.BILINEAR))
    return seen[inset(h, w)]


def matte(work, out, model, cpu):
    import onnxruntime

    with np.load(work / "control.npz") as data:
        windows, bodies = data["windows"], data["depth"] > 0
    painted = np.load(out / "painted.npz")["frames"]
    tall = windows[:, 3] - windows[:, 1]
    frames = np.flatnonzero((tall >= SMALL) & bodies.any(axis=(1, 2)))
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    wanted = "CPUExecutionProvider" if cpu else "CUDAExecutionProvider"
    if not cpu:
        import torch  # noqa: F401  Brings the CUDA libraries that the runtime needs.
    session = onnxruntime.InferenceSession(str(model), options, providers=[wanted])
    # Without one of its libraries it only warns, and then takes fifty times as long.
    if session.get_providers()[0] != wanted:
        raise SystemExit(f"{wanted} did not start; the warning above names the library")
    # The model picks whoever stands out, so keep only what is near this body.
    found = [cut(session, painted[i]) * grow(bodies[i], 24) for i in frames]
    whole = np.zeros(bodies.shape, np.uint8)
    if len(frames):
        whole[frames] = found
    np.savez_compressed(out / "matte.npz", matte=whole, frames=frames)
    pairs = zip(found, frames, strict=True)
    shares = [(m > 127).sum() / bodies[i].sum() for m, i in pairs]
    print("MATTE", len(frames), "of", len(painted), "frames", end=" ")
    print("area", np.round([min(shares, default=1), max(shares, default=1)], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for place in ("work", "out", "model"):
        parser.add_argument(place, type=Path)
    parser.add_argument("--cpu", action="store_true")
    matte(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
