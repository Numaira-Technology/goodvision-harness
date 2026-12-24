"""Light a repainted passenger with the hall's own light.

    python passenger_light.py FRAMES WORK OUT LIT --who ben [--strength 1]

A video model sees a depth map and a photo, so it paints clothes in the photo's
light: as bright under a dark ceiling as below the glass, without the shade that the
body throws on itself. Next to the rendered hall they looked cut out and too bright.

The photos are now flatly lit, so what the model paints is nearly the cloth itself.
Cycles knows how much light reaches each point of the body (its diffuse light passes,
kept by passenger_repaint.py prepare). This multiplies the two in scene light and
shows the result through the scene's own view transform, named in FRAMES/view.json. The
painting itself has a photo's tones: read back through AgX, skin gave off more light
than fell on it. How
bright the person is comes from REFLECTS, so the model can no longer let it drift.

OUT/matte.npz from passenger_matte.py tells the person from the hall around her. LIT
gets a painted.npz for passenger_repaint.py restore.
"""

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_reflection import blur, linear
from passenger_repaint import backdrop, beyond, glide
from passenger_tone import LUMA

VIEW = "view.json"
# Share of the light that each traveller gives back, as the geometric mean over the
# whole person, cloth, skin and hair. Measured on their reference photo and scaled so
# that the skin gives back what such skin does (0.30 to 0.36). The chest alone will not
# do: an open jacket shows a white T-shirt there.
REFLECTS = {
    "lin": 0.15,
    "qiu": 0.043,
    "zhou": 0.16,
    "wen": 0.094,
    "mei": 0.059,
    "han": 0.056,
    "tang": 0.152,
    "gao": 0.056,
}
# Outside this range a face shows that REFLECTS is wrong for this clip, since one
# factor holds for the whole person.
SKIN = (0.18, 0.60)
# A photo shows more contrast than the cloth had: skin came out 7 times as bright as
# navy linen, and really is 5 times.
TONE = 0.83
# The renderer's light carries the noise of a few samples, and the folds of a body
# that nobody sees any more. In pixels of the light's own size, half the crop's.
SOFT = 4.5
# From one pixel of the picture to the next that noise is as large as the light. A
# distant passenger's crop is enlarged up to 16 times, and without this many pixels of
# the picture and this many frames together, the noise shows as shiny leather.
GRAIN = 2.5
STEADY = 1.5


def develop(light, view):
    """The 8-bit picture of scene light, as the renderer's view transform shows it."""
    import OpenImageIO as oiio

    light = np.ascontiguousarray(light * 2 ** view["exposure"], np.float32)
    buffer = oiio.ImageBuf(oiio.ImageSpec(*light.shape[1::-1], 3, oiio.FLOAT))
    buffer.set_pixels(oiio.ROI(), light)
    out = oiio.ImageBufAlgo.ociodisplay(
        buffer,
        view["display"],
        view["view"],
        "scene_linear",
        looks=view["look"],
        colorconfig=view["config"],
    )
    if out.has_error:
        raise OSError(out.geterror())
    return np.clip(out.get_pixels(oiio.FLOAT)[..., :3], 0, 1) * 255


def cloth_in(picture):
    """What the painted surfaces give back, up to one factor for the whole picture."""
    # Per channel, as film and AgX do it. On the brightness alone, navy went electric.
    return linear(picture) ** TONE


def save_view(folder):
    """Called inside Blender by whoever renders the frames."""
    import bpy

    scene = bpy.context.scene
    data = Path(bpy.utils.resource_path("LOCAL")) / "datafiles/colormanagement"
    note = {
        "config": str(data / "config.ocio"),
        "display": scene.display_settings.display_device,
        "view": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "exposure": scene.view_settings.exposure,
    }
    (folder / VIEW).write_text(json.dumps(note, indent=2), encoding="utf-8")


def gather(light, body, soft):
    """Sums of light and of body around each pixel, nearby and far around."""
    body = body.astype(np.float32)[..., None]
    both = np.concatenate([light * body, body], axis=-1)
    return blur(both, soft), blur(both, 4 * soft)


def spread_out(near, far):
    """The light on the body, smooth, and carried a little beyond its outline."""
    sure = np.clip(near[..., 3:] / 0.05, 0, 1)
    near = near[..., :3] / np.maximum(near[..., 3:], 1e-3)
    far = far[..., :3] / np.maximum(far[..., 3:], 1e-3)
    return near * sure + far * (1 - sure)


def steadied(lights, bodies, windows):
    """The smooth light of each frame, helped by the frames around it.

    A crop follows its passenger, so the same place is nearly the same part of them.
    """
    scale = 2 * lights.shape[1] / (windows[:, 3] - windows[:, 1])
    softs = np.maximum(SOFT, GRAIN * scale / 2)
    reach = round(2 * STEADY)

    def sums(i):
        return gather(lights[i].astype(np.float32), bodies[i], softs[i])

    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(sums, range(len(lights))))

        def smooth(i):
            around = range(max(i - reach, 0), min(i + reach + 1, len(lights)))
            share = np.exp(-((np.array(around) - i) ** 2) / (2 * STEADY**2))
            share = (share / share.sum()).astype(np.float32)
            pairs = [found[k] for k in around]
            near = sum(w * a for w, (a, _) in zip(share, pairs, strict=True))
            far = sum(w * b for w, (_, b) in zip(share, pairs, strict=True))
            return spread_out(near, far)

        return list(pool.map(smooth, range(len(lights))))


def person(painted, plate, body):
    """Where the painting shows her: the old outline, and new cloth beyond it."""
    away = np.abs(painted.astype(np.float32) - plate).max(axis=-1)
    beyond = np.clip((blur(away, 1) - 14) / 20, 0, 1)
    near = blur(body.astype(np.float32), 3) > 0.02
    return np.maximum(blur(body.astype(np.float32), 0.8) * body, beyond * near * ~body)


def shade(cloth, light, body, share, strength=1.0):
    """Scene light that leaves the cloth where `light` falls on it.

    share turns what was painted into the share of light that it gives back.
    strength 0 keeps the shading as painted, under the average light.
    """
    mean = light[body].mean(axis=0)
    return cloth * share * (mean + strength * (light - mean))


def crop_points(joints, i, window, size):
    x0, y0, x1, y1 = window
    at = np.array(joints["frames"][f"{i:04d}"])[:, :2]
    at = (at - (x0, y0)) * (size[0] / (x1 - x0), size[1] / (y1 - y0))
    return dict(zip(joints["names"], at, strict=True))


def relight(frames, work, out, target, who, strength):
    data = np.load(work / "control.npz")
    painted = np.load(out / "painted.npz")["frames"]
    joints = json.loads((frames / "joints.json").read_text(encoding="utf-8"))
    view = json.loads((frames / VIEW).read_text(encoding="utf-8"))
    video, bodies, lights = data["video"], data["depth"] > 0, data["light"]
    h, w = bodies.shape[1:]
    levels, faces = [], []
    for i, image in enumerate(painted):
        body, luma = bodies[i], np.maximum(cloth_in(image) @ LUMA, 1e-3)
        # Nobody to measure behind a post; the frames around it decide.
        seen = body.mean() > 0.02
        levels.append(np.log(luma[body]).mean() if seen else np.nan)
        points = crop_points(joints, i, data["windows"][i], (w, h))
        x, y = np.round(points["nose"]).astype(int)
        face = np.s_[max(y - 8, 0) : max(y + 8, 0), max(x - 8, 0) : max(x + 8, 0)]
        sure = body[face].any() and seen
        faces.append(np.median(luma[face]) if sure else np.nan)
    known = np.flatnonzero(np.isfinite(levels))
    if len(known) < 4:
        raise ValueError("This passenger is hardly ever in view")
    steps = np.arange(len(levels))
    level = np.exp(glide(np.interp(steps, known, np.array(levels)[known]), 12))
    cut, sharp = None, ()
    if (out / "matte.npz").is_file():
        with np.load(out / "matte.npz") as found:
            cut, sharp = found["matte"], set(found["frames"].tolist())
    reflects = REFLECTS[who.partition(":")[0]]
    # Nobody rendered the light beyond the picture's edge.
    known = [~beyond(at, joints["size"], (w, h)) for at in data["windows"]]
    falls = steadied(lights, (bodies & known)[:, ::2, ::2], data["windows"])

    def lit(i):
        body = bodies[i]
        if not body.any():
            return painted[i]
        light = np.repeat(np.repeat(falls[i], 2, 0), 2, 1)
        share = reflects / level[i]
        shown = develop(shade(cloth_in(painted[i]), light, body, share, strength), view)
        if i in sharp:
            mine = cut[i][..., None] / 255
        else:
            mine = person(painted[i], backdrop(video[i], body), body)[..., None]
        return (painted[i] * (1 - mine) + shown * mine).round().astype("u1")

    with ThreadPoolExecutor(8) as pool:
        fresh = list(pool.map(lit, range(len(painted))))
    target.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target / "painted.npz", frames=fresh)
    shutil.copy(out / "run.json", target)
    skin = float(np.nanmedian(np.array(faces) / level)) * reflects
    note = {"reflects": reflects, "level": np.round(level, 4).tolist()}
    note |= {"skin": round(skin, 3), "strength": strength}
    (target / "light.json").write_text(json.dumps(note), encoding="utf-8")
    print("LIT", who, "painted at", level.min().round(3), "to", level.max().round(3))
    print("SKIN reflects", round(skin, 3), "" if SKIN[0] < skin < SKIN[1] else "ODD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for place in ("frames", "work", "out", "target"):
        parser.add_argument(place, type=Path)
    parser.add_argument("--who", required=True)
    parser.add_argument("--strength", type=float, default=1.0)
    relight(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
