"""Light a repainted passenger with the hall's own light.

    python passenger_light.py FRAMES WORK OUT LIT --who ben [--strength 1]

A video model sees a depth map and a photo, so it paints clothes in the photo's
light: as bright under a dark ceiling as below the glass, without the shade that the
body throws on itself. Next to the rendered hall they looked cut out and too bright.

The photos are now flatly lit, so what the model paints is nearly the cloth itself.
Cycles knows how much light reaches each point of the body (its diffuse light passes,
kept by passenger_repaint.py prepare). This multiplies the two in scene light and
goes back through the scene's own view transform, which FRAMES/view.json names. How
bright the cloth is comes from REFLECTS, so the model can no longer let it drift.

LIT gets a painted.npz for passenger_repaint.py restore.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_reflection import blur
from passenger_repaint import backdrop, glide
from passenger_tone import LUMA, chest

VIEW = "view.json"
# Share of the light that each traveller's top gives back, as measured on such cloth:
# black wool 0.03, dark denim 0.05 to 0.08, light grey jersey 0.4, clean white cotton
# 0.8. Worn cloth is duller than new.
REFLECTS = {
    "lin": 0.26,
    "qiu": 0.07,
    "zhou": 0.38,
    "wen": 0.07,
    "mei": 0.075,
    "han": 0.05,
    "tang": 0.32,
    "gao": 0.075,
}
# Skin of East Asian faces gives back 0.25 to 0.45. Outside this wider range the
# clothes were set wrongly, since one factor holds for the whole person.
SKIN = (0.12, 0.60)
# The renderer's light carries the noise of a few samples, and the folds of a body
# that nobody sees any more. In crop pixels of 832.
SOFT = 9


class View:
    """The scene's view transform, there and back."""

    def __init__(self, folder):
        self.set = json.loads((folder / VIEW).read_text(encoding="utf-8"))

    def turn(self, image, inverse):
        import OpenImageIO as oiio

        image = np.ascontiguousarray(image, np.float32)
        buffer = oiio.ImageBuf(oiio.ImageSpec(*image.shape[1::-1], 3, oiio.FLOAT))
        buffer.set_pixels(oiio.ROI(), image)
        out = oiio.ImageBufAlgo.ociodisplay(
            buffer,
            self.set["display"],
            self.set["view"],
            "scene_linear",
            looks=self.set["look"],
            inverse=inverse,
            colorconfig=self.set["config"],
        )
        if out.has_error:
            raise OSError(out.geterror())
        return out.get_pixels(oiio.FLOAT)[..., :3]

    def scene(self, picture):
        """Light in the scene from an 8-bit picture."""
        light = self.turn(np.asarray(picture, np.float32) / 255, inverse=True)
        return np.maximum(light, 0) / 2 ** self.set["exposure"]

    def picture(self, light):
        shown = self.turn(light * 2 ** self.set["exposure"], inverse=False)
        return np.clip(shown, 0, 1) * 255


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


def spread_out(light, body, soft):
    """The light on the body, smooth, and carried a little beyond its outline."""
    weight = blur(body.astype(np.float32), soft)
    near = blur(light * body[..., None], soft) / np.maximum(weight, 1e-3)[..., None]
    wide = blur(body.astype(np.float32), 4 * soft)
    far = blur(light * body[..., None], 4 * soft) / np.maximum(wide, 1e-3)[..., None]
    sure = np.clip(weight / 0.05, 0, 1)[..., None]
    return near * sure + far * (1 - sure)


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
    view, video, bodies = View(frames), data["video"], data["depth"] > 0
    h, w = bodies.shape[1:]
    scenes, levels, faces = [], [], []
    for i, image in enumerate(painted):
        points = crop_points(joints, i, data["windows"][i], (w, h))
        scenes.append(view.scene(image))
        luma = scenes[-1] @ LUMA
        patch, body = chest(points, (w, h)), bodies[i]
        # Behind a post there is no chest, and the frames around it decide.
        there = body[patch].mean() > 0.9
        levels.append(np.median(luma[patch]) if there else np.nan)
        x, y = np.round(points["nose"]).astype(int)
        face = np.s_[max(y - 8, 0) : y + 8, max(x - 8, 0) : x + 8]
        faces.append(np.median(luma[face]) if body[face].any() else np.nan)
    known = np.flatnonzero(np.isfinite(levels))
    if len(known) < 4:
        raise ValueError("The chest is hardly ever in view")
    steps = np.arange(len(levels))
    level = np.exp(glide(np.interp(steps, known, np.log(np.array(levels)[known])), 12))
    reflects, fresh = REFLECTS[who.partition(":")[0]], []
    for i, image in enumerate(painted):
        body = bodies[i]
        light = np.repeat(np.repeat(data["light"][i], 2, 0), 2, 1).astype(np.float32)
        light = spread_out(light, body, SOFT)
        lit = shade(scenes[i], light, body, reflects / level[i], strength)
        mine = person(image, backdrop(video[i], body), body)[..., None]
        fresh.append((image * (1 - mine) + view.picture(lit) * mine).round())
    target.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target / "painted.npz", frames=np.array(fresh, "u1"))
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
