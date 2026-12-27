"""Four physical falls side by side: fall_video.py WALKS.npz FONT.ttc OUT.mp4 SHEET.jpg

At normal speed first, then the fall itself at a third of the speed. All four
are lined up on the moment the foot hits the object.
"""
# ruff: noqa: RUF001

import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import av
import cv2
import mujoco
import numpy as np
from fall import RATE, Fall, simulate
from PIL import Image, ImageDraw, ImageFont

FALLS = [
    ("1  正常走，抢出一步没站住，跪下再撑地",
     Fall("step", "35_01", "L", 0.45, height=0.08, after=3.2)),
    ("2  快走，大步抢救，单手撑地后侧翻",
     Fall("lunge", "08_01", "R", 0.35, height=0.08, step=0.9, after=3.2)),
    ("3  快走，来不及迈步，双膝双手着地",
     Fall("knees", "08_01", "L", 0.7, height=0.12, delay=0.1, step=0, after=3.2)),
    ("4  正常走，脚快落地时绊住，转身前扑",
     Fall("dive", "07_01", "R", 0.75, height=0.08, twist=0.7, after=3.2)),
]  # fmt: skip
WIDE, HIGH, BEFORE, AFTER, SLOW = 960, 540, 0.8, 3.1, 3


def shoot(job):
    walks, font, label, fall = job
    model, path, info = simulate(dict(np.load(walks)), fall)
    if not 0 < info["phase"] < 1:
        raise ValueError(f"{fall.name}: the foot was not swinging when it hit")
    data = mujoco.MjData(model)
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.35
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDE, HIGH
    view = mujoco.Renderer(model, HIGH, WIDE)
    cam = mujoco.MjvCamera()
    hit = round(info["struck"] * RATE)
    # The camera pans after him, without his small jolts.
    walk = path[:, 7:9]
    wide = np.hanning(41)[1:-1]
    pad = np.pad(walk, ((19, 19), (0, 0)), mode="edge")
    smooth = np.column_stack(
        [np.convolve(pad[:, k], wide / wide.sum(), "valid") for k in (0, 1)]
    )
    text = Image.new("RGBA", (WIDE, 60))
    ImageDraw.Draw(text).text(
        (24, 12), label, font=ImageFont.truetype(font, 28), fill=(255, 255, 255, 255),
        stroke_width=3, stroke_fill=(0, 0, 0, 255),
    )  # fmt: skip
    text = np.asarray(text)
    shots = []
    for k in range(hit - round(BEFORE * RATE), hit + round(AFTER * RATE)):
        k = min(max(k, 0), len(path) - 1)
        data.qpos[:] = path[k]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = *smooth[k], 0.62
        cam.distance, cam.azimuth, cam.elevation = 3.7, 155, -2
        view.update_scene(data, cam)
        img = view.render().copy()
        a = text[..., 3:] / 255
        img[:60] = (img[:60] * (1 - a) + text[..., :3] * a).astype(np.uint8)
        shots.append(img)
    return shots, info


def main():
    walks, font, movie, sheet = sys.argv[1:]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(shoot, [(walks, font, *f) for f in FALLS]))
    for (label, _), (_, info) in zip(FALLS, done, strict=True):
        order = sorted(info["landed"].items(), key=lambda x: x[1])
        order = [
            f"{b} {t:.2f}" for b, t in order if "foot" not in b and "toes" not in b
        ]
        print(
            label,
            f"swing {info['phase']:.2f}, help {info['help']:.2f} body weights;",
            ", ".join(order[:6]),
        )
    a, b, c, d = (shots for shots, _ in done)
    frames = [
        np.vstack([np.hstack([w, x]), np.hstack([y, z])])
        for w, x, y, z in zip(a, b, c, d, strict=True)
    ]
    first, last = round((BEFORE - 0.15) * RATE), round((BEFORE + 1.5) * RATE)
    slow = [f for f in frames[first:last] for _ in range(SLOW)]
    with av.open(movie, "w") as out:
        stream = out.add_stream("libx264", rate=Fraction(RATE), options={"crf": "20"})
        stream.width, stream.height, stream.pix_fmt = 2 * WIDE, 2 * HIGH, "yuv420p"
        for f in frames + slow:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        out.mux(stream.encode())
    picks = np.linspace(0, round((BEFORE + 1.9) * RATE), 12).astype(int)
    small = [cv2.resize(frames[k][..., ::-1], (640, 360)) for k in picks]
    cv2.imwrite(
        sheet, np.vstack([np.hstack(small[k : k + 3]) for k in range(0, 12, 3)])
    )
    print(len(frames + slow) / RATE, "s")


if __name__ == "__main__":
    main()
