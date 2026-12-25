"""The robot's view beside a map from above, on which everyone's doings are named.

    python passenger_map.py PLAN.json FRAMES OUT.mp4 [--font CJK.ttc]

Small people far away are hard to follow in the film alone. PLAN.json comes from
`passenger_scene.py plan`, FRAMES holds 0000.png and so on: the render or the
repaint. The words come from `tells` of the CAST, so they are written once.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 16  # Unless the plan has its own.
VIEW, MAP = (900, 506), 380  # Pixels: the film, and the width of the map.
MARGIN_M, SIDE = 1.5, 10
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
INKS = "#e0559a #2f6fed #c0392b #444444 #8e44ad #1e9e63 #b9770e #117a8b".split()
INKS += ["#7a5230", "#5b7f00"]
PAPER, HALL, SIGHT, ROBOT = "#f7f6f3", "#cfcac0", "#e9eef4", "#22303c"
# Half as wide as far, for the Go1's 121 degrees across.
SPREAD, SIGHT_M = 1.78, 14
ROBOT_NAME = "机器狗"


class Ground:
    """From metres in the hall to pixels of the map, north up."""

    def __init__(self, points, size):
        low, high = points.min(0) - MARGIN_M, points.max(0) + MARGIN_M
        room = np.array(size) - 2 * SIDE
        self.scale = float((room / (high - low)).min())
        spare = room - self.scale * (high - low)
        self.low, self.high = low, high
        self.at = np.array([SIDE, size[1] - SIDE]) + spare / 2 * (1, -1)

    def __call__(self, point):
        x, y = (np.asarray(point, float) - self.low) * self.scale
        return float(self.at[0] + x), float(self.at[1] - y)


def told(tells, seconds):
    """What someone is doing at a moment: the last of the (s, words) begun."""
    return next((words for since, words in reversed(tells) if since <= seconds), "")


def overlap(a, b):
    """Shared pixels of two boxes (x0, y0, x1, y1)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def settle(spot, size, taken, room):
    """The corner of a label beside `spot` that covers the least of `taken`."""
    (x, y), (w, h) = spot, size
    ways = [(x + 9, y - h / 2), (x - 9 - w, y - h / 2)]
    ways += [
        (x + 5, y + 7),
        (x + 5, y - 7 - h),
        (x - 5 - w, y + 7),
        (x - 5 - w, y - 7 - h),
    ]

    def cost(way):
        box = (*way, way[0] + w, way[1] + h)
        outside = w * h - overlap(box, (2, 2, room[0] - 2, room[1] - 2))
        return 3 * outside + sum(overlap(box, other) for other in taken)

    return min(ways, key=cost)


def draw(plan, i, size, font):
    """The map at one film frame."""
    paths, eyes = np.array(plan["paths"]), np.array(plan["eyes"])
    seconds = i / plan.get("fps", FPS)
    ground = Ground(np.concatenate([*paths, eyes]), size)
    text = ImageFont.truetype(font, 12)
    sheet = Image.new("RGB", size, PAPER)
    pen = ImageDraw.Draw(sheet)
    eye, ahead = eyes[i], eyes[-1] - eyes[0]
    ahead = ahead / np.linalg.norm(ahead)
    aside = SPREAD * np.array([ahead[1], -ahead[0]])
    corners = [eye, *(eye + SIGHT_M * (ahead + k * aside) for k in (-1, 1))]
    pen.polygon([ground(p) for p in corners], fill=SIGHT)
    for x0, y0, x1, y1 in plan["boxes"]:
        seen = (x1 > ground.low[0]) & (x0 < ground.high[0])
        seen &= (y1 > ground.low[1]) & (y0 < ground.high[1])
        if seen and min(x1 - x0, y1 - y0) > 0.3:
            pen.rectangle([*ground((x0, y1)), *ground((x1, y0))], fill=HALL)
    for path in paths:
        pen.line([ground(p) for p in path], fill="#dedad2", width=1)
    for ink, path in zip(INKS, paths, strict=False):
        pen.line([ground(p) for p in path[: i + 1]] * (i > 0), fill=ink, width=3)
    pen.line([ground(p) for p in eyes[: i + 1]] * (i > 0), fill="#7a8794", width=2)

    spots = [ground(eye), *(ground(path[i]) for path in paths)]
    words = [ROBOT_NAME, *(told(tells, seconds) for tells in plan["tells"])]
    taken = [(x - 6, y - 6, x + 6, y + 6) for x, y in spots]
    # Words must stay off the ways already walked, too.
    walked = np.concatenate([line[: i + 1 : 3] for line in (*paths, eyes)])
    taken += [(x - 3, y - 3, x + 3, y + 3) for x, y in map(ground, walked)]
    for ink, (x, y), label in zip([ROBOT, *INKS], spots, words, strict=False):
        shape = pen.rectangle if ink == ROBOT else pen.ellipse
        shape([x - 6, y - 6, x + 6, y + 6], fill=ink, outline="white")
        wide = pen.textlength(label, font=text), 14
        corner = settle((x, y), wide, taken, size)
        pen.text(corner, label, font=text, fill=ink)
        taken.append((*corner, corner[0] + wide[0], corner[1] + wide[1]))
    pen.text((10, 8), f"俯视图 {seconds:.1f} 秒", font=text, fill=ROBOT)
    return sheet


def beside(view, sheet):
    out = Image.new("RGB", (VIEW[0] + sheet.width, VIEW[1]))
    out.paste(view.convert("RGB").resize(VIEW, Image.LANCZOS), (0, 0))
    out.paste(sheet, (VIEW[0], 0))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", default=FONT)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    count = len(plan["eyes"])
    frames = [args.frames / f"{i:04d}.png" for i in range(count)]
    missing = [f.name for f in frames if not f.is_file()]
    if missing:
        raise SystemExit(
            f"Missing {len(missing)} of {count} frames, first {missing[0]}"
        )
    size = f"{VIEW[0] + MAP}x{VIEW[1]}"
    command = [args.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += [
        "-s",
        size,
        "-r",
        str(plan.get("fps", FPS)),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
    ]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as film:
        for i, frame in enumerate(frames):
            sheet = draw(plan, i, (MAP, VIEW[1]), args.font)
            with Image.open(frame) as view:
                film.stdin.write(beside(view, sheet).tobytes())
        film.stdin.close()
        if film.wait():
            raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
