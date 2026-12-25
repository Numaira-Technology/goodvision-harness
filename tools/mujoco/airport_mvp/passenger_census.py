r"""Count the different travellers in walking-tour footage, and tally their labels.

    python passenger_census.py track DETECT.onnx POSE.onnx OUT CLIP... \
        [--device cuda]
    python passenger_census.py draw OUT TASK [--each 22]
    python passenger_census.py tally LABELS.jsonl [--audit AUDIT.jsonl]

`track` writes OUT/people.<clip>.json and up to three pictures per number, with all
faces hidden. `draw` takes the same number of people from every video at random and
lays them out for a labeller, who writes one line per person. Picture 1 says who is
meant. In a crowd a number can pass to somebody else, so the labeller lists in `same`
which other pictures show that person, and `pictures` hands out no others. `tally`
turns the lines into shares. Clips of one video are one cluster: people filmed together
dress alike, so ten videos of twenty say more than two of a hundred.

A walking camera keeps people who walk its way in view for minutes and passes
the others in seconds. Counting frames would weigh the first about 25 times. So
everybody counts once, and `how` tells who came near (`towards`), who was only
followed (`along`) and who left (`away`): if their shares differ, trust `towards`.
"""

import argparse
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

RATE = 6  # Frames per second: a walker moves half a body width.
LOST = 9  # Frames. Longer, and a passer-by takes over the lost one's number.
SAME = 0.25  # Overlap of the box with where it should be by now.
# Of 255. In the summer count 100 pictures of 543 showed somebody else than picture 1.
# This parts 65 of them, and 21 % of the right ones, which were seconds apart; between
# two frames a coat changes far less. What slips through, the labeller sorts out.
OTHER = 50
LINE = 0.30  # Of the picture's height: a grown-up about 6 m from a phone lens.
SEEN = 0.16  # Smaller than this, a bag strap is under two pixels.
VIEWS = 3
TALL = 420  # Pixels of a picture of one person.
NOSE, CROWN, NECK = 0, 17, 18  # Among the 26 Halpe points.
SURE = 0.35
T95 = {
    1: 12.7,
    2: 4.3,
    3: 3.18,
    4: 2.78,
    5: 2.57,
    7: 2.36,
    10: 2.23,
    15: 2.13,
    20: 2.09,
}


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def clothes(picture, box):
    """Median colour of the shirt and of the thighs, two rows of RGB."""
    x, y, w, h = box[0], box[1], box[2] - box[0], box[3] - box[1]
    rows = []
    for top, bottom in ((0.24, 0.44), (0.55, 0.72)):
        a, b = max(0, int(y + top * h)), max(0, int(y + bottom * h))
        c, d = max(0, int(x + 0.35 * w)), max(0, int(x + 0.65 * w))
        patch = picture[a : max(b, a + 1), c : max(d, c + 1)].reshape(-1, 3)
        rows.append(np.median(patch, axis=0) if len(patch) else np.full(3, np.nan))
    return np.array(rows, float)


def differ(a, b):
    """How far two outfits are apart: the shirt or the thighs, whichever is more."""
    apart = np.abs(a - b).mean(axis=1)
    return 0.0 if np.isnan(apart).all() else float(np.nanmax(apart))


def follow(frames, looks=None):
    """People, each a list of (frame, box), from the boxes of every frame.

    `looks` holds the `clothes` of every box. Two people who cross share one place for
    a moment, and without it the one in front takes over the other's number.
    """
    live, done = [], []
    for n, boxes in enumerate(frames):
        boxes = [np.asarray(b, float) for b in boxes]
        worn = looks[n] if looks else None
        done += [t for t in live if n - t["at"][-1][0] > LOST]
        live = [t for t in live if n - t["at"][-1][0] <= LOST]
        pairs = []
        for i, t in enumerate(live):
            last, box = t["at"][-1]
            ahead = box + t["pace"] * (n - last)
            pairs += [
                (overlap(ahead, b), i, j)
                for j, b in enumerate(boxes)
                if not worn or differ(t["worn"], worn[j]) < OTHER
            ]
        taken, busy = set(), set()
        for much, i, j in sorted(pairs, reverse=True):
            if much < SAME or i in busy or j in taken:
                continue
            busy.add(i)
            taken.add(j)
            t = live[i]
            last, box = t["at"][-1]
            t["pace"] = 0.5 * t["pace"] + 0.5 * (boxes[j] - box) / (n - last)
            t["at"].append((n, boxes[j]))
            t["worn"] = worn[j] if worn else None
        live += [
            {
                "at": [(n, b)],
                "pace": np.zeros(4),
                "worn": worn[j] if worn else None,
            }
            for j, b in enumerate(boxes)
            if j not in taken
        ]
    return [t["at"] for t in done + live]


def how(track, height):
    """Whether somebody came up to the line, left through it, or did neither."""
    tall = np.array([b[3] - b[1] for _, b in track]) / height
    k = min(5, len(tall))
    tall = np.convolve(
        np.pad(tall, (k // 2, k - 1 - k // 2), "edge"), np.ones(k) / k, "valid"
    )
    if tall[0] < LINE <= tall.max():
        return "towards"
    return "away" if tall[0] >= LINE > tall[-1] else "along"


def views(track, others, size):
    """Frames that show the whole body alone, apart in time, the largest first."""
    w, h = size
    fit = []
    for n, b in track:
        tall, wide = b[3] - b[1], b[2] - b[0]
        whole = b[0] > 3 and b[1] > 3 and b[2] < w - 3 and b[3] < h - 4
        crowd = max((overlap(b, o) for o in others[n] if o is not b), default=0)
        if whole and tall >= SEEN * h and 0.2 < wide / tall < 0.65 and crowd < 0.12:
            fit.append((tall, n, b))
    chosen = []
    apart = max(3, (track[-1][0] - track[0][0]) // (VIEWS + 1))
    for _, n, b in sorted(fit, key=lambda f: -f[0]):
        if all(abs(n - m) >= apart for m, _ in chosen):
            chosen.append((n, b))
        if len(chosen) == VIEWS:
            break
    return chosen


def face(points, box):
    """Left, top, right, bottom of a face. A box alone is off by half a head."""
    tall = box[3] - box[1]
    crown, neck, nose = (points[i] for i in (CROWN, NECK, NOSE))
    head = neck[1] - crown[1]
    # Somebody close is cut off at the waist, and the head is a third of the box.
    if min(crown[2], neck[2]) < SURE or not 0.06 * tall < head < 0.6 * tall:
        middle = (box[0] + box[2]) / 2
        return middle - 0.13 * tall, box[1], middle + 0.13 * tall, box[1] + 0.19 * tall
    middle = nose[0] if nose[2] >= SURE else (crown[0] + neck[0]) / 2
    half = 0.62 * head
    return middle - half, crown[1] + 0.2 * head, middle + half, neck[1] + 0.05 * head


def hide(picture, where):
    """Average the rectangle `where` into coarse squares, in place."""
    h, w = picture.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in where)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1 + 1), min(h, y1 + 1)
    step = max(3, (y1 - y0) // 3 + 1)
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            patch = picture[y : min(y + step, y1), x : min(x + step, x1)]
            patch[:] = patch.reshape(-1, patch.shape[-1]).mean(0)


def video(clip):
    """Which video a clip name such as `07-2m55` belongs to."""
    return re.split(r"[-/]", Path(str(clip)).name)[0]


def share(rows, yes):
    """Share of people for whom `yes`, and half its 95 % interval, by video.

    `yes` answers None where the labeller could not see: those people leave the
    share, never count as "no".
    """
    groups = defaultdict(list)
    for r in rows:
        if (answer := yes(r)) is not None:
            groups[video(r["clip"])].append(bool(answer))
    n = sum(map(len, groups.values()))
    if not n:
        return None
    p = sum(map(sum, groups.values())) / n
    k = len(groups)
    if k < 2:
        return {"share": p, "half": None, "people": n, "videos": k}
    spread = sum((sum(g) - p * len(g)) ** 2 for g in groups.values())
    t = T95[max(d for d in T95 if d <= k - 1)]
    half = t * (k / (k - 1) * spread) ** 0.5 / n
    return {"share": p, "half": half, "people": n, "videos": k}


def corrected(rows, audit, yes):
    """The share after a person re-labelled the random sample `audit` (PPI)."""
    said = {r["id"]: yes(r) for r in rows}
    told = share(rows, yes)
    pairs = [
        (said[a["id"]], yes(a))
        for a in audit
        if said.get(a["id"]) is not None and yes(a) is not None
    ]
    if not told or not pairs:
        return told
    wrong = np.array([bool(s) - bool(t) for s, t in pairs], float)
    out = told | {"share": told["share"] - wrong.mean(), "checked": len(pairs)}
    if told["half"] is not None:  # The sample that was checked is a sample as well.
        out["half"] = math.hypot(told["half"], 1.96 * wrong.std() / len(pairs) ** 0.5)
    return out


def odd(rows, questions, rare=1e-5):
    """Videos that answer a question unlike all others: (video, question, share, rest).

    Found one filmed in another season: twenty people and no short sleeve.
    """
    out = []
    for name, yes in questions.items():
        groups = defaultdict(list)
        for r in rows:
            if (answer := yes(r)) is not None:
                groups[video(r["clip"])].append(bool(answer))
        for v, own in groups.items():
            rest = [a for w, g in groups.items() if w != v for a in g]
            if not rest:
                continue
            n, k = len(own), sum(own)
            p = min(max(np.mean(rest), 1 / len(rest)), 1 - 1 / len(rest))
            chance = [math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
            if min(sum(chance[: k + 1]), sum(chance[k:])) < rare:
                out.append((v, name, k / n, float(np.mean(rest))))
    return out


def read(clip, ffmpeg, rate=RATE):
    """Frames of a clip as RGB arrays."""
    told = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(clip)], capture_output=True, text=True
    ).stderr
    w, h = map(int, re.search(r"Video:.*?(\d{3,5})x(\d{3,5})", told).groups())
    pipe = subprocess.Popen(
        [
            *(ffmpeg, "-v", "error", "-i", str(clip), "-vf", f"fps={rate}"),
            *("-f", "rawvideo", "-pix_fmt", "rgb24", "-"),
        ],
        stdout=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
    )
    while len(raw := pipe.stdout.read(w * h * 3)) == w * h * 3:
        yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)


def pictures(folder, row):
    """RGB arrays of the person `row` is about: picture 1 and those in `same`."""
    from PIL import Image

    out = []
    for k in (1, *row["same"]):
        with Image.open(Path(folder) / f"{row['id']}-{k}.jpg") as image:
            out.append(np.array(image.convert("RGB")))
    return out


def track_clip(clip, detect, pose, ffmpeg, out):
    from PIL import Image

    name = Path(clip).stem
    boxes, looks, size = [], [], None
    for picture in read(clip, ffmpeg):
        size = picture.shape[1::-1]
        found = np.array(detect(picture[:, :, ::-1])).reshape(-1, 4)
        boxes.append([b.astype(float) for b in found])
        looks.append([clothes(picture, b) for b in boxes[-1]])
    wanted, people = defaultdict(list), []
    for t in follow(boxes, looks):
        others = {n: [b for b in boxes[n] if overlap(b, at) < 0.99] for n, at in t}
        if len(t) >= RATE and (seen := views(t, others, size)):
            who = f"{name}/{len(people):03d}"
            tall = max(b[3] - b[1] for _, b in seen) / size[1]
            first, last = t[0][0] / RATE, t[-1][0] / RATE
            people.append(
                {"id": who, "clip": name, "how": how(t, size[1])}
                | {"tall": round(float(tall), 3), "from": first, "to": last}
                | {"pictures": len(seen)}
            )
            for k, (n, b) in enumerate(seen, 1):
                wanted[n].append((f"{who}-{k}", b))
    (Path(out) / name).mkdir(parents=True, exist_ok=True)
    for n, picture in enumerate(read(clip, ffmpeg)):
        if n not in wanted:
            continue
        picture = np.array(picture)
        marks, sure = pose(picture[:, :, ::-1], bboxes=boxes[n])
        for points, b in zip(np.dstack([marks, sure]), boxes[n], strict=True):
            hide(picture, face(points, b))
        for who, b in wanted[n]:
            tall = b[3] - b[1]
            x0, y0 = (int(max(0, v)) for v in (b[0] - 0.08 * tall, b[1] - 0.03 * tall))
            x1, y1 = int(b[2] + 0.08 * tall), int(b[3] + 0.03 * tall)
            part = Image.fromarray(picture[y0:y1, x0:x1])
            wide = max(1, round(part.width * TALL / part.height))
            part.resize((wide, TALL)).save(Path(out) / f"{who}.jpg", quality=90)
    (Path(out) / f"people.{name}.json").write_text(json.dumps(people))
    ways = [p["how"] for p in people]
    busy = int(np.median([len(b) for b in boxes])) if boxes else 0
    print(
        f"{name}: {len(boxes) / RATE:.0f} s, {busy} in view, {len(people)} people:",
        ", ".join(f"{ways.count(w)} {w}" for w in ("towards", "along", "away")),
        flush=True,
    )


def choose(people, each, seed=0):
    """`each` people of every video at random, those who came near before others."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for p in people:
        groups[video(p["clip"])].append(p)
    picked = []
    for name in sorted(groups):
        order = rng.permutation(len(groups[name]))
        group = [groups[name][i] for i in order]
        picked += sorted(group, key=lambda p: p["how"] != "towards")[:each]
    return sorted(picked, key=lambda p: (video(p["clip"]), p["id"]))


def lay_out(people, folder, out, wide=1500, tall=1330):
    """Sheets of numbered pictures under ids, picture 1 in a red frame."""
    from PIL import Image, ImageDraw

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sheet, spot, count = None, [0, 0], defaultdict(int)
    for k, p in enumerate(people):
        all_of = p | {"same": range(2, p["pictures"] + 1)}
        parts = [Image.fromarray(a) for a in pictures(folder, all_of)]
        width = sum(q.width + 8 for q in parts)
        if spot[0] + width > wide:
            spot = [0, spot[1] + TALL + 24]
        fresh = k == 0 or video(p["clip"]) != video(people[k - 1]["clip"])
        if fresh or spot[1] + TALL + 20 > tall:
            sheet, spot = Image.new("RGB", (wide, tall), "white"), [0, 0]
            count[video(p["clip"])] += 1
        pen, x = ImageDraw.Draw(sheet), spot[0]
        for n, q in enumerate(parts, 1):
            sheet.paste(q, (x, spot[1] + 20))
            name = p["id"] if n == 1 else str(n)
            pen.text((x + 2, spot[1]), name, fill="red", font_size=15)
            if n == 1:
                edge = (x, spot[1] + 20, x + q.width - 1, spot[1] + 19 + TALL)
                pen.rectangle(edge, outline="red", width=3)
            x += q.width + 8
        spot[0] += width + 14
        name = video(p["clip"])
        sheet.save(out / f"sheet-{name}-{count[name]}.jpg", quality=90)


def travellers(rows):
    """Grown-up travellers, everybody once."""
    return [r for r in rows if r["who"] == "adult" and not r.get("same_as")]


def known(key, *values):
    def yes(row):
        said = row.get(key)
        return None if said in (None, "unknown") else said in values

    return yes


def carries(*things):
    """Whether somebody carries one of `things`; any bag at all without `things`."""

    def yes(row):
        if row.get("bags") is None:
            return None
        return any(not things or b in things for b in row["bags"])

    return yes


QUESTIONS = {
    "女": known("sex", "f"),
    "明显是老人": known("age", "old"),
    "短袖或无袖": known("sleeve", "short", "none"),
    "上衣深色": known("top_tone", "dark"),
    "上衣浅色": known("top_tone", "light"),
    "上衣彩色": known("top_tone", "colour"),
    "长裤": known("bottom", "trousers"),
    "短裤": known("bottom", "shorts"),
    "裙子": known("bottom", "skirt", "dress"),
    "下装深色": known("bottom_tone", "dark"),
    "戴帽子": known("hat", True),
    "长发披着": known("hair", "long"),
    "扎马尾或盘发": known("hair", "ponytail", "bun"),
    "运动鞋": known("shoes", "sneakers"),
    "凉鞋或拖鞋": known("shoes", "sandals"),
    "浅色鞋": known("shoe_tone", "light"),
    "带着东西": carries(),
    "双肩包": carries("backpack"),
    "斜挎或单肩包": carries("crossbody", "shoulder"),
    "手提包或袋子": carries("handbag", "plastic"),
    "拉杆箱": carries("suitcase"),
    "推行李车": carries("trolley"),
    "一个人走": known("party", 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="do", required=True)
    t = sub.add_parser("track")
    t.add_argument("detect")
    t.add_argument("pose")
    t.add_argument("out")
    t.add_argument("clips", nargs="+")
    t.add_argument("--device", default="cpu")
    t.add_argument("--ffmpeg", default="ffmpeg")
    d = sub.add_parser("draw")
    d.add_argument("out", type=Path)
    d.add_argument("task", type=Path)
    d.add_argument("--each", type=int, default=22)
    s = sub.add_parser("tally")
    s.add_argument("labels")
    s.add_argument("--audit")
    args = parser.parse_args()
    if args.do == "tally":
        told = [json.loads(x) for x in Path(args.labels).read_text().splitlines()]
        audit = Path(args.audit).read_text().splitlines() if args.audit else []
        rows, audit = travellers(told), [json.loads(x) for x in audit]
        for v, name, own, rest in odd(rows, QUESTIONS):
            print(f"!! {v}: {name} {own:.0%}, elsewhere {rest:.0%}; look at its date")
        for name, yes in QUESTIONS.items():
            if s := corrected(rows, audit, yes):
                half = "-" if s["half"] is None else f"{100 * s['half']:.0f}"
                print(f"{name}\t{100 * s['share']:.0f}%\t±{half}\t{s['people']} 人")
    elif args.do == "draw":
        files = sorted(args.out.glob("people.*.json"))
        people = [p for f in files for p in json.loads(f.read_text())]
        picked = choose(people, args.each)
        lay_out(picked, args.out, args.task)
        (args.task / "people.json").write_text(json.dumps(picked))
        print(len(people), "tracks,", len(picked), "drawn")
    else:
        from rtmlib import YOLOX, RTMPose

        run = {"backend": "onnxruntime", "device": args.device}
        detect = YOLOX(args.detect, model_input_size=(640, 640), **run)
        pose = RTMPose(args.pose, model_input_size=(192, 256), **run)
        for clip in args.clips:
            track_clip(clip, detect, pose, args.ffmpeg, args.out)


if __name__ == "__main__":
    main()
