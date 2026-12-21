"""Bake and replay a seeded passenger performance on a recorded F-island walk."""

import argparse
import base64
import json
import subprocess
import tempfile
import time
from pathlib import Path

import layout_bridge
import numpy as np
import passenger_route
import preview_fall
import world
from playwright.sync_api import sync_playwright

WEB = preview_fall.WEB
FPS = 25
CASES = ("fall", "squat", "down")
WOMAN = "chinese-woman-in-casual-clothes"
MAN = "realistic-young-asian-man"


def direction(seed, kind):
    rng = np.random.default_rng(seed)
    plan = []
    events = []

    def place(name, style, role, x, y, yaw=0, start=0, **kwargs):
        plan.append(
            dict(
                name=name,
                style=style,
                role=role,
                x=x,
                y=y,
                yaw=yaw,
                start=start,
                phase=rng.uniform(0, 9),
                gaze=rng.uniform(0.6, 1) * rng.choice([-1.0, 1.0]),
                **kwargs,
            )
        )

    def event(name, action, start, end):
        events.append(dict(actor=name, action=action, start_s=start, end_s=end))

    if kind in CASES:
        place("traveller", "m03", "incident", -77.48, 50.05, 0.13, action=kind)
        if kind == "fall":
            event("traveller", "fall", 2.07, 3.65)
            event("traveller", "on_ground", 3.65, 8)
        elif kind == "squat":
            event("traveller", "crouch", 1.61, 3.05)
            event("traveller", "squatting", 3.05, 5.17)
            event("traveller", "stand_up", 5.17, 6.6)
        else:
            event("traveller", "on_ground", 0, 8)
        return plan, events
    baseline = kind == "baseline"

    def jitter():
        return rng.uniform(-0.22, 0.22)

    swap = bool(rng.integers(2))
    first, second = ("m03", "f07_idle") if baseline else (MAN, WOMAN)
    if swap:
        first, second = second, first
    place("arrival", first, "wait", -79.04, 41.8 + jitter(), 0.72 + jitter())
    start = 1.1 + jitter()
    place("reader", "m04_phone", "phone", -79.08, 45.48 + jitter(), 0.87, start)
    event("reader", "phone", 0, 30)
    event("reader", "look_up", start + 2.27, start + 4.86)
    place(
        "companion",
        second,
        "wait",
        -79.14,
        51.1 + jitter(),
        0.52,
    )
    speed = rng.uniform(0.98, 1.16)
    y = 64.6 + jitter()
    start = (y - 37) / (1 + speed) - 4.04
    for name, style in [("luggage", "m05"), ("friend", "f07")]:
        place(name, style, "pair", -75.94, y, 0, start, speed=speed)
        event(name, "walk", 0, 30)
        event(name, "talk", start + 0.72, start + 6.91)
    event("luggage", "pull_case", 0, 30)
    queue_styles = rng.permutation(["f05_hold", "m08_hold", "f12_hold"]).tolist()
    for i, (x, y, t) in enumerate(
        [(-80.37, 58.7, 11.94), (-80.37, 61.42, 13.12), (-81.92, 65.95, 18.9)]
    ):
        start = t + jitter()
        name = f"line{i}"
        place(name, queue_styles[i], "queue", x, y + jitter(), 0, start)
        for begin, end in [(1.93, 3.38), (5.68, 7.16)]:
            event(name, "advance", start + begin, start + end)
    for i, (x, y, style) in enumerate(
        [
            (-80.48, 55.45, "m06"),
            (-82, 57.6, "f03"),
            (-82, 62.3, "m12"),
            (-80.46, 65.1, "f02_phone"),
            (-80.39, 68.3, "f06"),
            (-82.04, 69.4, "m10"),
            (-80.32, 71.7, "f07_idle"),
        ]
    ):
        place(
            f"waiting{i}",
            style,
            "phone" if style.endswith("_phone") else "wait",
            x,
            y + jitter(),
            jitter(),
            19 if i == 3 else 0,
        )
        if style.endswith("_phone"):
            event(f"waiting{i}", "phone", 0, 30)
    start = 21.35 + jitter()
    place("staff", "f09", "guide", -76.8, 66.42 + jitter(), -0.18, start)
    event("staff", "scan", start + 0.52, start + 3.3)
    event("staff", "point", start + 3.3, start + 6.39)
    place("departing", "m03", "wait", -79.06, 70.1 + jitter(), 1.15)
    return plan, [
        e
        for e in events
        if not baseline or e["action"] in {"walk", "phone", "pull_case"}
    ]


def boot(page, tmp, stage, cast, width, fovy):
    driver = (
        "\nwindow.initPassengers=async (clips,width,fovy)=>{\n"
        + "\n".join(
            (WEB / f).read_text()
            for f in ("passenger.js", "patrol_take.js", "patrol_render.js")
        )
        + "\n};\n"
    )
    path = tmp / "replay.html"
    path.write_text(
        preview_fall.build_html(
            preview_fall.three_archive(),
            {"passengers": []},
            *layout_bridge.web_layout(stage),
            driver=driver,
        )
    )
    page.goto(path.resolve().as_uri(), timeout=90000)
    page.evaluate("window.chunks=[]")
    with cast.open() as file:
        while part := file.read(1024**2):
            page.evaluate("part=>chunks.push(part)", part)
    page.evaluate(
        "([width,fovy])=>initPassengers(JSON.parse(chunks.join('')),width,fovy)",
        [width, fovy],
    )
    page.evaluate("chunks.length=0")


def record(page, plan, events, kind, seed, stage, folder, cast):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "cast.json"
    if not target.exists():
        target.symlink_to(cast.resolve())
    if not target.samefile(cast):
        raise ValueError("Use a separate folder for a different cast")
    frames = FPS * (8 if kind in CASES else 30)
    seconds = np.arange(frames) / FPS
    if kind in CASES:
        seconds.fill(10)
    cameras, fovy = passenger_route.camera_samples(stage, seconds)
    kinds = page.evaluate("listing=>chooseCast(listing)", plan)
    blocks = []
    for first in range(0, frames, FPS):
        data = page.evaluate(
            "opts=>recordChunk(opts)",
            dict(first=first, count=FPS, fps=FPS, enhanced=kind != "baseline"),
        )
        blocks.append(np.frombuffer(base64.b64decode(data), "<f4"))
    matrix = np.concatenate(blocks).reshape(frames, len(plan), 571)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid bone or prop transform")
    np.savez(
        folder / "take.npz",
        names=[p["name"] for p in plan],
        styles=[p["style"] for p in plan],
        kinds=kinds,
        events=json.dumps(events),
        plan=json.dumps(plan),
        seed=seed,
        fps=FPS,
        camera=cameras,
        fovy=fovy,
        world_time=seconds,
        placement=matrix[:, :, :4],
        props=matrix[:, :, 4:11],
        motion=matrix[:, :, 11:].reshape(frames, len(plan), 80, 7),
    )
    (folder / "events.json").write_text(json.dumps(events, indent=2))


def render(page, folder, out, stills, errors):
    with np.load(folder / "take.npz") as t:
        if int(t["fps"]) != FPS:
            raise ValueError("Regenerate this take at the review frame rate")
        events = json.loads(str(t["events"]))
        n, a = t["motion"].shape[:2]
        samples = np.concatenate(
            [t["placement"], t["props"], t["motion"].reshape(n, a, -1)], axis=2
        ).astype("<f4")
        cams = t["camera"].reshape(n, 16)
        page.evaluate("plan=>chooseCast(plan)", json.loads(str(t["plan"])))
    process = None
    if not stills:
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "image2pipe",
                "-framerate",
                str(FPS),
                "-vcodec",
                "mjpeg",
                "-i",
                "-",
                "-vcodec",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )
    start = time.monotonic()
    check = {0, n // 2, n - 1}
    try:
        for frame in sorted(check | set(stills)) if stills else range(n):
            if frame < 0 or frame >= n:
                continue
            if frame % FPS == 0 or stills:
                block = samples[frame : frame + (1 if stills else FPS)]
                page.evaluate(
                    "data=>loadSamples(data)",
                    base64.b64encode(block.tobytes()).decode(),
                )
            args = dict(index=0 if stills else frame % FPS, cam=cams[frame].tolist())
            if frame in check:
                report = page.evaluate(
                    "opts=>replayFrame(opts)",
                    dict(args, inspect=True, events=events, frame=frame),
                )
                (folder / f"{frame:04}.json").write_text(json.dumps(report))
            jpeg = base64.b64decode(page.evaluate("opts=>replayFrame(opts)", args))
            if errors:
                raise RuntimeError(errors[:2])
            if process:
                process.stdin.write(jpeg)
            else:
                (folder / f"{frame:04}.jpg").write_bytes(jpeg)
            if stills or frame % 100 == 0:
                print(out.stem, frame, round(time.monotonic() - start, 1), flush=True)
    finally:
        if process:
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("ffmpeg failed")


def write_review(work, out):
    tracks = {}
    for path in out.glob("*.mp4"):
        source = work / path.stem / "take.npz"
        if source.is_file():
            with np.load(source) as take:
                tracks[path.name] = json.loads(str(take["events"]))
    template = (WEB / "patrol.html").read_text()
    (out / "index.html").write_text(
        template.replace("/* TRACKS */{}", json.dumps(tracks).replace("<", r"\u003c"))
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("world", type=Path)
    ap.add_argument("cast", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--takes", nargs="+", default=["17", "83", "baseline", *CASES])
    ap.add_argument("--stills", nargs="+", type=int)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    stage = world.open_world(args.world)
    _, fovy = passenger_route.camera_samples(stage, [0])
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            args=["--enable-gpu", "--use-angle=metal", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page(offline=True)
        errors = []

        def error(err):
            errors.append(str(err))
            print(str(err)[:600], flush=True)

        page.on("pageerror", error)
        page.on("console", lambda m: error(m.text) if m.type == "error" else None)
        boot(page, Path(temp), stage, args.cast, args.width, fovy)
        for key in args.takes:
            seed = int(key) if key.isdigit() else 17
            kind = "patrol" if key.isdigit() else key
            if kind not in ("baseline", "patrol", *CASES):
                ap.error("Choose a seed, baseline, fall, squat or down")
            name = "patrol-" + key if kind == "patrol" else key
            folder = args.work / name
            if not args.replay:
                record(
                    page, *direction(seed, kind), kind, seed, stage, folder, args.cast
                )
            print(name, "ready", flush=True)
            render(page, folder, args.out / (name + ".mp4"), args.stills, errors)
        browser.close()
    if not args.stills:
        write_review(args.work, args.out)


if __name__ == "__main__":
    main()
