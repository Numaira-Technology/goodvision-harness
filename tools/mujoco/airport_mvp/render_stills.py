"""Path-trace the recorded architecture with Blender Cycles. No .blend input."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import layout_bridge
import review_views
import world

BLENDER = "outputs/mujoco/assets/blender/Blender.app/Contents/MacOS/Blender"


def entrance_guide(scene, out):
    """Draw the two service panels seen in V11 for the packed study only."""
    import screen_content as screens
    from PIL import Image, ImageDraw, ImageFont

    # Use the same Noto face as the other powered signs.
    title = screens.font(Path("outputs/mujoco/assets/screens"))
    gap = 3
    image = Image.new("RGB", (2400, 400), (11, 13, 16))
    draw = ImageDraw.Draw(image)
    white = screens.WHITE
    red = (219, 43, 23)

    def text(x, y, value, size):
        face = ImageFont.truetype(str(title), size)
        draw.text((x, y), value, font=face, fill=white, anchor="mm")

    def caption(x, y, cn, en):
        text(x, y - 43, cn, 76)
        text(x, y + 39, en, 44)

    def arrow(x, y, direction):
        points = ((-48, 0), (50, 0), (0, -51), (50, 0), (0, 51))
        draw.line([(x + direction * a, y + b) for a, b in points], white, 17)

    def icon(x, y, name):
        draw.rounded_rectangle((x - 65, y - 65, x + 65, y + 65), 11, fill=red)
        if name == "bags":
            for dx in (-25, 25):
                u = x + dx
                draw.rounded_rectangle((u - 20, y - 26, u + 20, y + 33), 5, fill=white)
                draw.rectangle((u - 9, y - 39, u + 9, y - 21), outline=white, width=6)
        elif name == "wc":
            for dx in (-25, 25):
                u = x + dx
                draw.ellipse((u - 9, y - 43, u + 9, y - 25), fill=white)
                draw.rectangle((u - 10, y - 20, u + 10, y + 10), fill=white)
                for hand in (-1, 1):
                    draw.line((u + hand * 6, y, u + hand * 6, y + 39), white, 9)
                if dx > 0:
                    draw.polygon(
                        ((u, y - 18), (u - 21, y + 22), (u + 21, y + 22)), white
                    )
        elif name == "card":
            draw.rounded_rectangle(
                (x - 45, y - 26, x + 45, y + 26), 4, outline=white, width=6
            )
            draw.rectangle((x - 30, y - 11, x - 10, y + 11), fill=white)
            for dy in (-8, 7):
                draw.line((x, y + dy, x + 28, y + dy), white, 4)
        else:
            text(x, y - 4, name, 44 if len(name) > 1 else 78)

    for y in (100, 300):
        arrow(92, y, -1)
    icon(249, 100, "bags")
    caption(581, 100, "行李寄存", "Baggage Storage")
    icon(859, 100, "ATM")
    icon(1010, 100, "i")
    icon(249, 300, "card")
    caption(580, 300, "制证", "Temporary ID Card")
    arrow(1343, 100, -1)
    icon(1490, 100, "wc")
    icon(1641, 100, "i")
    caption(1879, 100, "洗手间", "Toilet")
    caption(1380, 300, "退税", "Tax Refund")
    icon(1591, 300, "¥")
    caption(1902, 300, "货币兑换", "Currency Exchange")
    icon(2165, 300, "$")
    arrow(2315, 300, 1)
    draw.line((0, 200, 2400, 200), (46, 45, 41), gap)
    draw.line((1200, 0, 1200, 400), (45, 43, 40), gap)
    png = out / "entrance-guide.png"
    image.save(png)
    scene["studio_guide"] = str(png.resolve())
    scene["guide_sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("--blender", default=shutil.which("blender") or BLENDER)
    parser.add_argument("--views", nargs="+")
    parser.add_argument(
        "--studio",
        action="store_true",
        help="Build and render the editable F-island architectural study",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Use the studio cameras on the unmodified layout for comparison",
    )
    parser.add_argument(
        "--studio-track",
        type=Path,
        help="Embed 720 camera poses [position, xyzw, vertical FOV] in F.blend",
    )
    parser.add_argument(
        "--pack-only",
        action="store_true",
        help="With --studio, write F.blend and camera files without rendering views",
    )
    parser.add_argument("--width", type=int, default=2304)
    parser.add_argument("--samples", type=int, default=72)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--passengers",
        action="store_true",
        help="Stage the F island queue with cached Rocketbox assets in occupied/",
    )
    args = parser.parse_args(argv)
    if args.studio and args.baseline:
        parser.error("Choose the studio study or the original baseline")
    if args.studio_track and not args.studio:
        parser.error("--studio-track requires --studio")
    survey = args.studio or args.baseline
    if survey and args.passengers:
        parser.error("The architectural study uses the unoccupied survey layout")
    if args.width <= 0 or args.samples <= 0:
        parser.error("Width and samples must be positive")
    if args.pack_only and not args.studio:
        parser.error("--pack-only requires --studio")
    if args.pack_only and args.views:
        parser.error("--pack-only cannot be combined with --views")
    if args.pack_only:
        args.views = []
    else:
        args.views = args.views or (
            ["F04", "F03", "F02", "F01", "F05"]
            if survey
            else ["island", "atrium", "counter"]
        )
    return parser, args


def main():
    parser, args = parse_args()
    survey = args.studio or args.baseline
    out = args.out or args.world.parent / ("studio" if survey else "stills")
    if args.baseline:
        out = out / "baseline"
    if args.passengers:
        out = out / "occupied"
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.world.read_bytes()).hexdigest()
    scene, images = layout_bridge.web_layout(world.open_world(args.world))
    scene["cameras"] = {v["key"]: v for v in review_views.cameras(scene)}
    # Extra views for inspecting the island. Keep the seven gallery slots stable.
    for part in scene["parts"]:
        if part["name"] == "island_5_pod_wall":
            head = next(
                (p for p in scene["parts"] if p["name"] == "column_0_2"),
                part,
            )
            x, y, _ = head["pos"]
            scene["cameras"].update(
                arcade=dict(
                    eye=[x - 10, y + 55, 1.65],
                    target=[x + 1, y + 81, 6.6],
                    lens=27,
                ),
                belt=dict(
                    eye=[x + 6, y + 4.3, 1.54],
                    target=[x + 2.5, y + 7.2, 1.2],
                    lens=31,
                ),
                queue=dict(
                    eye=[x - 22, y + 10, 1.6],
                    target=[x - 3, y + 11, 3.7],
                    lens=21,
                ),
                bank=dict(
                    eye=[x - 13, y + 7.6, 1.58],
                    target=[x - 3, y + 10.55, 2.18],
                    lens=25,
                ),
                apron=dict(
                    eye=[x - 14, y - 15, 7.6],
                    target=[x - 2, y + 2, 1.6],
                    lens=24,
                ),
                weave=dict(
                    eye=[x - 3.1, y - 6.9, 1.54],
                    target=[x - 0.1, y - 4.65, 0.38],
                    lens=31,
                ),
                west=dict(
                    eye=[x - 11.5, y - 18, 1.57],
                    target=[x - 6.45, y - 1, 3.83],
                    lens=23.5,
                ),
                close=dict(
                    eye=[x + 8.4, y - 5.9, 1.48],
                    target=[x + 4, y - 1, 1.95],
                    lens=25,
                ),
            )
            break
    scene.update(
        images=images,
        width=args.width,
        samples=args.samples,
        views=args.views,
        cpu=args.cpu,
    )
    if survey:
        if not any(p["name"] == "island_5_pod_wall" for p in scene["parts"]):
            parser.error("--studio needs the Xiang'an T1 F island")
        import studio_views

        scene["cameras"] = studio_views.cameras(scene["parts"])
        scene.update(studio=args.studio, baseline=args.baseline, world_sha256=digest)
        if args.studio:
            scene.pop("ceiling_spill", None)
            if args.studio_track:
                scene["track"] = studio_views.load_track(args.studio_track)
                scene["track_sha256"] = hashlib.sha256(
                    args.studio_track.read_bytes()
                ).hexdigest()
            # The same recorded stage can yield a different architectural
            # study when a shared component or the Cycles importer changes.
            study = hashlib.sha256()
            for source in (
                "studio_f.py",
                "cycles_scene.py",
                "court_portal.py",
                "layout_bridge.py",
                "gallery_court.py",
                "roof_liner.py",
                "timber_court.py",
            ):
                study.update(source.encode())
                study.update(
                    hashlib.sha256(
                        Path(__file__).with_name(source).read_bytes()
                    ).digest()
                )
            scene["study_sha256"] = study.hexdigest()
    if not set(args.views) <= scene["cameras"].keys():
        parser.error(f"Use views from {list(scene['cameras'])}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        job = Path(tmp) / "render.json"
        worker = Path(__file__).with_name("cycles_scene.py")
        if args.studio:
            worker = worker.with_name("studio_f.py")
            entrance_guide(scene, Path(tmp))
        cmd = [
            args.blender,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
        ]
        if args.passengers:
            import queue_study
            import render_island

            parts = {part["name"]: part for part in scene["parts"]}
            if "island_5_pod_wall" not in parts:
                parser.error("--passengers needs the Xiang'an F island")
            render_island.assets(False)
            scene["passengers"] = queue_study.passengers(parts)
            baked = Path(tmp).resolve() / "baked"
            bake = str(worker.with_name("terminal_people.py"))
            for options in ([], ["--queue"], ["--service"]):
                subprocess.run([*cmd, bake, "--", *options, str(baked)], check=True)
            scene["baked"] = str(baked)
            worker = worker.with_name("island_take.py")
        job.write_text(json.dumps(scene), encoding="utf-8")
        subprocess.run([*cmd, str(worker), "--", str(job.resolve())], check=True)
        if hashlib.sha256(args.world.read_bytes()).hexdigest() != digest:
            raise RuntimeError("USD changed while rendering")
        if args.baseline:
            (out / "cameras.json").write_text(
                json.dumps(
                    dict(
                        layout_sha256=digest,
                        cameras=scene["cameras"],
                        width=args.width,
                        samples=args.samples,
                        exposure=0.60,
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
        if args.studio:
            for name in ("F.blend", "cameras.json"):
                (Path(tmp) / name).replace(out / name)
            for k, route in studio_views.inspection_paths(scene["parts"]).items():
                (out / f"{k}-camera.json").write_text(
                    json.dumps(route), encoding="utf-8"
                )
        if args.passengers:
            (out / "passengers.json").write_text(
                json.dumps(
                    dict(world_sha256=digest, passengers=scene["passengers"]), indent=2
                ),
                encoding="utf-8",
            )
            shutil.copyfile(
                render_island.ASSETS / "LICENSE.md", out / "Rocketbox-LICENSE.md"
            )
        for name in args.views:
            path = Path(tmp) / f"{name}.png"
            path.replace(out / path.name)
            (out / f"{name}.sha256").write_text(digest + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
