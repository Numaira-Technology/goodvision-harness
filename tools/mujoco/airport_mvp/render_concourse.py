"""Render a local 30 s F-island review using the same USD and queues as roam.

From the repo root, with the simulation dependencies, Pillow, Playwright,
Chrome and Blender available and render_island.py's Rocketbox cache populated:
    python tools/mujoco/airport_mvp/render_concourse.py
    python tools/mujoco/xiangan_atlas.py

Use --inspection-route FILE for an independent pass. Both segments in
the JSON have a path (x, y offsets from F), target (x, y, absolute z)
and vertical fov. The camera heights, duration, cast and cut are fixed.
"""

import argparse
import base64
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import layout_bridge
import numpy as np
import preview_fall
import world
from face_mesh import refine_head
from PIL import Image
from playwright.sync_api import sync_playwright
from render_island import ASSETS, BASE, BLENDER, HERE, SOURCE, assets, digest, encoder

REVIEW = BASE / "reports/island-review"
FPS, COUNT, CUT = 24, 720, 22


def packed(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode()


def character(path, textures):
    with np.load(path) as cached:
        data = refine_head(dict(cached))
        names = data["materials"].tolist()
        for name in names:
            if name in textures:
                continue
            with Image.open(ASSETS / (name + "_color.tga")) as src:
                alpha = name.endswith("_opacity")
                image = src.convert("RGBA" if alpha else "RGB")
                image.thumbnail((1024, 1024))
                fmt = "png" if alpha else "jpeg"
                buf = io.BytesIO()
                image.save(buf, fmt, quality=94)
                textures[name] = (
                    f"data:image/{fmt};base64,"
                    + base64.b64encode(buf.getvalue()).decode()
                )
            # Reuse the tangent-space garment map from the Cycles pass.
            normal = ASSETS / (name + "_normal.tga")
            if name.endswith("_body") and normal.is_file():
                with Image.open(normal) as src:
                    image = src.convert("RGB")
                    image.thumbnail((1024, 1024))
                    buf = io.BytesIO()
                    image.save(buf, "jpeg", quality=94, subsampling=0)
                    textures[name + "_normal"] = (
                        "data:image/jpeg;base64,"
                        + base64.b64encode(buf.getvalue()).decode()
                    )
        # Duplicate only the vertices on texture seams. Store position samples
        # at 0.1 mm precision and keep the original motion's root travel.
        corners = np.column_stack([data["tri"].ravel(), data["uv"].reshape(-1, 2)])
        verts, indices = np.unique(corners, axis=0, return_inverse=True)
        slots = data["slots"].ravel()
        indices = indices.reshape(-1, 3)[np.argsort(slots, kind="stable")]
        stride = 3 if len(data["xyz"]) == 121 else 1
        xyz = data["xyz"][::stride, verts[:, 0].astype(int)]
        if len(verts) >= 65536 or abs(xyz).max() > 3.27:
            raise ValueError(path)
        face = data["face_weights"][verts[:, 0].astype(int)]
        active = np.flatnonzero(face.any(axis=1))
        jaw = data["jaw_delta"][verts[:, 0].astype(int)]
        lower = np.flatnonzero(jaw.any(axis=1))
        # Position of the eyes for each skeletal pose, before the fast
        # micro-expressions. The hair shading uses a local head frame.
        eye = face[:, 5] > 0
        eye_line = xyz[:, eye].mean(axis=1) if eye.any() else np.zeros((len(xyz), 3))
        head = data["head_weights"][verts[:, 0].astype(int), 0]
        moving = np.flatnonzero(head > 0)
        return dict(
            visibility=packed(
                np.rint(255 * data["visibility"][verts[:, 0].astype(int)]), "u1"
            ),
            pivot=data["head_pivots"][::stride].tolist(),
            neck=packed(np.column_stack((moving, head[moving])), "<f4"),
            eyes=eye_line.tolist(),
            face=packed(np.column_stack((active, face[active])), "<f4"),
            jaw=packed(np.column_stack((lower, jaw[lower])), "<f4"),
            head=data["face_rotation"][::stride].tolist(),
            names=names,
            sizes=(np.bincount(slots, minlength=len(names)) * 3).tolist(),
            indices=packed(indices, "<u2"),
            uv=packed(verts[:, 1:], "<f4"),
            xyz=packed(np.rint(xyz * 10000), "<i2"),
            distance=data["distance"][::stride].tolist(),
            walk=bool(data["walking"]),
            pull=bool(data["pull"]),
            handle=data["handle"].tolist(),
            torso=data["torso"][::stride].tolist(),
            phone=data["phones"][::stride].tolist() if "phones" in data else [],
        )


def prepare(tmp, fetch=False):
    assets(fetch)
    stage = REVIEW / "world.usdc"
    sha = digest(stage)
    crowd = json.loads((REVIEW / "passengers.json").read_text(encoding="utf-8"))
    if crowd["world_sha256"] != sha:
        raise ValueError("Queue positions are for a different revision")
    track = json.loads((SOURCE.parent / "web/track.json").read_text(encoding="utf-8"))[
        "frames"
    ]
    eye = sum(f["camera"][14] for f in track) / len(track)
    layout, images = layout_bridge.web_layout(world.open_world(stage))
    # Keep the camera and queue fields in a fixed order. The input digest
    # must not change when passengers.json is written with sorted keys.
    clip = dict(
        world_sha256=sha,
        eyeHeight=eye,
        passengers=crowd["passengers"],
        cut=CUT,
        fps=FPS,
    )
    page = preview_fall.build_html(
        BASE / "assets/three-0.180.0.tgz",
        clip,
        layout,
        images,
        driver="\nwindow.startFilm=async (cast,textures,width)=>{\n"
        + (HERE / "xiangan_web/film.js").read_text(encoding="utf-8")
        + "\n};\n",
    )
    (tmp / "screen.html").write_text(page, encoding="utf-8")
    baked = tmp / "baked"
    latest = max(
        (HERE / name).stat().st_mtime_ns
        for name in ("terminal_people.py", "face_mesh.py")
    )
    for flags, marker in (
        ([], "f08.npz"),
        (["--queue"], "f05_read.npz"),
        (["--kiosk"], "m11_tap.npz"),
        (["--crossings"], "f12_walk.npz"),
        (["--phones"], "f12_phone.npz"),
        (["--service"], "f05_service.npz"),
    ):
        ready = False
        if (baked / marker).exists() and (baked / marker).stat().st_mtime_ns >= latest:
            with np.load(baked / marker) as cache:
                ready = {
                    "torso",
                    "face_rotation",
                    "handle",
                    "head_weights",
                    "head_pivots",
                    "visibility",
                    "jaw_delta",
                }.issubset(cache.files)
        if not ready:
            subprocess.run(
                [
                    shutil.which("blender") or BLENDER,
                    "--background",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(HERE / "terminal_people.py"),
                    "--",
                    *flags,
                    str(baked),
                ],
                check=True,
            )
    textures = {}
    cast = {
        f.stem: character(f, textures)
        for f in sorted(baked.glob("*.npz"))
        if not f.stem.endswith("_read")
    }
    (tmp / "cast.json").write_text(
        json.dumps([cast, textures], separators=(",", ":")), encoding="utf-8"
    )
    return dict(
        world_sha256=sha,
        eye_height=eye,
        frames=COUNT,
        fps=FPS,
        cut_frame=CUT * FPS,
        renderer="WebGL",
        seconds=COUNT // FPS,
    )


def render_inputs(tmp):
    """Fingerprint the compiled WebGL scene and the actual animated cast.

    The second route is injected after page load. Neither digest depends
    on the camera path, and the cast file can be hundreds of megabytes.
    """
    cast = hashlib.sha256()
    with (tmp / "cast.json").open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            cast.update(block)
    return dict(screen_sha256=digest(tmp / "screen.html"), cast_sha256=cast.hexdigest())


def render(tmp, width, frames, route=None):
    inputs = render_inputs(tmp)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            args=[
                "--enable-gpu",
                "--use-angle=metal",
                "--ignore-gpu-blocklist",
            ],
        )
        page = browser.new_page()
        # A shader link failure may only appear in Chrome's console; a
        # returned JPEG is not sufficient evidence of a successful render.
        errors: list[str] = []

        def check_console(msg):
            if msg.type == "error" and (
                "WebGL" in msg.text or "Shader Error" in msg.text
            ):
                errors.append(msg.text[:1500])
            else:
                print(msg.text[:300], flush=True)

        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", check_console)
        page.goto((tmp / "screen.html").resolve().as_uri(), timeout=90000)
        if route is not None:
            page.evaluate("route => {window.inspectionRoute=route}", route)
        # The larger ensemble can exceed a single DevTools message.
        # Pass chunks as data, then parse once in the page.
        page.evaluate("window.castChunks = []; void 0")
        with (tmp / "cast.json").open(encoding="utf-8") as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                page.evaluate("chunk => window.castChunks.push(chunk)", chunk)
        stats = page.evaluate(
            """width => {
                const args = JSON.parse(window.castChunks.join(''));
                delete window.castChunks;
                return startFilm(...args, width);
            }""",
            width,
        )
        print(stats, flush=True)
        started = time.monotonic()
        for i, number in enumerate(frames):
            data = page.evaluate("frame => filmFrame(frame)", number)
            if errors:
                raise RuntimeError(f"WebGL failed on frame {number}: {errors[0]}")
            (tmp / f"{number:04}.jpg").write_bytes(base64.b64decode(data))
            if i % 48 == 0:
                print(number, round(time.monotonic() - started, 2), flush=True)
        browser.close()
    return {**stats, **inputs}


def publish(tmp, info):
    video = tmp / "concourse.mp4"
    subprocess.run(
        [
            encoder(),
            "-v",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(tmp / "%04d.jpg"),
            "-frames:v",
            str(COUNT),
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-movflags",
            "+faststart",
            str(video),
        ],
        check=True,
    )
    info["video_sha256"] = digest(video)
    if info["world_sha256"] != digest(REVIEW / "world.usdc"):
        raise ValueError("Scene changed during render")
    target = REVIEW / "concourse"
    if "inspection_route" in info:
        target = REVIEW / "验收/独立路线"
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(video, target.with_suffix(".mp4"))
    target.with_suffix(".json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def read_route(path):
    route = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(route, list) or len(route) != 2:
        raise ValueError("Expected two shots, at passenger and inspection height")
    for shot in route:
        for key, width in (("path", 2), ("target", 3)):
            points = np.asarray(shot[key], dtype=float)
            if (
                points.ndim != 2
                or points.shape[1] != width
                or len(points) < 2
                or not np.isfinite(points).all()
                or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) == 0)
            ):
                raise ValueError(f"Invalid camera {key}")
        if not 45 <= shot["fov"] <= 75:
            raise ValueError("Invalid vertical field of view")
    return route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing Rocketbox assets"
    )
    parser.add_argument("--frames", type=int, nargs="+", help="Test frames, no publish")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--work", type=Path, help="Keep frames and reuse baked motion")
    parser.add_argument(
        "--inspection-route", type=Path, help="Render an additional path to 验收/"
    )
    args = parser.parse_args()
    if args.width < 320 or args.width % 32:
        parser.error("Width must be at least 320 and a multiple of 32")
    if args.frames and (min(args.frames) < 0 or max(args.frames) >= COUNT):
        parser.error(f"Frame numbers must be between 0 and {COUNT - 1}")
    if args.frames and not args.work:
        parser.error("Use --work to keep test frames")
    route = read_route(args.inspection_route) if args.inspection_route else None
    with tempfile.TemporaryDirectory() as folder:
        tmp = args.work or Path(folder)
        tmp.mkdir(parents=True, exist_ok=True)
        info = prepare(tmp, args.fetch)
        if route is not None:
            info["inspection_route"] = route
        info.update(render(tmp, args.width, args.frames or range(COUNT), route))
        if not args.frames:
            publish(tmp, info)


if __name__ == "__main__":
    main()
