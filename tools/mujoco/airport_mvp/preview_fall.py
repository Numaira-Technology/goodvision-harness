"""Replay one Go1 fall in its recorded Xiang'an hall. See README.md."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import layout_bridge
import numpy as np
import review_views
import sensor
import world
from PIL import Image
from pxr import Usd, UsdGeom, UsdSkel

WEB = Path(__file__).parent / "xiangan_web"
THREE_SHA256 = "ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144"
FPS = 25
WIDTH, HEIGHT = 960, 540
MODEL = sensor.Sensor(vignette=0.18, blur_px=0.48, noise=1.4, crf=18)


def matrix(transform):
    # USD row vectors -> Three.js column vectors stored column-major.
    m = np.array(transform, dtype=float)
    return np.round(m, 7).ravel().tolist()


def clear_floor(joints, bones):
    """Pilot wardrobe only. Rotate each whole arm about its shoulder's local Y.

    Keep the elbow angle, limb lengths and everything outside that chain intact.
    Solve for the smallest lift clearing the elbow, palm and fingertips.
    """
    corrections = {}
    for side in ("l", "r"):
        a, b = (joints.index(part + side) for part in ("upperarm_", "forearm_"))
        arm, forearm = (np.reshape(bones[k], (4, 4)).T for k in (a, b))
        origin = arm[:3, 3]
        axis = arm[:3, 1] / np.linalg.norm(arm[:3, 1])
        points = forearm[:3, 3, None] + forearm[:3, 2, None] * [0, -0.28, -0.34]
        limit = np.array([0.06, 0.06, 0.025])
        if np.all(points[2] >= limit):
            continue
        u, v, w = axis
        cross = np.array([[0, -w, v], [w, 0, -u], [-v, u, 0]])
        for degrees in range(1, 46):
            theta = math.radians(-degrees)
            rotation = (
                np.eye(3)
                + math.sin(theta) * cross
                + (1 - math.cos(theta)) * (cross @ cross)
            )
            if np.all(rotation[2] @ (points - origin[:, None]) + origin[2] >= limit):
                change = np.eye(4)
                change[:3, :3] = rotation
                change[:3, 3] = origin - rotation @ origin
                for k, old in ((a, arm), (b, forearm)):
                    bones[k] = (change @ old).T.round(7).ravel().tolist()
                corrections[side] = degrees
                break
        else:
            raise ValueError("Arm outside the pilot correction range")
    return corrections


def sample(stage, control=False, ground_arms=False):
    event = next((e for e in world.events(stage) if e["type"] == "fall"), None)
    if event is None or len(event["actors"]) != 1:
        raise ValueError("Expected one actor in the first fall event")
    actor = stage.GetPrimAtPath("/World/People/" + event["actors"][0])
    # Textured travelers already use their posed mesh to establish contact.
    # The pilot's arm correction would alter the recorded motion a second time.
    if actor.GetChild("Appearance"):
        ground_arms = False
    skel = UsdSkel.Skeleton(actor.GetChild("Skeleton"))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(skel)
    joints = [str(j).split("/")[-1] for j in query.GetJointOrder()]
    cam = UsdGeom.Camera(stage.GetPrimAtPath("/World/Robot/front"))
    lens = cam.GetCamera()
    if cam.GetPrim().GetAttribute("goodvision:lens:model").Get() != "pinhole":
        raise ValueError("Only pinhole cameras are supported")
    if not math.isclose(
        lens.horizontalAperture / lens.verticalAperture, WIDTH / HEIGHT, rel_tol=1e-5
    ):
        raise ValueError("Expected a 16:9 camera")
    fovy = math.degrees(2 * math.atan(lens.verticalAperture / (2 * lens.focalLength)))
    start = math.floor(event["start_s"]) - 3
    times = world.camera_times(stage)
    if not times or start < times[0] or start + 12 - 1 / FPS > times[-1]:
        raise ValueError("Need the complete 12-second patrol window")
    frames = []
    for i in range(12 * FPS):
        t = start + i / FPS
        # Reflect time over the pre-event samples for the standing control.
        person_t = start + 3 - abs(3 - i / FPS % 6) if control else t
        poses = query.ComputeJointWorldTransforms(
            UsdGeom.XformCache(Usd.TimeCode(world.code(person_t)))
        )
        camera = cam.ComputeLocalToWorldTransform(world.code(t))
        bones = [matrix(pose) for pose in poses]
        frames.append(
            {
                "camera": matrix(camera),
                "bones": bones,
                "arm_lift_deg": clear_floor(joints, bones) if ground_arms else {},
            }
        )
    return {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "fovy": fovy,
        "actor": actor.GetName(),
        "joints": joints,
        "frames": frames,
        "source_start_s": start,
        "translation_xy_m": [0.0, 0.0],
        "control": control,
        "ground_arms": ground_arms,
        "event": None
        if control
        else {
            "type": "fall",
            "start_s": round(event["start_s"] - start, 6),
            "end_s": min(12.0, event["end_s"] - start),
        },
    }


def three_archive():
    """Pin the offline viewer dependency like the Go1 and floor assets."""
    path = Path("outputs/mujoco/assets/three-0.180.0.tgz")
    if not path.is_file():
        url = "https://registry.npmjs.org/three/-/three-0.180.0.tgz"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != THREE_SHA256:
            raise ValueError("Unexpected Three.js archive digest")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)
    return path


def gallery(folder, cameras, digest):
    """Embed only stills traced from this exact USD, in preset order."""
    for i, pose in enumerate(cameras):
        key = pose["key"]
        if (folder / f"{key}.sha256").read_text(encoding="utf-8").strip() != digest:
            raise ValueError(f"Stale Cycles view {key}")
        stream = io.BytesIO()
        with Image.open(folder / f"{key}.png") as image:
            image.convert("RGB").save(stream, "JPEG", quality=96, subsampling=0)
        payload = base64.b64encode(stream.getvalue()).decode("ascii")
        yield (
            f'<img class="photo" hidden id="photo{i}" '
            f'src="data:image/jpeg;base64,{payload}">'
        )


def build_html(archive, clip, layout, images, stills=None, *, driver=None):
    tags = []
    for i, path in enumerate(images):
        data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        tags.append(f'<img hidden id="tex{i}" src="data:image/png;base64,{data}">')
    cameras = review_views.cameras(layout)
    if stills:
        tags.extend(gallery(stills, cameras, clip["world_sha256"]))
    textures = "".join(tags)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != THREE_SHA256:
        raise ValueError("Use three-0.180.0.tgz from registry.npmjs.org")
    with tarfile.open(archive) as tgz:
        license_text = tgz.extractfile("package/LICENSE").read().decode()
        library = tgz.extractfile("package/build/three.cjs").read().decode()
    payload = json.dumps(
        dict(clip, layout=layout, cameras=cameras), separators=(",", ":")
    ).replace("<", r"\u003c")
    engine = (
        f"/* {license_text} */\nconst THREE={{}};"
        f"(function(exports){{{library}}})(THREE);"
    )
    controls = driver or (
        '\nif (location.hash === "#patrol" || /^#\\d+,\\d+$/.test(location.hash)) {\n'
        + 'document.body.classList.add("patrol");\n'
        + (WEB / "replay.js").read_text(encoding="utf-8")
        + "\n} else {\n"
        + (WEB / "studio.js").read_text(encoding="utf-8")
        + "\n}"
    )
    viewer = (
        'window.addEventListener("load", () => {\nconst clip='
        + payload
        + ";\n"
        + (WEB / "terminal.js").read_text(encoding="utf-8")
        + controls
        + "\nloading.hidden=true;\n});"
    )
    return (
        (WEB / "index.html")
        .read_text(encoding="utf-8")
        .replace("<!-- TEXTURES -->", textures)
        .replace("/* ENGINE */", engine)
        .replace("/* VIEWER */", viewer)
    )


def read_batch(chrome, profile, html, lo, hi):
    cmd = [
        str(chrome),
        "--headless",
        "--no-first-run",
        "--disable-background-networking",
        f"--user-data-dir={profile}",
        "--dump-dom",
        html.resolve().as_uri() + f"#{lo},{hi}",
    ]
    run = subprocess.run(cmd, capture_output=True, timeout=180, check=True)
    if b'<pre id="frames">' not in run.stdout:
        raise RuntimeError(f"No frames from browser: {run.stderr.decode()[-1400:]}")
    return parse_batch(run.stdout, lo, hi)


def parse_batch(dom, lo, hi):
    payload = dom.partition(b'<pre id="frames">')[2].partition(b"</pre>")[0]
    rows = json.loads(payload)
    if [row["i"] for row in rows] != list(range(lo, hi)):
        raise RuntimeError("Incomplete browser batch")
    return rows


def write_tracks(out, labels):
    """Write oracle person tracks, with no event name in the observation."""
    from goodvision_harness.contracts import NormalizedBBox
    from goodvision_harness.rich_labeling import RichLabelObject, RichLabelSnapshot

    with (out / "tracks.jsonl").open("w", encoding="utf-8") as fp:
        for row in labels:
            people = ()
            if row["box_px"]:
                left, top, right, bottom = row["box_px"]
                box = NormalizedBBox(
                    left / WIDTH, top / HEIGHT, right / WIDTH, bottom / HEIGHT
                )
                people = (RichLabelObject("person-01", "person", box),)
            snap = RichLabelSnapshot("xiangan", row["i"], row["t_s"], people)
            print(json.dumps(snap.as_dict()), file=fp)


def browser_batches(html, chrome, n):
    with tempfile.TemporaryDirectory() as profile:
        for lo in range(0, n, 50):
            yield read_batch(chrome, profile, html, lo, min(lo + 50, n))


def encode(out, batches, clip):
    import av

    shutter = sensor.Camera(MODEL, seed=0)
    labels = []
    n = len(clip["frames"])
    with av.open(str(out / "walk.mp4"), "w") as video:
        stream = video.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.options = {"crf": str(MODEL.crf)}
        for batch in batches:
            for row in batch:
                i = row["i"]
                with Image.open(io.BytesIO(base64.b64decode(row.pop("jpg")))) as image:
                    rgb = shutter(np.asarray(image.convert("RGB")))
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts = i
                video.mux(stream.encode(frame))
                labels.append(
                    {
                        **row,
                        "t_s": i / FPS,
                        "source_s": clip["source_start_s"] + i / FPS,
                    }
                )
            print(f"{len(labels)}/{n}", flush=True)
        video.mux(stream.encode())
    if [row["i"] for row in labels] != list(range(n)):
        raise RuntimeError("Incomplete or out-of-order video")
    doc = {
        "schema": "xiangan.web.pilot.v1",
        "resolution": [WIDTH, HEIGHT],
        "fps": FPS,
        "event": clip["event"],
        "box_format": "xyxy exclusive, top left origin, direct actor pixels only",
        "sensor": MODEL.to_json(),
        "frames": labels,
    }
    (out / "actor.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    write_tracks(out, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stills", type=Path, help="Matching set of Cycles renders")
    parser.add_argument(
        "--three", type=Path, help="Local three-0.180.0.tgz, downloaded if omitted"
    )
    parser.add_argument(
        "--chrome", type=Path, help="Optional Chrome executable for MP4 and actor boxes"
    )
    parser.add_argument(
        "--control", action="store_true", help="Pre-fall motion only, same camera"
    )
    parser.add_argument(
        "--ground-arms",
        action="store_true",
        help="Lift penetrating arms on the pilot body",
    )
    args = parser.parse_args()
    stage = world.open_world(args.world)
    clip = sample(stage, args.control, args.ground_arms)
    clip["world_sha256"] = hashlib.sha256(args.world.read_bytes()).hexdigest()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "track.json").write_text(
        json.dumps(clip, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    html = out / "replay.html"
    layout, images = layout_bridge.web_layout(stage)
    (out / "layout.json").write_text(
        json.dumps(layout, separators=(",", ":")), encoding="utf-8"
    )
    page = build_html(args.three or three_archive(), clip, layout, images, args.stills)
    temporary = html.with_suffix(".tmp")
    temporary.write_text(page, encoding="utf-8")
    temporary.replace(html)
    print(html, flush=True)
    if args.chrome:
        encode(out, browser_batches(html, args.chrome, len(clip["frames"])), clip)


if __name__ == "__main__":
    main()
