"""Render the robot camera's view of a recorded world with MuJoCo.

    python tools/mujoco/airport_mvp/render_route.py \
        outputs/mujoco/terminal-7/world.usdc --out outputs/mujoco/terminal-7/run
    python tools/mujoco/airport_mvp/render_route.py \
        outputs/mujoco/terminal-7/world.usdc --plan --cut-z 6 \
        --out outputs/mujoco/terminal-7/plan

The world (world.usdc from record_world.py) holds the hall, the people, the
robot camera's poses and the staged events; mjcf compiles it into a
MuJoCo scene and poses it at every frame. Frames are taken at --fps from the
recording. A walk writes walk.mp4, camera-trace.csv, labels.json and
event-visibility.csv (see labels.py); --labels-only skips the video.

--renderer picks how frames are drawn from the same scene: filament (default;
MuJoCo's physically based renderer, needs Python 3.12 or newer) or classic
(MuJoCo's OpenGL renderer). Labels come from rays, so they do not depend on
the renderer.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import av
import labels
import mjcf
import mujoco
import numpy as np
import sensor
import world
from mjcf.skins import PROXY_GROUP
from PIL import Image


class ClassicRenderer:
    """MuJoCo's OpenGL renderer (Phong shading, at most 8 lights)."""

    def __init__(self, model: mujoco.MjModel, width: int, height: int) -> None:
        # Only the sun and the headlight: the luminaires are hundreds.
        model.light_active[:] = (
            model.light_type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        )
        self.renderer = mujoco.Renderer(model, height, width)

    def render(self, data: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(data, camera=mjcf.CAMERA_NAME)
        return self.renderer.render()


class FilamentRenderer:
    """MuJoCo's Filament renderer: PBR materials, photometric lights, SSAO."""

    def __init__(self, model: mujoco.MjModel, width: int, height: int) -> None:
        if sys.version_info < (3, 12):
            raise SystemExit(
                "MuJoCo's Filament Python helpers need Python 3.12 or newer "
                "(collections.abc.Buffer); use a 3.12 environment or "
                "--renderer classic"
            )
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene
        from mujoco.rendering.filament import renderer as filament

        self.model = model
        self.context = mjrf.Context(mjrf.ContextConfig())
        self.renderer = filament.Renderer(self.context)
        self.scene = model_scene.ModelScene(
            self.context, model, self.renderer.scene("scene")
        )
        # Filament draws every group, including the native renderer's hidden
        # ray proxies. Only remove those from its scene, never from the model.
        for index in np.flatnonzero(model.geom_group == PROXY_GROUP):
            renderable = self.scene.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, index)
            self.scene.scene.remove_renderable(renderable)
        # Glass lets daylight through: translucent geoms cast no shadow, or the
        # glazed roof and skylights would keep the sun out of the hall.
        rgba = model.geom_rgba.copy()
        textured = model.geom_matid >= 0
        rgba[textured] = model.mat_rgba[model.geom_matid[textured]]
        self.glass = [
            r
            for geom in np.flatnonzero(rgba[:, 3] < 1.0)
            if (r := self.scene.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, geom))
        ]
        self.pixels = np.empty((height, width, 3), dtype=np.uint8)
        self.renderer.target("frame", self.pixels)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = model.camera(mjcf.CAMERA_NAME).id
        self._view = filament.View

    def render(self, data: mujoco.MjData) -> np.ndarray:
        self.scene.update(data)
        # update() sets every renderable's shadow from the model again
        # (MuJoCo 4.1), so the glass is cleared after it, every frame.
        for renderable in self.glass:
            renderable.set_cast_shadow(False)
        gl_camera = mujoco.mjv_camera2GLCamera(self.model, data, self.camera)
        self.renderer.render(
            [self._view(scene="scene", target="frame", camera=gl_camera)]
        )
        return self.pixels.copy()


RENDERERS = {"filament": FilamentRenderer, "classic": ClassicRenderer}


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
            encoding="utf-8",
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def render_plan(
    model: mujoco.MjModel,
    player: mjcf.Player,
    bounds: tuple[list, list],
    out: Path,
    size: int,
    cut_z: float | None,
) -> None:
    """Orthographic top view with a labelled metre grid, for picking waypoints.

    With cut_z set, geometry whose lowest point is above it (ceilings, roofs)
    is hidden so the floor is visible.
    """
    from PIL import ImageDraw

    lower, upper = np.asarray(bounds[0]), np.asarray(bounds[1])
    span = float(max(upper[0] - lower[0], upper[1] - lower[1])) * 1.05
    centre = (lower + upper) / 2
    if cut_z is not None:
        data_tmp = mujoco.MjData(model)
        mujoco.mj_forward(model, data_tmp)
        corners = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        )
        for geom in range(model.ngeom):
            centre_local, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
            local = centre_local + corners * half
            world = (
                local @ data_tmp.geom_xmat[geom].reshape(3, 3).T
                + data_tmp.geom_xpos[geom]
            )
            if world[:, 2].min() > cut_z:
                model.geom_rgba[geom, 3] = 0
    # MuJoCo 4.1 renders the free camera in perspective even when asked for
    # orthographic, so look straight down through a narrow field of view and
    # scale the grid at floor height: half the span = distance * tan(fovy / 2).
    fovy_deg = 10.0
    distance = (span / 2) / np.tan(np.radians(fovy_deg / 2))
    model.vis.global_.fovy = fovy_deg
    model.vis.map.zfar = (distance + float(upper[2] - lower[2])) / model.stat.extent * 2
    data = mujoco.MjData(model)
    player.pose(data, 0.0)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, size, size)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (centre[0], centre[1], lower[2])
    camera.distance = distance
    camera.azimuth = 90
    camera.elevation = -90
    renderer.update_scene(data, camera)
    image = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(image)
    scale = size / span  # pixels per metre; +x right, +y up

    def pixel(x: float, y: float) -> tuple[float, float]:
        return size / 2 + (x - centre[0]) * scale, size / 2 - (y - centre[1]) * scale

    step = max(1, round(span / 20))
    for value in range(int(np.floor(lower[0])), int(np.ceil(upper[0])) + 1):
        if value % step == 0:
            px, _ = pixel(value, 0)
            draw.line(
                [(px, 0), (px, size)],
                fill=(255, 0, 0) if value == 0 else (255, 200, 0),
                width=1,
            )
            draw.text((px + 2, 2), f"x={value}", fill=(255, 200, 0))
    for value in range(int(np.floor(lower[1])), int(np.ceil(upper[1])) + 1):
        if value % step == 0:
            _, py = pixel(0, value)
            draw.line(
                [(0, py), (size, py)],
                fill=(255, 0, 0) if value == 0 else (0, 200, 255),
                width=1,
            )
            draw.text((2, py + 2), f"y={value}", fill=(0, 200, 255))
    out.mkdir(parents=True, exist_ok=True)
    image.save(out / "top.png")

    model.vis.global_.fovy = 45
    camera.lookat[:] = centre
    camera.distance = span * 1.2
    for azimuth in (45, 135, 225, 315):
        camera.azimuth = azimuth
        camera.elevation = -35
        renderer.update_scene(data, camera)
        Image.fromarray(renderer.render()).save(out / f"oblique-{azimuth}.png")
    print(json.dumps({"grid_step_m": step, "span_m": round(span, 1)}))


def frame_times(stage, fps: int) -> list[float]:
    """Video frame times within the recorded camera poses."""
    recorded = world.camera_times(stage)
    start, end = recorded[0], recorded[-1]
    return [start + k / fps for k in range(int(round((end - start) * fps, 6)) + 1)]


def render_route(
    stage,
    model: mujoco.MjModel,
    out: Path,
    width: int,
    height: int,
    fps: int,
    video: bool = True,
    renderer_name: str = "filament",
    camera_model: sensor.Sensor = sensor.IDEAL,
) -> dict:
    """Render the walk; each frame passes through the camera model (sensor.py)
    before encoding. Labels come from rays and do not see it."""
    data = mujoco.MjData(model)
    player = mjcf.Player(model, stage)
    events = world.events(stage)
    renderer = RENDERERS[renderer_name](model, width, height) if video else None
    labeler = labels.EventLabeler(model, events, width, height)
    times = frame_times(stage, fps)
    camera = model.body(mjcf.CAMERA_BODY).mocapid[0]
    out.mkdir(parents=True, exist_ok=True)

    trace = ["t_s,x,y,z,qw,qx,qy,qz"]
    render_s = 0.0
    began = time.perf_counter()
    # Stream frames to the encoder so memory stays flat over long walks.
    container = av.open(str(out / "walk.mp4"), "w") if video else None
    if container is not None:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": str(camera_model.crf)}
    shutter = sensor.Camera(camera_model, seed=0)
    for t in times:
        frame_began = time.perf_counter()
        player.pose(data, t)
        mujoco.mj_forward(model, data)
        labeler.frame(data, t)
        if container is not None:
            pixels = shutter(renderer.render(data))
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            render_s += time.perf_counter() - frame_began
            container.mux(stream.encode(frame))
        pose = (*data.mocap_pos[camera], *data.mocap_quat[camera])
        trace.append(",".join(f"{v:.5f}" for v in (t, *pose)))
    if container is not None:
        container.mux(stream.encode())
        container.close()
    total_s = time.perf_counter() - began
    (out / "camera-trace.csv").write_text("\n".join(trace) + "\n", encoding="utf-8")
    staged = labeler.write(out, fps)["events"] if events else []
    meta = world.metadata(stage)
    result = {
        "frames": len(times),
        "people": len(stage.GetPrimAtPath("/World/People").GetChildren()),
        "duration_s": round(times[-1] - times[0], 3),
        "fps": fps,
        "resolution": [width, height],
        "render_s": round(render_s, 2),
        "render_ms_per_frame": round(render_s * 1000 / len(times), 1),
        "total_s_with_encoding": round(total_s, 2),
        "events_visible_s": {
            f"{n}:{e['type']}": e["visible_s"] for n, e in enumerate(staged)
        },
        "renderer": renderer_name if video else None,
        "world": {
            "seed": meta.get("goodvision:seed"),
            "camera": meta.get("goodvision:camera"),
            "git_commit": meta.get("goodvision:gitCommit"),
        },
        "mujoco": mujoco.__version__,
        "python": platform.python_version(),
        "git_commit": _git_commit(),
        "host": f"{platform.system()} {platform.machine()}",
    }
    (out / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", type=Path, help="world.usdc from record_world.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="render a gridded top view and oblique overviews instead of a walk",
    )
    parser.add_argument(
        "--cut-z",
        type=float,
        help="with --plan, hide geometry entirely above this height (m)",
    )
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--renderer", choices=sorted(RENDERERS), default="filament")
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="compute labels.json and the camera trace without rendering video",
    )
    parser.add_argument(
        "--sensor",
        type=Path,
        help="the camera model as JSON (sensor.Sensor; scene.json's "
        "variation.sensor); default: an ideal camera",
    )
    args = parser.parse_args()
    camera_model = sensor.IDEAL
    if args.sensor is not None:
        doc = json.loads(args.sensor.read_text(encoding="utf-8"))
        camera_model = sensor.Sensor.from_json(
            doc.get("variation", {}).get("sensor", doc)
        )

    # The compiled scene is kept beside the output for inspection in MuJoCo's viewer.
    # The plan view cuts geoms by height, so it keeps them apart; walks draw
    # the layout batched into a mesh per look.
    stage, model = mjcf.load(args.world, args.out / "scene.xml", batch=not args.plan)
    if args.plan:
        lower, upper = mjcf.geometry.layout_bounds(stage)
        render_plan(
            model,
            mjcf.Player(model, stage),
            (list(lower), list(upper)),
            args.out,
            1080,
            args.cut_z,
        )
        return
    result = render_route(
        stage,
        model,
        args.out,
        args.width,
        args.height,
        args.fps,
        video=not args.labels_only,
        renderer_name=args.renderer,
        camera_model=camera_model,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
