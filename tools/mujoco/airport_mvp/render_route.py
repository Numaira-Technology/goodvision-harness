"""Render a robot-dog camera walking a route through a MuJoCo scene.

The camera body is a mocap body: it is placed at each frame's interpolated
pose, so no robot physics runs. Waypoints are x, y in metres and yaw in
degrees (counter-clockwise from +X), keyed by t_s.

    python tools/mujoco/airport_mvp/render_route.py outputs/mujoco/terminal-7/scene.xml \
        outputs/mujoco/terminal-7/route.json --out outputs/mujoco/terminal-7/run
    python tools/mujoco/airport_mvp/render_route.py outputs/mujoco/terminal-7/scene.xml \
        --plan --cut-z 6 --out outputs/mujoco/terminal-7/plan

With events.json beside the scene, a walk also writes labels.json and
event-visibility.csv (see labels.py); --labels-only skips the video. With
--trace robot-trace.csv from walk_robot.py, the camera follows the simulated
robot's gait instead of gliding along the route.

--renderer picks how frames are drawn from the same scene: filament (default;
MuJoCo's physically based renderer, needs Python 3.12 or newer) or classic
(MuJoCo's OpenGL renderer). Labels come from rays, so they do not depend on
the renderer.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import av
import labels
import mujoco
import numpy as np
import people
from PIL import Image


def camera_quat(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Body orientation: yaw about +Z, then pitch down about the body's +Y."""
    yaw = np.radians(yaw_deg) / 2
    pitch = np.radians(pitch_deg) / 2
    q_yaw = np.array([np.cos(yaw), 0, 0, np.sin(yaw)])
    q_pitch = np.array([np.cos(pitch), 0, np.sin(pitch), 0])
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, q_yaw, q_pitch)
    return out


def interpolate(waypoints: list[dict], t: float) -> tuple[float, float, float]:
    times = [w["t_s"] for w in waypoints]
    x = np.interp(t, times, [w["x"] for w in waypoints])
    y = np.interp(t, times, [w["y"] for w in waypoints])
    yaws = np.unwrap(np.radians([w["yaw_deg"] for w in waypoints]))
    return float(x), float(y), float(np.degrees(np.interp(t, times, yaws)))


Pose = tuple[float, np.ndarray, np.ndarray]  # t_s, position, quaternion (w, x, y, z)


class ClassicRenderer:
    """MuJoCo's OpenGL renderer (Phong shading, at most 8 lights)."""

    def __init__(self, model: mujoco.MjModel, width: int, height: int) -> None:
        self.renderer = mujoco.Renderer(model, height, width)

    def render(self, data: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(data, camera="front")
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
        self.pixels = np.empty((height, width, 3), dtype=np.uint8)
        self.renderer.target("frame", self.pixels)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = model.camera("front").id
        self._view = filament.View

    def render(self, data: mujoco.MjData) -> np.ndarray:
        self.scene.update(data)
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
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def route_poses(route: dict, fps: int) -> list[Pose]:
    """A camera gliding along the route at a fixed height: no gait."""
    waypoints = route["waypoints"]
    height_m = route.get("camera_height_m", 0.66)
    pitch = route.get("camera_pitch_deg", 0.0)
    start, end = waypoints[0]["t_s"], waypoints[-1]["t_s"]
    poses = []
    for index in range(round((end - start) * fps) + 1):
        t = start + index / fps
        x, y, yaw = interpolate(waypoints, t)
        poses.append((t, np.array([x, y, height_m]), camera_quat(yaw, pitch)))
    return poses


def trace_poses(path: Path) -> list[Pose]:
    """Camera poses recorded by walk_robot.py, one row per frame."""
    with path.open() as handle:
        return [
            (
                float(row["t_s"]),
                np.array([float(row[k]) for k in ("x", "y", "z")]),
                np.array([float(row[k]) for k in ("qw", "qx", "qy", "qz")]),
            )
            for row in csv.DictReader(handle)
        ]


def render_plan(
    model: mujoco.MjModel,
    bounds: tuple[list, list],
    out: Path,
    size: int,
    cut_z: float | None,
    actors: list[dict],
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
    people.Crowd(model, actors).pose(data, 0.0)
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


def render_route(
    model: mujoco.MjModel,
    poses: list[Pose],
    actors: list[dict],
    events: list[dict],
    out: Path,
    width: int,
    height: int,
    fps: int,
    video: bool = True,
    renderer_name: str = "filament",
) -> dict:
    data = mujoco.MjData(model)
    renderer = RENDERERS[renderer_name](model, width, height) if video else None
    labeler = labels.EventLabeler(model, events, width, height)
    crowd = people.Crowd(model, actors)
    count = len(poses)
    start, end = poses[0][0], poses[-1][0]
    out.mkdir(parents=True, exist_ok=True)

    trace = ["t_s,x,y,z,qw,qx,qy,qz"]
    render_s = 0.0
    began = time.perf_counter()
    # Stream frames to the encoder so memory stays flat over long walks.
    container = av.open(str(out / "walk.mp4"), "w") if video else None
    if container is not None:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
    for t, position, quat in poses:
        frame_began = time.perf_counter()
        data.mocap_pos[0] = position
        data.mocap_quat[0] = quat
        crowd.pose(data, t)
        mujoco.mj_forward(model, data)
        labeler.frame(data, t)
        if container is not None:
            frame = av.VideoFrame.from_ndarray(renderer.render(data), format="rgb24")
            render_s += time.perf_counter() - frame_began
            container.mux(stream.encode(frame))
        trace.append(",".join(f"{v:.5f}" for v in (t, *position, *quat)))
    if container is not None:
        container.mux(stream.encode())
        container.close()
    total_s = time.perf_counter() - began
    (out / "camera-trace.csv").write_text("\n".join(trace) + "\n")
    staged = labeler.write(out, fps)["events"] if events else []
    result = {
        "frames": count,
        "people": len(actors),
        "duration_s": round(end - start, 3),
        "fps": fps,
        "resolution": [width, height],
        "render_s": round(render_s, 2),
        "render_ms_per_frame": round(render_s * 1000 / count, 1),
        "total_s_with_encoding": round(total_s, 2),
        "events_visible_s": {
            f"{n}:{e['type']}": e["visible_s"] for n, e in enumerate(staged)
        },
        "renderer": renderer_name if video else None,
        "mujoco": mujoco.__version__,
        "python": platform.python_version(),
        "git_commit": _git_commit(),
        "host": f"{platform.system()} {platform.machine()}",
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scene", type=Path, help="scene.xml from generate_terminal.py")
    parser.add_argument(
        "route", type=Path, nargs="?", help="route JSON with t_s/x/y/yaw_deg waypoints"
    )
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
    parser.add_argument(
        "--trace",
        type=Path,
        help="robot-trace.csv from walk_robot.py: camera poses with the gait",
    )
    parser.add_argument("--renderer", choices=sorted(RENDERERS), default="filament")
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="compute labels.json and the camera trace without rendering video",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    people_file = args.scene.parent / "people.json"
    actors = (
        json.loads(people_file.read_text())["actors"] if people_file.exists() else []
    )
    if args.plan:
        report = json.loads((args.scene.parent / "scene.json").read_text())
        render_plan(
            model,
            (report["bounds_min_m"], report["bounds_max_m"]),
            args.out,
            1080,
            args.cut_z,
            actors,
        )
        return
    if args.route is None:
        parser.error("route is required unless --plan is given")
    route = json.loads(args.route.read_text())
    poses = trace_poses(args.trace) if args.trace else route_poses(route, args.fps)
    if args.trace and abs((poses[1][0] - poses[0][0]) * args.fps - 1) > 1e-6:
        parser.error(f"{args.trace} was not recorded at --fps {args.fps}")
    events_file = args.scene.parent / "events.json"
    events = (
        json.loads(events_file.read_text())["events"] if events_file.exists() else []
    )
    result = render_route(
        model,
        poses,
        actors,
        events,
        args.out,
        args.width,
        args.height,
        args.fps,
        video=not args.labels_only,
        renderer_name=args.renderer,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
