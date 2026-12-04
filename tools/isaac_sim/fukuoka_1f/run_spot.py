"""Run the Fukuoka 1F clip in Isaac Sim 5.0 and record measured Spot-camera poses."""

import argparse
import bisect
import csv
import hashlib
import json
import math
import signal
import tempfile
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MOUNT = (0.34, 0.0, 0.18)
POSITION_TOLERANCE = 0.14
HEADING_TOLERANCE = math.radians(5)


def checkpoint_times(route):
    keys = route["waypoints"]
    if len(keys) < 2:
        raise ValueError("The route needs at least two waypoints.")
    for key in keys:
        for field in ("video_s", "x", "y", "yaw_deg"):
            value = key.get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid waypoint {field}: {value!r}.")
    times = [key["video_s"] for key in keys]
    if any(b <= a for a, b in pairwise(times)):
        raise ValueError("Waypoint video times must strictly increase.")
    start = route.get("start_video_s", times[0])
    end = route.get("end_video_s", times[-1])
    if (
        type(start) not in (int, float)
        or type(end) not in (int, float)
        or not (0 <= start < end and times[0] <= start and end <= times[-1])
    ):
        raise ValueError(
            "The clip must lie within the waypoint time range and "
            "start at or after zero."
        )
    return start, start + (end - start) / 2, end


def screenshot_name(stamp):
    minutes, seconds = divmod(int(stamp), 60)
    fraction = format(Decimal(str(stamp)), "f").partition(".")[2].rstrip("0")
    suffix = "." + fraction if fraction else ""
    return f"spot-{minutes:02d}-{seconds:02d}{suffix}.png"


def render_time(annotator):
    data = annotator.get_data()
    if not isinstance(data, dict) or not data.get("referenceTimeDenominator"):
        return None
    numerator = data.get("referenceTimeNumerator")
    if numerator is None:
        return None
    return Fraction(int(numerator), int(data["referenceTimeDenominator"]))


def desired(keys, video_s):
    times = [k["video_s"] for k in keys]
    index = max(0, min(len(keys) - 2, bisect.bisect_right(times, video_s) - 1))
    a, b = keys[index : index + 2]
    fraction = max(0, min(1, (video_s - a["video_s"]) / (b["video_s"] - a["video_s"])))
    x, y, degrees = [a[n] + fraction * (b[n] - a[n]) for n in ("x", "y", "yaw_deg")]
    angle = math.radians(degrees)
    return x - MOUNT[0] * math.cos(angle), y - MOUNT[0] * math.sin(angle), angle


def limit(v, bound):
    return max(-bound, min(bound, v))


def drive(pose, target, feedforward):
    x, y, angle = pose
    dx, dy = target[0] - x, target[1] - y
    error = math.remainder(target[2] - angle, 2 * math.pi)
    wx, wy = 1.65 * dx + feedforward[0], 1.65 * dy + feedforward[1]
    forward = math.cos(angle) * wx + math.sin(angle) * wy
    sideways = -math.sin(angle) * wx + math.cos(angle) * wy
    return (
        limit(forward, 0.78),
        limit(sideways, 0.52),
        limit(1.8 * error + feedforward[2], 0.90),
    )


def rgb8(pixels):
    """Replicator normally supplies uint8. Also handle a normalized float RGB buffer."""
    import numpy as np

    pixels = np.asarray(pixels)
    if pixels.shape not in ((540, 960, 4), (540, 960, 3)):
        raise ValueError(f"Unexpected camera buffer shape {pixels.shape}.")
    rgb = pixels[:, :, :3]
    if rgb.dtype == np.uint8:
        return rgb
    if (
        np.issubdtype(rgb.dtype, np.floating)
        and np.isfinite(rgb).all()
        and rgb.min() >= 0
        and rgb.max() <= 1
    ):
        return np.rint(255 * rgb).astype(np.uint8)
    raise ValueError(f"Unsupported camera RGB encoding {rgb.dtype}.")


def floor_level(rgb):
    """Median of the floor patch below the signs, in 8-bit sRGB."""
    import numpy as np

    h, w = rgb.shape[:2]
    floor = rgb[int(0.79 * h) : int(0.93 * h), int(0.40 * w) : int(0.64 * w)]
    return float(
        np.median(floor @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
    )


def next_light_gain(stops, level):
    # Tune the nine luminaires from the camera feed, then keep one trial setting.
    if 75 <= level <= 165:
        return stops

    def linear(srgb8):
        v = srgb8 / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    delta = math.log2(linear(115) / max(linear(level), 0.0001))
    return max(-10.0, min(10.0, stops + limit(delta, 3.0)))


def run(app, route, folder, headless, result):
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import get_current_stage, open_stage
    from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
    from isaacsim.storage.native import get_assets_root_path
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdLux

    frames = checkpoint_times(route)
    if not open_stage(str(ROOT / route["scene"])):
        raise RuntimeError("Could not open Fukuoka USD.")
    if not get_assets_root_path():
        raise RuntimeError(
            "The Isaac Sim 5.0 asset root for the Spot model and policy is unavailable."
        )
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=1 / 500,
        rendering_dt=1 / 50,
        physics_prim_path="/World/PhysicsScene",
    )
    stage = get_current_stage()
    # Allow settling and checkpoint capture beyond the authored 20 s reference playback.
    trial_timeout = frames[-1] - frames[0] + 105.0
    stage.SetEndTimeCode((trial_timeout + 10) * stage.GetTimeCodesPerSecond())
    omni.timeline.get_timeline_interface().set_end_time(trial_timeout + 10)
    lamps = []
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        if prim.IsA(UsdLux.SphereLight):
            intensity = UsdLux.SphereLight(prim).GetIntensityAttr()
            lamps.append((intensity, float(intensity.Get())))
    if not lamps:
        raise RuntimeError("The packaged hall light rig is missing.")
    gain = 0.0
    light_ready_at = 0.0
    attempts = []
    result["lighting"] = {
        "calibration": attempts,
        "gain_stops": gain,
        "review_frames": [],
    }
    keys = route["waypoints"]
    x, y, yaw = desired(keys, frames[0])
    spot = SpotFlatTerrainPolicy(
        prim_path="/World/Spot",
        name="Spot",
        position=np.array((x, y, 0.8)),
        orientation=np.array((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))),
    )
    rig = UsdGeom.Xform.Define(stage, "/World/MeasuredBody")
    translation = rig.AddTranslateOp()
    rotation = rig.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    camera = UsdGeom.Camera.Define(stage, "/World/MeasuredBody/Forward")
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateFocalLengthAttr(19)
    camera.CreateClippingRangeAttr((0.05, 90))
    eye = Gf.Vec3d(*MOUNT)
    camera.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(eye, eye + Gf.Vec3d(1, 0, 0.014), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )

    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(str(camera.GetPath()), (960, 540))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb.attach([product.path])
    reference_time = rep.AnnotatorRegistry.get_annotator("ReferenceTime")
    reference_time.attach([product.path])
    world.reset()
    if not headless:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport:
            viewport.camera_path = camera.GetPath()

    initialized = False
    elapsed = 0.0
    clock = float(frames[0])
    checkpoint = 0
    stable = 0.0
    latest = None
    latest_rotation = None
    next_rig = 0.0
    last_log = -1.0
    capture_deadline = None
    last_render_time = None
    saved_views = {}

    def step(dt):
        nonlocal initialized, elapsed, clock, stable, latest, latest_rotation, next_rig
        if result["status"] != "running" or dt <= 0:
            return
        try:
            elapsed += dt
            if elapsed > trial_timeout:
                raise RuntimeError(
                    f"Trial exceeded {trial_timeout:g} simulated seconds."
                )
            if not initialized:
                spot.initialize()
                initialized = True
                return
            pos, quat = spot.robot.get_world_pose()
            bx, by, bz = map(float, pos)
            w, qx, qy, qz = map(float, quat)
            if not all(math.isfinite(v) for v in (*pos, *quat)):
                raise RuntimeError("Non-finite robot pose.")
            yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            if elapsed > 1.6 and (bz < 0.21 or 1 - 2 * (qx * qx + qy * qy) < 0.64):
                raise RuntimeError("Spot tipped or fell.")
            q = Gf.Quatd(w, Gf.Vec3d(qx, qy, qz))
            latest_rotation = q
            measured_eye = Gf.Vec3d(bx, by, bz) + q.Transform(Gf.Vec3d(*MOUNT))
            look = q.Transform(Gf.Vec3d(1, 0, 0.014))
            camera_yaw = math.atan2(look[1], look[0])
            if elapsed >= next_rig:
                translation.Set(Gf.Vec3d(bx, by, bz))
                rotation.Set(q)
                next_rig = elapsed + 0.01
            target = desired(keys, clock)
            desired_eye = (
                target[0] + MOUNT[0] * math.cos(target[2]),
                target[1] + MOUNT[0] * math.sin(target[2]),
            )
            miss = math.dist(measured_eye[:2], desired_eye)
            angular = abs(math.remainder(camera_yaw - target[2], 2 * math.pi))
            latest = (
                elapsed,
                clock,
                bx,
                by,
                bz,
                *measured_eye,
                math.degrees(camera_yaw),
                miss,
                math.degrees(angular),
            )
            if elapsed < 1.6:
                spot.forward(dt, np.zeros(3))
                return
            if miss > 1.15:
                raise RuntimeError("Measured camera exceeded 1.15 m tracking error.")
            result["max_xy_tracking_error_m"] = max(
                result["max_xy_tracking_error_m"], round(miss, 4)
            )
            remaining = frames[checkpoint] - clock
            rate = (
                1.0
                if miss < 0.26 and angular < math.radians(11) and remaining > 1e-6
                else 0.0
            )
            future = desired(keys, min(clock + 0.04, frames[checkpoint]))
            ahead = tuple(
                rate * (b - a) / 0.04 for a, b in zip(target, future, strict=True)
            )
            spot.forward(dt, np.array(drive((bx, by, yaw), target, ahead)))
            if (
                remaining < 1e-6
                and miss <= POSITION_TOLERANCE
                and angular <= HEADING_TOLERANCE
            ):
                stable += dt
            else:
                stable = 0.0
            clock = min(frames[checkpoint], clock + rate * dt)
        except Exception as exc:
            result.update(status="failed", reason=str(exc))

    world.add_physics_callback("fukuoka_walk", callback_fn=step)
    world.play()
    try:
        with (folder / "camera-trace.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "sim_s",
                    "reference_video_s",
                    "base_x",
                    "base_y",
                    "base_z",
                    "eye_x",
                    "eye_y",
                    "eye_z",
                    "eye_yaw_deg",
                    "xy_error_m",
                    "yaw_error_deg",
                )
            )
            while app.is_running() and result["status"] == "running":
                world.step(render=True)
                if not world.is_playing():
                    raise RuntimeError("Timeline stopped before the end of the trial.")
                if latest is None or result["status"] != "running":
                    continue
                if latest[0] - last_log >= 0.049:
                    writer.writerow(tuple(round(v, 5) for v in latest))
                    last_log = latest[0]
                if stable < 0.28 or elapsed < light_ready_at:
                    capture_deadline = None
                    continue
                stamp = frames[checkpoint]
                first_attempt = capture_deadline is None
                if first_attempt:
                    capture_deadline = elapsed + 4.0
                elif elapsed >= capture_deadline:
                    raise RuntimeError(
                        f"No fresh RGB frame for video time {stamp:g}s "
                        "within 4 simulated seconds."
                    )

                # Render the measured rig pose without stepping the Spot controller.
                sample = latest
                translation.Set(Gf.Vec3d(*sample[2:5]))
                rotation.Set(latest_rotation)
                rep.orchestrator.step(
                    delta_time=0.0,
                    pause_timeline=False,
                    rt_subframes=4,
                    wait_for_render=True,
                )
                if result["status"] != "running":
                    break
                if latest is not sample:
                    # On a Replicator startup tick, retry from the new pose.
                    continue
                frame_time = render_time(reference_time)
                if first_attempt:
                    # Discard this first render after settling or changing lights.
                    if frame_time is not None and (
                        last_render_time is None or frame_time > last_render_time
                    ):
                        last_render_time = frame_time
                    continue
                if frame_time is None:
                    continue
                if last_render_time is None:
                    last_render_time = frame_time
                    continue
                if frame_time <= last_render_time:
                    continue
                last_render_time = frame_time
                pixels = rgb.get_data()
                if pixels is None or not getattr(pixels, "size", 0):
                    continue
                pixels = rgb8(pixels)
                digest = hashlib.sha256(pixels.tobytes()).digest()
                eye_xy, yaw_deg = sample[5:7], sample[8]
                if digest in saved_views:
                    old_xy, old_yaw = saved_views[digest]
                    if math.dist(old_xy, eye_xy) > POSITION_TOLERANCE or abs(
                        math.remainder(yaw_deg - old_yaw, 360)
                    ) > math.degrees(HEADING_TOLERANCE):
                        # A stale RGB buffer can outlive its corresponding timestamp.
                        continue
                level = floor_level(pixels)
                if checkpoint == 0:
                    attempts.append(
                        {"gain_stops": round(gain, 2), "floor_median": round(level, 1)}
                    )
                    adjusted = next_light_gain(gain, level)
                    if abs(adjusted - gain) > 0.05 and len(attempts) <= 6:
                        gain = adjusted
                        for intensity, base in lamps:
                            intensity.Set(base * 2**gain)
                        result["lighting"]["gain_stops"] = round(gain, 2)
                        light_ready_at = elapsed + 0.8
                        capture_deadline = None
                        continue
                # Keep captures and the trajectory even if lighting needs review.
                if level < 40 or level > 218:
                    result["lighting"]["review_frames"].append(stamp)
                name = screenshot_name(stamp)
                Image.fromarray(pixels).save(folder / name)
                saved_views[digest] = (eye_xy, yaw_deg)
                result["captures"].append(
                    dict(
                        video_s=stamp,
                        sim_s=round(sample[0], 3),
                        image=name,
                        render_reference_time=str(frame_time),
                        eye_xyz_m=list(sample[5:8]),
                        eye_yaw_deg=yaw_deg,
                        floor_median=round(level, 1),
                        xy_error_m=round(sample[-2], 4),
                        yaw_error_deg=round(sample[-1], 3),
                    )
                )
                checkpoint += 1
                if checkpoint == len(frames):
                    result["status"] = "passed"
                    break
                stable, capture_deadline = 0.0, None
            if result["status"] == "running":
                raise RuntimeError("Isaac Sim closed during the run.")
    finally:
        world.stop()
        rgb.detach()
        reference_time.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "trials",
        help="Parent directory. A new subdirectory is created for each run.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="spot-", dir=args.output))
    result = dict(
        status="running",
        robot="SpotFlatTerrainPolicy",
        captures=[],
        max_xy_tracking_error_m=0.0,
    )
    app = None
    previous_sigint = signal.getsignal(signal.SIGINT)
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        result["status"] = "interrupted"

    @contextmanager
    def record_outcome():
        nonlocal interrupted
        try:
            yield
        except KeyboardInterrupt:
            interrupted = True
        except SystemExit as exc:
            if exc.code in (None, 0, 130):
                interrupted = True
            else:
                result.update(
                    status="failed", reason=f"Isaac Sim exited with code {exc.code}."
                )
        except Exception as exc:
            result.update(status="failed", reason=str(exc))
        finally:
            if interrupted:
                result.update(status="interrupted", reason="The trial was interrupted.")
            report = folder / "result.json"
            pending = report.with_suffix(".tmp")
            pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            pending.replace(report)

    try:
        with record_outcome():
            from isaacsim import SimulationApp

            app = SimulationApp(
                {
                    "headless": args.headless,
                    "renderer": "RayTracedLighting",
                    "fast_shutdown": False,
                }
            )
            # Kit installs a SIGINT handler that unloads plugins and exits with code 0.
            signal.signal(signal.SIGINT, request_stop)
            route = json.loads((ROOT / "route.json").read_text(encoding="utf-8"))
            run(app, route, folder, args.headless, result)
        # Commit the report before shutting Kit down; also report shutdown failures.
        if app is not None:
            with record_outcome():
                app.close()
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
    print(f"{folder}  {result['status']}", flush=True)
    if interrupted:
        return 130
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
