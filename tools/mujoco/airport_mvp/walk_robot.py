"""Walk a simulated Unitree Go1 along a patrol route and record its camera.

The robot runs in MuJoCo physics with Google DeepMind's MuJoCo Playground
joystick policy (ONNX), which turns a body-frame velocity command into joint
targets 50 times a second. By default the physics scene holds
only the floor and the robot. --obstacles adds static contacts from a recorded
hall with the same layout as the route.

Commands track the route in time, not just in space: each control step aims at
where the route is at that moment, with the route's own velocity as feed-forward
and a proportional correction for position and heading. Events are staged on
the route's clock, so the robot must keep to it.

The camera sits on a mast on the trunk at the route's camera height and pitch;
it moves with the gait. The run writes robot-trace.csv (one row per control
step, 50 a second, the world recording's time code: camera position and
orientation, trunk height, roll, pitch, yaw and
distance from the route) and walk.json, and fails if the robot falls or
strays more than MAX_PATH_ERROR_M from the route.

    python tools/mujoco/airport_mvp/walk_robot.py \\
        outputs/mujoco/terminal-7/route.json --out outputs/mujoco/terminal-7/go1
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import fetch_go1
import mujoco
import numpy as np
import onnxruntime as rt
from camera_track import camera_quat, interpolate

SIM_DT = 0.004
CTRL_DT = 0.02  # the policy was trained at 50 Hz
ACTION_SCALE = 0.5
SETTLE_S = 1.0
# Inside the command ranges the policy was trained on (vx 1.5, vy 0.8, yaw 1.2).
MAX_VX, MAX_VY, MAX_WZ = 1.5, 0.5, 1.2
K_POSITION = 1.5  # 1/s
K_YAW = 2.0  # 1/s
MAST_FORWARD_M = 0.1
MAX_PATH_ERROR_M = 0.3
FALLEN_TRUNK_Z_M = 0.15


class Policy:
    """Playground's Go1 joystick policy: observation layout as in its sim2sim."""

    def __init__(self, path: Path, default_pose: np.ndarray) -> None:
        self.session = rt.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self.default_pose = default_pose
        self.last_action = np.zeros_like(default_pose, dtype=np.float32)

    def act(self, model, data, command: np.ndarray) -> np.ndarray:
        imu = data.site_xmat[model.site("imu").id].reshape(3, 3)
        observation = np.hstack(
            [
                data.sensor("local_linvel").data,
                data.sensor("gyro").data,
                imu.T @ np.array([0.0, 0.0, -1.0]),
                data.qpos[7:] - self.default_pose,
                data.qvel[6:],
                self.last_action,
                command,
            ]
        ).astype(np.float32)
        action = self.session.run(["continuous_actions"], {"obs": observation[None]})
        self.last_action = action[0][0].copy()
        return self.last_action * ACTION_SCALE + self.default_pose


def _yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _roll_pitch(quat: np.ndarray) -> tuple[float, float]:
    w, x, y, z = quat
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return math.degrees(roll), math.degrees(pitch)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def path_distance(waypoints: list[dict], x: float, y: float) -> float:
    """Distance from (x, y) to the route polyline."""
    best = math.inf
    for a, b in itertools.pairwise(waypoints):
        ax, ay, bx, by = a["x"], a["y"], b["x"], b["y"]
        length2 = (bx - ax) ** 2 + (by - ay) ** 2
        f = 0.0
        if length2 > 0:
            f = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length2
            f = min(max(f, 0.0), 1.0)
        best = min(best, math.hypot(x - ax - f * (bx - ax), y - ay - f * (by - ay)))
    return best


def _command(waypoints: list[dict], t: float, data) -> np.ndarray:
    """Body-frame (vx, vy, yaw rate) toward the route's pose at time t."""
    rx, ry, ryaw = interpolate(waypoints, t)
    nx, ny, nyaw = interpolate(waypoints, t + CTRL_DT)
    yaw = _yaw(data.qpos[3:7])
    vx_world = (nx - rx) / CTRL_DT + K_POSITION * (rx - data.qpos[0])
    vy_world = (ny - ry) / CTRL_DT + K_POSITION * (ry - data.qpos[1])
    wz = math.radians(nyaw - ryaw) / CTRL_DT + K_YAW * _wrap(math.radians(ryaw) - yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    vx = c * vx_world + s * vy_world
    vy = -s * vx_world + c * vy_world
    return np.array(
        [
            np.clip(vx, -MAX_VX, MAX_VX),
            np.clip(vy, -MAX_VY, MAX_VY),
            np.clip(wz, -MAX_WZ, MAX_WZ),
        ],
        dtype=np.float32,
    )


def walk(
    route: dict,
    assets: Path,
    out: Path,
    max_seconds: float | None = None,
    obstacles=None,
) -> dict:
    """Walk against the current USD stage, or a saved stage for a replay test."""
    path = str(assets / fetch_go1.SCENE)
    if obstacles is None:
        model = mujoco.MjModel.from_xml_path(path)
    else:
        import layout_bridge
        import world

        spec = mujoco.MjSpec.from_file(path)
        stage = (
            world.open_world(obstacles) if isinstance(obstacles, Path) else obstacles
        )
        instances = layout_bridge.add_obstacles(spec, stage)
        model = spec.compile()
        touched = set()
        supports = set()

    model.opt.timestep = SIM_DT
    data = mujoco.MjData(model)
    home = model.key("home").id
    mujoco.mj_resetDataKeyframe(model, data, home)
    policy = Policy(assets / fetch_go1.POLICY, model.key_qpos[home][7:].copy())

    waypoints = route["waypoints"]
    start = waypoints[0]
    data.qpos[0:2] = start["x"], start["y"]
    half = math.radians(start["yaw_deg"]) / 2
    data.qpos[3:7] = math.cos(half), 0.0, 0.0, math.sin(half)
    mujoco.mj_forward(model, data)

    steps_per_ctrl = round(CTRL_DT / SIM_DT)

    # Stand still first so the trunk height settles before it sets the mast.
    heights = []
    for step in range(round(SETTLE_S / SIM_DT)):
        if step % steps_per_ctrl == 0:
            data.ctrl[:] = policy.act(model, data, np.zeros(3, dtype=np.float32))
        mujoco.mj_step(model, data)
        heights.append(data.qpos[2])
    standing_z = float(np.mean(heights[len(heights) // 2 :]))
    mast = np.array([MAST_FORWARD_M, 0.0, route["camera_height_m"] - standing_z])
    mount = camera_quat(0.0, route.get("camera_pitch_deg", 0.0))

    end = waypoints[-1]["t_s"] if max_seconds is None else max_seconds
    frames = round(end / CTRL_DT) + 1
    rows = []
    began = time.perf_counter()
    for frame in range(frames):
        t = frame * CTRL_DT
        trunk = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        rotation = data.xmat[model.body("trunk").id].reshape(3, 3)
        camera = trunk + rotation @ mast
        camera_q = np.zeros(4)
        mujoco.mju_mulQuat(camera_q, quat, mount)
        roll, pitch = _roll_pitch(quat)
        error = path_distance(waypoints, trunk[0], trunk[1])
        rows.append(
            [
                t,
                *camera,
                *camera_q,
                trunk[2],
                roll,
                pitch,
                math.degrees(_yaw(quat)),
                error,
            ]
        )
        if trunk[2] < FALLEN_TRUNK_Z_M:
            raise SystemExit(
                f"the robot fell at t={t:.2f} s (trunk at {trunk[2]:.2f} m); "
                "check the command limits and gains in walk_robot.py"
            )
        if error > MAX_PATH_ERROR_M:
            raise SystemExit(
                f"the robot is {error:.2f} m off the route at t={t:.2f} s, "
                f"more than {MAX_PATH_ERROR_M} m; the route's 0.5 m clearance "
                "no longer holds. Raise K_POSITION or slow the route."
            )
        if frame == frames - 1:
            break
        data.ctrl[:] = policy.act(model, data, _command(waypoints, t, data))
        for _ in range(steps_per_ctrl):
            mujoco.mj_step(model, data)
            if obstacles is not None:
                for contact in data.contact:
                    for geom in contact.geom:
                        if geom >= 0 and model.geom_group[geom] == 4:
                            touched.add(int(model.geom_user[geom, 0]))
                        if geom >= 0 and model.geom_group[geom] == 5:
                            supports.add(model.geom(geom).name)
    simulate_s = time.perf_counter() - began

    out.mkdir(parents=True, exist_ok=True)
    header = ["t_s", "x", "y", "z", "qw", "qx", "qy", "qz"]
    header += ["trunk_z_m", "roll_deg", "pitch_deg", "yaw_deg", "path_error_m"]
    with (out / "robot-trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([[f"{v:.5f}" for v in row] for row in rows])
    table = np.array(rows)
    summary = {
        "robot": "Unitree Go1 (MuJoCo Menagerie)",
        "policy": f"MuJoCo Playground go1_policy.onnx @ {fetch_go1.PLAYGROUND[:12]}",
        "frames": frames,
        "duration_s": round(end, 3),
        "simulate_s": round(simulate_s, 2),
        "camera_height_m": {
            "mean": round(float(table[:, 3].mean()), 3),
            "std": round(float(table[:, 3].std()), 4),
        },
        "roll_deg_std": round(float(table[:, 9].std()), 2),
        "pitch_deg_std": round(float(table[:, 10].std()), 2),
        "max_path_error_m": round(float(table[:, 12].max()), 3),
        "mean_path_error_m": round(float(table[:, 12].mean()), 3),
    }
    if obstacles is not None:
        summary["layout_obstacles"] = len(instances)
        summary["contact_instance_ids"] = sorted(touched)
        summary["support_surfaces"] = sorted(supports)
    (out / "walk.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("route", type=Path, help="route.json from scenario.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--assets",
        type=Path,
        default=Path("outputs/mujoco/assets/go1"),
        help="Go1 model and policy; downloaded here by fetch_go1.py if missing",
    )
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument(
        "--obstacles", type=Path, help="world.usdc with matching layout"
    )
    args = parser.parse_args()
    route = json.loads(args.route.read_text(encoding="utf-8"))
    assets = fetch_go1.fetch(args.assets)
    print(
        json.dumps(
            walk(route, assets, args.out, args.max_seconds, args.obstacles), indent=2
        )
    )


if __name__ == "__main__":
    main()
