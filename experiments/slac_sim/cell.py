"""Shared PiPER geometry, plan and outcome criteria. No hardware I/O."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
URDF = ROOT / "assets/piper_description.urdf"
DT = 0.001
HZ = 40
NAMES = [f"joint{i}" for i in range(1, 9)]
# Exploratory PD targets, not manufacturer firmware.
KP = [2400, 2800, 2200, 550, 480, 260, 2400, 2400]
KD = [45, 52, 36, 5, 5, 2, 15, 15]
PAD_OFFSET = [0, -0.010, 0.0035]
PAD_SIZE = [0.024, 0.020, 0.007]
TCP = 0.1358 + PAD_OFFSET[1]
# Duration in seconds, cumulative state at END of segment.
STAGES = [
    ("起始", 0.25),
    ("下探", 0.80),
    ("夹紧", 0.40),
    ("提起", 0.80),
    ("横移", 1.4),
    ("落位", 0.8),
    ("松开", 0.4),
    ("退回", 0.8),
    ("静置", 0.45),
]
ENDS = np.round(np.cumsum([s for _, s in STAGES]), 5)
TOTAL = float(ENDS[-1])


def config(path=ROOT / "station.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixture(c):
    """Named stationary boxes. Coordinates and FULL extents in metres."""
    if "job" in c:
        from stations import layout

        yield from layout(c)
        return
    X, Y, _ = np.array(c["shell_mm"]) / 1000
    yield "table", [0.18, 0, -0.031], [0.76, 0.68, 0.04]
    h = c["base_mm"] / 1000 + 0.011
    yield "riser", [0, 0, (h / 2 - 0.011)], [0.14, 0.14, h]
    for idx, key in enumerate(["pick_mm", "drop_mm"]):
        x, y = np.array(c[key]) / 1000
        name = "tray" if not idx else "target"
        yield name, [x, y, -0.0055], [X + 0.056, Y + 0.064, 0.011]
        # 14 mm clearance each side in X, 20 mm in Y.
        for sign, post in [(-1, "a"), (1, "b")]:
            yield (
                name + "_x" + post,
                [x + sign * (X / 2 + 0.017), y, 0.006],
                [0.006, Y + 0.04, 0.012],
            )
            yield (
                name + "_y" + post,
                [x, y + sign * (Y / 2 + 0.023), 0.006],
                [X + 0.04, 0.006, 0.012],
            )


def start(c):
    return [
        abs_v / 1000
        for abs_v in (
            c["pick_mm"][0] + c["part_dx_mm"],
            c["pick_mm"][1],
            c["shell_mm"][2] / 2 + 0.15,
        )
    ]


def validate(c):
    if len(c["shell_mm"]) != 3 or not len(c["pick_mm"]) == len(c["drop_mm"]) == 2:
        raise ValueError("方壳需给定长宽高。取放点需给定 X 和 Y。")
    if not all(
        np.isfinite(list(np.asarray(v, dtype=float).reshape(-1))).all()
        for k, v in c.items()
        if k not in ("source", "arm")
    ):
        raise ValueError("参数含非有限值")
    if (
        min(
            *c["shell_mm"],
            c["mass_g"],
            c["pad_mu"],
            c["force_per_pad_N"],
            c["xy_tolerance_mm"],
            c["angle_tolerance_deg"],
            c["lift_mm"],
            c["open_mm"],
            c["goal_gap_mm"],
        )
        <= 0
        or c["base_mm"] < 0
    ):
        raise ValueError("尺寸、质量、摩擦及阈值应为正。底座高度不得为负")
    if (
        c["force_per_pad_N"] > 10
        or c["open_mm"] > 70
        or c["shell_mm"][1] >= c["open_mm"]
    ):
        raise ValueError("超出当前 URDF 的夹爪开口或单指力范围。需换具或更改假设")
    if (
        not 10 < c["grip_below_rim_mm"] < min(55, c["shell_mm"][2] - 23)
        or abs(c["part_dx_mm"]) > 13
    ):
        raise ValueError("抓取高度或初始位置超出本工装建模范围")


def within(c, xy_mm, z_mm, angle_deg):
    return bool(
        xy_mm <= c["xy_tolerance_mm"]
        and abs(z_mm) < 1
        and angle_deg <= c["angle_tolerance_deg"]
    )


def vec(v):
    return " ".join(str(float(x)) for x in v)


def specs():
    return [j for j in ET.parse(URDF).findall("joint") if j.get("type") != "fixed"]


def j5_range(c):
    # Optional software limit, always inside the vendor's range.
    limit = specs()[4].find("limit")
    a = np.deg2rad(c["j5_deg"])
    return [max(-a, float(limit.get("lower"))), min(a, float(limit.get("upper")))]


def plan(c):
    """Constrained URDF IK with continuity and orientation residuals."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as R

    validate(c)
    spec = specs()

    def nums(s):
        return np.fromstring(s, sep=" ")

    chain = [
        (
            nums(j.find("origin").get("xyz")),
            R.from_euler("xyz", nums(j.find("origin").get("rpy"))).as_matrix(),
        )
        for j in spec[:6]
    ]
    lim = np.array(
        [[float(j.find("limit").get(k)) for k in ("lower", "upper")] for j in spec[:6]]
    )
    if "j5_deg" in c:
        lim[4] = j5_range(c)
    vel = np.array([float(j.find("limit").get("velocity")) for j in spec])
    xy = np.array(c["pick_mm"], float)
    xy[0] += c["measured_dx_mm"]
    z = c["shell_mm"][2] - c["grip_below_rim_mm"]
    down = np.r_[xy, z] * 0.001
    goal = np.r_[c["drop_mm"], z + c["goal_gap_mm"]] * 0.001
    up = down.copy()
    up[2] += c["lift_mm"] * 0.001
    over = np.r_[goal[:2], up[2]]
    gap = 0.0005 * c["open_mm"]
    closed = max(
        0.001, 0.0005 * c["shell_mm"][1] - (c["force_per_pad_N"] + 0.25) / KP[6]
    )
    phases = [
        (up, gap),
        (down, gap),
        (down, closed),
        (up, closed),
        (over, closed),
        (goal, closed),
        (goal, gap),
        (over, gap),
        (over, gap),
    ]
    q = [np.arctan2(xy[1], xy[0]), 2, -1, 0, 0.8, np.arctan2(xy[1], xy[0])]

    def loss(q):
        r = np.eye(3)
        p = np.array([0.0, 0.0, c["base_mm"] * 0.001])
        for qi, (offset, rot) in zip(q, chain, strict=True):
            p += r @ offset
            r = r @ rot @ R.from_rotvec([0, 0, qi]).as_matrix()
        return np.r_[
            p + TCP * r[:, 2] - tgt,
            0.15 * R.from_matrix(r @ np.diag([-1, 1, -1])).as_rotvec(),
        ]

    out = []
    last = phases[0]
    for idx, ((stage, dur), (target, w)) in enumerate(zip(STAGES, phases, strict=True)):
        for u in np.linspace(0, 1, round(dur * HZ) + 1)[int(idx > 0) :]:
            s = u**3 * (10 + u * (6 * u - 15))
            tgt = last[0] + (target - last[0]) * s
            jaw = last[1] + (w - last[1]) * s
            q = least_squares(loss, q, bounds=lim.T, gtol=1e-10, max_nfev=55).x
            err = loss(q)
            if np.linalg.norm(err[:3]) > 0.00025 or np.linalg.norm(
                err[3:]
            ) > 0.15 * np.deg2rad(0.25):
                nearest = np.argmin(np.min(abs(lim - q[:, None]), axis=1)) + 1
                raise ValueError(
                    f"{stage}阶段未解出合规垂直姿态。J{nearest} 最接近限位"
                )
            out.append(np.r_[q, jaw, -jaw])
        last = (target, w)
    commands = np.array(out)
    if np.any(abs(np.diff(commands, axis=0)) * HZ > vel):
        raise ValueError("规划速度超出 URDF 限制")
    return commands


def interpolate(commands, t):
    u = min(t * HZ, len(commands) - 1)
    i = int(u)
    return commands[i] + (u - i) * (
        commands[min(i + 1, len(commands) - 1)] - commands[i]
    )
