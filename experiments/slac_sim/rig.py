"""Arm selection, factory geometry and inertia, simulated servos and tool."""

import math
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from cell import HZ, KP, STAGES, URDF, validate
from compare.screen import screen
from compare.source import extract, fp, models

TENSOR = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
LINKS = ["base_link", *[f"link{i}" for i in range(1, 7)]]
TOOL = ["gripper_base", "link7", "link8"]


@lru_cache(maxsize=5)
def spec(k):
    return extract(k)


def arm_for(c):
    k = c.get("arm", "piper")
    a = spec(k)
    if k == "piper" and "j5_deg" in c:
        # 69.9 deg rounds down very slightly from 1.22 rad. Larger values
        # are explicit, model-only sensitivity tests, never robot commands.
        limit = math.radians(float(c["j5_deg"]))
        if not 0 < limit <= math.radians(75):
            raise ValueError("PiPER J5 限位无效")
        joints = [list(row) for row in a["joints"]]
        joints[4][3:5] = [-limit, limit]
        return a | {"joints": joints}
    return a


def elite_data(k="elite"):
    base = fp(k) / "config" / ("cs612" if k == "cs612" else "cs66")
    text = (base / "physical_parameters.yaml").read_text(encoding="utf-8")
    effort = [
        float(v)
        for v in re.findall(
            r"max_effort:\s+(\S+)",
            (base / "joint_limits.yaml").read_text(encoding="utf-8"),
        )
    ]
    if len(effort) != 6:
        raise ValueError(f"{k} 力矩上限缺失")
    links = []

    def block(name):
        section = text.split("\n    " + name + ":\n", 1)[1]
        return dict(
            re.findall(
                r"^      (\w+):\s+(\S+)",
                "\n".join(section.splitlines()[: (3 if name.endswith("_cog") else 6)]),
                flags=re.M,
            )
        )

    for name in [
        "base",
        "shoulder",
        "upperarm",
        "forearm",
        "wrist_1",
        "wrist_2",
        "wrist_3",
    ]:
        mass = re.search(r"^  " + name + r"_mass:\s+(\S+)", text, flags=re.M).group(1)
        pos = block(name + "_cog")
        tensor = block(name)
        links.append(
            (mass, " ".join(pos[i] for i in "xyz"), " ".join(tensor[i] for i in TENSOR))
        )
    return links, effort


def inertial(u):
    o = u.find("inertial")
    assert all(float(v) == 0 for v in o.find("origin").get("rpy").split())
    return (
        o.find("mass").get("value"),
        o.find("origin").get("xyz"),
        " ".join(o.find("inertia").get(k) for k in TENSOR),
    )


@lru_cache(maxsize=5)
def dynamics(k):
    if k in ("elite", "cs612"):
        return elite_data(k)
    tree = ET.parse(URDF if k == "piper" else fp(k) / models[k][3])
    js = [j for j in tree.findall("joint") if j.get("type") == "revolute"]
    names = [js[0].find("parent").get("link")] + [
        j.find("child").get("link") for j in js
    ]
    return [inertial(tree.find(f'link[@name="{n}"]')) for n in names], [
        float(j.find("limit").get("effort")) for j in js
    ]


def parts(c):
    """Use an aligned flange and omit adapter mass."""
    k = c.get("arm", "piper")
    arm = arm_for(c)
    inert, effort = dynamics(k)
    body_data = {
        n: (v, fp(k) / mesh)
        for n, v, mesh in zip(LINKS, inert, arm["files"], strict=True)
    }
    joints = []
    for i, (xyz, rpy, axis, lo, hi, _) in enumerate(arm["joints"]):
        joints.append((LINKS[i], LINKS[i + 1], xyz, rpy, axis, lo, hi, effort[i]))
    tool = ET.parse(URDF)
    for n in TOOL:
        body_data[n] = (
            inertial(tool.find(f'link[@name="{n}"]')),
            URDF.parent / "meshes" / (n + ".STL"),
        )
    for n in ["joint6_to_gripper_base", "joint7", "joint8"]:
        j = tool.find(f'joint[@name="{n}"]')
        limit = j.find("limit")
        xyz, rpy = [
            np.fromstring(j.find("origin").get(f), sep=" ") for f in ["xyz", "rpy"]
        ]
        move = (
            (None, None, None, None)
            if limit is None
            else (
                np.fromstring(j.find("axis").get("xyz"), sep=" "),
                float(limit.get("lower")),
                float(limit.get("upper")),
                c["force_per_pad_N"],
            )
        )
        joints.append(
            (j.find("parent").get("link"), j.find("child").get("link"), xyz, rpy, *move)
        )
    return body_data, joints


class PlanningError(ValueError):
    """No command sequence met the requested pose and constraints."""


def commands(c):
    """Recompute IK for the specific arm. Only the planner result is reused."""
    validate(c)
    arm = arm_for(c)
    k = c.get("arm", "piper")
    result = screen(k, c, arm=arm, precise=True)
    if not result["ok"]:
        suffix = (
            "。请检查 J5 限位、底座或料盘位置"
            if k == "piper"
            else "。请复核工位或关节约束"
        )
        raise PlanningError(result["reason"] + suffix)
    gap = c["open_mm"] / 2000
    closed = max(0.001, c["shell_mm"][1] / 2000 - (c["force_per_pad_N"] + 0.25) / KP[6])
    last = gap
    widths = []
    for idx, (_, dt) in enumerate(STAGES):
        target = closed if 2 <= idx <= 5 else gap
        u = np.linspace(0, 1, round(dt * HZ) + 1)[int(idx > 0) :]
        widths.extend(last + (target - last) * u**3 * (10 + u * (-15 + 6 * u)))
        last = target
    jaw = np.asarray(widths)
    if c.get("count", 1) > 1:
        from stations import RETURN

        tail = np.r_[np.full(round(RETURN * HZ), gap), jaw[1:]]
        jaw = np.r_[jaw, np.tile(tail, c["count"] - 1)]
    return np.c_[result["q"], jaw, -jaw]
