"""Extract only the verified, version-pinned serial chains and mesh references."""

import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

here = Path(__file__).resolve().parent
assets = here / "models"
models = {
    "piper": (
        "松灵 PiPER",
        "agilexrobotics/piper_ros",
        "ac41fcbcdda598f01b51cf6175ed9a24d0dacadc",
        "src/piper_description/urdf/piper_description.urdf",
    ),
    "elite": (
        "艾利特 CS66",
        "EliteRobots/Elite_Robots_CS_ROS2_Description",
        "bb8ca600424c5b47e3e41d93d92e320506305f98",
        "config/cs66/default_kinematics.yaml",
    ),
    "jaka": (
        "节卡 Zu 5",
        "JAKARobotics/jaka_ros2",
        "8b68a93c2761cf513ff7192ca8ac052c25262cac",
        "src/jaka_description/urdf/jaka_zu5.urdf",
    ),
    "aubo": (
        "遨博 iS7",
        "AuboRobot/aubo_description",
        "47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1",
        "urdf/aubo_iS7.urdf",
    ),
    "cs612": (
        "艾利特 CS612(近似 CS612F)",
        "EliteRobots/Elite_Robots_CS_ROS2_Description",
        "bb8ca600424c5b47e3e41d93d92e320506305f98",
        "config/cs612/default_kinematics.yaml",
    ),
}


def fp(i):
    return (
        here.parent / "assets"
        if i == "piper"
        else assets / ("elite" if i == "cs612" else i)
    )


def extract(i):
    name, repo, sha, path = models[i]
    root = fp(i)
    lines = []
    if i in ("elite", "cs612"):
        series = "cs612" if i == "cs612" else "cs66"
        # Six local Z axes, with identity flange alignment.
        joints = [
            j
            for j in ET.parse(root / "urdf/cs_macro.xacro").findall(".//joint")
            if j.get("type") == "revolute"
        ]
        assert len(joints) == 6 and all(
            j.find("axis").get("xyz") == "0 0 1" for j in joints
        )

        def values(p, keys):
            text = (root / p).read_text(encoding="utf-8")
            return [
                [
                    float(n)
                    for n in re.findall(
                        "^    " + key + r":\s+(?:!degrees\s+)?([-0-9.]+)",
                        text,
                        flags=re.M,
                    )
                ]
                for key in keys
            ]

        geom = values(path, ("x", "y", "z", "roll", "pitch", "yaw"))
        bounds = values(
            f"config/{series}/joint_limits.yaml",
            ("min_position", "max_position", "max_velocity"),
        )
        assert all(len(col) == 6 for col in geom + bounds)
        assert (root / f"config/{series}/joint_limits.yaml").read_text(
            encoding="utf-8"
        ).count("!degrees") == 18
        for n in range(6):
            row = [col[n] for col in geom]
            lines.append(
                [row[:3], row[3:], [0, 0, 1], *[math.radians(col[n]) for col in bounds]]
            )
        files = [
            f"meshes/{series}/collision/" + v + ".stl"
            for v in [
                "base",
                "shoulder",
                "upperarm",
                "forearm",
                "wrist1",
                "wrist2",
                "wrist3",
            ]
        ]
    else:
        tree = ET.parse(root / ("piper_description.urdf" if i == "piper" else path))

        def vec(s):
            return [float(x) for x in s.split()]

        links = []
        for j in tree.findall("joint"):
            if j.get("type") != "revolute":
                continue
            parent = j.find("parent").get("link")
            if not links:
                links.append(parent)
            assert links[-1] == parent
            links.append(j.find("child").get("link"))
            o = j.find("origin")
            lines.append(
                [
                    vec(o.get("xyz")),
                    vec(o.get("rpy")),
                    vec(j.find("axis").get("xyz")),
                    *[
                        float(j.find("limit").get(k))
                        for k in ["lower", "upper", "velocity"]
                    ],
                ]
            )
        files = []
        for key in links:
            mesh = tree.find(f'link[@name="{key}"]/collision/geometry/mesh')
            filename = mesh.get("filename").split("/meshes/")[1]
            files.append(
                ("src/jaka_description/" if i == "jaka" else "") + "meshes/" + filename
            )
    assert len(lines) == 6
    # Conservative intersection with the second primary source where limits differ.
    if i == "aubo":
        lines[2][3:5] = [-math.radians(162), math.radians(162)]
        for n, limit in enumerate([223] * 3 + [237] * 3):
            lines[n][5] = min(lines[n][5], math.radians(limit))
    if i == "elite":
        for n, limit in enumerate([150, 150, 180, 230, 230, 230]):
            lines[n][5] = min(lines[n][5], math.radians(limit))
    if i == "piper":
        lines[4][5] = min(lines[4][5], math.radians(225))
    return dict(
        name=name,
        url=f"https://github.com/{repo}/blob/{sha}/{path}",
        joints=lines,
        files=files,
    )


def verify():
    for row in json.loads((here / "checksums.json").read_text(encoding="utf-8")):
        file = fp(row["id"]) / row["file"]
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("源文件校验未通过 " + str(file))


if __name__ == "__main__":
    verify()
    for key in models:
        print(key, extract(key)["name"])
