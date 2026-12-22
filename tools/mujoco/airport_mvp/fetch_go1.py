"""Download the Unitree Go1 model and walking policy, pinned and checked.

The model comes from MuJoCo Menagerie (BSD-3-Clause, by Unitree) and the
feet-only variant, scene and ONNX joystick policy from MuJoCo Playground
(Apache-2.0, by Google DeepMind), each at a fixed commit. Every file is checked
against its SHA-256, so a changed upstream file stops the download instead of
changing the gait. The files stay out of the repository (about 11 MB).

    python tools/mujoco/airport_mvp/fetch_go1.py --out outputs/mujoco/assets/go1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

PLAYGROUND = "07cd7c56cfca1fe807072f8a0f2ca42bda1988d4"
MENAGERIE = "526cc497b73413ecd990200b926be9357c6e6b26"
_PG = (
    f"https://raw.githubusercontent.com/google-deepmind/mujoco_playground/{PLAYGROUND}"
)
_GO1 = f"{_PG}/rss2025/mujoco_playground/_src/locomotion/go1/xmls"
_MN = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{MENAGERIE}/unitree_go1"

# Served path -> (URL, SHA-256).
FILES = {
    "go1_mjx_feetonly.xml": (
        f"{_GO1}/go1_mjx_feetonly.xml",
        "c33da7ff33b33d305163b6b05fadde9430b8777ccf1db88fda2e58d9cfabf82a",
    ),
    "scene_mjx_feetonly_flat_terrain.xml": (
        f"{_GO1}/scene_mjx_feetonly_flat_terrain.xml",
        "f89261e90ff2e92b5fcaaecd94fa6d3850c9574c2fc698cd01bfc05140056ed0",
    ),
    "sensor_feet.xml": (
        f"{_GO1}/sensor_feet.xml",
        "75c4e09936f4bbc529f4c538485e493283359df7d1bf6678390a830bef9b5e13",
    ),
    "go1_policy.onnx": (
        f"{_PG}/rss2025/mujoco_playground/experimental/sim2sim/onnx/go1_policy.onnx",
        "386cde6a1eac679e2f2a313ade2b395d9f26905b151ee3b019c2c4163d49b6f2",
    ),
    "LICENSE-playground": (
        f"{_PG}/LICENSE",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ),
    "LICENSE-unitree-go1": (
        f"{_MN}/LICENSE",
        "2b794acf1e250f5545ae5a47d81e5685ea5488ce077d1087ed8be5f81e9ba5c0",
    ),
    "assets/calf.stl": (
        f"{_MN}/assets/calf.stl",
        "ad3685e132454fd64e4ca3e5089f0d812fb53958e95c14913a22e3193e9e9ed8",
    ),
    "assets/hip.stl": (
        f"{_MN}/assets/hip.stl",
        "b6599b9dd2751ebd87449203223f5683a6c235268b76fcc443e00e0d974a06c0",
    ),
    "assets/thigh.stl": (
        f"{_MN}/assets/thigh.stl",
        "bbf7c0a441323088c59276dbec8a32e708a1c61f42d30a6f6775176366ea23f8",
    ),
    "assets/thigh_mirror.stl": (
        f"{_MN}/assets/thigh_mirror.stl",
        "1a90b89de47a57cb12a2d703f6b008a6ace8a1890a381c27723296fd0d00b9d8",
    ),
    "assets/trunk.stl": (
        f"{_MN}/assets/trunk.stl",
        "051a57995dc6f892fc9bc53cd94e9a894f3dc209fd646e94d55d764150013970",
    ),
}
SCENE = "scene_mjx_feetonly_flat_terrain.xml"
POLICY = "go1_policy.onnx"


def _point_meshes_at_assets(xml: str) -> str:
    """Upstream paths assume both repositories side by side; use assets/."""
    xml = re.sub(r'meshdir="[^"]*"', 'meshdir="assets"', xml)
    return re.sub(r'file="[^"]*/assets/([a-z_]+\.stl)"', r'file="\1"', xml)


def is_complete(out: Path) -> bool:
    return (out / "SOURCE.json").exists()


def fetch(out: Path) -> Path:
    """Download every file into out unless already done; return out."""
    if is_complete(out):
        return out
    for name, (url, expected) in FILES.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
        actual = hashlib.sha256(body).hexdigest()
        if actual != expected:
            raise SystemExit(
                f"{url} has SHA-256 {actual}, expected {expected}. Upstream "
                "changed at a pinned commit; check the change, then update the "
                "hash in fetch_go1.py."
            )
        if name == "go1_mjx_feetonly.xml":
            body = _point_meshes_at_assets(body.decode()).encode()
        target.write_bytes(body)
    source = {
        "mujoco_playground": PLAYGROUND,
        "mujoco_menagerie": MENAGERIE,
        "licenses": {
            "model": "BSD-3-Clause (Unitree), LICENSE-unitree-go1",
            "policy and scene": "Apache-2.0 (Google DeepMind), LICENSE-playground",
        },
        "files": {name: url for name, (url, _) in FILES.items()},
    }
    (out / "SOURCE.json").write_text(
        json.dumps(source, indent=2) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("outputs/mujoco/assets/go1"))
    print(fetch(parser.parse_args().out))


if __name__ == "__main__":
    main()
