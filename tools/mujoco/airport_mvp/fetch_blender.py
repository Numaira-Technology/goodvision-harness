"""Download Blender, pinned and checked, for rendering the world with Cycles.

The official build from blender.org (GPL-2.0-or-later) is checked against the
SHA-256 blender.org publishes and unpacked under --out; nothing is installed
system-wide. About 340 MB on macOS (Apple Silicon) and 400 MB on Linux x64.

    python tools/mujoco/airport_mvp/fetch_blender.py --out outputs/mujoco/assets/blender
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "5.1.1"
_BASE = f"https://download.blender.org/release/Blender{VERSION.rsplit('.', 1)[0]}"
# (system, machine) -> (archive, SHA-256 from blender-<version>.sha256, binary)
BUILDS = {
    ("Darwin", "arm64"): (
        f"blender-{VERSION}-macos-arm64.dmg",
        "ff6219b3aaab4d9adf548b9a32b3b31764fe740b6c741d16660c5c0f4ffe9841",
        "Blender.app/Contents/MacOS/Blender",
    ),
    ("Linux", "x86_64"): (
        f"blender-{VERSION}-linux-x64.tar.xz",
        "6f9fff89fef154ef7974d1a1c4b916ab4bc1f5618bcb48d5befee1bd0a7c7f2a",
        f"blender-{VERSION}-linux-x64/blender",
    ),
}


def _build() -> tuple[str, str, str]:
    key = (platform.system(), platform.machine())
    if key not in BUILDS:
        raise SystemExit(
            f"no pinned Blender build for {key}; add one to fetch_blender.BUILDS "
            f"from {_BASE}/blender-{VERSION}.sha256"
        )
    return BUILDS[key]


def binary(out: Path) -> Path:
    return out / _build()[2]


def is_complete(out: Path) -> bool:
    return (out / "SOURCE.json").exists() and binary(out).exists()


def _download(url: str, sha256: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "sim-tool-fetch"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != sha256:
        raise SystemExit(
            f"{url} has SHA-256 {digest.hexdigest()}, expected {sha256}; "
            "check blender.org's checksum file before changing BUILDS"
        )


def _unpack_dmg(dmg: Path, out: Path) -> None:
    with tempfile.TemporaryDirectory() as mount:
        subprocess.run(
            ["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", mount, dmg],
            check=True,
            capture_output=True,
        )
        try:
            subprocess.run(
                ["ditto", f"{mount}/Blender.app", out / "Blender.app"], check=True
            )
        finally:
            subprocess.run(
                ["hdiutil", "detach", mount], check=True, capture_output=True
            )


def fetch(out: Path) -> Path:
    """Download and unpack Blender into out if missing; return its binary."""
    if is_complete(out):
        return binary(out)
    archive, sha256, _ = _build()
    url = f"{_BASE}/{archive}"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / archive
        print(f"downloading {url}", file=sys.stderr)
        _download(url, sha256, path)
        for stale in out.iterdir():
            shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
        if archive.endswith(".dmg"):
            _unpack_dmg(path, out)
        else:
            with tarfile.open(path) as tar:
                tar.extractall(out, filter="tar")
    (out / "SOURCE.json").write_text(
        json.dumps({"url": url, "sha256": sha256, "version": VERSION}, indent=2) + "\n"
    )
    return binary(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/mujoco/assets/blender")
    )
    print(fetch(parser.parse_args().out))


if __name__ == "__main__":
    main()
