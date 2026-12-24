"""The repaint's weights from ModelScope, checked against their sha256.

    python weights.py FOLDER

One connection gets 1 to 3 MB/s and some servers behind the address are far slower, so
a range that takes longer than a minute is asked for again from where it stopped.
"""

import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "https://www.modelscope.cn/models/"
STEP = 128 << 20
PATIENCE = 60
LORA = "lightx2v/Wan2.2-Distill-Loras"
GGUF = "QuantStack/Wan2.2-VACE-Fun-A14B-GGUF"
FILES = [
    (
        "89003385f8a9d53ba58fd6ede647fdc90292e8568a54683fcfe6db5556a31769",
        LORA,
        "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors",
        "wan22",
    ),
    (
        "4df7c206f3189472da2f92c0a42dcf308f04433d9c14302d08d56e99a3f51322",
        LORA,
        "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors",
        "wan22",
    ),
    (
        "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793",
        "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        "vae/diffusion_pytorch_model.safetensors",
        "model/vae",
    ),
    (
        "46584a1be3a01d50cfdb7b4e326d01f9a4ef9ddeb2a85b6df8bcd5f5f874916c",
        GGUF,
        "HighNoise/Wan2.2-VACE-Fun-A14B-high-noise-Q4_K_M.gguf",
        "wan22",
    ),
    (
        "efa88568f8a8fec0b7e3867db40b8c940b95bcfcf5543cf9fb8db8c5aca1dac2",
        GGUF,
        "LowNoise/Wan2.2-VACE-Fun-A14B-low-noise-Q4_K_M.gguf",
        "wan22",
    ),
]


def ask(url, first, last):
    headers = {"Range": f"bytes={first}-{last}", "User-Agent": "curl/8"}
    # Direct: a proxy would carry 24 GB for nothing.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(urllib.request.Request(url, headers=headers), timeout=20)


def ranges(size, step=STEP):
    return [(a, min(a + step, size) - 1) for a in range(0, size, step)]


def part(url, path, first, last):
    for _ in range(40):
        start = time.monotonic()
        try:
            with ask(url, first, last) as reply, path.open("r+b") as out:
                out.seek(first)
                while first <= last and (block := reply.read(1 << 20)):
                    out.write(block)
                    first += len(block)
                    if time.monotonic() - start > PATIENCE:
                        break
        except OSError:
            time.sleep(1)
        if first > last:
            return
    raise RuntimeError(f"{path.name} stopped at byte {first}")


def one(root, pool, sha, repo, name, folder):
    path = root / folder / Path(name).name
    done = path.with_suffix(".ok")
    if done.exists():
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HOST}{repo}/resolve/master/{name}"
    with ask(url, 0, 0) as reply:
        size = int(reply.headers["Content-Range"].split("/")[1])
    with path.open("wb") as out:
        out.truncate(size)
    list(pool.map(lambda r: part(url, path, *r), ranges(size)))
    with path.open("rb") as data:
        good = hashlib.file_digest(data, "sha256").hexdigest() == sha
    print("OK" if good else "BAD", path.name, f"{size / 1e9:.1f} GB", flush=True)
    if good:
        done.touch()
    return good


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        good = [one(Path(sys.argv[1]), pool, *entry) for entry in FILES]
    sys.exit(0 if all(good) else "A file does not match its sha256")
