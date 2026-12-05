"""Freeze YOLOE-26 text prompts into a model-bound embedding NPZ (offline step).

The detector worker and the detector benchmark load only this NPZ, so they never
need the CLIP text encoder. Building it does: the first ``set_classes`` call
installs ultralytics' ``clip`` package and downloads ``mobileclip2_b.ts``
(about 254 MB) into the current directory. Run it in a scratch directory, not
in the repository.

    python tools/yoloe_prompts.py --weights /models/yoloe-26s-seg.pt \
        --classes person bag knife bottle --output /models/prompts/bag-v1.npz

Writes ``<output>.npz`` plus ``<output>.json`` with the class list, weight and
NPZ SHA-256 and package versions. Pin the NPZ hash with DETECTOR_PROMPTS_SHA256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_classes(classes: list[str]) -> list[str]:
    cleaned = [name.strip() for name in classes]
    if not cleaned or any(not name for name in cleaned):
        raise ValueError("classes must be non-empty strings")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("classes must be unique")
    return cleaned


def build(weights: Path, classes: list[str], output: Path) -> dict:
    classes = validate_classes(classes)
    output = Path(output)
    if output.suffix.lower() != ".npz":
        raise ValueError("output must end in .npz")
    sidecar = output.with_suffix(".json")
    if output.exists() or sidecar.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    import torch
    import ultralytics
    from ultralytics import YOLOE

    if not callable(getattr(YOLOE, "save_prompt_embeddings", None)):
        raise RuntimeError("YOLOE prompt NPZ support requires ultralytics>=8.4.116")
    model = YOLOE(str(weights))
    model.set_classes(classes)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save_prompt_embeddings(output)
    record = {
        "schema": "yoloe-prompts-v1",
        "classes": classes,
        "weights": Path(weights).name,
        "weights_sha256": sha256_file(Path(weights)),
        "npz": output.name,
        "npz_sha256": sha256_file(output),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
    }
    sidecar.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.weights, args.classes, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
