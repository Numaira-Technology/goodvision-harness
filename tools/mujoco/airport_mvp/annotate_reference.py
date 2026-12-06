"""Label reference views' elements with SAM 2 from box and point prompts.

references/<scene>/sam_prompts.json gives, per view, a list of
[class, box, foreground points, background points]. SAM 2 segments each;
classes are painted in their order in views.json, later over earlier, so
small elements win over the ceiling and floor behind them. `exclude`
(people, the watermark) is its box, not a mask.

A mask is clipped to its box widened by MARGIN_PX. When more of it than
MAX_CUT_FRACTION lies outside, the box was drawn too small and the element
would be cut short: that stops the run, naming the box, instead of cropping
silently (2026-12-06: columns cut at the boxes' ends, a tree column's
branches cut off).

Needs torch and SAM 2 (Apache-2.0), the `reference` extra, and the
checkpoint sam2.1_hiera_small.pt from Meta's SAM 2 release:

    python tools/mujoco/airport_mvp/annotate_reference.py \\
        --frames outputs/mujoco/reference/xiangan_t1 --checkpoint sam2.1_hiera_small.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import reference_views
from PIL import Image

MARGIN_PX = 40
MAX_CUT_FRACTION = 0.02
CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"


def clip_to_box(mask: np.ndarray, box: list[int], where: str) -> np.ndarray:
    x0, y0, x1, y1 = box
    keep = np.zeros_like(mask)
    keep[
        max(0, y0 - MARGIN_PX) : y1 + MARGIN_PX, max(0, x0 - MARGIN_PX) : x1 + MARGIN_PX
    ] = True
    cut = int((mask & ~keep).sum())
    if cut > MAX_CUT_FRACTION * max(int(mask.sum()), 1):
        raise ValueError(
            f"{where} box {box}: the mask runs {cut} px past the box; widen the box "
            f"in sam_prompts.json or add background points"
        )
    return mask & keep


def annotate(scene: str, frames: Path, checkpoint: Path, out: Path) -> None:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    doc = reference_views.load(scene)
    prompts = json.loads((doc["folder"] / "sam_prompts.json").read_text())
    order = {name: i for i, name in enumerate(doc["classes"])}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    predictor = SAM2ImagePredictor(build_sam2(CONFIG, str(checkpoint), device=device))
    out.mkdir(parents=True, exist_ok=True)
    for view, items in prompts["frames"].items():
        image = np.asarray(Image.open(frames / f"{view}.png").convert("RGB"))
        predictor.set_image(image)
        label = np.zeros(image.shape[:2], np.uint8)
        for cls, box, positive, negative in sorted(
            items, key=lambda item: order[item[0]]
        ):
            if cls == "exclude":
                mask = np.zeros_like(label, dtype=bool)
                x0, y0, x1, y1 = box
                mask[y0:y1, x0:x1] = True
            else:
                points = positive + negative
                kwargs = {"box": np.array(box, np.float32), "multimask_output": False}
                if points:
                    kwargs["point_coords"] = np.array(points, np.float32)
                    kwargs["point_labels"] = np.array(
                        [1] * len(positive) + [0] * len(negative)
                    )
                masks, _, _ = predictor.predict(**kwargs)
                mask = clip_to_box(masks[0].astype(bool), box, f"{view} {cls}")
            label[mask] = order[cls]
        Image.fromarray(label).save(out / f"{view}.png")
        print(
            view,
            {
                c: round(float((label == i).mean()), 3)
                for i, c in enumerate(doc["classes"])
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", default="xiangan-t1")
    parser.add_argument(
        "--frames", type=Path, required=True, help="reference_views.py --out"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, help="label folder; default the frames folder"
    )
    args = parser.parse_args()
    annotate(args.scene, args.frames, args.checkpoint, args.out or args.frames)


if __name__ == "__main__":
    main()
