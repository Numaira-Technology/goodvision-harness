"""Prepare the skinned and surface-only cast for both patrol renderers."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from motion_study import WEB, character, three_archive, three_script

PORTRAITS = ("chinese-woman-in-casual-clothes", "realistic-young-asian-man")


def standing(surface, template, female):
    # The GLBs join sleeves to torso and fingers to palms. Keep these two
    # models in standing roles until the limbs can be separated at the seams.
    with np.load(surface) as payload:
        xyz, tri, uv = (payload[key] for key in ("xyz", "tri", "uv"))
    height = float(xyz[:, 2].max())
    x, _y, z = xyz.T / height
    bones = template["bones"]
    spine = ["Pelvis", "Spine", "Spine1", "Spine2", "Neck"]
    anchors = np.array([0.37, 0.55, 0.675, 0.77, 0.856])
    # Keep the long lock lying over the sweater with the shoulder.
    blend = z.copy()
    if female:
        blend -= (
            np.clip((np.abs(x) - 0.034) / 0.035, 0, 1)
            * np.clip((0.884 - z) / 0.09, 0, 1)
            * 0.034
        )
    w = np.zeros((len(z), 4))
    joints = np.zeros_like(w, dtype=int)
    idx = np.clip(np.searchsorted(anchors, blend) - 1, 0, len(spine) - 2)
    u = np.clip((blend - anchors[idx]) / (anchors[idx + 1] - anchors[idx]), 0, 1)
    w[:, 1] = u * u * (3 - 2 * u)
    w[:, 0] = 1 - w[:, 1]
    ids = np.array([bones.index(key) for key in spine])
    joints[:, 0] = ids[idx]
    joints[:, 1] = ids[idx + 1]
    rest = np.asarray(template["poses"][0])[:, :3].copy() * height / 1.76
    for k, pivot in zip(ids, [0.505, 0.58, 0.659, 0.75, 0.831], strict=True):
        rest[k] = [0, 0.026, height * pivot]
    neutral = np.column_stack(
        [rest, np.zeros((len(rest), 3)), np.ones(len(rest))]
    ).tolist()
    encoded = base64.b64encode(surface.with_suffix(".png").read_bytes()).decode()
    return dict(
        bones=bones,
        parents=template["parents"],
        tri=tri.tolist(),
        bind_xyz=xyz.round(7).tolist(),
        rest=rest.tolist(),
        joints=joints.tolist(),
        weights=w.round(7).tolist(),
        poses=[neutral, neutral],
        distance=[0, 0],
        phones=[],
        handle=None,
        uv=uv.reshape(-1, 2).round(7).tolist(),
        sizes=[3 * len(tri)],
        order=list(range(len(tri))),
        textures=["data:image/png;base64," + encoded],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clips", type=Path)
    ap.add_argument("surfaces", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    cast = {p.stem: character(p) for p in sorted(args.clips.glob("*.npz"))}
    for i, (name, base) in enumerate(zip(PORTRAITS, ("f07_idle", "m03"), strict=True)):
        cast[name] = standing(args.surfaces / (name + ".npz"), cast[base], i == 0)
    args.out.write_text(json.dumps(cast, separators=(",", ":"), allow_nan=False))
    if args.review:
        sample = {key: cast[key] for key in PORTRAITS}
        args.review.parent.mkdir(parents=True, exist_ok=True)
        gallery = {
            key: f"{key}-new.png"
            for key in ("pair", "side", "rear", "low", "woman", "man", "full", "patrol")
            if (args.review.parent / f"{key}-new.png").is_file()
        }
        if (args.review.parent / "pair-rocket.png").is_file():
            gallery["rocket"] = "pair-rocket.png"
        args.review.write_text(
            (WEB / "surface.html")
            .read_text()
            .replace("STILL_PAYLOAD", json.dumps(gallery))
            .replace("/* THREE */", three_script(three_archive()))
            .replace("CAST_PAYLOAD", json.dumps(sample, separators=(",", ":")))
            .replace("/* ANIMATION */", (WEB / "passenger.js").read_text())
        )


if __name__ == "__main__":
    main()
