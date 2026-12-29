"""Read Go1 takes from T1-motion.zip (NumPy and MuJoCo, no renderer required).

    python replay.py T1-motion.zip --group 17 --time-drop
    python replay.py T1-motion.zip --take skid_0 skid_17
    python replay.py T1-motion.zip --list

Only time a selected, single descent with a standing lead-in and visible bottom.
A drop can be intentional. This is not an event classifier.
"""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

# Dec 28 team bundle, kept outside git. Validate it before loading any scene.
BUNDLE = "https://drive.google.com/file/d/1G0AWgAaZwGzLdsxCvcWctqb6R3UgHE5D/view"
SHA256 = "8bc1c9a2da52975b55c53ebeed980faa86e0c6c9272d4c341f0bf27496320e75"


def descent(t, down):
    """Wei's 10-90% convention, measured before recovery. Down increases floorward.

    Supply one continuous, preselected action. Include at least 0.2 s upright
    and stop before a second action. For a camera track use the hip midpoint
    in image y (positive down). For a 3D pelvis use negative world height.
    """
    t, down = np.asarray(t, float), np.asarray(down, float)
    if t.ndim != 1 or t.shape != down.shape or len(t) < 6:
        raise ValueError("need at least six paired samples")
    if not np.isfinite([t, down]).all():
        raise ValueError("need paired finite samples")
    dt = np.diff(t)
    if dt.min() <= 0 or dt.max() > 2.5 * np.median(dt):
        raise ValueError("broken or non-monotone track")
    smooth = np.convolve(np.pad(down, 1, "edge"), [1 / 3] * 3, "valid")
    lead = t <= t[0] + 0.2
    if lead.sum() < 3:
        raise ValueError("insufficient upright samples")
    before = np.median(smooth[lead])
    # The lowest point of this single action, not the pose after recovery.
    drop = smooth - before
    depth = drop.max()
    if depth <= 3 * np.ptp(smooth[lead]):
        raise ValueError("no resolved low point")
    # A flat landing can drift by millimetres through the last sample.
    # Reject a moving cutoff unless the low pose settles or reverses.
    bottom = np.flatnonzero(drop >= 0.98 * depth)[0]
    if t[-1] - t[bottom] < 0.16 - 1e-9 and drop[-1] >= 0.98 * depth:
        raise ValueError("no resolved low point")
    fraction = drop[: bottom + 1] / depth
    end = np.flatnonzero(fraction > 0.9)[0]
    start = np.flatnonzero(fraction[:end] < 0.1)
    if not start.size or lead[start[-1]]:
        raise ValueError("missing upright lead-in")
    return t[start[-1]], t[end]


def frames(model):
    """Yield Go1 keyframes with companions and props, without stepping physics.

    The MjData buffer is reused. Copy arrays you need beyond the current frame.
    """
    import mujoco

    data = mujoco.MjData(model)
    for i in range(model.nkey):
        mujoco.mj_resetDataKeyframe(model, data, i)
        mujoco.mj_forward(model, data)
        yield data


def replay(archive, take):
    """Load one complete MuJoCo session by its exported name."""
    import mujoco

    paths = [p for p in archive.namelist() if p.endswith(f"/sessions/{take}.xml")]
    if len(paths) != 1:
        raise ValueError(f"unknown or ambiguous take {take!r}")
    return mujoco.MjModel.from_xml_string(archive.read(paths[0]).decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=BUNDLE)
    parser.add_argument("bundle", type=Path)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--list", action="store_true")
    which.add_argument("--group", type=int, choices=range(1, 23))
    which.add_argument("--take", nargs="+")
    parser.add_argument(
        "--time-drop", action="store_true", help="time one known descent"
    )
    args = parser.parse_args()
    raw = args.bundle.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        parser.error("expected the Dec 28 T1-motion.zip from " + BUNDLE)
    with ZipFile(io.BytesIO(raw)) as archive:
        index = archive.read("T1-motion/index.csv").decode("utf-8-sig")
        rows = csv.reader(io.StringIO(index))
        next(rows)
        pairs = {}
        for group, _, _, _, _, _, xml, _ in rows:
            pairs.setdefault(group, []).append(Path(xml).stem)
        if args.list:
            for group, names in pairs.items():
                print(group, *names)
            return
        for name in args.take or pairs[str(args.group)]:
            model = replay(archive, name)
            pelvis = next(
                i for i in range(model.nbody) if model.body(i).name.endswith("__pelvis")
            )
            height = np.array([d.xpos[pelvis, 2] for d in frames(model)])
            line = f"{name}: {model.nkey} frames, camera {model.camera(0).name}"
            if args.time_drop:
                try:
                    start, end = descent(model.key_time, -height)
                except ValueError as exc:
                    line += f", unavailable ({exc})"
                else:
                    line += f", {start:.3f} to {end:.3f} s ({end - start:.3f} s)"
            print(line)


if __name__ == "__main__":
    main()
