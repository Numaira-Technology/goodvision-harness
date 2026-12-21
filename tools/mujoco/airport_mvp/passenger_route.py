"""Build a shared 30 s Go1 camera recording along the F island queue."""

import argparse
import json
import math
from pathlib import Path

import fetch_textures
import numpy as np
import record_world
import scenario
import world
from layouts.xiangan_t1 import SCENE
from pxr import UsdGeom


def east_walk(layout):
    parts = {obj["name"]: obj for obj in layout["objects"]}
    x, y, _ = parts["island_5_post_e_0_0"]["pos"]
    # Leave the waiting area to the left of the robot. The mast looks
    # slightly up so approaching travellers stay in frame at short range.
    start = (x + 1.85, y - 17.35)
    return dict(
        camera_height_m=0.66,
        camera_pitch_deg=-4.5,
        speed_m_s=1.0,
        waypoints=scenario._timed([start, (start[0], start[1] + 30)], 1.0, 1.5),
    )


def camera_samples(stage, times):
    times = np.asarray(times, dtype=float)
    available = world.camera_times(stage)
    if (
        not available
        or times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or times.min() < available[0]
        or times.max() > available[-1]
    ):
        raise ValueError("Choose camera times inside the recorded Go1 walk")
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/Robot/front"))
    lens = camera.GetCamera()
    if camera.GetPrim().GetAttribute(
        "goodvision:lens:model"
    ).Get() != "pinhole" or not math.isclose(
        lens.horizontalAperture / lens.verticalAperture, 16 / 9, rel_tol=1e-5
    ):
        raise ValueError("Replay requires the 16:9 pinhole front camera")
    fovy = math.degrees(2 * math.atan(lens.verticalAperture / (2 * lens.focalLength)))
    # USD uses row vectors. Three and Blender multiply column vectors.
    poses = np.stack(
        [np.array(camera.ComputeLocalToWorldTransform(world.code(t))).T for t in times]
    )
    return poses, fovy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("outputs/mujoco/assets"))
    args = parser.parse_args()
    if (args.folder / "layout.json").exists():
        parser.error("Choose a new build directory, not an existing scenario")
    scenario.generate(
        args.folder,
        scene=SCENE,
        events=(),
        max_seconds=30,
        t1_profile=Path(__file__).parent / "profiles/xiangan_departure.json",
    )
    route = east_walk(json.loads((args.folder / "layout.json").read_text()))
    (args.folder / "route.json").write_text(json.dumps(route, indent=2) + "\n")
    record_world.record(
        args.folder,
        go1=args.assets / "go1",
        screens=args.assets / "screens",
        floor_textures=fetch_textures.fetch(args.assets / "textures"),
        with_people=False,
        bake_light=True,
    )


if __name__ == "__main__":
    main()
