"""Render one passenger through the four fixed F-island lenses.

Every candidate shares the light, lens, resolution and sample count, so a
difference between two panels comes from the person.

    blender -b F-phone.blend --python passenger_panel.py -- OUT [--scan FOLDER]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

VIEWS = ("full", "hall", "low", "rear")
SAMPLES = 16
SCALE = 0.75


def main():
    from mathutils import Vector
    from passenger_queue import setup_gpu
    from passenger_scan import replace_reader
    from passenger_views import TERMINAL_VIEWS, shot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scan", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = setup_gpu(SAMPLES)
    scene.frame_set(1)
    origin = scene.objects["Traveller"].matrix_world.translation.copy()
    if args.scan:
        replace_reader(args.scan.resolve())
    for key in VIEWS:
        eye, target, lens, w, h = TERMINAL_VIEWS[key]
        shot(
            scene,
            out / f"{key}.png",
            origin + Vector(eye),
            origin + Vector(target),
            lens,
            round(w * SCALE),
            round(h * SCALE),
        )


if __name__ == "__main__":
    main()
