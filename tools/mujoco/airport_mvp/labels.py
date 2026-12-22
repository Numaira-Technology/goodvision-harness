"""Label when each staged event is visible to the robot camera.

For every frame, key points on each event person (both ends and the middle
of every limb capsule, the centre of every other geom) are projected into the
camera image. A point inside the image counts as visible when a ray from the
camera (`mj_ray`) hits that person before anything else. Rays need no OpenGL,
so this runs on headless machines; the box is the hull of the visible key
points, an approximation of the person's pixel box.

An event is visible in a frame when at least MIN_VISIBLE_FRACTION of its
people's key points are visible and the longer side of their box is at least
MIN_BOX_PX; a person lying on the floor is wide rather than tall.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import mujoco
import numpy as np

MIN_VISIBLE_FRACTION = 0.3
MIN_BOX_PX = 24
NEAR_M = 0.05


def _geom_points(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> list:
    centre = data.geom_xpos[geom]
    axes = data.geom_xmat[geom].reshape(3, 3)
    size = model.geom_size[geom]
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        half = axes[:, 2] * size[1]
        return [centre - half, centre, centre + half]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        longest = int(np.argmax(size))
        half = axes[:, longest] * size[longest] * 0.9
        return [centre - half, centre, centre + half]
    return [centre.copy()]


class EventLabeler:
    """Accumulates per-frame visibility of events for one camera."""

    def __init__(
        self,
        model: mujoco.MjModel,
        events: list[dict],
        width: int,
        height: int,
        camera: str = "front",
    ) -> None:
        self.model = model
        self.events = events
        self.width, self.height = width, height
        self.camera = model.camera(camera).id
        fovy = math.radians(model.cam_fovy[self.camera])
        self.focal = (height / 2) / math.tan(fovy / 2)
        self.geoms: dict[str, set[int]] = {}
        self.knife: dict[str, set[int]] = {}
        for event in events:
            for name in event["actors"]:
                root = model.body(name).id
                owned = {
                    g
                    for g in range(model.ngeom)
                    if model.body_rootid[model.geom_bodyid[g]] == root
                }
                self.geoms[name] = owned
                self.knife[name] = {
                    g for g in owned if "_knife_" in (model.geom(g).name or "")
                }
        self.rows: list[dict] = []
        self._hit = np.zeros(1, dtype=np.int32)

    def _project(self, data: mujoco.MjData, point: np.ndarray):
        origin = data.cam_xpos[self.camera]
        rotation = data.cam_xmat[self.camera].reshape(3, 3)
        local = rotation.T @ (point - origin)
        depth = -local[2]  # MuJoCo cameras look along their -Z axis
        if depth < NEAR_M:
            return None
        u = self.width / 2 + self.focal * local[0] / depth
        v = self.height / 2 - self.focal * local[1] / depth
        if not (0 <= u < self.width and 0 <= v < self.height):
            return None
        return u, v

    def _visible(self, data: mujoco.MjData, point: np.ndarray, owned: set) -> bool:
        origin = data.cam_xpos[self.camera]
        mujoco.mj_ray(self.model, data, origin, point - origin, None, 1, -1, self._hit)
        return int(self._hit[0]) in owned

    def frame(self, data: mujoco.MjData, t: float) -> None:
        """Record visibility at time t; data must already be forwarded."""
        for index, event in enumerate(self.events):
            if not event["start_s"] <= t <= event["end_s"]:
                continue
            total = seen = knife_total = knife_seen = 0
            pixels = []
            for name in event["actors"]:
                owned = self.geoms[name]
                for geom in sorted(owned):
                    is_knife = geom in self.knife[name]
                    for point in _geom_points(self.model, data, geom):
                        total += 1
                        knife_total += is_knife
                        pixel = self._project(data, point)
                        if pixel is None or not self._visible(data, point, owned):
                            continue
                        seen += 1
                        knife_seen += is_knife
                        pixels.append(pixel)
            fraction = seen / total
            box = None
            if pixels:
                us, vs = zip(*pixels, strict=True)
                box = [round(min(us)), round(min(vs)), round(max(us)), round(max(vs))]
            visible = (
                fraction >= MIN_VISIBLE_FRACTION
                and box is not None
                and max(box[2] - box[0], box[3] - box[1]) >= MIN_BOX_PX
            )
            self.rows.append(
                {
                    "t_s": round(t, 3),
                    "event": index,
                    "type": event["type"],
                    "visible_fraction": round(fraction, 3),
                    "knife_fraction": (
                        round(knife_seen / knife_total, 3) if knife_total else None
                    ),
                    "box_px": box,
                    "visible": visible,
                }
            )

    def summary(self, fps: float) -> list[dict]:
        """Each event with its visible intervals, merged frame by frame."""
        step = 1.0 / fps
        result = []
        for index, event in enumerate(self.events):
            times = [
                r["t_s"] for r in self.rows if r["event"] == index and r["visible"]
            ]
            intervals: list[list[float]] = []
            for t in times:
                if intervals and t - intervals[-1][1] <= step * 1.5:
                    intervals[-1][1] = t
                else:
                    intervals.append([t, t])
            knife = [
                r["knife_fraction"]
                for r in self.rows
                if r["event"] == index and r["visible"] and r["knife_fraction"]
            ]
            result.append(
                {
                    **event,
                    "visible_intervals_s": intervals,
                    "visible_s": round(len(times) * step, 2),
                    "first_visible_s": times[0] if times else None,
                    "knife_visible_s": round(len(knife) * step, 2)
                    if event["type"] == "weapon"
                    else None,
                }
            )
        return result

    def write(self, out: Path, fps: float) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        with (out / "event-visibility.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "t_s",
                    "event",
                    "type",
                    "visible_fraction",
                    "knife_fraction",
                    "box_x0",
                    "box_y0",
                    "box_x1",
                    "box_y1",
                    "visible",
                ]
            )
            for r in self.rows:
                box = r["box_px"] or ["", "", "", ""]
                knife = "" if r["knife_fraction"] is None else r["knife_fraction"]
                writer.writerow(
                    [
                        r["t_s"],
                        r["event"],
                        r["type"],
                        r["visible_fraction"],
                        knife,
                        *box,
                        int(r["visible"]),
                    ]
                )
        labels = {
            "camera": self.model.camera(self.camera).name,
            "fps": fps,
            "resolution": [self.width, self.height],
            "min_visible_fraction": MIN_VISIBLE_FRACTION,
            "min_box_px": MIN_BOX_PX,
            "events": self.summary(fps),
        }
        (out / "labels.json").write_text(
            json.dumps(labels, indent=2) + "\n", encoding="utf-8"
        )
        return labels
