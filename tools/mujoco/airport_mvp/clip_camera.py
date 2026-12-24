"""The camera of every frame of a clip, in one file beside the frames.

The render, the 2D joints and the floor's reflection all have to agree on it. A
camera on a walking robot also rolls, so a target point no longer describes it.
Metres in the hall, pixels from the top left, depth along the optical axis as in
Cycles' Depth pass. Needs only numpy.
"""

import json
import math
from typing import NamedTuple

import numpy as np

NAME = "camera.json"
# The Go1's camera as passenger_queue.py --film shows it.
ROBOT_FOVY, ROBOT_SIZE = 90.0, (1280, 720)


class Camera(NamedTuple):
    eye: np.ndarray
    axes: np.ndarray  # Rows: right, down and ahead in the hall.
    fovy: float  # Degrees.
    size: tuple  # Width and height.

    @property
    def focal(self):
        return self.size[1] / 2 / math.tan(math.radians(self.fovy) / 2)

    def project(self, points):
        """Pixel x and y, and depth, per point. Behind the camera depth is < 0."""
        x, y, z = self.axes @ (np.asarray(points, float) - self.eye).T
        w, h = self.size
        return np.stack(
            [w / 2 + self.focal * x / z, h / 2 + self.focal * y / z, z], axis=1
        )

    def wider(self):
        """The same view, with half a picture more on every side."""
        tall = 2 * math.tan(math.radians(self.fovy) / 2)
        w, h = self.size
        fovy = math.degrees(2 * math.atan(tall))
        return self._replace(fovy=fovy, size=(2 * w, 2 * h))

    def rays(self):
        """Per pixel, the step in metres for one metre of depth."""
        w, h = self.size
        x, y = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        steps = np.stack([x / self.focal, y / self.focal, np.ones_like(x)], axis=-1)
        return steps @ self.axes


def look_at(eye, target, fovy, size):
    """A level camera."""
    eye = np.asarray(eye, float)
    ahead = np.asarray(target, float) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, (0, 0, 1))
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(ahead, right), ahead])
    return Camera(eye, axes, float(fovy), tuple(size))


def mounted(position, quat, fovy, size):
    """The camera on a mount from camera_track: +X ahead, +Z up."""
    from passenger_queue import mount_to_camera

    axes = mount_to_camera(quat).T * np.array([[1], [-1], [-1]])
    return Camera(np.asarray(position, float), axes, float(fovy), tuple(size))


def ride(poses, since, count, fps, end, course):
    """`count` recorded mount poses from time `since`, moved to another place.

    They move as one rigid piece about the vertical, so the bob, pitch, roll and
    speed stay the robot's own. The last one stands on `end`, and the straight
    line from the first to the last runs along `course`, degrees from +X.
    """
    times = np.array([p[0] for p in poses])
    at = since + np.arange(count) / fps
    if at[0] < times[0] or at[-1] > times[-1]:
        raise ValueError(f"The trace covers {times[0]:.2f} to {times[-1]:.2f} s")
    # The nearest row can be 10 ms off, a jitter of 12 mm at walking speed.
    after = np.clip(np.searchsorted(times, at), 1, len(times) - 1)
    u = ((at - times[after - 1]) / (times[after] - times[after - 1]))[:, None]
    where, turn = (np.array([p[k] for p in poses]) for k in (1, 2))
    where = (1 - u) * where[after - 1] + u * where[after]
    a, b = turn[after - 1], turn[after]
    b = b * np.where((a * b).sum(axis=1) < 0, -1, 1)[:, None]
    turn = (1 - u) * a + u * b
    turn /= np.linalg.norm(turn, axis=1)[:, None]
    dx, dy = (where[-1] - where[0])[:2]
    yaw = math.radians(course) - math.atan2(dy, dx)
    c, s = math.cos(yaw), math.sin(yaw)
    spun = (where[:, :2] - where[-1, :2]) @ np.array([[c, s], [-s, c]])
    where = np.column_stack([spun + np.asarray(end, float), where[:, 2]])
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    w, x, y, z = turn.T
    turn = np.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], 1)
    return where, turn


def save(folder, cameras, fps):
    first = cameras[0]
    data = {
        "size": first.size,
        "fovy": first.fovy,
        "fps": fps,
        "axes": "rows: right, down, ahead",
        "frames": {
            f"{i:04d}": {"eye": c.eye.tolist(), "axes": c.axes.tolist()}
            for i, c in enumerate(cameras)
        },
    }
    (folder / NAME).write_text(json.dumps(data), encoding="utf-8")


def load(folder):
    """The cameras of a clip, by frame name."""
    data = json.loads((folder / NAME).read_text(encoding="utf-8"))
    out = {}
    for name, frame in data["frames"].items():
        axes = np.array(frame["axes"])
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6):
            raise ValueError(f"Frame {name} has a camera that is not a rotation")
        eye = np.array(frame["eye"])
        out[name] = Camera(eye, axes, data["fovy"], tuple(data["size"]))
    return out
