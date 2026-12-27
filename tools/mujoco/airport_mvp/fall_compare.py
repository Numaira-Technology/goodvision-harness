"""Time a fall in a video, or in the keyed performances of PR 149.

    uv run --no-project --python 3.12 --with rtmlib --with onnxruntime \
        --with opencv-python-headless --with numpy \
        python fall_compare.py pose IN.mp4 OUT.npz
    ... python fall_compare.py video OUT.npz ...
    ... python fall_compare.py keys AIRPORT_MVP_OF_PR_149 TRACK.csv ...

Only durations compare between the two: a video has no metric scale, and hips
in the image also move with perspective when the person falls toward the camera.
Check the video by eye as well. A person who enters mid-fall gives a duration
that is far too short.
"""

import sys
from pathlib import Path

import numpy as np

HIPS = slice(11, 13)  # COCO keypoints
# Assumed shoe corners from the ankle joint: toe, ball, heel. An ankle rises
# 10 cm on tiptoe, so its height alone does not say that the foot left the floor.
SOLE = ((0.16, 0, -0.09), (0.12, 0, -0.09), (-0.06, 0, -0.09))


def pose(source, out):
    import cv2
    from rtmlib import Body

    body = Body(mode="balanced", backend="onnxruntime", device="cpu")
    video = cv2.VideoCapture(source)
    step = max(1, round(video.get(cv2.CAP_PROP_FPS) / 15))
    times, people, last, i = [], [], None, 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if i % step == 0:
            points, scores = body(frame)
            if len(points):
                hips = points[:, HIPS].mean(1)
                if last is None:
                    size = np.ptp(points, axis=1).sum(1) * scores.mean(1)
                    j = int(np.argmax(size))
                else:
                    j = int(np.argmin(np.linalg.norm(hips - last, axis=1)))
                last = hips[j]
                people.append(np.c_[points[j], scores[j]])
                times.append(video.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        i += 1
    np.savez(out, t=np.array(times), k=np.array(people))


def descent(t, down):
    """Start and end of the 10-90 % drop. `down` grows toward the floor."""
    t, down = np.asarray(t, float), np.asarray(down, float)
    smooth = np.convolve(np.pad(down, 1, "edge"), [1 / 3] * 3, "valid")
    gain = np.interp(t + 0.4, t, smooth) - smooth
    fast = int(np.argmax(np.where(t < t[-1] - 0.5, gain, 0)))
    before = np.median(smooth[(t >= t[fast] - 0.8) & (t <= t[fast] - 0.3)])
    after = np.median(smooth[(t > t[fast] + 1.2) & (t < t[fast] + 2.5)])
    done = (smooth - before) / (after - before)
    end = fast + int(np.argmax(done[fast:] > 0.9))
    start = end - int(np.argmax(done[end::-1] < 0.1))
    return t[start], t[end]


def _matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def heights(rig, row):
    """Pelvis, the lowest point of either shoe, the lower knee and wrist."""
    at, turn = {}, {}
    joints = row[3:].reshape(-1, 4)
    for i, (path, offset) in enumerate(rig):
        *_, parent, name = ("", *path.split("/"))
        if i == 0:
            at[name], turn[name] = row[:3] + offset, np.eye(3)
        else:
            at[name] = at[parent] + turn[parent] @ np.array(offset)
            turn[name] = turn[parent] @ _matrix(joints[i - 1])
    feet = ("ankle_l", "ankle_r")
    sole = min((at[a] + turn[a] @ np.array(o))[2] for a in feet for o in SOLE)
    low = [min(at[n + s][2] for s in "lr") for n in ("shin_", "wrist_")]
    return at["pelvis"][2], sole, *low


def keys(rig, track):
    data = np.loadtxt(track, delimiter=",", skiprows=1)
    times, rows = data[:, 0] / 1000, data[:, 1:] / 10000
    t = np.arange(times[0], times[-1], 1 / 60)
    rows = np.stack([np.interp(t, times, x) for x in rows.T], axis=1)
    return t, *np.array([heights(rig, r) for r in rows]).T


def main(command, *args):
    if command == "pose":
        pose(*args)
    elif command == "video":
        for name in args:
            data = np.load(name)
            a, b = descent(data["t"], data["k"][:, HIPS, 1].mean(1))
            print(f"{Path(name).stem}: {b - a:.2f} s ({a:.2f} to {b:.2f})")
    elif command == "keys":
        sys.path.insert(0, args[0])
        from travelers.motion import RIG

        for name in args[1:]:
            t, pelvis, sole, knee, wrist = keys(RIG, name)
            a, b = descent(t, -pelvis)
            # Joint centres: a knee or wrist this low rests on the floor.
            standing = (t >= 0) & (np.cumsum((knee < 0.12) | (wrist < 0.08)) == 0)
            print(
                f"{Path(name).stem}: {b - a:.2f} s ({a:.2f} to {b:.2f}), "
                f"shoes at most {sole[standing].max():.3f} m up until knee or hand"
            )
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
