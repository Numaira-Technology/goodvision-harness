"""Body joints in metres above the floor: solve.py TRACK.npz T0 DOWN OUT

From DOWN seconds on, the picture shows him lying: a hip and a knee are pulled
to the floor, which the landmarks alone leave a hand too high.

One bundle adjustment finds the joints of all frames, the bone lengths, the
stereo pair and the size of the person. The recording has no calibration. The
camera is read off the square floor tiles of the empty room.
Output axes: Z up, floor at 0, the camera looks along +Y.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

track, begin, down, out = sys.argv[1:]
data = np.load(track)
keep = data["t"] >= float(begin)
times, found = data["t"][keep], data["found"][keep]
wide, high = data["size"]
USED = [0, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, *range(23, 33)]
AT = {j: k for k, j in enumerate(USED)}
F, J = len(times), len(USED)
mid = np.nanmedian(found[:, :, :, USED], axis=2)
spread = np.nanmedian(np.abs(found[:, :, :, USED] - mid[:, :, None]), axis=2)
seen2, seen3, sure = mid[..., :2], mid[..., 2:5], mid[..., 5]
sigma2 = 6 + 2 * spread[..., :2].max(-1) + 15 * (1 - sure)
hips = [AT[23], AT[24]]
rel = seen3 - seen3[:, :, hips].mean(2, keepdims=True)
sigma3 = 0.08 + spread[..., 2:5].max(-1)
print("landmark spread between views, px", np.median(spread[..., :2]).round(1))

# Pairs of a left and a right bone share one length.
BONES = [
    [(11, 12)], [(23, 24)], [(11, 23), (12, 24)], [(11, 24), (12, 23)],
    [(11, 13), (12, 14)], [(13, 15), (14, 16)], [(23, 25), (24, 26)],
    [(25, 27), (26, 28)], [(27, 29), (28, 30)], [(29, 31), (30, 32)],
    [(27, 31), (28, 32)], [(15, 19), (16, 20)], [(15, 17), (16, 18)],
    [(17, 19), (18, 20)], [(7, 8)], [(0, 7), (0, 8)],
]  # fmt: skip
pairs = np.array([(AT[a], AT[b]) for g in BONES for a, b in g])
group = np.array([k for k, g in enumerate(BONES) for _ in g])
loose = np.array([0.04 if k in (0, 2, 3) else 0.01 for k in group])
size = np.linalg.norm(rel[:, :, pairs[:, 0]] - rel[:, :, pairs[:, 1]], axis=-1)
length0 = np.array([np.median(size[:, :, group == k]) for k in range(len(BONES))])
# How far the joint stays inside the body: skin touches the floor first.
THICK = dict.fromkeys((0, 7, 8), 0.07) | dict.fromkeys((11, 12), 0.09)
THICK |= dict.fromkeys((13, 14, 25, 26), 0.05) | dict.fromkeys((23, 24), 0.1)
THICK |= dict.fromkeys((27, 28), 0.05)
thick = np.array([THICK.get(j, 0.02) for j in USED])

G = 9  # focal, stereo turn (3), baseline, tilt, roll, height, size of the person
L = len(BONES)
# Tile joints: rows at y = 572, 675, 812, 1018, 1340, columns 385 px apart at
# y = 1018, so the horizon is at y = -70. Tiles of 0.8 m:
# with 0.6 m the person would be 1.25 m tall.
FOCAL, TILT, HEIGHT = 1.404, np.radians(30.6), 1.95
CENTRE = np.array([wide / 2, high / 2])


def small(r):
    x, y, z = r
    return np.array([[1, -z, y], [z, 1, -x], [-y, x, 1]])


def floor(g):
    """Rows: right, forward along the floor, up, as seen by the camera."""
    ct, st, cr, sr = np.cos(g[5]), np.sin(g[5]), np.cos(g[6]), np.sin(g[6])
    up = np.array([sr * ct, -cr * ct, -st])
    ahead = np.array([0, 0, 1]) - up * up[2]
    ahead /= np.linalg.norm(ahead)
    return np.array([np.cross(ahead, up), ahead, up])


def split(x):
    return x[:G], x[G : G + L], x[G + L :].reshape(F, J, 3)


dt = np.median(np.diff(times))
lying = np.clip((times - float(down)) / 0.3, 0, 1)[:, None]


def parts(x):
    g, length, p = split(x)
    f = 1000 * g[0]
    left = CENTRE + f * p[..., :2] / p[..., 2:]
    q = p @ small(g[1:4]).T - np.array([0.1 * g[4], 0, 0])
    right = CENTRE + f * q[..., :2] / q[..., 2:]
    root = p[:, hips].mean(1, keepdims=True)
    up = p @ floor(g)[2] + g[7] - thick
    bone = np.linalg.norm(p[:, pairs[:, 0]] - p[:, pairs[:, 1]], axis=-1)
    slow = np.exp(-np.maximum(up, 0) / 0.03)  # Whatever touches the floor stays.
    slide = (p[1:] - p[:-1]) * np.minimum(slow[1:], slow[:-1])[..., None]
    bend = (p[2:] - 2 * p[1:-1] + p[:-2]) / dt**2
    soft = lambda r: r / np.sqrt(1 + np.abs(r))  # noqa: E731  Few wild landmarks.
    return {
        "left": soft((left - seen2[:, 0]) / sigma2[:, 0, :, None]),
        "right": soft((right - seen2[:, 1]) / sigma2[:, 1, :, None]),
        "shape": np.concatenate(
            [
                soft((p - root - g[8] * rel[:, e]) / sigma3[:, e, :, None])
                for e in (0, 1)
            ],
            1,
        )
        * 0.5,
        "bone": (bone - length[group]) / loose,
        "floor": np.minimum(up, 0) / 0.01,
        "rest": np.column_stack(
            [up[:, [AT[a], AT[b]]].min(1) for a, b in ((23, 24), (25, 26))]
        )
        * lying
        / 0.02,
        # He never flies: in every frame something carries him.
        "touch": -0.02 * np.log(np.exp(-up / 0.02).sum(1)) / 0.015,
        "slide": slide / 0.03,
        "smooth": soft(bend / 12),
        "prior": np.concatenate(
            [
                [(g[0] - FOCAL) / 0.03, *(g[1:4] / 0.03), (g[8] - 1) / 0.2],
                [
                    (g[4] - 1) / 1,
                    (g[5] - TILT) / 0.01,
                    g[6] / 0.01,
                    (g[7] - HEIGHT) / 0.02,
                ],
                (length / g[8] - length0) / (0.05 * length0),
            ]
        ),
    }


def cost(x):
    return np.concatenate([v.ravel() for v in parts(x).values()])


# Start: the model's own pose, pushed out to where it has the right size.
p0 = rel.mean(1)
flat = p0[..., :2] - p0[..., :2].mean(1, keepdims=True)
img = seen2[:, 0] - seen2[:, 0].mean(1, keepdims=True)
depth = 1000 * FOCAL * np.sqrt((flat**2).sum((1, 2)) / (img**2).sum((1, 2)))
centre = np.column_stack([(seen2[:, 0].mean(1) - CENTRE) / (1000 * FOCAL), np.ones(F)])
p0 = p0 + (centre * depth[:, None])[:, None] - p0.mean(1, keepdims=True)
x0 = np.concatenate([[FOCAL, 0, 0, 0, 1, TILT, 0, HEIGHT, 1], length0, p0.ravel()])

marks = parts(x0)
frame_of = np.full((F, J, 3), 0) + np.arange(F)[:, None, None]
rows = []
for name, v in marks.items():
    n = v.size
    if name == "prior":
        rows.append([None] * n)
        continue
    shape = v.reshape(v.shape[0], -1)
    offset = {"slide": (0, 1), "smooth": (0, 1, 2)}.get(name, (0,))
    rows.append(
        [(i, offset) for i in range(shape.shape[0]) for _ in range(shape.shape[1])]
    )
rows = [r for part in rows for r in part]
pattern = lil_matrix((len(rows), len(x0)), dtype=int)
pattern[:, : G + L] = 1
for k, r in enumerate(rows):
    if r:
        for o in r[1]:
            a = G + L + (r[0] + o) * J * 3
            pattern[k, a : a + J * 3] = 1
fit = least_squares(
    cost, x0, jac_sparsity=pattern.tocsr(), x_scale="jac", max_nfev=80, verbose=0
)
g, length, p = split(fit.x)
print("cost", round(2 * fit.cost), "of", len(fit.fun), "after", fit.nfev, fit.message)
print("focal", round(1000 * g[0]), "baseline", round(0.1 * g[4], 3), "m")
print("size of the person", round(g[8], 2))
print(
    "camera height", round(g[7], 2), "m, looks down", round(np.degrees(g[5]), 1), "deg"
)
names = "shoulders hips side cross upperarm forearm thigh shank heel foot".split()
print(dict(zip(names, length.round(3).tolist(), strict=False)))
for e, name in enumerate(("left", "right")):
    q = p if e == 0 else p @ small(g[1:4]).T - np.array([0.1 * g[4], 0, 0])
    off = CENTRE + 1000 * g[0] * q[..., :2] / q[..., 2:] - seen2[:, e]
    print(
        name,
        "reprojection px, median",
        np.median(np.linalg.norm(off, axis=-1)).round(1),
    )
world = p @ floor(g).T
world[..., 2] += g[7]
np.savez(out, t=times, joints=world, used=USED, camera=g, floor=floor(g), pixels=seen2)
low = (world[..., 2] - thick).min(1)
print("lowest point, cm", (100 * low).round().astype(int).tolist())
print("hip height, cm", (100 * world[:, hips, 2].mean(1)).round().astype(int).tolist())
jerk = np.linalg.norm(np.diff(world, 3, axis=0), axis=-1).mean() * 1000
print("mean third difference, mm", jerk.round(1), Path(out).name)
