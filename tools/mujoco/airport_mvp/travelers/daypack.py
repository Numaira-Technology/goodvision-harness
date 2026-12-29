"""A small travel pack, built in bind space. One material and one chest bone."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .avatar import Part

FABRIC = {"ocean": "26747a", "amber": "d68135", "slate": "49596b"}


def daypack(body: Part, bind, fabric: str):
    joint = list(bind).index("chest")
    colors = [FABRIC[fabric], "1e303b", "485965", "dfe2ca", "bb663a", "8c9da4"]
    image = Image.new("RGB", (len(colors), 1))
    image.putdata([tuple(bytes.fromhex(s)) for s in colors])
    image = image.resize((len(colors) * 24, 24), Image.Resampling.NEAREST)
    xyz, faces, swatches = [], [], []

    def loft(grid, material):
        count, n = grid.shape[:2]
        i = len(xyz) + np.arange(count - 1)[:, None] * n + np.arange(n)
        j = np.roll(i, -1, axis=1)
        faces.extend(np.stack([i, j, j + n, i, j + n, i + n], -1).reshape(-1, 3))
        xyz.extend(grid.reshape(-1, 3))
        swatches.extend([material] * (grid.size // 3))

    def ring(n, exponent):
        t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        uv = np.column_stack([np.cos(t), np.sin(t)])
        return np.sign(uv) * np.abs(uv) ** exponent

    def panel(x, y, z, a, b, h, mat):
        # A rounded rectangular cross-section.
        u = np.linspace(-np.pi / 2, np.pi / 2, 11)
        r = np.cos(u) ** 0.48
        base = np.array([x, y, z])
        contour = ring(20, 0.55)
        grid = np.empty((len(u), len(contour), 3))
        grid[:, :, :2] = contour[None, :, :] * [a, b] * r[:, None, None]
        grid[:, :, 2] = (h * np.sign(u) * np.abs(np.sin(u)) ** 0.5)[:, None]
        loft(grid + base, mat)

    def strap(knots, width, thickness, mat, axis=(0.0, 1.0, 0.0)):
        # Cubic centreline, with a flat sewn webbing cross section.
        path = np.pad(np.array(knots, dtype=float), ((1, 1), (0, 0)), mode="edge")
        a, b, c, d = [path[k : k + len(knots) - 1, None, :] for k in range(4)]
        t = np.linspace(0, 1, 5, endpoint=False)[None, :, None]
        curve = b + 0.5 * t * (
            c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))
        )
        curve = np.vstack((curve.reshape(-1, 3), knots[-1]))
        normal = np.cross(np.gradient(curve, axis=0), axis)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        u, v = ring(8, 0.55).T
        loft(
            curve[:, None, :]
            + width * u[:, None] * np.array(axis)
            + thickness * v[None, :, None] * normal[:, None, :],
            mat,
        )

    x, y, z = body.vertices.T
    back = x[(abs(y) < 0.13) & (z > 1.13) & (z < 1.38)].min()
    front = x[(abs(y) < 0.14) & (z > 1.16) & (z < 1.36)].max()
    core = (
        np.isin(body.joints, [joint, list(bind).index("pelvis")]) * body.weights
    ).sum(1) > 0.45
    waist = np.quantile(abs(y[core & (z > 1.04) & (z < 1.23)]), 0.96)
    shell = back - 0.073
    panel(shell, 0, 1.17, 0.092, 0.166, 0.222, 0)
    panel(shell - 0.082, 0, 1.095, 0.045, 0.141, 0.128, 1)
    panel(shell - 0.123, 0, 1.09, 0.009, 0.112, 0.052, 0)
    panel(shell - 0.132, 0, 1.09, 0.004, 0.041, 0.017, 4)
    panel(shell - 0.136, 0, 1.091, 0.002, 0.03, 0.004, 3)
    strap(
        [
            (shell - 0.106, -0.122, 1.165),
            (shell - 0.12, -0.083, 1.179),
            (shell - 0.121, 0, 1.18),
            (shell - 0.12, 0.083, 1.179),
            (shell - 0.106, 0.122, 1.165),
        ],
        0.003,
        0.003,
        2,
        (0.0, 0.0, 1.0),
    )
    for side in (-1, 1):
        strap(
            [
                (shell - 0.019, 0.158 * side, 1.08),
                (shell - 0.019, 0.157 * side, 1.29),
                (shell - 0.019, 0.11 * side, 1.364),
                (shell - 0.019, 0, 1.39),
            ],
            0.006,
            0.005,
            1,
            (1.0, 0.0, 0.0),
        )
        panel(shell, 0.158 * side, 1.07, 0.063, 0.02, 0.087, 1)

        def rail(y, z, xx, side=side):
            return xx, y * side, z

        line = [
            rail(0.095, 1.34, shell),
            rail(0.12, 1.44, back * 0.64),
            rail(0.126, 1.46, 0.022),
            rail(0.123, 1.41, front * 0.65),
            rail(0.121, 1.28, front * 0.88),
            rail(waist * 0.91, 1.154, front * 0.5),
            rail(waist + 0.01, 1.077, 0.0),
            rail(0.128, 0.98, shell),
        ]
        strap(line, 0.022, 0.012, 1)
        strap([(xx + 0.016, yy, zz) for xx, yy, zz in line[3:6]], 0.016, 0.004, 2)
        panel(front * 0.88 + 0.014, 0.122 * side, 1.262, 0.008, 0.023, 0.012, 5)
    strap(
        [
            (shell, -0.057, 1.36),
            (shell, -0.047, 1.415),
            (shell, 0.047, 1.415),
            (shell, 0.057, 1.36),
        ],
        0.011,
        0.006,
        1,
        (1.0, 0.0, 0.0),
    )
    panel(shell - 0.122, 0.073, 1.175, 0.008, 0.008, 0.03, 4)
    vertices = np.array(xyz, dtype="f4")
    n = len(vertices)
    uv = np.column_stack(
        ((np.array(swatches) + 0.5) / len(colors), np.full(n, 0.5))
    ).astype("f4")
    return Part(
        "daypack",
        vertices,
        np.array(faces, dtype="i4"),
        uv,
        np.tile(np.array([joint, 0, 0, 0], dtype="i4"), (n, 1)),
        np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype="f4"), (n, 1)),
        image,
    )
