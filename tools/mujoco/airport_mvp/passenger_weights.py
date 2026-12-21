"""Skin weight smoothing on mesh edges in bind space (metres)."""

import numpy as np


def diffuse(co, edges, weights, gain, iterations):
    # Panels can coincide after splitting sleeves or legs. A spatial
    # nearest-neighbour search would tie them back together.
    i, j = np.vstack((edges, edges[:, ::-1])).T
    inv = 1 / np.maximum(np.linalg.norm(co[i] - co[j], axis=1), 0.005)
    degree = np.bincount(i, inv, minlength=len(co))
    inv /= degree[i]
    step = np.where(degree > 0, gain, 0)[:, None]
    w = np.array(weights, dtype=float)
    for _ in range(iterations):
        near = np.zeros_like(w)
        np.add.at(near, i, inv[:, None] * w[j])
        w += step * (near - w)
    return w
