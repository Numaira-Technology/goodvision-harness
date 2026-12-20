"""Refine articulated head geometry from the existing gait cache.

One Loop subdivision pass on the opaque head. Build connectivity before
splitting vertices by UV. Keep open borders fixed at the collar, eyelids
and mouth, and transport the expression controls with the same stencil as
the skin. Hair cards and the lower-resolution body stay intact.
"""

import numpy as np


def refine_head(data):
    heads = [i for i, name in enumerate(data["materials"]) if name.endswith("_head")]
    if not heads:
        return data
    slots = data["slots"]
    mask = slots == heads[0]
    tri = data["tri"][mask]
    if not len(tri):
        return data
    xyz = data["xyz"]
    count = xyz.shape[1]
    pairs = np.stack((tri, np.roll(tri, -1, axis=1)), axis=2).reshape(-1, 2)
    # The point opposite each oriented edge defines its side of the stencil.
    third = np.roll(tri, 1, axis=1).ravel()
    edges, inverse, incidence = np.unique(
        np.sort(pairs, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    inverse = inverse.ravel()
    interior = incidence == 2
    sides = np.argsort(inverse, kind="stable")
    stops = np.cumsum(incidence)[interior]
    other = third[sides[stops - 2]]
    opposite = third[sides[stops - 1]]
    valence = np.bincount(edges.ravel(), minlength=count)
    fixed = np.zeros(count, dtype=bool)
    fixed[edges[~interior].ravel()] = True
    smooth = np.flatnonzero((valence >= 3) & ~fixed)
    degree = valence[smooth]
    beta = np.where(degree == 3, 3 / 16, 3 / (8 * degree))[:, None]
    # Rocketbox stores the face on the central island, with the scalp
    # against the top of the atlas. Pulling in the scalp would separate
    # the roots of the alpha cards. Pin the mouth opening as well.
    strength = np.ones(count, dtype=np.float32)
    if any(n.endswith("_opacity") for n in data["materials"]):
        chart = data["uv"].reshape(-1, 3, 2)[mask]
        x, y = chart[..., 0] - 0.5, 1 - chart[..., 1]
        skin = np.clip((0.226 - abs(x)) * 17, 0, 1)
        skin *= np.clip((y - 0.173) * 17, 0, 1) * np.clip((0.60 - y) * 15, 0, 1)
        mouth = np.hypot(x, (y - 0.407) * 1.9)
        skin *= np.clip((mouth - 0.037) * 21, 0, 1)
        np.minimum.at(strength, tri, skin)
    beta *= strength[smooth, None]
    a, b = edges.T
    edge_weight = 0.125 * (strength[a[interior]] + strength[b[interior]])[:, None]

    def refine(values):
        # One row per vertex, with any number of position samples or controls.
        midpoint = 0.5 * (values[a] + values[b])
        midpoint[interior] += edge_weight * (
            0.5 * (values[other] + values[opposite]) - midpoint[interior]
        )
        neighbours = np.zeros_like(values)
        np.add.at(neighbours, a, values[b])
        np.add.at(neighbours, b, values[a])
        result = np.concatenate((values, midpoint))
        result[smooth] += beta * (neighbours[smooth] - degree[:, None] * values[smooth])
        return result

    def split(corners, mids):
        ring = np.stack((corners, mids, np.roll(mids, 1, axis=1)), axis=2)
        return np.concatenate((ring.reshape((-1, *mids.shape[1:])), mids))

    uv = data["uv"].reshape(-1, 3, 2)
    chart = uv[mask]
    refined_uv = split(chart, 0.5 * (chart + np.roll(chart, -1, axis=1)))
    indices = split(tri, count + inverse.reshape(-1, 3))
    result = dict(data)
    result["tri"] = np.concatenate((data["tri"][~mask], indices))
    result["uv"] = np.concatenate((uv[~mask], refined_uv)).reshape(-1, 2)
    result["slots"] = np.concatenate((slots[~mask], np.repeat(slots[mask], 4)))
    coords = refine(xyz.transpose(1, 0, 2).reshape(count, -1))
    result["xyz"] = coords.reshape(-1, len(xyz), 3).transpose(1, 0, 2)
    for field in ("face_weights", "head_weights", "visibility", "jaw_delta"):
        if field in data:
            result[field] = refine(data[field])
    return result


def skin_visibility(vertices, triangles, slots, names):
    """Cosine-weighted visibility of the face and clothing in the bind pose.

    Only near occlusion is attached to the skin. The moving head, luggage
    and room cast broader contact shadows in the live camera pass. Do not
    let transparent hair cards cast the shadow of a solid rectangle.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    solid = [i for i, n in enumerate(names) if n.endswith(("_head", "_body"))]
    opaque = triangles[np.isin(slots, solid)]
    visibility = np.ones((len(vertices), 1), np.float32)
    if not len(opaque):
        return visibility
    tree = BVHTree.FromPolygons(vertices.tolist(), opaque.tolist(), all_triangles=True)
    # Share normals across the texture seam. The occlusion should depend on
    # the surface, independently of where the texture islands are cut.
    p, q, r = vertices[opaque].transpose(1, 0, 2)
    normals = np.cross(q - p, r - p)
    _, seams = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    seams = seams.ravel()
    sums = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(sums, seams[opaque[:, i]], normals)
    count = 112
    directions = []
    for i in range(count):
        angle = i * 2.399963229728653
        z = (2 * i + 1) / count - 1
        rho = (1 - z * z) ** 0.5
        directions.append(Vector((rho * np.cos(angle), rho * np.sin(angle), z)))
    radius = 0.061
    for index in np.unique(opaque):
        n = Vector(sums[seams[index]]).normalized()
        origin = Vector(vertices[index]) + n * 0.00065
        blocked, total = 0.0, 0.0
        for ray in directions:
            cosine = n.dot(ray)
            if cosine <= 0.0:
                continue
            total += cosine
            distance = tree.ray_cast(origin, ray, radius)[3]
            if distance is not None:
                blocked += cosine * (1 - distance / radius) ** 2
        if total > 0:
            visibility[index, 0] = 1 - blocked / total
    return visibility
