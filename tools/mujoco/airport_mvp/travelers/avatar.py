"""Fit a Blender-prepared Rocketbox avatar to the terminal's rig."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import people
from PIL import Image, ImageFilter, ImageOps


@dataclass
class Part:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    color: Image.Image


def unpack(file):
    with np.load(file, allow_pickle=False) as data:
        names = data["names"].tolist()
        source = dict(zip(names, data["pivots"], strict=True))
        parts = []
        points, ids, weights = data["xyz"], data["ids"], data["weights"]
        faces, groups = data["faces"], data["groups"]
        indices_by_corner, uv_by_corner = data["vi"], data["uv"]
        for i, name in enumerate(data["materials"]):
            corners = faces[groups == i].ravel()
            vi = indices_by_corner[corners]
            uv = uv_by_corner[corners]
            _, indices, inv = np.unique(
                np.column_stack((vi, uv)),
                axis=0,
                return_index=True,
                return_inverse=True,
            )
            selected = vi[indices]
            with Image.open(io.BytesIO(data[name].tobytes())) as img:
                img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                color = img.convert("RGBA")
            parts.append(
                Part(
                    name.split("_", 1)[1],
                    points[selected],
                    inv.reshape(-1, 3).astype(np.int32),
                    uv[indices],
                    ids[selected],
                    weights[selected],
                    color,
                )
            )
    return source, names, parts


def _point_down(v):
    # Shortest rotation onto -Z preserves each limb's twist.
    v = v / np.linalg.norm(v)
    x, y, z = np.cross(v, [0, 0, -1])
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + k + k @ k / (1 - v[2])


def fit(parts, source, names, bind, build: float):
    """Retarget the A pose once. Runtime deformation is the engine's native skin."""
    # The outfit and uncovered skin meet at seams. Use the same transform
    # at every vertex sharing a bind position, including across material splits.
    src = source
    top = max(p.vertices[:, 2].max() for p in parts)
    bottom = min(p.vertices[:, 2].min() for p in parts)
    normalized = people.STANDARD_HEIGHT_M / (top - bottom)
    levels = [bottom, src["Pelvis"][2], src["L UpperArm"][2], src["Neck"][2], top]
    heights = [
        0,
        bind["pelvis"][2],
        bind["upperarm_l"][2],
        min(bind["head"][2], 1.70 - 0.87 * (top - src["Neck"][2]) * normalized),
        1.70,
    ]
    anchor = {
        "Pelvis": "pelvis",
        "Spine": "pelvis",
        "Spine1": "chest",
        "Spine2": "chest",
        "Neck": "head",
    }
    limbs = {}
    for side, suffix in (("L ", "_l"), ("R ", "_r")):
        anchor[side + "Clavicle"] = "chest"
        for a, b, key in (
            ("UpperArm", "Forearm", "upperarm"),
            ("Forearm", "Hand", "forearm"),
            ("Hand", "Finger22", "wrist"),
            ("Thigh", "Calf", "thigh"),
            ("Calf", "Foot", "shin"),
            ("Foot", "Toe0", "ankle"),
        ):
            target = key + suffix
            name = side + a
            anchor[name] = target
            direction = src[side + b] - src[name]
            factor = {
                "upperarm": 0.29,
                "forearm": 0.24,
                "wrist": 0.165,
                "thigh": 0.44,
                "shin": 0.39,
            }
            if key == "ankle":
                matrix = np.diag(
                    [normalized, normalized, 0.09 / (src[name][2] - bottom)]
                )
            else:
                width = normalized * (1 + 0.55 * (build - 1))
                matrix = np.diag(
                    [width, width, factor[key] / np.linalg.norm(direction)]
                ) @ _point_down(direction)
            limbs[target] = (src[name], matrix)

    def joint(n):
        if n in anchor:
            return anchor[n]
        if n.startswith(("L Finger", "R Finger")):
            return "wrist_l" if n.startswith("L ") else "wrist_r"
        if n.endswith("Toe0"):
            return "ankle_l" if n.startswith("L ") else "ankle_r"
        return "head"

    target_names = list(bind)
    lookup = np.array([target_names.index(joint(n)) for n in names])
    for part in parts:
        v = part.vertices
        ids = lookup[part.joints]
        weights = part.weights / part.weights.sum(1, keepdims=True)
        body = v.copy()
        body[:, 2] = np.interp(v[:, 2], levels, heights)
        # Broadening the torso should not also widen the face.
        body[:, 0] -= np.interp(
            v[:, 2],
            levels,
            [0, 0, src["L UpperArm"][0], src["Neck"][0], src["Neck"][0]],
        )
        body[:, :2] *= (
            normalized
            * np.interp(
                body[:, 2],
                [0, 1.12, 1.39, 1.47],
                [build, build, 1 + 0.4 * (build - 1), 1],
            )[:, None]
        )
        fitted = body.copy()
        for target, (origin, matrix) in limbs.items():
            influence = (weights * (ids == target_names.index(target))).sum(1)
            use = influence > 0
            position = (v[use] - origin) @ matrix.T + bind[target]
            fitted[use] += influence[use, None] * (position - body[use])
        part.vertices = fitted
        part.weights = weights
        part.joints = ids.astype(np.int32)


def blend_bends(part: Part, bind, *, kneeling=False) -> None:
    """Blend the fabric across folded joints once in the bind pose."""
    names = list(bind)
    weights = np.zeros((len(part.vertices), len(names)))
    rows = np.arange(len(weights))[:, None]
    np.add.at(weights, (rows, part.joints), part.weights)
    for side in ("_l", "_r"):
        for upper, lower, span in (
            ("upperarm", "forearm", 0.144),
            ("thigh", "shin", 0.232),
        ):
            i, j = names.index(upper + side), names.index(lower + side)
            # The fitted limbs point down in the bind pose. Preserve the total
            # weight of the pair, including at UV seams and material splits.
            z = part.vertices[:, 2] - bind[lower + side][2]
            alpha = np.clip(0.5 - z / (2 * span), 0, 1)
            total = weights[:, i] + weights[:, j]
            weights[:, i], weights[:, j] = total * (1 - alpha), total * alpha
    if kneeling:
        # The jacket hem needs to follow the raised thigh on its own side.
        _, y, z = part.vertices.T
        hips = [names.index(n) for n in ("pelvis", "thigh_l", "thigh_r")]
        left = np.clip(0.5 + y / (2 * bind["thigh_l"][1]), 0, 1)
        leg = np.clip(0.5 + (bind["pelvis"][2] - z) / 0.44, 0, 1)
        fractions = np.column_stack((1 - leg, leg * left, leg * (1 - left)))
        existing = weights[:, hips]
        target = fractions * existing.sum(axis=1, keepdims=True)
        weights[:, hips] += np.clip((z - 0.54) / 0.15, 0, 1)[:, None] * (
            target - existing
        )
        # Fade the sleeve into the shoulder above the elbow as both arms reach down.
        chest = names.index("chest")
        for sign, joint in ((1, "upperarm_l"), (-1, "upperarm_r")):
            arm = names.index(joint)
            rise = z - bind[joint][2]
            mix = (
                np.clip((rise + 0.175) / 0.11, 0, 1)
                * (sign * y > 0.065)
                * (rise < 0.052)
            )
            total = weights[:, chest] + weights[:, arm]
            across = np.clip(0.5 + (sign * y - 0.135) / 0.16, 0, 1)
            sleeve = np.minimum(across, np.clip(0.5 - rise / 0.29, 0, 1))
            weights[:, arm] += mix * (total * sleeve - weights[:, arm])
            weights[:, chest] = total - weights[:, arm]
    part.joints = np.argsort(-weights, axis=1)[:, :4].astype(np.int32)
    w = np.take_along_axis(weights, part.joints, axis=1)
    part.weights = w / w.sum(axis=1, keepdims=True)


def _trim(part, w):
    """MuJoCo skins have no alpha mask. Refine hair strands near cutouts."""
    image = part.color
    alpha = np.asarray(image)[:, :, 3]

    def opacity(uv):
        x, y = np.moveaxis(((uv % 1) * image.size).astype(int), -1, 0)
        return alpha[image.height - 1 - y, x].astype(float) - 85.5

    # Midpoints share interpolated influences, even across a UV seam.
    data = np.column_stack((part.vertices, part.uv, w))
    # FBX hair contains coincident front/back triangles. USD is double
    # sided. Drawing both rows doubles the opacity and causes z-fighting.
    _, points = np.unique(part.vertices.round(5), axis=0, return_inverse=True)
    _, first = np.unique(np.sort(points[part.faces], axis=1), axis=0, return_index=True)
    faces = part.faces[np.sort(first)]
    for _ in range(2):
        uv = data[faces, 3:5]
        border = ((opacity(uv) > 0) != (opacity(uv.mean(1))[:, None] > 0)).any(1)
        border &= np.ptp(data[faces, :3], axis=1).max(1) > 0.013
        if not border.any():
            break
        a, b, c = faces[border].T
        edges = np.vstack((np.c_[a, b], np.c_[b, c], np.c_[c, a]))
        pairs, idx = np.unique(np.sort(edges), axis=0, return_inverse=True)
        ab, bc, ca = idx.reshape(3, -1) + len(data)
        data = np.vstack((data, data[pairs].mean(1)))
        faces = np.vstack(
            (
                faces[~border],
                np.array([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
                .transpose(0, 2, 1)
                .reshape(-1, 3),
            )
        )
    if part.name == "glasses":
        # The lens has a sparse UV fan. Keep its frame, never fill the lens.
        faces = faces[opacity(data[faces, 3:5].mean(1)) > 70]
    # Clip triangles at the silhouette rather than dropping whole tufts.
    a = opacity(data[:, 3:5])
    inside = a[faces] > 0
    tips = inside.sum(1)
    pieces = [faces[tips == 3]]
    for count in (1, 2):
        mask = tips == count
        if not mask.any():
            continue
        first = (inside[mask] == (count == 1)).argmax(1)
        i, j, k = np.take_along_axis(
            faces[mask], (first[:, None] + np.arange(3)) % 3, axis=1
        ).T
        edges, inverse = np.unique(
            np.sort(np.vstack((np.c_[i, j], np.c_[i, k])), axis=1),
            axis=0,
            return_inverse=True,
        )
        left, right = edges.T
        ij, ik = inverse.reshape(2, -1) + len(data)
        fraction = a[left] / (a[left] - a[right])
        data = np.vstack(
            (data, data[left] + (data[right] - data[left]) * fraction[:, None])
        )
        if count == 1:
            pieces.append(np.c_[i, ij, ik])
        else:
            pieces.extend((np.c_[ij, j, k], np.c_[ij, k, ik]))
    used, indices = np.unique(np.vstack(pieces), return_inverse=True)
    part.faces = indices.reshape(-1, 3).astype(np.int32)
    part.vertices, part.uv, w = np.split(data[used], [3, 5], axis=1)
    return w


def _hair_albedo(image):
    # Pad colour outside cutouts, so bilinear sampling and mipmaps don't
    # mix the black of unused texels into the narrow strands.
    layer = image.resize((1, 1), Image.Resampling.BOX).convert("RGB").resize(image.size)
    for step in (16, 4, 1):
        sample = image.resize(
            tuple(max(1, x // step) for x in image.size), Image.Resampling.BOX
        )
        sample = sample.resize(image.size, Image.Resampling.BILINEAR)
        layer.paste(
            sample, mask=sample.getchannel("A").point(lambda v: min(255, v * 4))
        )
    return layer


def _silver(image, amount, head):
    tone = ImageOps.colorize(image.convert("L"), "#48494a", "#f2f1ed")
    if not head:
        return Image.blend(image, tone, amount)
    # Rocketbox head UVs put the crown across the top, the temples toward
    # each side and extra locks to the lower right. Preserve face and ears.
    u, v = np.meshgrid(np.linspace(0, 1, image.width), np.linspace(0, 1, image.height))
    line = np.interp(
        abs(u - 0.5),
        [0, 0.126, 0.195, 0.24, 0.3, 0.335, 0.46],
        [0.115, 0.135, 0.294, 0.296, 0.296, 0.38, 0.437],
    )
    mask = np.maximum(line - v, np.minimum(v - 0.73, u - 0.4))
    field = Image.fromarray(
        (255 * amount * np.clip(0.5 + mask * 18, 0, 1)).astype("u1")
    )
    return Image.composite(tone, image, field)


def finish(part: Part, grey: float):
    """Select a hair tint and keep cutout silhouettes in both renderers."""
    image = part.color
    # Several source bones can map to the same joint. Blender overwrites
    # repeated influences, whereas OpenUSD sums them. Author each joint once.
    n = len(part.vertices)
    w = np.zeros((n, max(4, int(part.joints.max()) + 1)), dtype="f4")
    np.add.at(w, (np.arange(n)[:, None], part.joints), part.weights)
    if part.name in {"opacity", "glasses"}:
        w = _trim(part, w)
        if part.name == "opacity":
            image = _hair_albedo(image)
    image = image.convert("RGB")
    if grey and part.name in {"head", "opacity"}:
        image = _silver(image, grey, part.name == "head")
    if part.name == "opacity":
        mask = part.color.getchannel("A")
        # Fade card edges into the textured scalp instead of duplicating the
        # thick hair roots above it. Preserve individual fine strands.
        edge = mask.filter(ImageFilter.GaussianBlur(image.width * 0.009))
        image.putalpha(
            Image.composite(mask, Image.new("L", mask.size), edge).point(
                lambda c: c * 0.51
            )
        )
    part.color = image
    part.joints = np.argsort(-w, axis=1)[:, :4].astype(np.int32)
    part.weights = np.take_along_axis(w, part.joints, axis=1)
    part.weights /= part.weights.sum(axis=1, keepdims=True)
