"""Put MakeHuman's shoes and hair on the bodies of a register, without Blender.

An .mhclo file ties every vertex of a garment to three of the body, so a shoe follows
any foot. Used for what is stiff: `passenger_wardrobe.py` grows the clothes. The pack
"makehuman_system_assets" is CC0 (static.makehumancommunity.org/assets/assetpacks).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from passenger_wardrobe import Garment


@dataclass
class Model:
    name: str
    ties: np.ndarray  # (N, 3) vertices of the body.
    shares: np.ndarray  # (N, 3) of each of them.
    offsets: np.ndarray  # (N, 3) in the units of `scales`.
    scales: list  # For x, y, z: two vertices of the body and their usual distance.
    faces: list
    seams: list  # Of every face's corners, the rows in `uv`.
    uv: np.ndarray
    hides: np.ndarray  # Vertices of the body that it covers.
    texture: Path | None

    def on(self, points, weights):
        """The garment on a body, with the bones' weights of what it is tied to."""
        size = [abs(points[a, i] - points[b, i]) / d for i, (a, b, d) in self.scales]
        at = np.einsum("nk,nki->ni", self.shares, points[self.ties])
        # Shares may be negative where a vertex hangs outside its triangle.
        lean = np.clip(self.shares, 0, None)
        lean = lean / lean.sum(1, keepdims=True)
        bones = np.einsum("nk,nkb->nb", lean, weights[self.ties])
        return Garment(self.name, at + self.offsets * size, self.faces, bones)


def load(path):
    """Read NAME.mhclo with the .obj and .mhmat next to it."""
    path, head, rows, hidden, into = Path(path), {}, [], [], None
    for line in path.read_text(errors="replace").splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] in ("verts", "delete_verts"):
            into = rows if words[0] == "verts" else hidden
        elif into is not None and words[0].lstrip("-").isdigit():
            into.append(words)
        else:  # Some files name the material between "verts" and the vertices.
            head[words[0]] = words[1:]
    ties, shares, offsets = [], [], []
    for r in rows:
        if len(r) == 1:  # Sits exactly on one vertex.
            r = [r[0]] * 3 + ["1", "0", "0", "0", "0", "0"]
        ties.append([int(x) for x in r[:3]])
        shares.append([float(x) for x in r[3:6]])
        x, up, front = (float(x) for x in r[6:9])
        offsets.append([x, -front, up])
    scales = []  # The file has y up and z to the front.
    for axis, key in enumerate(("x_scale", "z_scale", "y_scale")):
        a, b, d = head[key]
        scales.append((axis, (int(a), int(b), float(d))))
    uv, faces, seams = mesh(path.parent / head["obj_file"][0])
    texture = None
    if "material" in head:
        for line in (path.parent / head["material"][0]).read_text().splitlines():
            if line.startswith("diffuseTexture"):
                texture = path.parent / line.split(maxsplit=1)[1].strip()
    return Model(
        path.stem,
        np.array(ties),
        np.array(shares),
        np.array(offsets),
        scales,
        faces,
        seams,
        uv,
        spans(hidden),
        texture,
    )


def spans(rows):
    """Vertex numbers from lines like "10 12 - 15"."""
    out, words = [], [w for r in rows for w in r]
    i = 0
    while i < len(words):
        if words[i] == "-":
            out += range(out[-1] + 1, int(words[i + 1]) + 1)
            i += 2
        else:
            out.append(int(words[i]))
            i += 1
    return np.array(out, int)


def mesh(path):
    uv, faces, seams = [], [], []
    for line in Path(path).read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "vt":
            uv.append([float(x) for x in words[1:3]])
        elif words[0] == "f":
            corners = [w.split("/") for w in words[1:]]
            faces.append(tuple(int(c[0]) - 1 for c in corners))
            seams.append(tuple(int(c[1]) - 1 for c in corners))
    return np.array(uv), faces, seams
