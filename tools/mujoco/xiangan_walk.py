"""Visual study of the curb and a representative concourse bay in metres.

Reference: BV1bBsw6HE96 at 01:30-01:36 and 02:37-02:50, plus exterior
and airside plates 02,10 of the local survey. All furniture, bay dimensions
and the choice of point along each edge are illustrative.
"""

import math
from functools import lru_cache
from itertools import pairwise

import numpy as np
import shapely as sh
from ezdxf.addons import text2path
from ezdxf.fonts import fonts

COLORS = dict(
    sail="f9f6e9",
    soffit="e3e1dc",
    enamel="f4f4ef",
    graphite="292e35",
    satin="a1abb4",
    chrome="cbd4db",
    basalt="8c9496",
    asphalt="525a62",
    roadmark="eeeadf",
    weather="6e8b96",
    reflection="86a9b6",
    green="86d63f",
    darksign="1a212a",
    lettering="fafbf8",
    gate="ffbe47",
    lamp="fff5df",
    belt="1a497c",
    wool="175b78",
    polished="dbd8cf",
    railglass="a1c1c8",
    slat="e2e1db",
    black="262929",
    tread="48515a",
    shell="727979",
    seat="50616a",
    linen="a49988",
    framing="484e54",
    timber="ab7350",
    terracotta="aa5036",
    cove="ffe1a0",
    sunstrip="e1f6ff",
    joint="a5a196",
)
LEVELS = {"Dropoff": 2, "Pier": 1, "Baffles": 1}


def quad(a, b, c, d):
    return a, b, c, a, c, d


@lru_cache(maxsize=80)
def lettering(s):
    """Vector outlines stay legible in the mesh-only GLB as well as USD."""
    face = fonts.get_font_face("Arial Bold.ttf" if s.isascii() else "Arial Unicode.ttf")
    contours = []
    for path in text2path.make_paths_from_str(s, face):
        xy = [(p.x, p.y) for p in path.flattening(0.007, segments=2)]
        if len(xy) > 2:
            contours.append(sh.LineString([*xy, xy[0]]))
    poly = sh.build_area(sh.union_all(contours))
    if poly.is_empty:
        raise ValueError(s)
    x, y, u, v = poly.bounds
    triangles = sh.get_parts(sh.constrained_delaunay_triangles(poly))
    a = sh.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
    return (a - [(x + u) * 0.5, (y + v) * 0.5]) / [u - x, v - y]


class Bay:
    def __init__(self, mesh, group):
        self.mesh = mesh
        self.group = group

    def add(self, mat, p):
        self.mesh.add(self.group, mat, p)

    def block(self, mat, x, y, z, w, d, h):
        self.mesh.bar(self.group, mat, (x - w / 2, y), (x + w / 2, y), d, z, h)

    def pipe(self, mat, start, end, r, r2=None, n=8):
        a, b = np.array(start), np.array(end)
        axis = b - a
        axis = axis / np.linalg.norm(axis)
        u = np.cross(axis, [0, 0, 1] if abs(axis[2]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        t = np.linspace(0, 2 * math.pi, n + 1)
        ring = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        s = a + r * ring
        e = b + (r2 if r2 is not None else r) * ring
        for i in range(n):
            self.add(mat, quad(s[i], s[i + 1], e[i + 1], e[i]))
        for i in range(1, n - 1):
            self.add(mat, [s[0], s[i + 1], s[i], e[0], e[i], e[i + 1]])

    def sign(self, mat, s, x, y, z, w, h, across=False, back=False):
        a = lettering(s)
        px, py = a[:, 0] * w * (-1 if back else 1), a[:, 1] * h + z
        self.add(
            mat,
            np.column_stack(
                [np.full_like(px, x), y - px, py]
                if across
                else [x + px, np.full_like(px, y), py]
            ),
        )

    def place(self, origin, angle):
        c, s = math.cos(angle), math.sin(angle)
        for (key, mat), pts in self.mesh.tri.items():
            if key == self.group:
                self.mesh.tri[key, mat] = (
                    np.asarray(pts) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
                    + origin
                )


def exterior(mesh, origin):
    b = Bay(mesh, "Dropoff")
    box = b.block
    # Wide pavement and a recessed traffic surface, seen from the pavement.
    box("asphalt", 0, -18.9, 0.01, 300, 21, 0.025)
    box("basalt", 0, -4.65, 0.04, 300, 8.9, 0.15)
    box("roadmark", 0, -9.07, 0.038, 299, 0.16, 0.028)
    for x in range(-143, 144, 4):
        box("joint", x, -4.6, 0.191, 0.018, 8.8, 0.004)
    for y in np.arange(-8.45, -0.4, 1.1):
        box("joint", 0, y, 0.191, 300, 0.02, 0.004)
    for x in range(-135, 136, 15):
        for y in (-22, -16):
            box("roadmark", x, y, 0.041, 7, 0.16, 0.01)
    for n in range(-9, 10):
        x = n * 15
        # Curved membrane with a depressed meeting point at each support.
        for i in range(10):

            def sail(i, j, x=x):
                u = i / 10
                v = j / 10
                return (
                    x + 15 * u,
                    -29 + 17 * v,
                    6.6
                    + 2.45 * (2 * v - 1) ** 2
                    + 0.76 * math.sin(math.pi * u)
                    - 0.63 * math.sin(math.pi * v) ** 2 * math.cos(math.pi * u) ** 4,
                )

            for j in range(10):
                b.add(
                    "sail",
                    quad(
                        sail(i, j), sail(i + 1, j), sail(i + 1, j + 1), sail(i, j + 1)
                    ),
                )
            for k in (0, 10):
                b.pipe("enamel", sail(i, k), sail(i + 1, k), 0.081, n=5)
            b.pipe("satin", sail(0, i), sail(0, i + 1), 0.105, n=6)
        b.pipe("enamel", (x, -20.5, 0.04), (x, -20.5, 4.1), 0.39, 0.21, 12)
        for sign in (-1, 1):
            p = (x, -20.5, 2.25)
            for j in range(1, 7):
                q = (x, -20.5 + sign * 3.7 * (j / 6) ** 2, 2.25 + 0.76 * j)
                b.pipe("enamel", p, q, 0.19 - j * 0.011, 0.18 - j * 0.011)
                p = q
        box("basalt", x, -20.5, 0.04, 3, 1.7, 0.19)
    # Overhang with panel seams, recessed linear lighting and shadow reveal.
    box("soffit", 0, -4.85, 9.3, 300, 10, 1.1)
    box("graphite", 0, -9.87, 10.42, 300, 0.17, 0.15)
    box("lamp", 0, -9.7, 9.255, 300, 0.11, 0.05)
    for x in np.arange(-150, 150, 2.5):
        box("satin", x, -4.88, 9.281, 0.018, 9.78, 0.021)
    for y in (-7, -3):
        box("lamp", 0, y, 9.26, 300, 0.085, 0.055)
    # Glass vestibules in the observed style. Only the centre is identified.
    for x in range(-108, 109, 54):
        box("enamel", x, -1.75, 0.2, 16, 3, 5)
        box("weather", x, -3.29, 0.2, 14, 0.08, 4.3)
        box("enamel", x, -3.35, 4.26, 17, 1.05, 0.95)
        box("reflection", x, -3.29, 5.21, 16, 0.09, 3.93)
        for a in range(-7, 8):
            box("chrome", x + a, -3.37, 0.24, 0.064, 0.095, 4.02)
            box("framing", x + a, -3.355, 5.21, 0.025, 0.04, 4.03)
        for h in (0.43, 1.2, 1.32, 3.74):
            box("enamel", x, -3.385, h, 14, 0.04, 0.046)
        for dx in (-4, 0, 4):
            box("chrome", x + dx, -3.46, 0.2, 2.82, 0.12, 3.48)
            box("glazing", x + dx, -3.54, 0.27, 2.65, 0.08, 3.26)
            box("chrome", x + dx, -3.6, 0.27, 0.05, 0.04, 3.26)
            for h in (1.2, 1.34):
                box("enamel", x + dx, -3.6, h, 2.67, 0.04, 0.06)
        if x == 0:
            b.sign("green", "3", x, -3.49, 6.42, 1.12, 1.85)
            b.sign("framing", "国内出发", x, -3.89, 4.88, 1.92, 0.41)
            b.sign("framing", "Domestic Departures", x, -3.89, 4.53, 2.32, 0.18)
            box("green", -1.65, -3.89, 4.39, 0.72, 0.03, 0.7)
            b.sign("lettering", "✈", -1.65, -3.93, 4.73, 0.51, 0.49)
    for side in (-1, 1):
        for j in range(12):
            box("roadmark", side * 20, -9.7 - 0.78 * j, 0.039, 4.8, 0.38, 0.012)
    for x in (-57, -3.3, 51):
        box("darksign", x, -8.33, 0.19, 0.32, 0.9, 2.8)
        box("satin", x, -8.34, 0.25, 0.34, 0.84, 1.52)
        if x == -3.3:
            b.sign("green", "3", x - 0.17, -8.33, 2.62, 0.37, 0.54, True)
            b.sign("lettering", "国内出发", x - 0.17, -8.33, 2.14, 0.72, 0.17, True)
            b.sign(
                "lettering",
                "Domestic Departures",
                x - 0.17,
                -8.33,
                1.98,
                0.74,
                0.07,
                True,
            )
    for i in range(-20, 21):
        x = i * 2.75
        if abs(x + 3.3) < 1:
            continue
        last = 0.055
        for a, c in pairwise(np.linspace(-1.35, 1.55, 7)):
            r = 0.31
            b.pipe(
                "basalt",
                (x, -8.49, 0.5 + r * math.sin(a)),
                (x, -8.49, 0.5 + r * math.sin(c)),
                last,
                r * math.cos(c),
                14,
            )
            last = r * math.cos(c)
    b.place(origin, 0)


def seats(b, x, y, sign):
    box = b.block
    box("framing", x, y, 0.28, 0.1, 3.88, 0.106)
    for d in (-1.43, 1.43):
        box("chrome", x, y + d, 0.03, 0.68, 0.072, 0.046)
        box("satin", x, y + d, 0.06, 0.1, 0.082, 0.29)
    # Bent seat shell with a continuous upholstered back and armrests.
    for j in range(6):
        cy = y + (j - 2.5) * 0.64
        profile = [
            (0.32, 0.42),
            (0.29, 0.46),
            (-0.1, 0.42),
            (-0.17, 0.46),
            (-0.28, 0.91),
            (-0.32, 0.96),
            (-0.36, 0.95),
            (-0.24, 0.44),
            (-0.15, 0.365),
            (0.3, 0.38),
            (0.32, 0.42),
        ]
        pts = [(x + sign * dx, h) for dx, h in profile]
        for (a, h), (c, k) in pairwise(pts):
            b.add(
                "seat" if j % 4 else "linen",
                quad(
                    (a, cy - 0.29, h),
                    (a, cy + 0.29, h),
                    (c, cy + 0.29, k),
                    (c, cy - 0.29, k),
                ),
            )
        for d in (-0.29, 0.29):
            for a, i, jj, k in [(0, 1, 8, 9), (1, 2, 8, 8), (2, 3, 7, 8), (3, 5, 6, 7)]:
                b.add(
                    "shell",
                    quad(*[(pts[m][0], cy + d, pts[m][1]) for m in (a, i, jj, k)]),
                )
    for j in range(7):
        cy = y + (j - 3) * 0.64
        box("chrome", x, cy, 0.32, 0.046, 0.046, 0.31)
        box("framing", x, cy, 0.625, 0.44, 0.058, 0.045)


def pier(mesh, origin, angle):
    # The front glazing lies at local y=-24. x follows the mapped window line.
    b = Bay(mesh, "Pier")
    box = b.block
    box("polished", 0, 0, 0.008, 120, 47, 0.026)
    box("wool", 2, -16.3, 0.035, 104, 14.65, 0.012)
    for i in range(-4, 5):
        x = 12 * i
        for y in (-20, -7.7, 7.7, 20):
            b.pipe("enamel", (x, y, 0.04), (x, y, 5.55), 0.42, n=20)
            b.pipe("satin", (x, y, 0.043), (x, y, 0.16), 0.434, n=20)
        for j in range(4):
            box("satin", x + j * 3, -23.7, 0, 0.10, 0.18, 5.9)
    for h in (0.24, 1.1, 4.1, 5.23):
        box("satin", 0, -23.7, h, 120, 0.16, 0.095)
    # Core retail volumes, exposed waiting bays on the apron side.
    for x, y, w in [
        (-38, -8, 24),
        (-7, -8, 15),
        (31, -8, 13),
        (-35, 8, 35),
        (0, 8, 26),
        (32, 8, 22),
    ]:
        sign = 1 if y > 0 else -1
        edge = y - 3 * sign
        box("enamel", x, y, 0.04, w, 6, 3.97)
        box("graphite", x, y, 3.92, w + 0.14, 6.25, 0.34)
        box("lamp", x, y, 4.26, w + 0.17, 6.28, 0.09)
        box("enamel", x, y, 4.35, w + 0.24, 6.35, 0.12)
        box(
            "timber" if y > 0 else "terracotta",
            x,
            edge - sign * 0.035,
            0.15,
            w - 1,
            0.1,
            3.55,
        )
        for dx in np.arange(-w / 2 + 1, w / 2 - 1, 1.5):
            box("framing", x + dx, edge - sign * 0.11, 0.2, 1.42, 0.08, 2.65)
            box("weather", x + dx, edge - sign * 0.18, 0.29, 1.34, 0.04, 2.46)
            box("lamp", x + dx, edge - sign * 0.20, 2.68, 1.34, 0.02, 0.034)
        for dx in (-w / 2 + 0.5, w / 2 - 0.5):
            for j in range(7):
                box(
                    "joint",
                    x + dx + (j - 3) * 0.105,
                    edge - sign * 0.14,
                    0.26,
                    0.026,
                    0.06,
                    2.25,
                )
        if y < 0:
            b.sign(
                "lettering",
                "TEA  &  BAKERY",
                x,
                edge + 0.17,
                3.35,
                3.8,
                0.33,
                back=True,
            )
        if y > 0:
            b.sign(
                "lettering",
                "COFFEE" if x == 0 else "XIAMEN",
                x,
                edge - 0.167,
                3.35,
                2.48,
                0.37,
            )
    # A pair of moving walks and its landing. No moving surface in physics.
    for y in (-1.04, 1.04):
        box("tread", -24, y, 0.04, 44, 1.58, 0.075)
        for i in (-1, 1):
            v = y + 0.84 * i
            box("satin", -24, v, 0.05, 44, 0.18, 0.29)
            box("railglass", -24, v, 0.34, 43.6, 0.055, 0.61)
            box("black", -24, v, 0.958, 43.7, 0.104, 0.076)
            box("lamp", -24, v, 0.31, 43.72, 0.184, 0.025)
        for x in (-45.91, -2.12):
            box("gate", x, y, 0.115, 0.12, 1.53, 0.015)
    for x, caption in [
        (-32, "B64-73  |  B74"),
        (-12, "B65-71  |  B72"),
        (12, "B65-71  |  B72"),
        (38, "B65-70  |  B71"),
    ]:
        for dy in (-2.1, 2.1):
            box("framing", x, dy, 3.97, 0.03, 0.03, 1.95)
        box("darksign", x, 0, 3.27, 0.17, 5.5, 0.83)
        box("graphite", x - 0.01, 0, 3.27, 0.18, 5.5, 0.29)
        for dy in (-1.82, 1.82):
            box("green", x - 0.095, dy, 3.605, 0.04, 0.35, 0.35)
            b.sign("lettering", "✈", x - 0.13, dy, 3.78, 0.26, 0.27, True)
        b.sign("lettering", caption, x - 0.10, 0, 3.815, 3.1, 0.32, True)
        b.sign("lettering", "↑", x - 0.102, 2.33, 3.80, 0.32, 0.34, True)
        b.sign("lettering", "→", x - 0.102, -2.33, 3.80, 0.37, 0.34, True)
        b.sign(
            "lettering",
            "卫生间    Toilet      ·      饮用水    Drinking Water",
            x - 0.103,
            0,
            3.42,
            3.4,
            0.135,
            True,
        )
    for x in (-22, 18):
        box("soffit", x, -22, 0.04, 5.5, 2, 4.25)
        box("weather", x, -20.97, 0.06, 3.4, 0.12, 2.76)
        for dx in (-1.62, 0, 1.62):
            box("satin", x + dx, -20.89, 0.04, 0.055, 0.07, 2.82)
        for h in (1.07, 1.19):
            box("enamel", x, -20.87, h, 3.42, 0.043, 0.044)
        box("framing", x, -20.87, 2.59, 3.48, 0.08, 0.46)
        for side in (-1, 1):
            box(
                "blue" if side == 1 else "terracotta",
                x + 0.845 * side,
                -20.80,
                2.63,
                1.63,
                0.065,
                0.38,
            )
            b.sign(
                "lettering",
                "登机口" if side == 1 else "GATES",
                x + 0.845 * side,
                -20.754,
                2.82,
                0.88,
                0.17,
                back=True,
            )
        # The number is a visual reference, not a surveyed gate coordinate.
        for dx in (-2.65, 2.65):
            box("darksign", x + dx, -19.5, 0.06, 1.12, 0.3, 2.93)
            box("blue", x + dx, -19.5, 1.76, 1.16, 0.31, 0.37)
            b.sign(
                "lettering",
                "登机口   GATE",
                x + dx,
                -19.3,
                2.28,
                0.79,
                0.087,
                back=True,
            )
            b.sign("lettering", "XIAMEN", x + dx, -19.30, 1.955, 0.72, 0.136, back=True)
            for h in (1.16, 1.28, 1.4, 1.52):
                box("satin", x + dx, -19.337, h, 0.85, 0.015, 0.015)
        for dx in (-1.6, -0.3, 1.1):
            for dy in (-17.5, -15, -12.5, -10):
                b.pipe("chrome", (x + dx, dy, 0.05), (x + dx, dy, 0.92), 0.033, n=6)
                b.pipe("satin", (x + dx, dy, 0.06), (x + dx, dy, 0.10), 0.16, n=10)
            box("belt", x + dx, -13.75, 0.82, 0.025, 7.5, 0.082)
        for side in (-1, 1):
            for row in (6.2, 9.2, 12.2):
                for direction in (-1, 1):
                    seats(b, x + side * row + 0.40 * direction, -14, direction)
    # Signs face travellers approaching from the central aisle.
    for x, number in [(-22, "B73"), (18, "B72")]:
        for dx in (-2.65, 2.65):
            b.sign("gate", number, x + dx, -19.33, 2.63, 0.87, 0.335, back=True)
        b.sign("gate", number, x, -20.90, 3.55, 1.78, 0.58, back=True)
    b.place(origin, angle)
    c = Bay(mesh, "Baffles")
    c.block("black", 0, 0, 5.85, 120, 47.95, 0.09)
    for side in (-1, 1):
        for n in range(85):
            y = side * (4.18 + 0.23 * n)
            c.block("slat", 0, y, 5.51, 120, 0.154, 0.19)
        c.block("enamel", 0, side * 2.61, 5.42, 120, 3.04, 0.22)
        for i in range(-29, 30):
            c.block("joint", 2 * i, side * 2.61, 5.41, 0.012, 3.04, 0.02)
        for x in range(-58, 59, 4):
            for y in (3.5, 8.15, 14.4, 20.3):
                c.pipe("lamp", (x, y * side, 5.388), (x, y * side, 5.421), 0.095)
    c.block("sunstrip", 0, 0, 5.59, 120, 2.22, 0.12)
    for x in range(-60, 61, 3):
        c.block("fin", x, 0, 5.51, 0.08, 2.3, 0.11)
    c.place(origin, angle)


def add_details(mesh, t, cx, front, z, f):
    curb = (cx, front, z)
    exterior(mesh, curb)
    # Fit the airport-facing edge from the current map, with no gate survey.
    edge = next(
        (p, q)
        for p, q in pairwise(t.exterior.coords)
        if min(p[0], q[0]) > 410 and max(p[1], q[1]) < -235 and abs(p[0] - q[0]) > 205
    )
    a, b = sorted(edge)
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    x = (a[0] + b[0]) / 2
    y = (a[1] + b[1]) / 2
    anchor = (x - 24 * math.sin(angle), y + 24 * math.cos(angle), f)
    pier(mesh, anchor, angle)
    return dict(curb=dict(origin=curb, angle=0), pier=dict(origin=anchor, angle=angle))
