"""Build cases and bags in Blender from their specs.

One set of functions makes every size: radii, ribs, wheels and rails all come
from luggage_spec.py.
"""

import math

import luggage_shape as shape
import numpy as np
from luggage_spec import CASTOR_SIDES, CASTOR_TRAIL, GRIP, POCKET, SPECS


def turn(axis, degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return np.array(
        {
            "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
            "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
            "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
        }[axis]
    )


def moved(part, at, rotation=None):
    points, faces = part[0], part[1]
    if rotation is not None:
        points = points @ np.asarray(rotation).T
    return points + np.asarray(at, float), faces


def loop(spec, x, out=0.0, *, body=None, middle=None, step=0.012):
    """A closed path around the body at depth x, `out` from its surface."""
    _, w, h = body or spec.body
    points, normals = shape.rounded_rect((w / 2, h / 2), spec.outline, step=step)
    points = points + normals * out
    high = spec.bottom + h / 2 if middle is None else middle
    path = np.column_stack([np.full(len(points), x), np.add(points, (0, high))])
    return path, np.column_stack([np.zeros(len(points)), normals])


def hull(spec, ribs=None):
    """The moulded shell, standing at its height, with ribs pressed in."""
    _, w, h = spec.body
    extra = [(), (), ()]
    if ribs:
        along, pitch, wide, deep, count, end = ribs
        # Ribs need a finer grid across them than anything else on the shell.
        across = np.arange(-count * pitch / 2, count * pitch / 2 + 1e-9, wide / 7)
        extra[1 if along == "z" else 2] = across
        extra[0] = spec.body[0] / 2 - 0.004 * np.arange(1, 24)
    skin = shape.moulded(
        spec.body, spec.outline, spec.edge, step=0.006, fine=0.003, extra=extra
    )
    x, y, z = skin.points.T
    face = np.abs(skin.normals[:, 0])
    crown = (1 - (2 * y / w) ** 2) * (1 - (2 * z / h) ** 2)
    offset = 0.0045 * face * np.maximum(crown, 0)
    if ribs:
        # They run over the edges and stop short of the zip on the narrow sides.
        past = np.where(face > 0.5, 0, np.maximum(end - np.abs(x), 0))
        pressed = shape.groove(y if along == "z" else z, pitch, count, wide, past)
        offset -= deep * pressed * shape.ease((np.abs(x) - end + 0.004) / 0.006)
    skin = shape.pushed(skin, offset)
    # Published depths include the dome of the faces.
    points = skin.points * (spec.body[0] / np.ptp(skin.points[:, 0]), 1, 1)
    points[:, 2] += spec.bottom + h / 2
    return shape.Skin(points, skin.faces, skin.normals)


def wells(spec, skin):
    """Lift the bottom around each wheel, or the wheel would sink into it."""
    cx, cy = spec.castor
    x, y, z = skin.points.T
    if spec.spinner:
        inside = (0.050 - np.hypot(np.abs(x) - cx, np.abs(y) - cy)) / 0.014
    else:
        inside = np.minimum(x - cx + 0.052, np.abs(y) - cy + 0.030) / 0.012
    roof = spec.wheel + 0.008
    lift = np.maximum(roof - z, 0) * shape.ease(inside)
    if spec.spinner:
        lift = lift * (skin.normals[:, 2] < 0.2)
    points = skin.points + np.outer(lift, (0, 0, 1))
    return shape.Skin(points, skin.faces, shape.normals_of(points, skin.faces))


def split(skin, low, high):
    """The two halves of a shell on either side of the band low < x < high."""
    x = skin.points[:, 0]
    parts = []
    for side in (x <= low, x >= high):
        faces = skin.faces[side[skin.faces].all(1)]
        used, new = np.unique(faces, return_inverse=True)
        parts.append(
            shape.Skin(skin.points[used], new.reshape(-1, 4), skin.normals[used])
        )
    return parts


class Builder:
    """Turns arrays into Blender objects under one root."""

    def __init__(self, name):
        import bpy

        self.name = name
        self.col = bpy.data.collections.new(f"Luggage.{name}")
        bpy.context.scene.collection.children.link(self.col)
        self.root = self.empty("Root")

    def empty(self, name, parent=None, at=(0, 0, 0)):
        import bpy

        obj = bpy.data.objects.new(f"{self.name}.{name}", None)
        obj.empty_display_size = 0.02
        self.col.objects.link(obj)
        obj.parent = parent
        obj.location = at
        return obj

    def add(self, name, part, material, *, parent=None, wear=None, dust=None, sharp=40):
        """Link one mesh. Wear defaults to how far a normal is from any axis."""
        import bpy

        points, faces = np.asarray(part[0], float), np.asarray(part[1])
        mesh = bpy.data.meshes.new(f"{self.name}.{name}")
        mesh.vertices.add(len(points))
        mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, np.int32))
        mesh.update(calc_edges=True)
        mesh.validate()
        mesh.shade_smooth()
        if sharp:
            mesh.set_sharp_from_angle(angle=math.radians(sharp))
        if wear is None:
            normals = shape.normals_of(points, faces)
            wear = ((1 - np.abs(normals).max(1)) / 0.42) ** 1.3
        if dust is None:
            dust = np.exp(-np.maximum(points[:, 2], 0) / 0.05)
        for key, value in (("wear", wear), ("dust", dust)):
            data = np.broadcast_to(np.asarray(value, np.float32), len(mesh.vertices))
            layer = mesh.attributes.new(key, "FLOAT", "POINT")
            layer.data.foreach_set("value", np.ascontiguousarray(data))
        mesh.materials.append(material)
        obj = bpy.data.objects.new(f"{self.name}.{name}", mesh)
        self.col.objects.link(obj)
        obj.parent = parent or self.root
        return obj


def ring(b, name, spec, x, material, profile, out=0.0, **kwargs):
    """Sweep a profile all the way around the case at depth x."""
    path, normals = loop(spec, x, out)
    return b.add(
        name, shape.tube(path, normals, profile, closed=True), material, **kwargs
    )


def band(wide, high, bevel=0.0006):
    """A flat strip's profile with broken edges."""
    a, h, c = wide / 2, high / 2, bevel
    right = [(a - c, -h), (a, -h + c), (a, h - c), (a - c, h)]
    return [*right, *((-x, y) for x, y in reversed(right))]


def carry_handle(b, at, side, looks, *, long=0.150, wide=0.026, rise=0.009, soft=False):
    """A flexible carry handle between two mounts, on top or on the +Y side."""
    t = np.linspace(-1, 1, 25)
    hump = (1 - np.abs(t) ** 4) * rise
    thick = 0.012 if soft else 0.0065
    # Local frame: X along the handle, Z away from the case.
    path = np.column_stack([t * long / 2, 0 * t, hump - thick / 2])
    grip = shape.tube(
        path, np.tile((0, 0, 1.0), (25, 1)), shape.oval(wide, thick, power=3.2)
    )
    spin = turn("z", 90) if side == "top" else turn("y", 90) @ turn("z", 90)
    if side == "side":
        spin = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    b.add("Grip strap", moved(grip, at, spin), looks["strap"], dust=0.15)
    for s in (-1, 1):
        mount = shape.pebble((0.034, wide + 0.008, 0.012), power=5)
        mount = moved(mount, (s * (long / 2 - 0.004), 0, 0.0))
        b.add("Grip mount", moved(mount, at, spin), looks["trim"], dust=0.15)


def trolley(b, spec, looks):
    """Bezel, two-stage rails and the grip."""
    x, high = spec.bar
    top = spec.bottom + spec.body[2]
    half = spec.rails / 2
    deep, wide = spec.rail
    bezel = shape.pebble((0.034, spec.rails + 0.058, 0.014), power=7, count=64)
    b.add("Bezel", moved(bezel, (x, 0, top - 0.0035)), looks["trim"], dust=0.2)
    foot = high - 0.052
    joint = top + max(0.03, 0.54 * (foot - top))
    for s in (-1, 1):
        up = np.array([[1.0, 0, 0]] * 2)
        for name, low, end, cut in (
            ("Rail outer", top - 0.03, joint, 0.0),
            ("Rail inner", max(joint - 0.15, top - 0.03), foot + 0.02, 0.0045),
        ):
            path = np.array([[x, s * half, low], [x, s * half, end]])
            section = shape.oval(wide - cut, deep - cut, power=6, count=24)
            b.add(name, shape.tube(path, up, section), looks["rail"], dust=0.05)
        collar = shape.pebble((deep + 0.004, wide + 0.004, 0.016), power=6)
        b.add("Rail collar", moved(collar, (x, s * half, joint - 0.004)), looks["trim"])
        socket = shape.pebble((deep + 0.007, wide + 0.007, 0.007), power=6)
        b.add("Rail socket", moved(socket, (x, s * half, top + 0.003)), looks["dark"])
    # The grip bends down into the rails, thicker where the hand closes.
    bend, points = 0.017, []
    for s, start in ((-1, math.pi), (1, math.pi / 2)):
        corner = [
            (s * (half - bend) + bend * math.cos(a), high - bend + bend * math.sin(a))
            for a in start - np.linspace(0, math.pi / 2, 9)
        ]
        leg = [(s * half, foot + k * 0.009) for k in range(4)]
        points += leg + corner if s < 0 else corner + leg[::-1]
    points = np.array(points)
    way = shape.unit(np.gradient(points, axis=0))
    out = np.column_stack([np.zeros(len(way)), -way[:, 1], way[:, 0]])
    path = np.column_stack([np.full(len(points), x), points])
    profile = shape.oval(*GRIP, power=2.6, count=24)
    b.add("Handle", shape.tube(path, out, profile), looks["grip"], dust=0.0, wear=0.35)
    button = shape.pebble((0.013, 0.036, 0.006), power=4)
    b.add("Handle button", moved(button, (x, 0, high + GRIP[1] / 2)), looks["trim"])


def wheel(b, parent, radius, wide, looks, *, y=0.0, face=(1, -1)):
    """A tyre with a dished hub; `face` lists the sides on which it shows."""
    flat = turn("x", -90)
    r, w = radius, wide / 2
    tyre = [(r * 0.70, -w), (r - 0.003, -w), (r - 0.0008, -w + 0.0016)]
    tyre += [(r, -w * 0.4), (r, w * 0.4)]
    tyre += [(r - 0.0008, w - 0.0016), (r - 0.003, w), (r * 0.70, w)]
    ring = shape.turned(tyre)
    film = 0.25 + 0.75 * (np.hypot(*ring[0][:, :2].T) > r - 0.002)
    b.add(
        "Tyre",
        moved(ring, (0, y, 0), flat),
        looks["tread"],
        parent=parent,
        wear=0.4,
        dust=film,
    )
    hub = [(r * 0.71, -w + 0.0012), (r * 0.71, w - 0.0012)]
    b.add(
        "Hub",
        moved(shape.turned(hub), (0, y, 0), flat),
        looks["hub"],
        parent=parent,
        dust=0.25,
        wear=0.4,
    )
    for s in face:
        cap = [
            (r * 0.30, -0.002),
            (r * 0.30, 0.0004),
            (r * 0.24, 0.0014),
            (0.0005, 0.0018),
        ]
        place = turn("x", -90 * s)
        b.add(
            "Hub cap",
            moved(shape.turned(cap, count=24), (0, y + s * w, 0), place),
            looks["trim"],
            parent=parent,
            dust=0.2,
        )
        rim = [
            (r * 0.62, -0.001),
            (r * 0.62, 0.0003),
            (r * 0.56, 0.0003),
            (r * 0.55, -0.001),
        ]
        b.add(
            "Hub rim",
            moved(shape.turned(rim), (0, y + s * w, 0), place),
            looks["dark"],
            parent=parent,
            dust=0.4,
        )


def castor(b, spec, k, at, looks):
    """A swivelling twin wheel. Its empties let the motion steer and spin it."""
    r = spec.wheel / 2
    trail = CASTOR_TRAIL
    swivel = b.empty(f"Castor.{k}", b.root, (*at, 0))
    axle = b.empty(f"Wheel.{k}", swivel, (-trail, 0, r))
    for s in (-1, 1):
        wheel(b, axle, r, 0.0115, looks, y=s * 0.0112, face=(s,))
    roof = spec.wheel + 0.008
    disc = [
        (0.021, roof - 0.013),
        (0.0235, roof - 0.010),
        (0.0235, roof - 0.002),
        (0.016, roof + 0.004),
    ]
    b.add("Fork disc", shape.turned(disc), looks["trim"], parent=swivel, dust=0.5)
    # The web between the tyres and a guard over them, one moulding in reality.
    a = np.linspace(math.radians(8), math.radians(172), 25)
    far = r + 0.0028
    path = np.column_stack([far * np.cos(a) - trail, 0 * a, r + far * np.sin(a)])
    out = np.column_stack([np.cos(a), 0 * a, np.sin(a)])
    guard = shape.tube(path, out, shape.oval(0.030, 0.0042, power=3.5, count=20))
    b.add("Fork guard", guard, looks["trim"], parent=swivel, dust=0.35)
    web = shape.pebble((r * 1.5, 0.0085, r * 1.35), power=2.6)
    web = moved(web, (-trail, 0, r * 1.30))
    b.add("Fork web", web, looks["trim"], parent=swivel, dust=0.35)


def cups(b, spec, looks):
    """Plastic cups that hold the castors and wrap the bottom corners."""
    skin = hull(spec)
    x, y, z = skin.points.T
    d, w, _ = spec.body
    # A rounded block around the corner, seen from any of its three sides.
    gap = (d / 2 - np.abs(x)) / 0.082, (w / 2 - np.abs(y)) / 0.086
    gap = np.abs([*gap, (z - spec.bottom) / 0.046])
    level = (1 - (gap**3.0).sum(0) ** (1 / 3.0)) * 4
    skin = wells(spec, skin)
    b.add(
        "Corner cup",
        shape.cover(skin, np.clip(level, -1, 1), 0.0022, under=0.0045)[:2],
        looks["trim"],
        sharp=0,
        wear=0.5,
        dust=0.35,
    )


def zipper(b, spec, xs, looks):
    """Tape, coils and the bound edges of the two shells."""
    low, high = min(xs) - 0.0105, max(xs) + 0.0105
    ring(
        b,
        "Zip tape",
        spec,
        (low + high) / 2,
        looks["tape"],
        band(high - low + 0.004, 0.002),
        out=-0.0028,
    )
    for x in xs:
        ring(
            b,
            "Zip coil",
            spec,
            x,
            looks["coil"],
            shape.oval(0.0062, 0.0026, count=10),
            out=-0.0014,
        )
    for x in (low, high):
        ring(
            b,
            "Piping",
            spec,
            x,
            looks["trim"],
            shape.oval(0.0046, 0.0052, count=12),
            out=-0.0004,
            dust=None,
        )
    return low, high


def number_lock(b, spec, x, z, looks, *, y=None):
    """A flush three-dial lock with both zip pulls parked in it."""
    y = spec.body[1] / 2 if y is None else y
    b.add(
        "Lock",
        moved(shape.pebble((0.034, 0.012, 0.066), power=6, count=48), (x, y, z)),
        looks["trim"],
    )
    b.add(
        "Lock plate",
        moved(shape.pebble((0.024, 0.003, 0.054), power=7), (x, y + 0.0055, z)),
        looks["steel"],
    )
    for k in range(3):
        dial = shape.turned(
            [(0.0052, -0.0022), (0.0056, -0.0014), (0.0056, 0.0014), (0.0052, 0.0022)],
            count=20,
        )
        b.add(
            "Lock dial",
            moved(dial, (x + 0.002, y + 0.0042, z + 0.004 - 0.0062 * k), None),
            looks["dark"],
        )
    key = shape.turned(
        [(0.0045, 0), (0.0045, 0.0012), (0.0038, 0.0016), (0.0012, 0.0014)], count=20
    )
    b.add(
        "Lock key",
        moved(key, (x, y + 0.0065, z + 0.018), turn("x", -90)),
        looks["steel"],
    )
    slot = shape.pebble((0.0012, 0.0012, 0.005), power=6, count=12)
    b.add("Lock slot", moved(slot, (x, y + 0.0083, z + 0.018)), looks["dark"])
    for s in (-1, 1):
        pull = shape.pebble((0.008, 0.0035, 0.024), power=4)
        b.add(
            "Zip pull",
            moved(pull, (x + s * 0.0055, y + 0.006, z - 0.043)),
            looks["steel"],
        )
        slide = shape.pebble((0.010, 0.006, 0.013), power=4)
        b.add(
            "Zip slider",
            moved(slide, (x + s * 0.0055, y + 0.0015, z - 0.053)),
            looks["steel"],
        )


def hard_case(b, spec, looks):
    """A zipped polycarbonate spinner."""
    small = spec.size[2] < 0.6
    xs = (0.0,) if small else (-0.012, 0.012)
    ribs = (
        ("z", 0.0265, 0.0105, 0.0036, 10, 0.036)
        if small
        else ("y", 0.0405, 0.0125, 0.0036, 13, 0.040)
    )
    low, high = zipper(b, spec, xs, looks)
    skin = wells(spec, hull(spec, ribs))
    for part in split(skin, low, high):
        b.add("Shell", part[:2], looks["shell"], sharp=0, wear=corners(spec, part))
    cups(b, spec, looks)
    return skin


def corners(spec, skin):
    """Wear of a shell: bottom corners most, edges some, faces hardly."""
    n = np.sort(np.abs(skin.normals), axis=1)
    three = np.clip(n[:, 0] / 0.45, 0, 1)
    two = np.clip(n[:, 1] / 0.70, 0, 1)
    high = (skin.points[:, 2] - spec.bottom) / spec.body[2]
    side = shape.ease((np.abs(skin.points[:, 1]) / (spec.body[1] / 2) - 0.93) / 0.07)
    return np.clip(three * (1.0 - 0.35 * high) + 0.30 * two + 0.22 * side + 0.05, 0, 1)


def feet(b, spec, looks):
    """Studs on the side the case is laid on."""
    y, d = -spec.body[1] / 2, spec.body[0]
    for z in (0.14, 0.86):
        for s in (-1, 1):
            foot = shape.turned(
                [(0.011, -0.004), (0.011, 0.003), (0.0085, 0.0062), (0.002, 0.0070)],
                count=24,
            )
            at = (s * d * 0.27, y, spec.bottom + z * spec.body[2])
            b.add("Side foot", moved(foot, at, turn("x", 90)), looks["trim"])


def framed_case(b, spec, looks):
    """A big check-in case: two shells in an aluminium frame, guarded corners."""
    rim = 0.0185
    skin = wells(spec, hull(spec, ("z", 0.0480, 0.0130, 0.0036, 9, 0.048)))
    for part in split(skin, -rim + 0.004, rim - 0.004):
        b.add("Shell", part[:2], looks["shell"], sharp=0, wear=corners(spec, part))
    ring(b, "Frame seal", spec, 0.0, looks["dark"], band(0.012, 0.004), out=-0.001)
    for s in (-1, 1):
        outer = [(0.0090, -0.004), (0.0090, 0.0018), (0.0072, 0.0034), (0.0045, 0.0034)]
        outer += [(0.0035, 0.0024), (-0.0035, 0.0024)]
        outer += [
            (-0.0045, 0.0034),
            (-0.0072, 0.0034),
            (-0.0090, 0.0018),
            (-0.0090, -0.004),
        ]
        ring(b, "Frame", spec, s * 0.0096, looks["frame"], outer, wear=0.45, sharp=30)
    guards(b, spec, looks)
    cups(b, spec, looks)
    for z in (0.27, 0.73):
        latch(b, spec, spec.bottom + z * spec.body[2], looks)
    return skin


def guards(b, spec, looks):
    """Metal caps on the top corners, each held by three rivets.

    The castor cups guard the bottom ones.
    """
    skin = hull(spec)
    points, normals = skin.points, skin.normals
    signs = np.sign(points - (0, 0, spec.bottom + spec.body[2] / 2))
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        here = (signs == (sx, sy, 1)).all(1)
        # The corner is where the normal leans equally to all three sides.
        apex = points[np.where(here, np.abs(normals).min(1), -1).argmax()]
        away = (np.abs(points - apex) ** 2.6).sum(1) ** (1 / 2.6)
        level = np.clip(np.where(here, (0.046 - away) / 0.012, -1), -1, 1)
        cap = shape.cover(skin, level, 0.0018, under=0.0045)
        b.add("Corner guard", cap[:2], looks["guard"], sharp=0, wear=0.55)
        for way in ((0.05, 0.6, 0.75), (0.75, 0.05, 0.6), (0.75, 0.6, 0.05)):
            aim = shape.unit(np.array(way) * (sx, sy, 1))
            score = normals @ aim - 30 * np.abs(away - 0.031)
            i = np.where(here, score, -99).argmax()
            dome = [
                (0.0040, -0.001),
                (0.0038, 0.0005),
                (0.0026, 0.0012),
                (0.0008, 0.0015),
            ]
            dome = moved(
                shape.turned(dome, count=20),
                points[i] + normals[i] * 0.0018,
                frame_to(normals[i]),
            )
            b.add("Rivet", dome, looks["steel"])


def frame_to(normal):
    """A rotation that takes +Z to a direction."""
    z = shape.unit(normal)
    x = shape.unit(np.cross((0, 1, 0) if abs(z[1]) < 0.9 else (1, 0, 0), z))
    return np.stack([x, np.cross(z, x), z], 1)


def latch(b, spec, z, looks):
    """A frame latch with its lever, dials and key."""
    y = spec.body[1] / 2
    b.add(
        "Latch base",
        moved(
            shape.pebble((0.058, 0.012, 0.058), power=7, count=56), (0, y + 0.0025, z)
        ),
        looks["steel"],
    )
    b.add(
        "Latch lever",
        moved(
            shape.pebble((0.036, 0.007, 0.040), power=6, count=48),
            (0.006, y + 0.0085, z),
        ),
        looks["frame"],
    )
    b.add(
        "Latch gap",
        moved(shape.pebble((0.040, 0.002, 0.044), power=7), (0.006, y + 0.0083, z)),
        looks["dark"],
    )
    key = shape.turned(
        [(0.0048, 0), (0.0048, 0.0014), (0.0040, 0.0018), (0.0012, 0.0016)], count=20
    )
    b.add(
        "Latch key",
        moved(key, (0.006, y + 0.0118, z + 0.006), turn("x", -90)),
        looks["dark"],
    )


def bag(size, outline, edge, at, *, crown=0.006, slack=0.0012, seed=1, step=0.006):
    """A stuffed fabric box: domed faces that are nowhere quite flat."""
    skin = shape.moulded(size, outline, edge, step=step, fine=0.003)
    _, y, z = skin.points.T
    face = np.abs(skin.normals[:, 0])
    dome = (1 - (2 * y / size[1]) ** 2) * (1 - (2 * z / size[2]) ** 2)
    offset = crown * face * np.maximum(dome, 0) ** 0.6
    offset += slack * shape.lumps(skin.points, 0.09, seed)
    skin = shape.pushed(skin, offset)
    return shape.Skin(skin.points + np.asarray(at, float), skin.faces, skin.normals)


def outline_of(size, outline, at, x, *, inset=0.0, low=None, step=0.008):
    """A path around a bag at depth x. With `low` it is open there, for a zip."""
    points, normals = shape.rounded_rect((size[1] / 2, size[2] / 2), outline, step=step)
    points = points - normals * inset
    path = np.column_stack([np.full(len(points), x), np.add(points, at[1:])])
    normals = np.column_stack([np.zeros(len(points)), normals])
    if low is not None:
        start = int(path[:, 2].argmin())
        path, normals = np.roll(path, -start, 0), np.roll(normals, -start, 0)
        high = path[:, 2] > low
        path, normals = path[high], normals[high]
        if path[0, 1] > path[-1, 1]:
            path, normals = path[::-1], normals[::-1]
    return path, normals


def welt(b, size, outline, edge, at, x, looks, material="cloth2"):
    """The piped seam along an edge of a bag."""
    side = np.sign(x - at[0])
    path, normals = outline_of(
        size, outline, at, x - side * 0.3 * edge, inset=0.3 * edge
    )
    normals = normals + np.array([side, 0, 0])
    cord = shape.tube(path, normals, shape.oval(0.0052, 0.0052, count=10), closed=True)
    b.add("Welt", cord, looks[material], wear=0.7, sharp=0)


def zip_line(b, path, normals, looks, *, tape=0.026, pulls=(0.5,)):
    """A coil zip on its tape along an open path, with sliders and pulls."""
    path = path + normals * 0.0006
    b.add(
        "Zip tape",
        shape.tube(path, normals, band(tape, 0.0022)),
        looks["tape"],
        sharp=0,
        dust=0.15,
    )
    coil = shape.tube(
        path + normals * 0.0012, normals, shape.oval(0.0060, 0.0028, count=10)
    )
    b.add("Zip coil", coil, looks["coil"], sharp=0, dust=0.1)
    way = shape.unit(np.gradient(path, axis=0))
    for share in pulls:
        i = round(share * (len(path) - 1))
        frame = np.stack([way[i], np.cross(normals[i], way[i]), normals[i]], 1)
        slide = shape.pebble((0.013, 0.0095, 0.0055), power=4)
        b.add(
            "Zip slider",
            moved(slide, path[i] + 0.0025 * normals[i], frame),
            looks["steel"],
        )
        # Pulls hang down whatever way the zip runs.
        pull = shape.pebble((0.0024, 0.0085, 0.034), power=4)
        at = path[i] + 0.0062 * normals[i] - (0, 0, 0.018)
        face = (
            frame_to((0, 0, 1)) if abs(normals[i][2]) > 0.8 else side_frame(normals[i])
        )
        b.add("Zip pull", moved(pull, at, face), looks["coil"])


def side_frame(normal):
    """X along a level direction, Z up."""
    x = shape.unit(np.array([normal[0], normal[1], 0]))
    return np.stack([x, np.cross((0, 0, 1), x), (0, 0, 1)], 1)


def soft_case(b, spec, looks):
    """A two-wheeled fabric case with front pockets."""
    d, w, h = spec.body
    # Stuffed faces bulge by a few millimetres, which published sizes include.
    d -= 0.014
    size, at = (d - POCKET, w, h), (POCKET / 2, 0, spec.bottom + h / 2)
    front, back = -d / 2 + POCKET, d / 2
    skin = wells(spec, bag(size, spec.outline, spec.edge, at, crown=0.004, seed=3))
    b.add("Body", skin[:2], looks["cloth"], sharp=0, wear=corners(spec, skin))
    for x in (front, back):
        welt(b, size, spec.outline, spec.edge, at, x, looks)
    path, normals = outline_of(
        size, spec.outline, at, front + 0.040, low=spec.bottom + 0.10
    )
    zip_line(b, path, normals, looks, pulls=(0.60, 0.62))
    path, normals = outline_of(
        size, spec.outline, at, front + 0.076, low=spec.bottom + 0.10
    )
    zip_line(b, path, normals, looks, tape=0.018, pulls=())
    for low, high, deep, seed in (
        (0.018, 0.318, POCKET, 5),
        (0.330, 0.500, POCKET - 0.012, 8),
    ):
        box = (deep + 0.03, w - 0.046, high - low)
        middle = (front - deep / 2 + 0.015, 0, spec.bottom + (low + high) / 2)
        pocket = bag(box, 0.030, 0.013, middle, crown=0.009, slack=0.002, seed=seed)
        b.add("Pocket", pocket[:2], looks["cloth"], sharp=0)
        welt(b, box, 0.030, 0.013, middle, middle[0] - box[0] / 2, looks)
        path, normals = outline_of(
            box, 0.030, middle, front - deep * 0.45, low=middle[2] - box[2] * 0.22
        )
        zip_line(b, path, normals, looks, tape=0.020, pulls=(0.70,))
    patch = shape.pebble((0.004, 0.052, 0.017), power=6)
    b.add(
        "Patch",
        moved(patch, (front - POCKET + 0.0025, 0, spec.bottom + 0.435)),
        looks["steel"],
    )
    # Hard corners: housings of the wheels behind, a skid plate in front.
    x, y, z = skin.points.T
    cx, cy = spec.castor
    house = np.minimum((x - cx + 0.060) / 0.02, (np.abs(y) - cy + 0.040) / 0.02)
    house = np.minimum(house, (spec.bottom + 0.100 - z) / 0.02)
    b.add(
        "Wheel housing",
        shape.cover(skin, np.clip(house, -1, 1), 0.0028)[:2],
        looks["trim"],
        sharp=0,
    )
    plate = np.minimum((spec.bottom + 0.030 - z) / 0.012, (cx - 0.066 - x) / 0.012)
    b.add(
        "Skid plate",
        shape.cover(skin, np.clip(plate, -1, 1), 0.0022)[:2],
        looks["trim"],
        sharp=0,
    )
    for s in (-1, 1):
        foot = shape.pebble((0.030, 0.046, spec.bottom + 0.02), power=5)
        b.add(
            "Foot",
            moved(foot, (front + 0.035, s * (w / 2 - 0.055), (spec.bottom + 0.02) / 2)),
            looks["trim"],
        )
        cheek = shape.pebble((0.050, 0.004, 0.062), power=3)
        for side in (-1, 1):
            b.add(
                "Wheel cheek",
                moved(cheek, (cx - 0.004, s * (cy + side * 0.0165), 0.056)),
                looks["trim"],
                dust=0.4,
            )
    top = spec.bottom + h
    carry_handle(b, (0.012, 0, top), "top", looks, long=0.170, wide=0.032, soft=True)
    carry_handle(
        b,
        (0.062, w / 2, spec.bottom + 0.5 * h),
        "side",
        looks,
        long=0.170,
        wide=0.032,
        soft=True,
    )
    axle = b.empty("Wheel.0", b.root, (cx, 0, spec.wheel / 2))
    for s in (-1, 1):
        wheel(b, axle, spec.wheel / 2, 0.024, looks, y=s * cy)


def over_edge(spec, *, drop=0.03):
    """Depths and heights from the carry handle over the front edge of the top."""
    top, front = spec.bottom + spec.body[2], -spec.body[0] / 2
    if spec.kind == "soft":
        edge = front + POCKET
        return [
            (0.012, top + 0.012),
            (edge + 0.02, top + 0.006),
            (edge - 0.008, top - 0.012),
            (front - 0.004, top - 0.050),
        ]
    return [
        (-0.022, top + 0.010),
        (front + 0.045, top + 0.005),
        (front + 0.012, top - 0.006),
        (front - 0.002, top - drop),
    ]


def draped(b, name, spec, y, looks, look, wide, thick, path):
    """A strip lying over the front edge at width y, along (depth, height)."""
    path = curve(path, 45)
    points = np.column_stack([path[:, 0], np.full(len(path), y), path[:, 1]])
    way = shape.unit(np.gradient(path, axis=0))
    out = np.column_stack([way[:, 1], 0 * way[:, 0], -way[:, 0]])
    strip = shape.tube(points, out, band(wide, thick, thick / 5))
    return b.add(name, strip, looks[look], sharp=0, dust=0.0, wear=0), len(points)


def name_tag(b, spec, y, looks, *, lean=7):
    """A blank address tag hanging from the carry handle."""
    path = over_edge(spec)
    x, z = path[-1]
    path.append((x - 0.003, z - 0.030))
    draped(b, "Tag strap", spec, y, looks, "strap", 0.010, 0.0022, path)
    face = turn("x", lean)
    for name, size, look, out, low in (
        ("Tag", (0.0036, 0.058, 0.098), "leather", 0.006, 0.072),
        ("Tag card", (0.0012, 0.044, 0.062), "paper", 0.0078, 0.078),
    ):
        part = shape.pebble(size, power=7, count=48)
        at = np.array([x - out, y, z - 0.02]) + face @ (0, 0, -low + 0.02)
        b.add(name, moved(part, at, face), looks[look], dust=0.05, wear=0.2)


def bag_strip(b, spec, y, looks, *, long=0.20):
    """The airline's paper strip: around a handle, its ends stuck together."""
    path = over_edge(spec, drop=0.04)
    x, z = path[-1]
    path += [(x - 0.007, z - 0.35 * long), (x - 0.004, z - long)]
    obj, count = draped(b, "Bag strip", spec, y, looks, "strip", 0.046, 0.0008, path)
    share = np.repeat(np.linspace(0, 1, count), 8)
    side = np.tile([1, 1, 1, 1, 0, 0, 0, 0], count)
    spot = np.vstack([np.column_stack([share, side]), [[0, 0.5], [1, 0.5]]])
    uv = obj.data.uv_layers.new(name="UV")
    index = np.empty(len(obj.data.loops), np.int32)
    obj.data.loops.foreach_get("vertex_index", index)
    uv.data.foreach_set("uv", spot[index].astype(np.float32).ravel())


def settle(points, faces, stiff, *, frames=40, pressure=6.0, grow=0.03):
    """Let cloth with a little too much fabric buckle around its stiff parts.

    Noise never folds the way a stuffed bag does. Returns the settled mesh, one
    level smoother.
    """
    import bpy

    mesh = bpy.data.meshes.new("Settle")
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    obj = bpy.data.objects.new("Settle", mesh)
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    pins = obj.vertex_groups.new(name="Pin")
    for i in np.flatnonzero(stiff > 0):
        pins.add([int(i)], float(stiff[i]), "REPLACE")
    cloth = obj.modifiers.new("Cloth", "CLOTH")
    s = cloth.settings
    s.quality, s.mass, s.air_damping = 10, 0.1, 5
    s.effector_weights.gravity = 0.25
    s.tension_stiffness = s.compression_stiffness = 25
    s.shear_stiffness, s.bending_stiffness = 8, 0.35
    s.vertex_group_mass, s.pin_stiffness = "Pin", 1.0
    s.shrink_min = -grow
    s.use_pressure, s.uniform_pressure_force = True, pressure
    cloth.point_cache.frame_start, cloth.point_cache.frame_end = 1, frames
    smooth = obj.modifiers.new("Smooth", "SUBSURF")
    smooth.levels = 1
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
    done = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(len(done.vertices) * 3, np.float32)
    done.vertices.foreach_get("co", out)
    quads = np.array([list(p.vertices) for p in done.polygons])
    bpy.data.objects.remove(obj)
    scene.frame_set(1)
    out = out.reshape(-1, 3).astype(float)
    return shape.Skin(out, quads, shape.normals_of(out, quads))


def grounded(skin):
    """What bulges into the floor lies flat on it."""
    points = skin.points.copy()
    points[:, 2] = np.maximum(points[:, 2], 0.0020)
    return shape.Skin(points, skin.faces, shape.normals_of(points, skin.faces))


def onto(skin, path, *, lift=0.0):
    """Lay a path on a surface: nearest points and the normals there."""
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons(skin.points.tolist(), skin.faces.tolist())
    points = np.asarray(path, float)
    # A zip or strap is stiffer than the cloth: it bridges the small folds.
    for rounds in (5, 2):
        hits = [tree.find_nearest(p) for p in points.tolist()]
        points = calm([h[0] for h in hits], rounds)
        normals = shape.unit(calm([h[1] for h in hits], 12))
    return points + normals * lift, normals


def calm(path, rounds):
    """Smooth a path, keeping its ends."""
    path = np.array(path, float)
    for _ in range(rounds):
        path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    return path


def near(points, path, reach):
    """1 for points on a path, falling to 0 at `reach`."""
    gap = np.linalg.norm(points[:, None] - np.asarray(path)[None], axis=2).min(1)
    return shape.ease(1.6 * (1 - gap / reach))


def webbing(b, name, points, normals, looks, *, wide=0.022, thick=0.0018, look="web"):
    b.add(
        name,
        shape.tube(points, normals, band(wide, thick, 0.0004)),
        looks[look],
        sharp=0,
        dust=0.1,
    )


def curve(points, count=40):
    """A smooth path through a few points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(0, 1, max(2, count // (len(p) - 3)), endpoint=i == len(p) - 3)[
            :, None
        ]
        a, m, n, z = p[i - 1 : i + 3]
        out.append(
            0.5
            * (
                2 * m
                + (n - a) * t
                + (2 * a - 5 * m + 4 * n - z) * t**2
                + (3 * m - a - 3 * n + z) * t**3
            )
        )
    return np.concatenate(out)


def pack(b, spec, looks):
    """A travel backpack that stands on its base, straps at +X."""
    d, w, h = spec.body
    # The stuffed panels bulge past the seams, and the size includes that.
    h -= 0.010
    deep = d - 0.048
    back = d / 2 - 0.012

    def slim(x, z):
        """Thinner towards the top, with the back panel straight."""
        return back - (back - x) * (1 - 0.42 * shape.ease((z / h - 0.25) / 0.85))

    size, at = (deep, w - 0.02, h), (back - deep / 2, 0, h / 2)
    skin = shape.moulded(size, 0.085, 0.045, step=0.009, fine=0.007)
    points = skin.points + at
    stiff = shape.ease((points[:, 0] - back + 0.022) / 0.012)
    stiff = np.maximum(stiff, shape.ease((0.020 - points[:, 2]) / 0.014))
    points[:, 0] = slim(points[:, 0], points[:, 2])
    arch, _ = outline_of(size, 0.085, at, 0, low=0.10)
    arch[:, 0] = slim(back - deep * 0.50, arch[:, 2])
    y = np.linspace(-0.105, 0.105, 24)
    line = np.column_stack([np.zeros(24), y, np.full(24, 0.335)])
    line[:, 0] = slim(back - deep, line[:, 2]) - 0.004
    # Zips and seams hold the cloth, and the panels between them bulge.
    seam, _ = outline_of(size, 0.085, at, 0, low=0.02, inset=0.013)
    seam[:, 0] = slim(back - deep, seam[:, 2]) + 0.013
    for path, hold in ((arch, 0.95), (line, 0.7), (seam, 0.8)):
        stiff = np.maximum(stiff, hold * near(points, path, 0.016))
    main = grounded(settle(points, skin.faces, stiff))
    b.add("Body", main[:2], looks["cloth"], sharp=0, wear=0.25)
    # The front pocket grows out of the main compartment.
    size2, at2 = (0.075, w - 0.055, 0.245), (0, 0, 0.140)
    pocket = shape.moulded(size2, 0.050, 0.026, step=0.008, fine=0.006)
    p = pocket.points + at2
    face = slim(back - deep, p[:, 2])
    p[:, 0] += face + 0.006
    stiff = shape.ease((pocket.points[:, 0] - 0.002) / 0.012)
    stiff = np.maximum(stiff, 0.6 * shape.ease((0.030 - p[:, 2]) / 0.014))
    gate, _ = outline_of(size2, 0.050, at2, 0, low=0.13)
    gate[:, 0] = slim(back - deep, gate[:, 2]) - 0.004
    rim, _ = outline_of(size2, 0.050, at2, 0, low=0.02, inset=0.008)
    rim[:, 0] = slim(back - deep, rim[:, 2]) - 0.024
    for path, hold in ((gate, 0.95), (rim, 0.8)):
        stiff = np.maximum(stiff, hold * near(p, path, 0.014))
    front = grounded(settle(p, pocket.faces, stiff, grow=0.035))
    b.add("Pocket", front[:2], looks["cloth"], sharp=0, wear=0.3)
    # Zips: one arch over the top, one over the pocket, one across the front.
    zip_line(b, *onto(main, arch, lift=0.0016), looks, pulls=(0.56, 0.60))
    zip_line(b, *onto(front, gate, lift=0.0016), looks, tape=0.020, pulls=(0.72,))
    zip_line(b, *onto(main, line, lift=0.0008), looks, tape=0.020, pulls=(0.93,))
    # Base panel, side pockets and compression straps.
    base = np.clip((0.050 - main.points[:, 2]) / 0.012, -1, 1)
    b.add(
        "Base",
        shape.cover(main, base, 0.0016, under=0.001)[:2],
        looks["cloth2"],
        sharp=0,
    )
    base = np.clip((0.050 - front.points[:, 2]) / 0.012, -1, 1)
    b.add(
        "Base",
        shape.cover(front, base, 0.0016, under=0.001)[:2],
        looks["cloth2"],
        sharp=0,
    )
    for s in (-1, 1):
        x, z = main.points[:, 0], main.points[:, 2]
        side = (s * main.points[:, 1] - w / 2 + 0.045) / 0.012
        level = np.minimum(side, (0.185 + 0.10 * (x - back + deep / 2) - z) / 0.012)
        level = np.minimum(level, (back - 0.018 - x) / 0.012)
        b.add(
            "Side pocket",
            shape.cover(main, np.clip(level, -1, 1), 0.0035)[:2],
            looks["cloth2"],
            sharp=0,
        )
        t = np.linspace(back - 0.012, back - deep + 0.012, 16)
        strap = np.column_stack(
            [slim(t, np.full(16, 0.265)), np.full(16, s * w / 2), np.full(16, 0.265)]
        )
        at, normals = onto(main, strap, lift=0.0014)
        webbing(b, "Side strap", at, normals, looks, wide=0.018)
        clip = shape.pebble((0.034, 0.007, 0.026), power=5)
        b.add(
            "Buckle",
            moved(
                clip,
                at[9] + 0.003 * normals[9],
                np.stack(
                    [
                        shape.unit(at[10] - at[8]),
                        normals[9],
                        np.cross(shape.unit(at[10] - at[8]), normals[9]),
                    ],
                    1,
                ),
            ),
            looks["trim"],
        )
    # Shoulder straps: padded, then webbing down to the base.
    for s in (-1, 1):
        pad = curve(
            [
                (back - 0.004, s * 0.050, 0.425),
                (back + 0.030, s * 0.062, 0.415),
                (back + 0.052, s * 0.085, 0.33),
                (back + 0.046, s * 0.105, 0.21),
                (back + 0.030, s * 0.115, 0.135),
            ]
        )
        t = np.linspace(0, 1, len(pad))
        slope = 1 - 0.18 * t - 0.45 * np.clip((t - 0.90) / 0.10, 0, 1) ** 2
        normal = np.column_stack(
            [np.ones(len(pad)), np.zeros(len(pad)), 0.35 * np.ones(len(pad))]
        )
        b.add(
            "Strap",
            shape.tube(
                pad, normal, shape.oval(0.062, 0.013, power=4, count=24), scale=slope
            ),
            looks["cloth2"],
            sharp=0,
            wear=0.4,
        )
        tail = curve(
            [
                pad[-3],
                (back + 0.024, s * 0.120, 0.09),
                (back - 0.012, s * 0.128, 0.035),
            ],
            16,
        )
        webbing(b, "Strap web", tail, normal[: len(tail)], looks)
    # A sleeve across the back slips over the rails of a case.
    y = np.linspace(-0.128, 0.128, 41)
    x = back + 0.004 + 0.030 * shape.ease((0.128 - np.abs(y)) / 0.030)
    band_path = np.column_stack([x, y, np.full(41, 0.200)])
    way = shape.unit(np.gradient(band_path, axis=0))
    out = np.column_stack([way[:, 1], -way[:, 0], way[:, 2]])
    webbing(b, "Sleeve", band_path, out, looks, wide=0.14, thick=0.003, look="cloth2")
    hoop = curve(
        [
            (back - 0.006, -0.045, h - 0.012),
            (back - 0.004, -0.040, h + 0.010),
            (back - 0.002, 0, h + 0.024),
            (back - 0.004, 0.040, h + 0.010),
            (back - 0.006, 0.045, h - 0.012),
        ],
        32,
    )
    out = hoop - (back, 0, h - 0.05)
    webbing(b, "Haul loop", hoop, out, looks, wide=0.024, thick=0.004)


def materials(name, spec):
    import luggage_look as look

    black = (0.018, 0.018, 0.019)
    looks = dict(
        trim=look.plastic(f"{name}.trim", black, rough=0.48),
        dark=look.plastic(f"{name}.dark", (0.006, 0.006, 0.006), rough=0.6),
        strap=look.plastic(f"{name}.strap", (0.022, 0.022, 0.023), rough=0.62),
        grip=look.plastic(f"{name}.grip", (0.02, 0.02, 0.021), rough=0.42, dusty=0.2),
        hub=look.plastic(f"{name}.hub", (0.09, 0.09, 0.092), rough=0.45),
        tread=look.tread(f"{name}.tread"),
        steel=look.metal(f"{name}.steel", (0.52, 0.52, 0.53), rough=0.25),
        rail=look.metal(f"{name}.rail", (0.55, 0.56, 0.57), rough=0.32),
        tape=look.fabric(f"{name}.tape", (0.012, 0.012, 0.013), relief=0.0001),
        coil=look.plastic(f"{name}.coil", (0.028, 0.028, 0.03), rough=0.4),
    )
    looks |= dict(
        leather=look.plastic(f"{name}.leather", (0.075, 0.030, 0.014), rough=0.5),
        paper=look.paper(f"{name}.paper"),
        strip=look.barcode(f"{name}.strip"),
    )
    seed = sum(map(ord, name))
    if spec.kind == "zipped":
        looks["shell"] = look.polycarbonate(f"{name}.shell", spec.colour, seed=seed)
    elif spec.kind == "framed":
        looks["shell"] = look.polycarbonate(
            f"{name}.shell", spec.colour, rough=0.33, relief=0.00003, seed=seed
        )
        looks["shell"].node_tree.nodes["Principled BSDF"].inputs[
            "Metallic"
        ].default_value = 0.7
        looks["frame"] = look.metal(f"{name}.frame", (0.62, 0.62, 0.63), rough=0.3)
        looks["guard"] = look.metal(
            f"{name}.guard", (0.50, 0.50, 0.51), rough=0.34, brushed=None, scuffed=0.8
        )
    else:
        looks["cloth"] = look.fabric(f"{name}.cloth", spec.colour, seed=seed)
        looks["cloth2"] = look.fabric(
            f"{name}.cloth2", tuple(0.7 * c for c in spec.colour), seed=seed + 1
        )
        looks["web"] = look.fabric(f"{name}.web", (0.014, 0.014, 0.015), thread=0.0018)
    return looks


def build(name):
    spec = SPECS[name]
    b = Builder(name)
    looks = materials(name, spec)
    make = dict(zipped=hard_case, framed=framed_case, soft=soft_case, pack=pack)
    make[spec.kind](b, spec, looks)
    if spec.kind in ("zipped", "framed"):
        top = spec.bottom + spec.body[2]
        carry_handle(b, (-0.022, 0, top), "top", looks, long=0.150)
        side = (
            spec.body[0] * 0.25,
            spec.body[1] / 2,
            spec.bottom + 0.45 * spec.body[2],
        )
        carry_handle(b, side, "side", looks, long=0.150)
        feet(b, spec, looks)
        cx, cy = spec.castor
        for k, (sx, sy) in enumerate(CASTOR_SIDES):
            castor(b, spec, k, (sx * cx, sy * cy), looks)
    if name == "trunk28":
        bag_strip(b, spec, 0.045, looks)
    if name in ("soft20", "hard24"):
        name_tag(b, spec, -0.05, looks)
    if spec.kind == "zipped":
        number_lock(b, spec, 0.0, spec.bottom + 0.70 * spec.body[2], looks)
    if spec.rails:
        trolley(b, spec, looks)
    return b
