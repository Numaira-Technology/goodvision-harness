"""An airport baggage cart and what lies on it. NumPy only, in metres.

The cart stands on z = 0 with its rear axle above the origin and X pointing ahead.
It is open at the back: the feet of whoever pushes it swing in between the rear wheels.
Its size is that of the usual nesting cart, 0.95 x 0.6 x 1.0 m; no maker's drawing.
"""

import math

import luggage_shape as shape
import numpy as np
import tow_motion as tow
from luggage_spec import SPECS

HALF = 0.25  # y of the rear wheels and the uprights.
REAR_R, FRONT_R = 0.075, 0.055
FRONT = (0.66, 0.17)  # Where the front castors swivel.
TRAIL = 0.03
BAR = (0.032, 0.032, 0.46)
HANDLE = (-0.13, 1.0)
DECK = ((0.20, 0.19), (0.78, 0.22))  # x and z of the deck's back and front edge.
REST = ((0.18, 0.20), (0.06, 0.80))  # The same for the frame that cases lean on.
STEEL, RUBBER = (0.42, 0.43, 0.44), (0.02, 0.02, 0.021)
CART = tow.Cart(
    ahead=HANDLE[0],
    along=HANDLE[1],
    bar=BAR,
    grip=0.17,
    axle=HALF,
    castors=((FRONT[0], FRONT[1]), (FRONT[0], -FRONT[1])),
    trail=TRAIL,
    # Toes swing in under the deck.
    walls=((0.16, 0.17, 0.40), (0.09, 0.40, 0.65), (0.04, 0.65, 0.85)),
)


def joined(parts):
    points, faces, start = [], [], 0
    for some, corners in parts:
        points.append(some)
        faces.append(np.asarray(corners) + start)
        start += len(some)
    return np.concatenate(points), np.concatenate(faces)


def rod(path, thick, out=(0, 0, 1), flat=None):
    """A bent tube along `path`, or a slat of `thick` by `flat`."""
    path = np.asarray(path, float)
    fine = np.linspace(0, len(path) - 1, 6 * (len(path) - 1) + 1)
    path = np.stack([np.interp(fine, np.arange(len(path)), v) for v in path.T], 1)
    path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    section = shape.oval(flat or thick, thick, power=5 if flat else 2, count=12)
    return shape.tube(path, np.tile(np.array(out, float), (len(path), 1)), section)


def between(line, u):
    (x, z), (x1, z1) = line
    return x + u * (x1 - x), z + u * (z1 - z)


def disc(radius, wide, at):
    """A wheel on an axle along Y."""
    w = wide / 2
    points, faces = shape.turned(
        [(radius - 0.006, -w), (radius, -w / 2), (radius, w / 2), (radius - 0.006, w)],
        count=28,
    )
    return points @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) + at, faces


def body():
    """The parts that keep their place, as {name: (points, faces)}."""
    painted, steel, rubber = [], [], []
    for s in (HALF, -HALF):
        low, high = (0.0, s, 0.17), (HANDLE[0] + 0.02, s, HANDLE[1] - 0.05)
        painted.append(rod([low, (-0.01, s, 0.55), high], 0.034, (1, 0, 0)))
        steel.append(rod([(0, s, 0.17), (0.3, s, 0.18), (0.78, 0.8 * s, 0.22)], 0.03))
        steel.append(rod([(0, s, 0.17), (0, s, REAR_R)], 0.026, (1, 0, 0)))
        front = (FRONT[0], math.copysign(FRONT[1], s), 0.0)
        post = [np.add(front, (0, 0, z)) for z in (0.21, 2 * FRONT_R + 0.012)]
        steel.append(rod(post, 0.03, (1, 0, 0)))
        end = (HANDLE[0], s * 0.98, HANDLE[1])
        rubber.append(rod([high, end], 0.036, (1, 0, 0)))
    for u in np.linspace(0, 1, 6):
        x, z = between(DECK, u)
        wide = HALF * (1 - 0.2 * u)
        steel.append(rod([(x, -wide, z), (x, wide, z)], 0.012, flat=0.05))
    for u in (0.0, 0.35, 0.7, 1.0):
        x, z = between(REST, u)
        steel.append(rod([(x, -HALF, z), (x, HALF, z)], 0.02))
    for y in (-0.12, 0.0, 0.12):
        ends = [(*between(REST, u), y) for u in (0, 1)]
        steel.append(rod([(x, y, z) for x, z, y in ends], 0.012, (1, 0, 0)))
    # The basket for hand luggage hangs over the rest, before the handle.
    for z in (0.80, 0.86, 0.92):
        corners = [(-0.05, HALF), (0.14, HALF), (0.14, -HALF), (-0.05, -HALF)]
        steel.append(rod([(x, 0.95 * y, z) for x, y in corners], 0.008))
    for x in (0.0, 0.05, 0.10):
        steel.append(rod([(x, -0.95 * HALF, 0.80), (x, 0.95 * HALF, 0.80)], 0.006))
    half = BAR[2] / 2 + 0.02
    ends = [(HANDLE[0], y, HANDLE[1]) for y in (-half, half)]
    rubber.append(rod(ends, BAR[1]))
    bumper = [(0.72, 0.21), (0.80, 0.17), (0.80, -0.17), (0.72, -0.21)]
    rubber.append(rod([(x, y, 0.22) for x, y in bumper], 0.035))
    named = {"painted": painted, "steel": steel, "rubber": rubber}
    return {name: joined(parts) for name, parts in named.items()}


def basket(i):
    """Where the i-th hand bag stands: beside the one before."""
    return np.array([0.045, 0.1 * (-1) ** i, 0.81])


def wheels(solved):
    """All tyres in the cart's frame at every step: (T, P, 3) and faces."""
    out, faces, start = [], [], 0

    def add(points, corners):
        nonlocal start
        out.append(points)
        faces.append(np.asarray(corners) + start)
        start += points.shape[1]

    for k, s in enumerate((1, -1)):
        points, corners = disc(REAR_R, 0.035, (0, 0, 0))
        spin = tow.about("y", solved["rear"][:, k] / REAR_R)
        turned = np.einsum("tij,pj->tpi", spin, points)
        add(turned + np.array([0, s * HALF, REAR_R]), corners)
    for k, (x, y) in enumerate(CART.castors):
        points, corners = disc(FRONT_R, 0.03, (0, 0, 0))
        spin = tow.about("y", solved["rolled"][:, k] / FRONT_R)
        steer = tow.about("z", solved["castor"][:, k] - solved["case_yaw"])
        turned = np.einsum("tij,pj->tpi", spin, points)
        turned = turned + np.array([-TRAIL, 0, FRONT_R])
        turned = np.einsum("tij,tpj->tpi", steer, turned)
        add(turned + np.array([x, y, 0]), corners)
    return np.concatenate(out, 1), np.concatenate(faces)


def stack(names):
    """Where cases lie on the deck, as (name, frame, pivot) in the cart's frame.

    They lie on their broad side across the cart, the largest at the bottom, with
    their edges against the rest.
    """
    (x, z), (x1, z1) = DECK
    ahead = tow.unit((x1 - x, 0, z1 - z))
    up = np.array([-ahead[2], 0, ahead[0]])
    # A case's height runs across the cart, its rails face down.
    frame = np.stack([-up, ahead, np.cross(-up, ahead)], 1)
    at, high = np.array([x, 0, z]) + 0.008 * up, 0.0
    out = []
    for name in sorted(names, key=lambda n: -math.prod(SPECS[n].size)):
        deep, wide, tall = SPECS[name].size
        middle = at + (high + deep / 2) * up + (0.03 + wide / 2) * ahead
        origin = middle - frame[:, 2] * tall / 2
        out.append((name, frame, origin + frame @ SPECS[name].pivot))
        high += deep + 0.004
    return out
