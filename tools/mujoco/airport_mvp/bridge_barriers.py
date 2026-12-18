"""Optional ground-level barriers in H03, near the west lift.

Location, count, plastic profile and colour are inferred. Each run uses the
centre of its first unit, measured back from the front edge of the court.
The recorded units are stationary obstacles for a particular episode.
"""

from math import cos, isfinite, radians, sin

from gallery_court import recorded

PITCH = 1.03
EPS = 1e-9  # float error in pos ± size only; far below the 1 mm authoring grid


def validate(runs):
    if not isinstance(runs, list):
        raise ValueError("bridge_barriers")
    for run in runs:
        if not isinstance(run, dict) or set(run) != {
            "x_m",
            "setback_m",
            "yaw_deg",
            "count",
        }:
            raise ValueError("bridge_barriers: missing or extra placement fields")
        if type(run["count"]) is not int or not 1 <= run["count"] <= 64:
            raise ValueError("bridge_barriers: count")
        for field in ("x_m", "setback_m", "yaw_deg"):
            value = run[field]
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"bridge_barriers: {field}")
    return runs


def fit(hall, runs):
    parts = {p["name"]: p for p in hall.objects}
    court = recorded(parts)
    slabs = _slabs(parts)
    for i, run in enumerate(validate(runs)):
        yaw = run["yaw_deg"]
        c, s = cos(radians(yaw)), sin(radians(yaw))
        dx, dy = abs(c) * 0.5 + abs(s) * 0.18, abs(s) * 0.5 + abs(c) * 0.18
        for j in range(run["count"]):
            x = run["x_m"] + PITCH * j * c
            y = court.front - run["setback_m"] + PITCH * j * s
            if not any(
                left - EPS <= x - dx
                and x + dx <= right + EPS
                and near - EPS <= y - dy
                and y + dy <= far + EPS
                for left, right, near, far in slabs
            ):
                raise ValueError("bridge_barriers: outside departure slab")

            _unit(hall, f"portable_{i}_{j}", x, y, c, s, yaw)


def _slabs(parts):
    """Maximal rectangles (left, right, near, far) of the floor and its lips.

    The lips form one row on the far edge of "floor", separated by notches,
    so a box lies in the union iff it fits in "floor" or in one lip extended
    back through "floor".
    """

    def bounds(p):
        (x, y), (w, d) = p["pos"][:2], p["size"][:2]
        return x - w, x + w, y - d, y + d

    floor = bounds(parts["floor"])
    slabs = [floor]
    lips = sorted(
        bounds(p) for name, p in parts.items() if name.startswith("floor_apron_lip_")
    )
    for left, right, near, far in lips:
        if (
            abs(near - floor[3]) > EPS
            or left < floor[0] - EPS
            or right > floor[1] + EPS
        ):
            raise ValueError("bridge_barriers: lip detached from departure slab")
        last = slabs[-1]
        if len(slabs) > 1 and left <= last[1] + EPS:
            # Abutting lips are one span; a notch of any real width is not.
            if abs(far - last[3]) > EPS:
                raise ValueError("bridge_barriers: uneven lip row")
            slabs[-1] = last[0], max(last[1], right), last[2], far
        else:
            slabs.append((left, right, floor[2], far))
    return slabs


def _unit(hall, stem, x, y, c, s, yaw):
    red = ".48 .021 .025 1"

    def piece(label, a, z, w, d, h, colour=red):
        hall.box(
            f"{stem}_{label}",
            (x + a * c, y + a * s, z),
            (w, d, h),
            "laminate",
            colour,
            yaw_deg=yaw,
            cls="partition",
        )

    piece("base", 0, 0.07, 0.5, 0.18, 0.07)
    piece("body", 0, 0.20, 0.485, 0.134, 0.06)
    piece("cap", 0, 0.416, 0.49, 0.108, 0.046)
    # Open handholds keep the distinctive silhouette against the floor.
    for n, dx in enumerate((-0.43, -0.143, 0.143, 0.43)):
        piece(f"rib_{n}", dx, 0.315, 0.055, 0.101, 0.055)
    for n, dx in enumerate((-0.335, 0.335)):
        piece(f"mark_{n}", dx, 0.419, 0.078, 0.11, 0.019, ".84 .817 .72 1")
