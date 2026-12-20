"""Inferred daylight lining over the central bay (H03/04, T04, T13).

A visual detail derived from recorded roof edges and bearings. Dimensions
are estimates in metres. No artificial light or walkable surfaces here.
"""

from bisect import bisect_left
from itertools import pairwise

PITCH = 1.5
HALF_BAYS = 24
TRUSS_STEPS = 8
# H03/H04 show about two glass courses per truss panel at the crown.
STEPS = 2 * TRUSS_STEPS
# Deep transverse members at 1/4 and 5/8 of the height.
DEEP = (STEPS // 4, STEPS * 5 // 8)
CROSSMEMBER_DEPTH = 0.35


def fit(panel, axis, deck, heads, *, datum=None, band=None):
    """Form a low sill and a bank of lights. Return the original panel
    for older, shallower roof voids that cannot fit the inner truss.

    band is the recorded central tilted band of this bank, if any.
    """
    rows = panel["rows"]
    half = HALF_BAYS * PITCH
    crown = deck - 2.35
    sill = []
    for x, h, y, z, lip in rows:
        t = max(0, min(1, (half + 14 - abs(x)) / 14))
        # H03 and H04 show a continuous white curb just behind the
        # far tips. Estimate its central top from the box soffit and
        # return to the existing shoulder as the opening narrows.
        top = z + 0.62
        if datum is not None:
            u = max(0, min(1, (half - abs(x)) / 9))
            top += max(0, min(datum, crown - 1.0) - top) * u * u * (3 - 2 * u)
        sill.append((x, h, y, z, lip + (top - lip) * t * t * (3 - 2 * t)))

    # The inner truss has to clear the finished sill, including the upstand.
    if any(top + 1.6 > crown for x, _, _, _, top in sill if abs(x) <= half):
        return panel

    def sill_at(x):
        i = bisect_left(sill, (x,))
        a, b = sill[i - 1], sill[i]
        f = (x - a[0]) / (b[0] - a[0])
        edge = a[2] + f * (b[2] - a[2])
        base = a[4] + f * (b[4] - a[4])
        return x, edge, base

    def point(x, t):
        _, edge, base = sill_at(x)
        y = axis + (edge - axis) * (0.990 - 0.52 * t)
        # Preserve the bow of the glass when a taller curb shortens
        # the rise. Otherwise the lower courses crowd together in H04.
        rise = crown - base
        bow = 0.46 * rise
        if datum is not None:
            bow = max(bow, min(4 * 0.68, 0.85 * rise))
        z = base + rise * t + bow * t * (1 - t)
        return (x, y, z)

    def drop(p, dz):
        return (p[0], p[1], p[2] - dz)

    frames = []
    panes = []
    # Split around the actual column crossheads. Keep the jambs just
    # outside each bearing instead of running the panes through concrete.
    spans = []
    left = -half
    for x, w in sorted(heads):
        if x + w <= -half or x - w >= half:
            continue
        # At a tree column two intervals can overlap. Never resume
        # the glass inside the wider of the two supports.
        if left < x - w - 0.09:
            spans.append((left, x - w - 0.09))
        left = max(left, x + w + 0.09)
    spans.append((left, half))
    for start, end in spans:
        if end - start < 0.4:
            continue
        stations = (
            [start]
            + [
                i * PITCH
                for i in range(-HALF_BAYS, HALF_BAYS + 1)
                if start + 0.4 < i * PITCH < end - 0.4
            ]
            + [end]
        )
        for i, x in enumerate(stations):
            major = abs(x - round(x / (5 * PITCH)) * 5 * PITCH) < 0.001
            width = 0.34 if major else 0.083
            strip = [point(x, j / STEPS) for j in range(STEPS + 1)]
            for p, q in pairwise(strip):
                frames.append((p, q, width, 1.6 * width))
            if major:
                # Finer panes must not multiply the truss: the lower chord
                # and diagonals stay on every STEPS // TRUSS_STEPS-th point.
                for j, (p, q) in enumerate(pairwise(strip[:: STEPS // TRUSS_STEPS])):
                    frames.append((drop(p, 1.02), drop(q, 1.02), 0.225, 0.276))
                    frames.append(
                        (
                            drop(p, 1.02 * (j % 2 == 0)),
                            drop(q, 1.02 * (j % 2 == 1)),
                            0.069,
                            0.092,
                        )
                    )
            if major:
                top = strip[-1]
                frames.append((top, (x, top[1], deck - 0.12), 0.105, 0.105))
            if i == 0:
                continue
            previous = stations[i - 1]
            for j, p in enumerate(strip):
                q = point(previous, j / STEPS)
                # T04: two deeper transverse members behind the fine grid.
                # Use course indices so these remain continuous over the
                # undulating sill, with the same sections on both banks.
                # T13: a heavy lower curb, a fine rail where the pane
                # meets the truss. A second curb obscures the crossbands.
                w = 0.245 if j == 0 else 0.17 if j in DEEP else 0.112
                frames.append((q, p, w, w * 1.35))
                if j < STEPS:
                    panes.append((q, p, strip[j + 1], point(previous, (j + 1) / STEPS)))
            # The bearing rails below the glass read separately from
            # the mullions even looking obliquely up the long axis.
            for t in (0.12, 0.48, 0.82):
                p = point(x, t)
                frames.append(
                    (drop(point(previous, t), 0.55), drop(p, 0.55), 0.08, 0.102)
                )
                if not major:
                    frames.append((drop(p, 0.55), p, 0.047, 0.047))
    strut = _crossmember(band, point, sill_at(0)) if band is not None else None
    if strut is not None:
        frames.append(strut)
    return dict(panel, rows=sill, clerestory=dict(frames=frames, panes=panes))


def _crossmember(band, point, start):
    """Continue the central transverse beam from the curb up to its band.

    Render lining only, derived from the recorded band: a sloping member at
    x=0 from the sill lip to where the band's centreline meets the glazing.
    Return None when they never meet inside the band's real length.
    """
    band, (dy, dz) = band
    x, cy, cz = band["pos"]
    if abs(x) > 0.001 or abs(dy) < 1e-6:
        return None
    slope = dz / dy

    def gap(t):
        _, y, z = point(0, t)
        return z - (cz + slope * (y - cy))

    lo, hi = 0.0, 1.0
    if gap(lo) * gap(hi) > 0:
        return None
    # Bracket the intersection on the curved glazing to sub-millimetre precision.
    for _ in range(32):
        mid = (lo + hi) / 2
        if gap(lo) * gap(mid) <= 0:
            hi = mid
        else:
            lo = mid
    top = point(0, hi)
    if abs(top[1] - cy) > band["size"][1] * abs(dy):
        return None
    return (start, top, 2 * band["size"][0], CROSSMEMBER_DEPTH)
