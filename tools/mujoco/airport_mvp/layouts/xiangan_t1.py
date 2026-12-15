"""Xiamen Xiang'an T1's departure hall, built from public photos and maps.

The scene the customer will recognise: check-in islands of 23 counters, each
under a 360-degree LED ring, running in from the landside facade towards the
dragon-boat skylight, which crosses the building parallel to the facade, with
domestic security beyond it. The satellite survey fixes the plan: the boat's
axis 104 m in from the facade, 13 strip skylights (the oars) a side at 18 m
pitch, the islands between them. We model the whole 300 m facade, all six
islands A-F, and the boat, its tips cut by the end walls.

Everything here comes from xiangan-t1-survey-20261205.md, where each figure
is marked stated, measured (from photos or satellite imagery) or assumed;
replace them with the drawings when we get them. The geometry is fixed; the
seed only places people and events and picks the lights' colour temperature.
scenario.py --layout xiangan-t1 plays a scenario in it.

Axes as hall.py's: +X along the facade, +Y from the landside facade (y = 0)
toward airside, +Z up, metres. x = 0 is the middle of the boat and of the
building.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

import assets
import lighting
from hall import Hall, frange

from layouts.generated import (
    FLOWER_BRANCH_RADIUS_M,
    FLOWER_TRUNK_RADIUS_M,
)

# Plan, measured on satellite imagery (survey, "Site plan"). The landside
# roof edge is 129 m from the boat's axis, but its last 22 m is a canopy over
# the curb beyond a glazed band 100-106 m out: we take that band as the
# facade (inferred).
BOAT_AXIS_Y = 104.0  # from the facade
SECURITY_Y = BOAT_AXIS_Y + 24.0  # beyond the boat (photos 51, 173); assumed
HALL = {
    # The whole roof's length, about 300 m (measured). Photos show the hall
    # going on east of island F; what is beyond the oars is not yet known.
    "length": 300.0,
    "depth": SECURITY_Y + 10.0,
    "height": 18.0,  # measured roughly in photo 42
}
OAR_PITCH_M = 18.0  # measured: 13 strip skylights a side, x -108 to +108
# Each oar is a narrow shaft from the boat's cove out to a blade. Landside,
# where each blade starts and ends, metres from the boat's axis, from the
# middle oar (0) to the outermost (6): measured, about +-3 m (the middle
# ones partly under a label on the sheet). The roof narrows toward its
# ends and the blades shorten and draw in with it.
OAR_BLADES_M = ((45, 85), (45, 83), (42, 78), (41, 72), (39, 62), (36, 56), (30, 41))
# The oar skylights (assets/skylight.py), each a 3.3 m blade (measured) as
# wide all along with round ends (photos 51, 286, and the satellite sheet's
# dark bars); from below the shaft out to the boat is a thin slot, 0.2 m
# (assumed from photo 286's middle oar; photo 51 shows none between a blade
# and the boat). The white grilles across them (photos 58, 286), the white
# wells up to the glazing (photos 31, 36) and the warm LED line along the +x
# edge (photo 31; the other edge a white lip, photo 51): sizes assumed.
OAR = assets.OarSkylight()
# Islands every other oar, the oars between over the aisles: 6 islands and
# 7 aisles make the 13 oars (inferred; photos 42, 51 and 284 show islands
# running in from the facade under the strips).
ISLAND_PITCH_M = 2 * OAR_PITCH_M
# The boat, 同舟竞渡 (assets/boat.py): 250 m by 33 m (measured), 602 battens
# (stated), 0.83 m apart. The gunwale, the battens' lower ends, waves along
# it: down to 5.5 m at the tree columns' forks, on the islands' lines, up to
# 10 m between (photos 51, 172; measured roughly in 172, scaled by the
# welcome screen, taken as 3.5 m tall). Straight battens run from the
# glazing's edge at 0.3 of the half width down to the gunwale; the middle
# is open glazing over a white spine and V ribs (photo 283). 20 x 16 cm,
# the gaps about 3 times a batten's width (photos 60, 277).
BOAT = assets.DragonBoat(dip_pitch=ISLAND_PITCH_M, dip_x=ISLAND_PITCH_M / 2)
# All six, stated: the door-4 walk (BV16Y8C6eEWG) ends at F, so the
# reference views need it. West to east; the order is assumed.
ISLAND_LETTERS = "ABCDEF"
ISLANDS = len(ISLAND_LETTERS)
# The islands, as the check-in island asset's defaults (assets/checkin.py):
# 23 counters (stated), 12 on the west row numbered first (photo 284's
# F13-23 are the other row), 2.2 m apart, the ring 13.3 m across at its head
# (measured). The rounded service desk projects into
# the apron. Its return clears the first desk and the column passes through
# its centre. Display, collision and the patrol share these dimensions.
ISLAND = assets.CheckinIsland(
    pod=assets.Pod(y=-3.35, radius=4.45, wall_radius=2.52),
    ring=assets.Ring(lit=True, end_segments=48, brim_m=0.08, rear_throw_m=2.5),
    kiosk_pitch=1.13,
    service_fittings=True,
)
ISLAND_LOOKS = assets.IslandLooks()
COUNTER_PITCH_M = ISLAND.counter_pitch
QUEUE_DEPTH_M = ISLAND.queue_depth
AISLE_WIDTH_M = 8.5
ISLAND_LENGTH_M = ISLAND.length
# Anchor the ring and the column to the surveyed layout. A deeper service
# desk moves the counter rows airside, leaving the entrance and aisle fixed.
POD_Y = 50.0  # ring front at ~43.35 m (landmarks.json, 47.5 +/- 5.5 m)
ISLAND_Y0 = POD_Y - ISLAND.pod.y
Y_MAIN = POD_Y - 9.5  # the landside aisle, in front of the pods

WHITE = "0.93 0.93 0.92 1"
SIGN_BLACK = "0.10 0.11 0.12 1"
# Wayfinding signs (assets/signage.py): black, about 4 m wide on two posts
# (photo 284); assumed a sign's rows at about 0.6 m and its bottom above
# heads.
SIGN = assets.WayfindingSign()
SIGN_Y = 24.0

CEILING_BAND_M = 3.0  # the roof opening follows the boat's plan in 3 m steps
# Either side of the opening the ceiling curves down into the boat's edge
# (photos 51, 172); a straight slope this wide and deep stands for the
# curve. Both assumed: the photos give no scale up there.
COVE_WIDTH_M = 6.0
COVE_DROP_M = 2.5
# Along each gunwale, tree columns (assets/tree_column.py) on the islands'
# lines and plain columns on the aisles' lines, rising through the battens
# (photos 51, 172, 284), 15 m from the axis: just inside the gunwale.
TREE_COLUMN_DY = 15.0
TREE = assets.TreeColumn(
    trunk_radius=FLOWER_TRUNK_RADIUS_M, branch_radius=FLOWER_BRANCH_RADIUS_M
)
# Plain columns on the island lines, 18 m apart, one through each pod (photos
# 36, 47, 209).
COLUMN_YS = tuple(POD_Y + 18.0 * k for k in (-2, -1, 0, 1))
# Columns measured where the plan above has none, by structure from motion
# on the door-4 walk (2026-12-06): SAM 3 masks of "column" in its 96
# frames, each a bearing from its camera, where they agree across frames
# and where the column's foot meets the floor. Placed in the scene by the
# reference registration. The walk moves mostly toward what it films, so
# most columns' distances stay unknown: only those both cues agree on.
MEASURED_COLUMNS = ((70.0, 30.7),)

SECURITY = assets.SecurityCheckpoint()  # 8 e-gates 3 m apart (assumed)
SECURITY_HALF_WIDTH_M = SECURITY.half_width

# The dock wall (码头墙, photos 31, 51, 78): granite ashlar, the edge of the
# commercial mezzanine (3.5F) over security, which passes through it. Its
# top, the mezzanine floor, carries a glass balustrade and Minnan pavilions.
DOCK_Y = SECURITY_Y + 1.5  # its face; assumed just behind the e-gates
MEZZANINE_Z = 5.0  # assumed: half the 3F-4F storey
MEZZANINE_SLAB_M = 0.4
# Photo 31: about ten courses over the wall's height, blocks two to three
# times as long as high; the stone a grey beige between photo 78's wall
# (linear 0.195 0.190 0.147) and photo 31's (0.186 0.156 0.126), at a
# light granite's albedo, about 0.45 (assumed). Joints thin and pointed
# near flush, a little darker than the stone; a coping course caps it, a
# little proud (photo 31; sizes assumed). assets/dock_wall.py's defaults.
DOCK = assets.DockWall(top=MEZZANINE_Z)
CLEAR_GLASS = "0.03 0.04 0.04 0.12"  # low-iron glass of lifts and balustrades
BALUSTRADE_M = 1.1
BALUSTRADE_POST_PITCH_M = 1.5  # steel posts between the panes (photo 31)
# Pavilions on the mezzanine, timber frames under dark tiled roofs with
# swallowtail ridges (燕尾脊, photo 31); placement and sizes assumed.
PAVILION_XS = (-62.0, -32.0, 34.0, 66.0)
PAVILION = assets.Pavilion()  # 12 x 5 m, eaves 3.4 m, tiles at 27 degrees
# Boulders at the wall's foot (photo 31): 2-4 m long, up to about 1.5 m
# out of the floor; a weathered granite a little warmer than the wall.
BOULDERS = assets.Boulders()
GLASS_LIFTS_X = (-22.0, 22.0)

# Landside, outside the facade: the roof runs on 22 m as a canopy over the
# departures curb (satellite imagery, above), over a pavement and the road.
CANOPY_M = 22.0
PAVEMENT_M = 6.0  # assumed
# The curtain wall's white mullions and transoms (survey); spacing assumed.
MULLION_PITCH_FACADE_M = 3.0
TRANSOM_PITCH_M = 4.5  # glass lifts up to the mezzanine (photo 51)


@dataclass
class XiangAnScene:
    name: str = "xiangan-t1"

    def hall(self, rng: random.Random) -> Hall:
        return Hall(
            length=HALL["length"],
            depth=HALL["depth"],
            height=HALL["height"],
            islands=ISLANDS,
            island_length=ISLAND_LENGTH_M,
            counter_pitch=COUNTER_PITCH_M,
            queue_depth=QUEUE_DEPTH_M,
            aisle_width=AISLE_WIDTH_M,
            island=ISLAND,
        )

    def ceiling_z(self, hall: Hall, x: float, y: float) -> float | None:
        """The roof; over the boat, the battens' underside, which carries
        lights (Douyin 7650441149425196517 at 270 s); over an island, its
        ring's soffit, which carries downlights (photo 209)."""
        if _under_island(x, y):
            return ISLAND.ring.z[0] - ISLAND.ring.soffit_m
        if y > DOCK_Y:  # under the mezzanine; dock_wall lights its top
            return MEZZANINE_Z - MEZZANINE_SLAB_M
        if _in_oar(hall, x, y):  # a skylight: no luminaire hangs in it
            return None
        return _roof_z(hall, x, y)

    def build(self, hall: Hall, rng: random.Random, variation=None) -> dict:
        """The hall as built; a variation changes nothing in it (its light
        and people vary through lighting.py and scenario.py)."""
        island_xs = island_positions()
        shell(hall)
        boat(hall)
        oars(hall)
        for k, cx in enumerate(island_xs):
            assets.checkin_island(
                hall,
                k,
                assets.Pose(cx, ISLAND_Y0),
                ISLAND,
                ISLAND_LOOKS,
                ISLAND_LETTERS[k],
            )
        columns(hall, island_xs)
        security(hall)
        dock_wall(hall)
        signs_and_bins(hall, island_xs)
        entrance_zone(hall)
        east = hall.length / 2 - 6
        return {
            "island_xs": island_xs,
            "island_y0": ISLAND_Y0,
            "y_main": Y_MAIN,
            # The far patrol runs along the boat's landside gunwale, between
            # the islands' ends and the columns under it.
            "y_far": BOAT_AXIS_Y - TREE_COLUMN_DY - 5.0,
            "x_east": east,
            # The patrol keeps to the islands, half an aisle past the
            # outer ones: the hall's 300 m runs on past them with nothing to
            # see (2026-12-06: the walk's first and last half minute).
            "route_start_x": island_xs[0] - ISLAND_PITCH_M / 4,
            "route_end_x": island_xs[-1] + ISLAND_PITCH_M / 4,
        }


SCENE = XiangAnScene()


def _roof_z(hall: Hall, x: float, y: float) -> float:
    """The roof's underside at (x, y): the battens over the boat, the cove
    beside it, else the flat ceiling."""
    d, half = abs(y - BOAT_AXIS_Y), BOAT.half(x)
    if d < half:
        return BOAT.hull_z(d, x, hall.height) - 0.2
    if d < half + COVE_WIDTH_M:  # under the cove
        return hall.height - COVE_DROP_M * (half + COVE_WIDTH_M - d) / COVE_WIDTH_M
    return hall.height


def island_positions() -> list[float]:
    """Island centres on every other oar, symmetric about the boat's middle."""
    return [ISLAND_PITCH_M * (k - (ISLANDS - 1) / 2) for k in range(ISLANDS)]


def shell(hall: Hall) -> None:
    L, D, H = hall.length, hall.depth, hall.height
    hall.box(
        "floor", (0, D / 2, -0.05), (L / 2, D / 2, 0.05), "stone_floor", cls="floor"
    )
    ceiling(hall)
    hall.box(
        "facade_landside",
        (0, -0.1, H / 2),
        (L / 2, 0.1, H / 2),
        "glass",
        cls="glass_facade",
    )
    # Airside the hall goes on over the mezzanine: no sky is seen there
    # (photo 51), so a closed light wall ends the model.
    hall.box(
        "wall_airside", (0, D + 0.2, H / 2), (L / 2, 0.2, H / 2), "wall", cls="wall"
    )
    # One glazed plane over the whole roof: the ceiling hides it but where
    # the boat and the oars open it (photo 51: white, fritted).
    hall.box(
        "skylight_glazing",
        (0, D / 2, H + OAR.well + 0.1),
        (L / 2, D / 2, 0.02),
        "skylight_glass",
        cls="skylight",
    )
    hall.box(
        "wall_west",
        (-L / 2 - 0.2, D / 2, H / 2),
        (0.2, D / 2, H / 2),
        "wall",
        cls="wall",
    )
    hall.box(
        "wall_east",
        (L / 2 + 0.2, D / 2, H / 2),
        (0.2, D / 2, H / 2),
        "wall",
        cls="wall",
    )
    for index, x in enumerate(range(int(-L / 2 + 12), int(L / 2), 24)):
        hall.box(
            f"entrance_{index}", (x, 0.15, 1.6), (2.0, 0.05, 1.6), "door", cls="door"
        )
    landside(hall)


def landside(hall: Hall) -> None:
    """The curtain wall's frame, and outside it the canopy, pavement and road."""
    L, H = hall.length, hall.height
    n = 0
    for x in frange(-L / 2, L / 2 + 1e-6, MULLION_PITCH_FACADE_M):
        hall.box(
            f"facade_mullion_{n}",
            (x, 0.1, H / 2),
            (0.05, 0.15, H / 2),
            "steel",
            WHITE,
            cls="beam",
        )
        n += 1
    for z in frange(TRANSOM_PITCH_M, H, TRANSOM_PITCH_M):
        hall.box(
            f"facade_mullion_{n}",
            (0, 0.1, z),
            (L / 2, 0.12, 0.05),
            "steel",
            WHITE,
            cls="beam",
        )
        n += 1
    hall.box(
        "ceiling_canopy",
        (0, -CANOPY_M / 2, H + 0.1),
        (L / 2, CANOPY_M / 2, 0.1),
        "ceiling",
        cls="ceiling",
    )
    hall.box(
        "outdoor_pavement",
        (0, -PAVEMENT_M / 2 - 0.2, -0.05),
        (L / 2, PAVEMENT_M / 2, 0.05),
        "stone_floor",
        cls="ground",
    )
    far = 3 * CANOPY_M
    hall.box(
        "outdoor_road",
        (0, -PAVEMENT_M - 0.2 - far / 2, -0.2),
        (L / 2 + far, far / 2, 0.05),
        "asphalt",
        cls="ground",
    )


def ceiling(hall: Hall) -> None:
    """The roof, open over the boat and the oars: daylight comes in there.

    Strips along the hall, each open as wide as the boat is there and cut
    round the oars' openings; next to the boat each strip slopes down into
    a cove.
    """
    L, D, H = hall.length, hall.depth, hall.height
    A, W = BOAT_AXIS_Y, COVE_WIDTH_M
    slope = math.hypot(W, COVE_DROP_M) / 2
    openings = [oar.opening() for oar in _oars(hall)]
    bands = round(L / CEILING_BAND_M)
    edges = {-L / 2 + L * k / bands for k in range(bands + 1)}
    for x0, x1, _, _ in openings:
        edges |= {x0, x1}
    edges = sorted(e for e in edges if -L / 2 <= e <= L / 2)
    n = 0
    for xa, xb in itertools.pairwise(edges):
        cx, hx = (xa + xb) / 2, (xb - xa) / 2
        half = max(BOAT.half(xa), BOAT.half(xb))
        holes = sorted((y0, y1) for x0, x1, y0, y1 in openings if x0 < cx < x1)
        for y0, y1 in ((0.0, A - half - W), (A + half + W, D)):
            for ya, yb in _subtract(y0, y1, holes):
                hall.box(
                    f"ceiling_{n}",
                    (cx, (ya + yb) / 2, H + 0.1),
                    (hx, (yb - ya) / 2, 0.1),
                    "ceiling",
                    cls="ceiling",
                )
                n += 1
        for side in (-1, 1):
            # from the flat ceiling at half + W down to the opening's edge
            tilt = math.degrees(math.atan2(side * COVE_DROP_M, W))
            hall.box(
                f"ceiling_{n}",
                (cx, A + side * (half + W / 2), H + 0.1 - COVE_DROP_M / 2),
                (hx, slope, 0.1),
                "ceiling",
                euler_deg=(round(tilt, 3), 0.0, 0.0),
                cls="ceiling",
            )
            n += 1

    # Lay paired slot diffusers in the opaque strips between oar wells.
    # Finishes and sizes are estimates, aligned with the surveyed roof grid.
    for i, x in enumerate(frange(-L / 2 + 2 * CEILING_BAND_M, L / 2, OAR_PITCH_M / 2)):
        if abs(x - round(x / OAR_PITCH_M) * OAR_PITCH_M) < OAR_PITCH_M / 4:
            continue
        end = A - BOAT.half(x) - W - 1
        for j, y in enumerate(frange(6, end - 4, 12)):
            for k, dx in enumerate((-0.094, 0.094)):
                hall.box(
                    f"vent_{i}_{j}_{k}",
                    (x + dx, y, H - 0.016),
                    (0.048, 3.8, 0.016),
                    "shutter",
                    "0.076 .081 .09 1",
                    cls="ceiling_slat",
                )
            for k, dy in enumerate((-4.14, 4.14)):
                hall.cylinder(
                    f"roof_trim_{i}_{j}_{k}",
                    x,
                    y + dy,
                    0.13,
                    0.036,
                    "screen",
                    cls="luminaire",
                    z0=H - 0.036,
                )
                hall.cylinder(
                    f"roof_lens_{i}_{j}_{k}",
                    x,
                    y + dy,
                    0.096,
                    0.013,
                    "linear_led",
                    "1 .88 .73 1",
                    cls="luminaire",
                    z0=H - 0.041,
                )


def _subtract(y0: float, y1: float, holes: list[tuple[float, float]]):
    """[y0, y1] less the sorted holes, as a list of intervals; slivers under
    a centimetre, where a hole meets the cove, are dropped."""
    parts, start = [], y0
    for h0, h1 in holes:
        if h1 <= start or h0 >= y1:
            continue
        if h0 > start + 0.01:
            parts.append((start, h0))
        start = max(start, h1)
    if start < y1 - 0.01:
        parts.append((start, y1))
    return parts


def boat(hall: Hall) -> None:
    """The dragon boat on its axis, cut by the end walls, a V rib at each oar."""
    assets.dragon_boat(
        hall,
        assets.Pose(0.0, BOAT_AXIS_Y),
        BOAT,
        hall.height,
        hall.length / 2,
        _oar_xs(hall),
    )


def _oar_xs(hall: Hall) -> list[float]:
    """The oars inside the hall: 13 a side at OAR_PITCH_M, centred."""
    xs = [OAR_PITCH_M * (k - 6) for k in range(13)]
    return [x for x in xs if abs(x) < hall.length / 2 - 2]


def _oars(hall: Hall) -> list[assets.Oar]:
    """Landside each oar's shaft runs from the boat's cove to its blade over
    the islands' zone; airside only the shaft is in the hall, on to
    security."""
    A, W = BOAT_AXIS_Y, COVE_WIDTH_M
    out = []
    for x in _oar_xs(hall):
        edge = BOAT.half(x) + W
        start, end = OAR_BLADES_M[round(abs(x) / OAR_PITCH_M)]
        out.append(assets.Oar(x, A - edge, A - start, A - end, OAR))
        out.append(assets.Oar(x, A + edge, SECURITY_Y - 2, SECURITY_Y - 2, OAR))
    return out


def _in_oar(hall: Hall, x: float, y: float) -> bool:
    return any(oar.contains(x, y) for oar in _oars(hall))


def oars(hall: Hall) -> None:
    """The 13 oar skylights a side (photos 36, 51, 58, 286, 331)."""
    assets.oar_skylights(hall, _oars(hall), hall.height)


def _under_island(x: float, y: float) -> bool:
    """Whether (x, y) is under an island's ring soffit."""
    return any(ISLAND.under_soffit(x - cx, y - ISLAND_Y0) for cx in island_positions())


def columns(hall: Hall, island_xs: list[float]) -> None:
    """White cylinders on the island lines; along the boat's gunwales, tree
    columns on the island lines and plain ones between."""
    for i, x in enumerate(island_xs):
        for j, y in enumerate(COLUMN_YS):
            hall.cylinder(
                f"column_{i}_{j}",
                x,
                y,
                0.5,
                hall.height,
                "plaster",
                WHITE,
                cls="column",
            )
    lines = sorted(island_xs + [(a + b) / 2 for a, b in itertools.pairwise(island_xs)])
    lines = [lines[0] - ISLAND_PITCH_M / 2, *lines, lines[-1] + ISLAND_PITCH_M / 2]
    first = len(island_xs) + len(lines)  # numbered after the gunwale's
    for i, (x, y) in enumerate(MEASURED_COLUMNS):
        name = f"column_{first + i}_0"
        hall.cylinder(name, x, y, 0.5, hall.height, "plaster", WHITE, cls="column")
    for i, x in enumerate(lines):
        for j, side in enumerate((-1, 1)):
            name = f"column_{len(island_xs) + i}_{j}"
            y = BOAT_AXIS_Y + side * TREE_COLUMN_DY
            if x in island_xs:
                _boat_tree(hall, name, x, side)
            elif abs(x) < hall.length / 2 - 1:
                hall.cylinder(
                    name, x, y, 0.5, hall.height, "plaster", WHITE, cls="column"
                )


def _boat_tree(hall: Hall, name: str, x: float, side: int) -> None:
    """A tree column on a gunwale, its branches in toward the axis to meet
    the battens (photo 172)."""
    d = TREE_COLUMN_DY
    spec = TREE if side < 0 else TREE.mirrored()
    assets.tree_column(
        hall,
        name,
        assets.Pose(x, BOAT_AXIS_Y + side * d),
        spec,
        lambda dx, dy: BOAT.hull_z(d - abs(dy), x + dx, hall.height),
    )


def security(hall: Hall) -> None:
    """Domestic security beyond the boat: e-gates under a welcome banner."""
    assets.security_checkpoint(hall, assets.Pose(0.0, SECURITY_Y), SECURITY)


def dock_wall(hall: Hall) -> None:
    """The granite dock wall either side of security, the mezzanine behind
    and over it, its balustrade, pavilions and glass lifts."""
    L, D = hall.length, hall.depth
    gap = SECURITY_HALF_WIDTH_M
    spans = [(-L / 2, -gap, 0.0), (gap, L / 2, 0.0), (-gap, gap, 4.0)]
    wall = assets.Pose(0.0, DOCK_Y)
    # The wall's own pattern, the same every seed.
    assets.dock_wall(hall, wall, DOCK, spans, random.Random(31))
    # The mezzanine's slab, over security and back to the airside wall.
    z = MEZZANINE_Z - MEZZANINE_SLAB_M / 2
    hall.box(
        "mezzanine_slab",
        (0, (DOCK_Y + 0.5 + D) / 2, z),
        (L / 2, (D - DOCK_Y - 0.5) / 2, MEZZANINE_SLAB_M / 2),
        "ceiling",
        cls="floor",
    )
    for k, (x0, x1) in enumerate(((-L / 2, -gap), (-gap, gap), (gap, L / 2))):
        hall.box(
            f"mezzanine_balustrade_{k}",
            ((x0 + x1) / 2, DOCK_Y + 0.1, MEZZANINE_Z + BALUSTRADE_M / 2),
            ((x1 - x0) / 2, 0.01, BALUSTRADE_M / 2),
            "glass",
            CLEAR_GLASS,
            cls="railing",
        )
        hall.box(
            f"mezzanine_rail_{k}",
            ((x0 + x1) / 2, DOCK_Y + 0.1, MEZZANINE_Z + BALUSTRADE_M),
            ((x1 - x0) / 2, 0.03, 0.03),
            "steel",
            cls="railing",
        )
        for i, x in enumerate(frange(x0, x1 + 1e-6, BALUSTRADE_POST_PITCH_M)):
            hall.box(
                f"mezzanine_rail_{(k + 1) * 1000 + i}",
                (x, DOCK_Y + 0.1, MEZZANINE_Z + BALUSTRADE_M / 2),
                (0.025, 0.025, BALUSTRADE_M / 2),
                "steel",
                cls="railing",
            )
    # The mezzanine is lit as the hall is, from the roof (photo 31): the
    # hall's grid, which hangs under the slab there, repeated over it.
    flux = lighting.luminaire_flux_lm(
        lighting.DEPARTURE_HALL_LUX, lighting.LUMINAIRE_SPACING_M
    )
    half = lighting.LUMINAIRE_SPACING_M / 2
    for x in frange(-L / 2 + half, L / 2, lighting.LUMINAIRE_SPACING_M):
        for y in frange(half, D, lighting.LUMINAIRE_SPACING_M):
            if y <= DOCK_Y + 0.5:
                continue
            z = _roof_z(hall, x, y) - lighting.LUMINAIRE_DROP_M
            hall.downlight(
                (x, y, z), flux, lighting.beam_half_angle_deg(z - MEZZANINE_Z)
            )
    for k, x in enumerate(PAVILION_XS):
        at = assets.Pose(x, DOCK_Y + 1.5 + PAVILION.depth / 2, MEZZANINE_Z)
        assets.pavilion(hall, k, at, PAVILION)
    for k, x in enumerate(GLASS_LIFTS_X):
        top = MEZZANINE_Z + 3.2
        assets.glass_shaft(hall, k, assets.Pose(x, DOCK_Y - 1.6), 1.3, top)
    # Boulders along the wall's foot from security out to the end walls.
    start, end = SECURITY_HALF_WIDTH_M + 1.5, L / 2 - 2.0
    runs = [(-start, -end), (start, end)]
    assets.boulders(hall, wall, BOULDERS, runs, random.Random(37), GLASS_LIFTS_X)


# Between door 4 and island F (references/xiangan_t1, 2026-12-06): SfM
# points under each element's label in the reference views, put in the
# scene by the reference registration; extents are their 10th-90th
# percentiles, rounded to 0.5 m. Measured: the extents below. Assumed: the
# lift's height, the shop's back, what holds the mezzanine up.
# A mezzanine, seen from below as grey linear slats (frames 0067, 0085). Its
# soffit reads 7.0 m at y 24 rising to 8.5 m at y 52; whether it slopes or
# the registration tilts is not known, so it is level at the mean.
ENTRANCE_MEZZANINE = (60.0, 68.0, 24.0, 54.0)  # x0, x1, y0, y1
ENTRANCE_SOFFIT_Z = 7.5
ENTRANCE_SLAT_PITCH_M = 0.3
# The shop under its west part: white walls to 5.3 m, a planted green wall
# and a glazed front on its landside face (0067), measured at y 31-36. Its
# back is assumed 5 m behind: its white fascia's points reach y 45, which
# would close the main aisle and run into island E as modelled; which of
# the two is wrong is open.
ENTRANCE_SHOP = (55.5, 65.0, 31.5, 36.5)
ENTRANCE_SHOP_Z = 5.3
ENTRANCE_GREEN_WALL_X = (55.5, 57.5)
# A freestanding flight board, 3 m by 2 m from 1.2 m up, in front of the
# measured column (0067).
ENTRANCE_FIDS = (70.0, 29.5)
# A glass lift by the walk (0059): x 83-87, y 17-25; its glass reads to
# 4.9 m where the frame cuts it; taken to the mezzanine's level.
ENTRANCE_LIFT = (83.0, 87.0, 17.0, 25.0)
# Its front (x 83) seen from 0059 and cut by the plane x = 83: two landing
# doors at y 21.1-23.6 and 17.0-19.5 (local 1.4-3.9 and 5.5-8.0 from y 25),
# their header signs 2.5-3.1 m up, the first box beam 3.4-4.0 m (heights
# read 0.2 m low against the floor and are raised by that).
ENTRANCE_LIFT_DOORS = (
    assets.Door(left=1.43, jamb=0.75, width=1.2, green=0.45, green_first=False),
    assets.Door(left=5.53, jamb=0.6, width=1.2, green=0.4, green_first=True),
)
# The hanging direction sign before island F (0085): 6 m wide, 4.3-5.0 m up.
ENTRANCE_SIGN = (77.0, 44.0)


def entrance_zone(hall: Hall) -> None:
    """The landside zone between door 4 and island F, as measured."""
    x0, x1, y0, y1 = ENTRANCE_MEZZANINE
    z = ENTRANCE_SOFFIT_Z
    hall.box(
        "entrance_mezzanine_slab",
        ((x0 + x1) / 2, (y0 + y1) / 2, z + 0.35),
        ((x1 - x0) / 2, (y1 - y0) / 2, 0.3),
        "panel",
        cls="floor",
    )
    for n, x in enumerate(frange(x0 + 0.15, x1, ENTRANCE_SLAT_PITCH_M)):
        hall.box(
            f"entrance_mezzanine_slat_{n}",
            (x, (y0 + y1) / 2, z - 0.1),
            (0.03, (y1 - y0) / 2, 0.1),
            "shutter",
            cls="ceiling_slat",
        )
    hall.box(
        "entrance_mezzanine_rail",
        (x1, (y0 + y1) / 2, z + 1.2),
        (0.02, (y1 - y0) / 2, 0.55),
        "glass",
        CLEAR_GLASS,
        cls="railing",
    )
    sx0, sx1, sy0, sy1 = ENTRANCE_SHOP
    h = ENTRANCE_SHOP_Z
    walls = (
        ((sx0 + sx1) / 2, sy1, (sx1 - sx0) / 2, 0.1),  # back
        (sx0, (sy0 + sy1) / 2, 0.1, (sy1 - sy0) / 2),  # west
        (sx1, (sy0 + sy1) / 2, 0.1, (sy1 - sy0) / 2),  # east
    )
    for n, (cx, cy, hx, hy) in enumerate(walls):
        hall.box(
            f"entrance_shop_wall_{n}",
            (cx, cy, h / 2),
            (hx, hy, h / 2),
            "plaster",
            WHITE,
            cls="wall",
        )
    gx0, gx1 = ENTRANCE_GREEN_WALL_X
    hall.box(
        "entrance_green_wall",
        ((gx0 + gx1) / 2, sy0, 2.25),
        ((gx1 - gx0) / 2, 0.15, 2.25),
        "leaf",
        cls="plant",
    )
    hall.box(
        "entrance_shopfront",
        ((gx1 + sx1) / 2, sy0, 1.5),
        ((sx1 - gx1) / 2, 0.02, 1.5),
        "glass",
        CLEAR_GLASS,
        cls="shopfront",
    )
    hall.box(
        "entrance_shop_fascia_0",
        ((sx0 + sx1) / 2, sy0, (3.0 + h) / 2),
        ((sx1 - sx0) / 2, 0.1, (h - 3.0) / 2),
        "plaster",
        WHITE,
        cls="wall",
    )
    fx, fy = ENTRANCE_FIDS
    hall.box(
        "entrance_fids_0", (fx, fy, 2.2), (1.5, 0.08, 1.0), "display", cls="monitor"
    )
    for j, dx in enumerate((-1.3, 1.3)):
        hall.box(
            f"entrance_fids_0_leg_{j}",
            (fx + dx, fy, 0.6),
            (0.05, 0.05, 0.6),
            "steel",
            cls="stanchion",
        )
    lx0, lx1, ly0, ly1 = ENTRANCE_LIFT
    assets.glass_lift(
        hall,
        90,
        assets.Pose.footprint(
            ((lx0 + lx1) / 2, (ly0 + ly1) / 2), -90.0, ly1 - ly0, lx1 - lx0
        ),
        width=ly1 - ly0,
        depth=lx1 - lx0,
        top=ENTRANCE_SOFFIT_Z + 0.65,
        doors=ENTRANCE_LIFT_DOORS,
    )
    sx, sy = ENTRANCE_SIGN
    hall.box(
        "entrance_sign_0",
        (sx, sy, 4.65),
        (3.0, 0.05, 0.35),
        "sign",
        SIGN_BLACK,
        cls="sign",
    )


def signs_and_bins(hall: Hall, island_xs: list[float]) -> None:
    """Black overhead signs with green pictograms; bins along the facade."""
    # A free-standing sign on two posts before each island (photo 284).
    for k, x in enumerate(island_xs):
        at = assets.Pose(x, SIGN_Y)
        assets.wayfinding_sign(hall, k, at, SIGN, ISLAND_LETTERS[k])
    for n in range(10):
        hall.cylinder(
            f"bin_{n}",
            -hall.length / 2 + 10 + n * 17,
            3.0,
            0.25,
            0.9,
            "steel",
            "0.35 0.35 0.37 1",
            cls="bin",
        )
