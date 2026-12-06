"""Xiamen Xiang'an T1's departure hall, built from public photos and maps.

The scene the customer will recognise: check-in islands of 23 counters, each
under a 360-degree LED ring, running in from the landside facade towards the
dragon-boat skylight, which crosses the building parallel to the facade, with
domestic security beyond it. The satellite survey fixes the plan: the boat's
axis 128 m in from the facade, 13 strip skylights (the oars) a side at 18 m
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
import materials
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
BOAT_HALF_LENGTH_M = 125.0  # measured: about 250 m tip to tip
BOAT_HALF_WIDTH_M = 16.5  # measured: about 33 m at mid-length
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
OAR_BLADE_WIDTH_M = 3.3  # measured
OAR_SHAFT_WIDTH_M = 1.0  # measured roughly: a dark line on the sheet
# In plan a blade is an oar's (photos 58, 286, 331): it flares out of the
# shaft over the first part of its length and its far end is round.
OAR_NECK_SHARE = 0.3  # assumed from the photos' proportions
OAR_STEP_M = 0.5  # the outline's resolution
# The openings' white grilles (photos 58, 286): slats across each oar and
# one member along it; spacing and depth assumed from the photos.
GRILLE_PITCH_M = 0.5
GRILLE_DEPTH_M = 0.4
# The ceiling meets a curved edge in OAR_STEP_M steps; a white flange this
# wide, just under the ceiling, follows the true outline and hides them.
OAR_FLANGE_M = 0.35
# Each opening is a light well: white sides rising to the glazing, lit by
# the daylight coming down them (photos 31, 36); depth assumed.
OAR_WELL_M = 1.2
# A warm line of LED light runs along one long edge of every opening, the
# +x one as photo 31's perspective reads (the other is a white lip, photo
# 51); its width assumed.
OAR_LED_M = 0.08
# Islands every other oar, the oars between over the aisles: 6 islands and
# 7 aisles make the 13 oars (inferred; photos 42, 51 and 284 show islands
# running in from the facade under the strips).
ISLAND_PITCH_M = 2 * OAR_PITCH_M
# All six, stated: the door-4 walk (BV16Y8C6eEWG) ends at F, so the
# reference views need it. West to east; the order is assumed.
ISLAND_LETTERS = "ABCDEF"
ISLANDS = len(ISLAND_LETTERS)
# The islands, as the check-in island asset's defaults (assets/checkin.py):
# 23 counters (stated), 12 on the west row numbered first (photo 284's
# F13-23 are the other row), 2.2 m apart, the ring 13.3 m across at its head
# (measured). The ring dark, as one photo shows it (team review 2026-12-06).
ISLAND = assets.CheckinIsland()
ISLAND_LOOKS = assets.IslandLooks()
COUNTER_PITCH_M = ISLAND.counter_pitch
QUEUE_DEPTH_M = ISLAND.queue_depth
AISLE_WIDTH_M = 8.5
ISLAND_LENGTH_M = ISLAND.length
# The islands' far ends about 8 m short of the gunwale: in photo 51 the far
# end, the gunwale and the tree column beyond are all about 58 m from the
# camera, measured by the rings' and the louvres' heights.
ISLAND_Y0 = BOAT_AXIS_Y - BOAT_HALF_WIDTH_M - 8.0 - ISLAND_LENGTH_M
Y_MAIN = ISLAND_Y0 - 10.0  # the landside aisle, in front of the pods

WHITE = "0.93 0.93 0.92 1"
SIGN_BLACK = "0.10 0.11 0.12 1"
POD_Y = ISLAND_Y0 + ISLAND.pod.y
# Wayfinding signs: black, about 4 m wide on two posts (photo 284); assumed
# a sign's rows at about 0.6 m and its bottom above heads.
SIGN_SIZE_M = (4.0, 1.8)
SIGN_BOTTOM_M = 2.4
SIGN_Y = 24.0

# The boat, 同舟竞渡.
LOUVRES_PER_SIDE = 301  # stated: 602 louvres; 0.83 m apart over 250 m
# The gunwale, the louvres' lower ends, waves along the boat: down to the
# tree columns' forks, up again between them (photos 51, 172). Measured
# roughly in 172, scaled by the welcome screen, taken as 3.5 m tall.
GUNWALE_Z_AT_TREE_M = 5.5
GUNWALE_Z_BETWEEN_M = 10.0
# Straight louvres run across the flanks, from the glazing's edge at 0.3 of
# the half width down to the gunwale (photos 51, 172); the middle is open
# glazing over a white spine and V ribs (photo 283). 20 x 16 cm, the gaps
# about 3 times a louvre's width (photos 60, 277).
LOUVRE_INNER = 0.3
LOUVRE_HALF = (0.10, 0.08)
SPINE_HALF_M = 0.6  # the white spine under the keel skylight
SPINE_DROP_M = 0.6
RIB_REACH_M = 4.0  # a V rib runs this far along from the spine to a flank
CEILING_BAND_M = 3.0  # the roof opening follows the boat's plan in 3 m steps
# Either side of the opening the ceiling curves down into the boat's edge
# (photos 51, 172); a straight slope this wide and deep stands for the
# curve. Both assumed: the photos give no scale up there.
COVE_WIDTH_M = 6.0
COVE_DROP_M = 2.5
MULLION_PITCH_M = 1.5  # the glazing's white grid
FLANK = {-1: "l", 1: "a"}  # the boat's landside and airside flanks, in names
# Along each gunwale, tree columns on the islands' lines and plain columns
# on the aisles' lines, rising through the louvres (photos 51, 172, 284).
TREE_COLUMN_DY = 15.0  # from the axis: just inside the gunwale
TREE_FORK_Z_M = 5.0  # the branches open just under the gunwale (photo 172)
TREE_BRANCH_TIPS = ((6.5, 2.5), (2.5, 6.5))  # along x, in toward the axis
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

E_GATES = 8
E_GATE_PITCH_M = 3.0
SECURITY_HALF_WIDTH_M = E_GATES * E_GATE_PITCH_M / 2 + 2

# The dock wall (码头墙, photos 31, 51, 78): granite ashlar, the edge of the
# commercial mezzanine (3.5F) over security, which passes through it. Its
# top, the mezzanine floor, carries a glass balustrade and Minnan pavilions.
DOCK_Y = SECURITY_Y + 1.5  # its face; assumed just behind the e-gates
MEZZANINE_Z = 5.0  # assumed: half the 3F-4F storey
MEZZANINE_SLAB_M = 0.4
# Photo 31: about ten courses over the wall's height, blocks two to three
# times as long as high; the stone a grey beige between photo 78's wall
# (linear 0.195 0.190 0.147) and photo 31's (0.186 0.156 0.126), at a
# light granite's albedo, about 0.45 (assumed).
DOCK_COURSE_M = 0.42
DOCK_BLOCK_M = (0.6, 1.5)
# Joints are thin and pointed near flush, a little darker than the stone
# (photo 31): blocks stand 5 mm apart over mortar 2 cm back.
DOCK_JOINT_M = 0.005
DOCK_MORTAR_RECESS_M = 0.02
DOCK_MORTAR = "0.33 0.31 0.27 1"
DOCK_STONE_RGB = (0.47, 0.44, 0.38)
# A coping course caps the wall, a little proud (photo 31); sizes assumed.
DOCK_COPING_M = (0.3, 0.06)  # high, proud
CLEAR_GLASS = "0.03 0.04 0.04 0.12"  # low-iron glass of lifts and balustrades
BALUSTRADE_M = 1.1
BALUSTRADE_POST_PITCH_M = 1.5  # steel posts between the panes (photo 31)
# Pavilions on the mezzanine, timber frames under dark tiled roofs with
# swallowtail ridges (燕尾脊, photo 31); placement and sizes assumed.
PAVILION_XS = (-62.0, -32.0, 34.0, 66.0)
PAVILION_SIZE_M = (12.0, 5.0)  # along the wall, deep
PAVILION_EAVE_M = 3.4
PAVILION_PITCH_DEG = 27.0
PAVILION_TIMBER_RGB = "0.42 0.28 0.17 1"  # posts, beams, rafters (photo 31)
PAVILION_BOARD_RGB = "0.55 0.40 0.26 1"  # the boards between, paler
RAFTER_PITCH_M = 0.6  # assumed
# Boulders at the wall's foot (photo 31): 2-4 m long, up to about 1.5 m
# out of the floor; a weathered granite a little warmer than the wall.
BOULDER_HALF_LENGTH_M = (1.0, 2.0)
BOULDER_HEIGHT_M = (0.6, 1.0)  # semi-axis
BOULDER_SINK = 0.4  # the centre's height, in semi-axes: mostly buried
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
        """The roof; over the boat, the louvres' underside, which carries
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
    """The roof's underside at (x, y): the louvres over the boat, the cove
    beside it, else the flat ceiling."""
    d, half = abs(y - BOAT_AXIS_Y), _boat_half(x)
    if d < half:
        return _hull_z(hall, d, x) - 0.2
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
        (0, D / 2, H + OAR_WELL_M + 0.1),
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
    openings = _oar_openings(hall)
    bands = round(L / CEILING_BAND_M)
    edges = {-L / 2 + L * k / bands for k in range(bands + 1)}
    for x0, x1, _, _ in openings:
        edges |= {x0, x1}
    edges = sorted(e for e in edges if -L / 2 <= e <= L / 2)
    n = 0
    for xa, xb in itertools.pairwise(edges):
        cx, hx = (xa + xb) / 2, (xb - xa) / 2
        half = max(_boat_half(xa), _boat_half(xb))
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


def _lens(x: float) -> float:
    """1 at the boat's mid-length, 0 at its tips: an ellipse in plan."""
    return math.sqrt(max(0.0, 1 - (x / BOAT_HALF_LENGTH_M) ** 2))


def _boat_half(x: float) -> float:
    return BOAT_HALF_WIDTH_M * _lens(x)


def _gunwale_z(x: float) -> float:
    """The louvres' lowest point across the boat at x: lowest over the tree
    columns, on the islands' lines, highest midway between them."""
    phase = 2 * math.pi * (x - ISLAND_PITCH_M / 2) / ISLAND_PITCH_M
    dip = (1 + math.cos(phase)) / 2  # 1 over a tree column, 0 between
    return GUNWALE_Z_BETWEEN_M - (GUNWALE_Z_BETWEEN_M - GUNWALE_Z_AT_TREE_M) * dip


def _hull_z(hall: Hall, d: float, x: float) -> float:
    """Height of the louvres' underside at d from the axis, x along it:
    straight from the glazing's edge down to the gunwale."""
    half = _boat_half(x)
    ridge = hall.height - SPINE_DROP_M
    inner = LOUVRE_INNER * half
    f = min(1.0, max(0.0, (d - inner) / max(half - inner, 1e-6)))
    return ridge - f * (ridge - _gunwale_z(x))


def boat(hall: Hall) -> None:
    """同舟竞渡: an upturned hull of wood-grain louvres (photos 60, 172, 277).

    Along the middle, open glazing on a white grid, with a white spine and
    V ribs under it. On each flank louvres run across the boat from the
    glazing's edge down to the gunwale, which bows out to mid-length and
    dives toward the tips. It is 250 m long, inside the 300 m hall.
    """
    L, H, A = hall.length, hall.height, BOAT_AXIS_Y
    hall.box(
        "boat_spine",
        (0, A, H - SPINE_DROP_M / 2),
        (L / 2, SPINE_HALF_M, SPINE_DROP_M / 2),
        "plaster",
        WHITE,
        cls="beam",
    )
    pitch = 2 * BOAT_HALF_LENGTH_M / LOUVRES_PER_SIDE
    for n in range(LOUVRES_PER_SIDE):
        x = -BOAT_HALF_LENGTH_M + (n + 0.5) * pitch
        if abs(x) > L / 2 - 0.3:
            continue
        db = _boat_half(x)
        da = LOUVRE_INNER * db
        za, zb = _hull_z(hall, da, x), _hull_z(hall, db, x)
        for side in (-1, 1):
            tilt = math.degrees(math.atan2(side * (zb - za), db - da))
            hall.box(
                f"boat_louvre_{FLANK[side]}_{n}_0",
                (x, A + side * (da + db) / 2, (za + zb) / 2),
                (LOUVRE_HALF[0], math.hypot(db - da, za - zb) / 2, LOUVRE_HALF[1]),
                "wood_slat",
                euler_deg=(round(tilt, 3), 0.0, 0.0),
                cls="ceiling_slat",
            )
    # V ribs at each oar: from the spine along and out to each flank's edge.
    for k, x in enumerate(_oar_xs(hall)):
        x_end = x + RIB_REACH_M
        for side in (-1, 1):
            hall.strut(
                f"boat_frame_{FLANK[side]}_{k}",
                (x, A, H - SPINE_DROP_M),
                (x_end, A + side * LOUVRE_INNER * _boat_half(x_end), H - SPINE_DROP_M),
                0.12,
                "plaster",
                WHITE,
                cls="beam",
            )
    # The glazing's grid, white against the sky.
    n = 0
    W = BOAT_HALF_WIDTH_M
    for d in frange(-W, W + 1e-6, MULLION_PITCH_M):
        # where the lens is d wide: the mullion's half length
        reach = BOAT_HALF_LENGTH_M * math.sqrt(max(0.0, 1 - (d / W) ** 2))
        reach = min(reach - 2, L / 2)
        if reach <= 0:
            continue
        hall.box(
            f"boat_mullion_{n}",
            (0, A + d, H - 0.12),
            (reach, 0.03, 0.06),
            "plaster",
            WHITE,
            cls="beam",
        )
        n += 1


def _oar_xs(hall: Hall) -> list[float]:
    """The oars inside the hall: 13 a side at OAR_PITCH_M, centred."""
    xs = [OAR_PITCH_M * (k - 6) for k in range(13)]
    return [x for x in xs if abs(x) < hall.length / 2 - 2]


@dataclass(frozen=True)
class Oar:
    """One oar skylight: a shaft from root to blade, then a blade to tip,
    along y at x (hall metres; the blade's length is 0 for a bare shaft)."""

    x: float
    root: float
    blade: float
    tip: float

    @property
    def way(self) -> int:
        return 1 if self.tip > self.root else -1

    def half(self, y: float) -> float:
        """Half the opening's width at y: OAR_SHAFT_WIDTH_M along the shaft,
        then a neck flaring to OAR_BLADE_WIDTH_M, then a round end."""
        u, length = (y - self.blade) * self.way, abs(self.tip - self.blade)
        if u <= 0:
            return OAR_SHAFT_WIDTH_M / 2 if (y - self.root) * self.way >= 0 else 0.0
        if u >= length:
            return 0.0
        t = min(1.0, u / OAR_NECK_SHARE * length)
        flare = t * t * (3 - 2 * t)
        half = (OAR_SHAFT_WIDTH_M + (OAR_BLADE_WIDTH_M - OAR_SHAFT_WIDTH_M) * flare) / 2
        r = OAR_BLADE_WIDTH_M / 2
        if length - u < r:
            half = min(half, math.sqrt(max(0.0, r * r - (u - length + r) ** 2)))
        return half

    def stations(self) -> list[float]:
        """Ys along the oar where its outline turns, root to tip."""
        ys = [self.root, self.blade]
        length = abs(self.tip - self.blade)
        steps = frange(OAR_STEP_M, length, OAR_STEP_M)
        ys += [self.blade + self.way * u for u in steps]
        ys.append(self.tip)
        return sorted(set(ys), key=lambda y: (y - self.root) * self.way)

    def widest(self) -> float:
        return max(self.half(y) for y in self.stations()[:-1])


def _oars(hall: Hall) -> list[Oar]:
    """Landside each oar's shaft runs from the boat's cove to its blade over
    the islands' zone; airside only the shaft is in the hall, on to
    security."""
    A, W = BOAT_AXIS_Y, COVE_WIDTH_M
    out = []
    for x in _oar_xs(hall):
        edge = _boat_half(x) + W
        start, end = OAR_BLADES_M[round(abs(x) / OAR_PITCH_M)]
        out.append(Oar(x, A - edge, A - start, A - end))
        out.append(Oar(x, A + edge, SECURITY_Y - 2, SECURITY_Y - 2))
    return out


def _oar_openings(hall: Hall) -> list[tuple[float, float, float, float]]:
    """(x0, x1, y0, y1): the box round each oar that the ceiling leaves to
    oars() to fill round the outline."""
    out = []
    for oar in _oars(hall):
        w = oar.widest()
        out.append((oar.x - w, oar.x + w, *sorted((oar.root, oar.tip))))
    return out


def _in_oar(hall: Hall, x: float, y: float) -> bool:
    return any(
        min(o.root, o.tip) < y < max(o.root, o.tip) and abs(x - o.x) < o.half(y)
        for o in _oars(hall)
    )


def oars(hall: Hall) -> None:
    """The 13 oar skylights a side (photos 36, 51, 58, 286, 331): openings
    in the roof shaped as oars, each a white well up to the glazing with a
    grille of slats across it, through which the daylight comes."""
    H = hall.height
    zc, hz = H + OAR_WELL_M / 2, OAR_WELL_M / 2
    n = 0

    def part(centre, half, material, color=None, yaw=0.0, cls="ceiling"):
        nonlocal n
        hall.box(f"ceiling_oar_{n}", centre, half, material, color, yaw, cls=cls)
        n += 1

    for oar in _oars(hall):
        x, ys, w = oar.x, oar.stations(), oar.widest()
        halves = [oar.half(y) for y in ys]
        halves[-1] = oar.half(ys[-1] - 1e-6 * oar.way)  # a bare shaft's end
        # The ceiling round the outline, step by step, never into it.
        for (ya, ha), (yb, hb) in itertools.pairwise(zip(ys, halves, strict=True)):
            inner = max(ha, hb)
            if w - inner > 0.005:
                for side in (-1, 1):
                    part(
                        (x + side * (w + inner) / 2, (ya + yb) / 2, H + 0.1),
                        ((w - inner) / 2, abs(yb - ya) / 2, 0.1),
                        "ceiling",
                    )
        # The well's walls on the true outline, with a flange under the
        # steps where the outline curves.
        for side in (-1, 1):
            for (ya, ha), (yb, hb) in itertools.pairwise(zip(ys, halves, strict=True)):
                (xa, xb), dy = (x + side * ha, x + side * hb), yb - ya
                length = math.hypot(xb - xa, dy)
                if length < 1e-6:
                    continue
                yaw = math.degrees(math.atan2(dy, xb - xa))
                mid = ((xa + xb) / 2, (ya + yb) / 2)
                part((*mid, zc), (length / 2, 0.05, hz), "ceiling", yaw=yaw)
                if abs(hb - ha) > 1e-3:
                    nx, ny = dy / length, -(xb - xa) / length  # a normal
                    if nx * side < 0:
                        nx, ny = -nx, -ny
                    f = OAR_FLANGE_M / 2
                    part(
                        (mid[0] + nx * f, mid[1] + ny * f, H - 0.01),
                        (length / 2, f, 0.01),
                        "ceiling",
                        yaw=yaw,
                    )
        for y, h in ((ys[0], halves[0]), (ys[-1], halves[-1])):
            if h > 0.01:  # an end that is not a point
                part((x, y, zc), (h + 0.05, 0.05, hz), "ceiling")
        # A warm LED line beside the shaft and the blade's straight part.
        length = abs(oar.tip - oar.blade)
        for y0, y1, h in (
            (oar.root, oar.blade, OAR_SHAFT_WIDTH_M / 2),
            (
                oar.blade + oar.way * OAR_NECK_SHARE * length,
                oar.tip - oar.way * OAR_BLADE_WIDTH_M / 2,
                OAR_BLADE_WIDTH_M / 2,
            ),
        ):
            if (y1 - y0) * oar.way > 1:
                part(
                    (x + h + 0.12, (y0 + y1) / 2, H - 0.01),
                    (OAR_LED_M / 2, abs(y1 - y0) / 2, 0.01),
                    "linear_led",
                    cls="luminaire",
                )
        # The grille: slats across, one member along.
        span = abs(oar.tip - oar.root)
        for u in frange(GRILLE_PITCH_M / 2, span, GRILLE_PITCH_M):
            y = oar.root + oar.way * u
            h = oar.half(y)
            if h > 0.05:
                part(
                    (x, y, H + 0.1),
                    (h, 0.02, GRILLE_DEPTH_M / 2),
                    "plaster",
                    WHITE,
                    cls="ceiling_slat",
                )
        part(
            (x, (oar.root + oar.tip) / 2, H + 0.1),
            (0.03, span / 2, GRILLE_DEPTH_M / 2),
            "plaster",
            WHITE,
            cls="ceiling_slat",
        )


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
    """A white trunk forking under the gunwale into four branches that rise
    along the boat and in toward its axis to meet the louvres (photo 172)."""
    d = TREE_COLUMN_DY
    y = BOAT_AXIS_Y + side * d
    radius = FLOWER_TRUNK_RADIUS_M
    hall.cylinder(name, x, y, radius, TREE_FORK_Z_M, "plaster", WHITE, cls="column")
    b = 0
    for along, inward in TREE_BRANCH_TIPS:
        for sign in (-1, 1):
            tip_x, tip_d = x + sign * along, d - inward
            hall.strut(
                f"{name}_branch_{b}",
                (x, y, TREE_FORK_Z_M - 0.3),
                (tip_x, BOAT_AXIS_Y + side * tip_d, _hull_z(hall, tip_d, tip_x)),
                FLOWER_BRANCH_RADIUS_M,
                "plaster",
                WHITE,
                cls="column",
            )
            b += 1


def security(hall: Hall) -> None:
    """Domestic security beyond the boat: e-gates under a welcome banner."""
    x0 = -(E_GATES - 1) * E_GATE_PITCH_M / 2
    for n in range(E_GATES):
        x = x0 + n * E_GATE_PITCH_M
        for s, dx in (("l", -0.45), ("r", 0.45)):
            hall.box(
                f"gate_{n}_{s}",
                (x + dx, SECURITY_Y, 0.5),
                (0.12, 0.7, 0.5),
                "laminate",
                WHITE,
                cls="security_gate",
            )
        hall.box(
            f"gate_{n}_top",
            (x - 0.45, SECURITY_Y - 0.55, 1.35),
            (0.04, 0.04, 0.35),
            "steel",
            cls="security_gate",
        )
    width = SECURITY_HALF_WIDTH_M
    hall.box(
        "security_banner",
        (0, SECURITY_Y + 0.5, 5.2),
        (width, 0.08, 1.2),
        "led_screen",
        "0.80 0.88 0.97 1",
        screen={"content": "banner", "width_m": 2 * width, "height_m": 2.4},
        cls="led_screen",
    )
    for n, x in enumerate((-6.0, -2.0, 2.0, 6.0)):
        hall.box(
            f"xray_{n}",
            (x, SECURITY_Y + 4.0, 0.65),
            (0.55, 2.2, 0.65),
            "machine",
            cls="xray_machine",
        )
    hall.box(
        "security_screen",
        (0, SECURITY_Y + 7.0, 2.0),
        (width, 0.2, 2.0),
        "wall",
        "0.92 0.92 0.92 1",
        cls="partition",
    )


def dock_wall(hall: Hall) -> None:
    """The granite dock wall either side of security, the mezzanine behind
    and over it, its balustrade, pavilions and glass lifts."""
    L, D = hall.length, hall.depth
    gap = SECURITY_HALF_WIDTH_M
    rng = random.Random(31)  # the wall's own pattern, the same every seed
    n = 0
    courses = round(MEZZANINE_Z / DOCK_COURSE_M)
    for x0, x1, z_from in ((-L / 2, -gap, 0), (gap, L / 2, 0), (-gap, gap, 4.0)):
        hall.box(  # the mortar behind the blocks
            f"wall_dock_{n}",
            (
                (x0 + x1) / 2,
                DOCK_Y + DOCK_MORTAR_RECESS_M + 0.2,
                (z_from + MEZZANINE_Z) / 2,
            ),
            ((x1 - x0) / 2, 0.2, (MEZZANINE_Z - z_from) / 2),
            "granite_wall",
            DOCK_MORTAR,
            cls="wall",
        )
        n += 1
        rise, proud = DOCK_COPING_M
        hall.box(
            f"wall_dock_{n}",
            ((x0 + x1) / 2, DOCK_Y + 0.25 - proud / 2, MEZZANINE_Z - rise / 2),
            ((x1 - x0) / 2, 0.25 + proud / 2, rise / 2),
            "granite_wall",
            " ".join(f"{v * 1.08:.3f}" for v in DOCK_STONE_RGB) + " 1",
            cls="wall",
        )
        n += 1
        for c in range(courses):
            h = (MEZZANINE_Z - DOCK_COPING_M[0]) / courses
            z0 = c * h
            if z0 < z_from - 1e-6:
                continue
            x = x0 - rng.uniform(0, DOCK_BLOCK_M[1]) if c % 2 else x0
            while x < x1:
                length = rng.uniform(*DOCK_BLOCK_M)
                a, b = max(x, x0), min(x + length, x1)
                if b - a > 0.1:
                    shade = rng.uniform(0.82, 1.15)
                    warm = rng.uniform(-0.03, 0.03)
                    rgb = (
                        DOCK_STONE_RGB[0] * shade * (1 + warm),
                        DOCK_STONE_RGB[1] * shade,
                        DOCK_STONE_RGB[2] * shade * (1 - warm),
                    )
                    proud = rng.uniform(0.0, 0.04)
                    hall.box(
                        f"wall_dock_{n}",
                        ((a + b) / 2, DOCK_Y + 0.15 - proud / 2, z0 + h / 2),
                        (
                            (b - a) / 2 - DOCK_JOINT_M,
                            0.15 + proud / 2,
                            h / 2 - DOCK_JOINT_M,
                        ),
                        "granite_wall",
                        " ".join(f"{v:.3f}" for v in rgb) + " 1",
                        cls="wall",
                    )
                    n += 1
                x += length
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
        _pavilion(hall, k, x, DOCK_Y + 1.5 + PAVILION_SIZE_M[1] / 2)
    for k, x in enumerate(GLASS_LIFTS_X):
        _glass_lift(hall, k, x, DOCK_Y - 1.6)
    _boulders(hall)


def _boulders(hall: Hall) -> None:
    """Weathered granite boulders along the wall's foot, half sunk, with
    clipped shrubs between them (photo 31). Each is three or four
    overlapping ellipsoids, so its outline is lumpy, not an oval."""
    rng = random.Random(37)  # the same every seed, as the wall
    base = [float(v) for v in materials.MATERIALS["boulder"].rgba.split()[:3]]
    n = s = 0
    for side in (-1, 1):
        x = side * (SECURITY_HALF_WIDTH_M + 1.5)
        end = side * (hall.length / 2 - 2.0)
        while side * (end - x) > 0:
            a = rng.uniform(*BOULDER_HALF_LENGTH_M)
            cx = x + side * a
            if any(abs(cx - lx) < a + 2.0 for lx in GLASS_LIFTS_X):
                x += side * (2 * a + 1.0)
                continue
            b = rng.uniform(0.5, 0.75) * a
            c = rng.uniform(*BOULDER_HEIGHT_M)
            shade = rng.uniform(0.8, 1.15)
            rgb = " ".join(f"{v * shade:.3f}" for v in base) + " 1"
            yaw = rng.uniform(-20, 20)
            y = DOCK_Y - b * 0.8
            lobes = [((0.0, 0.0, 0.0), (a, b, c))] + [
                (
                    (rng.uniform(-0.7, 0.7) * a, rng.uniform(-0.4, 0.4) * b, 0.0),
                    (
                        a * rng.uniform(0.35, 0.65),
                        b * rng.uniform(0.5, 0.9),
                        c * rng.uniform(0.6, 1.05),
                    ),
                )
                for _ in range(rng.randint(2, 3))
            ]
            for (ox, oy, _), radii in lobes:
                hall.ellipsoid(
                    f"dock_boulder_{n}",
                    (cx + ox, y + oy, radii[2] * BOULDER_SINK),
                    radii,
                    "boulder",
                    rgb,
                    yaw + rng.uniform(-25, 25),
                    cls="rock",
                )
                n += 1
            x += side * (2 * a * rng.uniform(0.7, 0.95))
            if rng.random() < 0.7:  # a shrub in the gap, a clump of six
                r = rng.uniform(0.3, 0.5)
                for _ in range(6):
                    q = r * rng.uniform(0.45, 0.8)
                    hall.ellipsoid(
                        f"dock_shrub_{s}",
                        (
                            x + side * rng.uniform(-0.6, 0.6),
                            DOCK_Y - rng.uniform(0.3, 0.7),  # behind, on the rocks
                            rng.uniform(0.5, 1.2),
                        ),
                        (q * 1.2, q, q * 0.85),
                        "shrub",
                        cls="plant",
                    )
                    s += 1
                x += side * r


def _pavilion(hall: Hall, k: int, cx: float, cy: float) -> None:
    """A timber pavilion: posts, beams and a tiled gable roof whose ridge
    sweeps up at both ends into swallowtails (photo 31)."""
    length, depth = PAVILION_SIZE_M
    z0, eave = MEZZANINE_Z, MEZZANINE_Z + PAVILION_EAVE_M
    n = 0
    for x in frange(cx - length / 2, cx + length / 2 + 1e-6, length / 4):
        for y in (cy - depth / 2, cy + depth / 2):
            hall.box(
                f"pavilion_{k}_post_{n}",
                (x, y, (z0 + eave) / 2),
                (0.13, 0.13, (eave - z0) / 2),
                "oak",
                PAVILION_TIMBER_RGB,
                cls="pillar",
            )
            n += 1
    for j, y in enumerate((cy - depth / 2, cy + depth / 2)):
        hall.box(
            f"pavilion_{k}_beam_{j}",
            (cx, y, eave - 0.2),
            (length / 2 + 0.3, 0.15, 0.2),
            "oak",
            PAVILION_TIMBER_RGB,
            cls="pillar",
        )
    pitch = math.radians(PAVILION_PITCH_DEG)
    run = depth / 2 + 1.0  # eaves overhang a metre
    rise = run * math.tan(pitch)
    slope = run / math.cos(pitch) / 2
    for j, side in enumerate((-1, 1)):
        hall.box(
            f"pavilion_{k}_roof_{j}",
            (cx, cy + side * run / 2, eave + rise / 2),
            (length / 2 + 1.0, slope, 0.08),
            "roof_tile",
            euler_deg=(round(-side * PAVILION_PITCH_DEG, 3), 0.0, 0.0),
            cls="roof",
        )
        # Under the tiles, timber boards on rafters (photo 31's eaves).
        below = 0.1 / math.cos(pitch)
        hall.box(
            f"pavilion_{k}_soffit_{j}",
            (cx, cy + side * run / 2, eave + rise / 2 - below),
            (length / 2 + 1.0, slope, 0.015),
            "oak",
            PAVILION_BOARD_RGB,
            euler_deg=(round(-side * PAVILION_PITCH_DEG, 3), 0.0, 0.0),
            cls="roof",
        )
        for i, x in enumerate(
            frange(cx - length / 2 - 0.9, cx + length / 2 + 1.0, RAFTER_PITCH_M)
        ):
            hall.box(
                f"pavilion_{k}_rafter_{j * 1000 + i}",
                (x, cy + side * run / 2, eave + rise / 2 - below - 0.06),
                (0.04, slope, 0.05),
                "oak",
                PAVILION_TIMBER_RGB,
                euler_deg=(round(-side * PAVILION_PITCH_DEG, 3), 0.0, 0.0),
                cls="roof",
            )
    ridge = eave + rise + 0.1
    hall.box(
        f"pavilion_{k}_ridge",
        (cx, cy, ridge),
        (length / 2 + 0.8, 0.15, 0.18),
        "roof_tile",
        cls="roof",
    )
    for j, side in enumerate((-1, 1)):
        end = cx + side * (length / 2 + 0.8)
        hall.strut(
            f"pavilion_{k}_swallowtail_{j}",
            (end, cy, ridge),
            (end + side * 1.4, cy, ridge + 0.9),
            0.12,
            "roof_tile",
            cls="roof",
        )


def _glass_lift(hall: Hall, k: int, cx: float, cy: float) -> None:
    """A glass lift shaft from the hall floor to above the mezzanine."""
    half, top = 1.3, MEZZANINE_Z + 3.2
    for j, (dx, dy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        hall.box(
            f"lift_{k}_post_{j}",
            (cx + dx * half, cy + dy * half, top / 2),
            (0.06, 0.06, top / 2),
            "steel",
            cls="elevator",
        )
    for j, (dx, dy, hx, hy) in enumerate(
        (
            (0, -1, half, 0.01),
            (0, 1, half, 0.01),
            (-1, 0, 0.01, half),
            (1, 0, 0.01, half),
        )
    ):
        hall.box(
            f"lift_{k}_glass_{j}",
            (cx + dx * half, cy + dy * half, top / 2),
            (hx, hy, top / 2),
            "glass",
            CLEAR_GLASS,
            cls="elevator",
        )
    hall.box(
        f"lift_{k}_roof",
        (cx, cy, top + 0.1),
        (half, half, 0.1),
        "steel",
        cls="elevator",
    )
    hall.box(
        f"lift_{k}_car",
        (cx, cy, 1.25),
        (half - 0.25, half - 0.25, 1.25),
        "machine",
        cls="elevator",
    )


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
    w, h = SIGN_SIZE_M
    z = SIGN_BOTTOM_M + h / 2
    for k, x in enumerate(island_xs):
        letter = ISLAND_LETTERS[k]
        hall.box(
            f"wayfinding_{k}",
            (x, SIGN_Y, z),
            (w / 2, 0.06, h / 2),
            "sign",
            SIGN_BLACK,
            cls="sign",
        )
        hall.box(
            f"wayfinding_icon_{k}",
            (x, SIGN_Y - 0.07, z),
            (w / 2, 0.01, h / 2),
            "display",
            SIGN_BLACK,
            screen={"content": "sign", "label": letter, "width_m": w, "height_m": h},
            cls="sign",
        )
        for j, dx in enumerate((-0.42, 0.42)):
            hall.cylinder(
                f"wayfinding_post_{k}_{j}",
                x + dx * w,
                SIGN_Y + 0.1,
                0.06,
                SIGN_BOTTOM_M + h,
                "steel",
                cls="sign",
            )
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
