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

    python tools/mujoco/airport_mvp/xiangan_t1.py --seed 7 \
        --out outputs/mujoco/xiangan-7

Writes the same files as generate_terminal.py, which plays the scenario.
Axes as there: +X along the facade, +Y from the landside facade (y = 0)
toward airside, +Z up, metres. x = 0 is the middle of the boat and of the
building.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import assets
import generate_terminal as terminal
import materials
from generate_terminal import COUNTER_FACE_M, SIDE, Hall

# Plan, measured on satellite imagery (survey, "Site plan"). The landside
# roof edge is 129 m from the boat's axis, but its last 22 m is a canopy over
# the curb beyond a glazed band 100-106 m out: we take that band as the
# facade (inferred).
BOAT_AXIS_Y = 104.0  # from the facade
BOAT_HALF_LENGTH_M = 125.0  # measured: about 250 m tip to tip
BOAT_HALF_WIDTH_M = 16.5  # measured: about 33 m at mid-length
SECURITY_Y = BOAT_AXIS_Y + 24.0  # beyond the boat (photos 51, 173); assumed
HALL = {
    # The whole roof's length, about 300 m (measured). The reference views
    # see the hall go on east of island F (compare_views.py, 2026-12-06:
    # a 216 m hall's end wall filled 20-31% of their frames, and none of
    # the photos'); what is out there beyond the oars is not yet known.
    "length": 300.0,
    "depth": SECURITY_Y + 10.0,
    "height": 18.0,  # measured roughly in photo 42
}
OAR_PITCH_M = 18.0  # measured: 13 strip skylights a side, x -108 to +108
OAR_BLADE_Y = (BOAT_AXIS_Y - 80.0, BOAT_AXIS_Y - 40.0)  # measured: the wide part
OAR_BLADE_WIDTH_M = 3.0  # measured, roughly
OAR_SHAFT_WIDTH_M = 1.0  # the narrow part on to the boat; assumed
# The openings' white grilles (photo 51): slats along each oar and cross
# members; spacing and depth assumed from the photo's proportions.
GRILLE_PITCH_M = 0.25
GRILLE_CROSS_PITCH_M = 1.2
GRILLE_DEPTH_M = 0.4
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
COUNTERS = 23  # per island, stated (138 in all); 12 on the west row, 11 east
COUNTERS_WEST = 12  # numbered first: photo 284's F13-23 are the other row
COUNTER_PITCH_M = 2.2  # survey of Chinese halls; consistent with photo 37
QUEUE_DEPTH_M = 5.5
AISLE_WIDTH_M = 8.5
ISLAND_LENGTH_M = 29.0  # holds 12 counters at COUNTER_PITCH_M
# The islands' far ends about 8 m short of the gunwale: in photo 51 the far
# end, the gunwale and the tree column beyond are all about 58 m from the
# camera, measured by the rings' and the louvres' heights.
ISLAND_Y0 = BOAT_AXIS_Y - BOAT_HALF_WIDTH_M - 8.0 - ISLAND_LENGTH_M
Y_MAIN = ISLAND_Y0 - 10.0  # the landside aisle, in front of the pods

WHITE = "0.93 0.93 0.92 1"
SIGN_BLACK = "0.10 0.11 0.12 1"
SIGN_GREEN = "0.10 0.65 0.30 1"  # departures and check-in pictograms
QUEUE_BELT_BLUE = "0.12 0.20 0.45 1"
# Ring content, as average colour: Xiamen Air blue, welcome text on white,
# China Southern's sky blue and scenic pictures.
RING_COLOURS = (
    "0.10 0.35 0.80 1",
    "0.85 0.90 0.97 1",
    "0.35 0.65 0.90 1",
    "0.55 0.45 0.75 1",
)
# The screen's bottom and top, measured on island F by structure from
# motion (references/xiangan_t1/landmarks.json): 3.1 and 4.0 m.
RING_Z = (3.1, 4.0)
RING_FASCIA_M = 0.4  # metal band above the screen
# The ring dark, its LEDs off, as one photo of it shows (team review
# 2026-12-06: its pictures need not be modelled): a dark glossy panel. Lit,
# it shows screen_content's ring picture.
RING_LIT = False
# The ring's top edge: a thick dark grey metal rim (0059, 0085, 0114).
RING_FASCIA = "0.10 0.10 0.11 1"
RING_BACK_M = 0.08  # the ring's dark structure behind the screen
RING_SCREEN_M = 0.02
# The ring's head is 13.3 m across, measured on island F by structure
# from motion (landmarks.json); photo 36, from which it was first taken
# at 8.1 m, shows the information desk, a different element.
RING_HEAD_WIDTH_M = 13.3
RING_MARGIN_M = RING_HEAD_WIDTH_M / 2 - COUNTER_FACE_M  # outside the counters
# Island F's letter cube, by structure from motion (23 points on its face
# in reference view door4-0114): its face 4.6 m landside of the pod's
# centre, on the island's axis, from 4.9 to 6.4 m up.
LETTER_FACE_FROM_POD_M = 4.6
LETTER_HALF_M = 0.75
LETTER_Z_M = 5.65
RING_END_SEGMENTS = 18  # the ends read round (photos 36, 47)
POD_RADIUS_M = 3.0  # measured: about 6 m across in photos 36 and 47
# The pod's white core rises from the counter to the ring's soffit, a dark
# shadow gap at its top (photo 36).
POD_WALL_RADIUS_M = 2.65
POD_GAP_M = 0.25
POD_COUNTER_M = 1.1
POD_PLINTH_M = 0.12  # the counter's oak plinth (photo 36)
POD_GRILLE_M = 0.5  # grey louvred band low on the core (photo 36)
POD_PANEL_M = 1.25  # the core's white panels, seam to seam (photo 36)
# The ring's white soffit, deep enough that its rim reads as a white band
# under the screen (photo 36); depth assumed.
RING_SOFFIT_M = 0.35
# Downlights round the soffit's edge light the counters' passenger side and
# the pod (photo 209 shows them in a row). Spacing and lamp assumed: typical
# recessed downlights of 1500 lm with a 30-degree half angle.
RING_DOWNLIGHT_PITCH_M = 1.5
RING_DOWNLIGHT_LM = 1500.0
RING_DOWNLIGHT_BEAM_DEG = 30.0
# Photo 36's pod wall reads brighter than the ceiling: wall-washers in the
# ring's soffit light the core. Their inset from the band's inner edge,
# pitch and flux are assumed.
POD_WASHER_INSET_M = 0.1
POD_WASHER_PITCH_M = 1.0
POD_WASHER_LM = 1200.0
POD_Y = ISLAND_Y0 - 0.5
# Steel cables hang the ring's landside end from the column through the pod
# (photos 36, 47).
RING_CABLES = 6
# The ring's white soffit juts out past the screen like a brim (photo 36)
# and carries downlights (photo 209). It is a band, not a lid: photos 36
# and 51 look up through the ring at the louvres, and 209 shows its inner
# edge. In 36 the band's inner edge is about the screen's width across
# (790 px against 780), so it reaches a little inside the screen.
RING_BRIM_M = 0.7
RING_SOFFIT_INNER_M = 0.3
RING_CABLE_Z = 9.0  # where they leave the column; assumed
# Wayfinding signs: black, about 4 m wide on two posts (photo 284); assumed
# a sign's rows at about 0.6 m and its bottom above heads.
SIGN_SIZE_M = (4.0, 1.8)
SIGN_BOTTOM_M = 2.4
SIGN_Y = 24.0
KIOSKS_PER_SIDE = 4  # either side of the pod
KIOSK_PITCH_M = 1.0  # measured in photo 39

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
        )

    def ceiling_z(self, hall: Hall, x: float, y: float) -> float | None:
        """The roof; over the boat, the louvres' underside, which carries
        lights (Douyin 7650441149425196517 at 270 s); over an island, its
        ring's soffit, which carries downlights (photo 209)."""
        if _under_island(x, y):
            return RING_Z[0] - RING_SOFFIT_M
        if y > DOCK_Y:  # under the mezzanine; dock_wall lights its top
            return MEZZANINE_Z - MEZZANINE_SLAB_M
        return _roof_z(hall, x, y)

    def build(self, hall: Hall, rng: random.Random) -> dict:
        island_xs = island_positions()
        shell(hall)
        boat(hall)
        oars(hall)
        for k, cx in enumerate(island_xs):
            island(hall, k, cx)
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
    hall.box("floor", (0, D / 2, -0.05), (L / 2, D / 2, 0.05), "stone_floor")
    ceiling(hall)
    hall.box(
        "facade_landside",
        (0, -0.1, H / 2),
        (L / 2, 0.1, H / 2),
        "glass",
    )
    # Airside the hall goes on over the mezzanine: no sky is seen there
    # (photo 51), so a closed light wall ends the model.
    hall.box("wall_airside", (0, D + 0.2, H / 2), (L / 2, 0.2, H / 2), "wall")
    # One glazed plane over the whole roof: the ceiling hides it but where
    # the boat and the oars open it (photo 51: white, fritted).
    hall.box(
        "skylight_glazing",
        (0, D / 2, H + OAR_WELL_M + 0.1),
        (L / 2, D / 2, 0.02),
        "skylight_glass",
    )
    hall.box("wall_west", (-L / 2 - 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall")
    hall.box("wall_east", (L / 2 + 0.2, D / 2, H / 2), (0.2, D / 2, H / 2), "wall")
    for index, x in enumerate(range(int(-L / 2 + 12), int(L / 2), 24)):
        hall.box(f"entrance_{index}", (x, 0.15, 1.6), (2.0, 0.05, 1.6), "door")
    landside(hall)


def landside(hall: Hall) -> None:
    """The curtain wall's frame, and outside it the canopy, pavement and road."""
    L, H = hall.length, hall.height
    n = 0
    for x in terminal._frange(-L / 2, L / 2 + 1e-6, MULLION_PITCH_FACADE_M):
        hall.box(
            f"facade_mullion_{n}", (x, 0.1, H / 2), (0.05, 0.15, H / 2), "steel", WHITE
        )
        n += 1
    for z in terminal._frange(TRANSOM_PITCH_M, H, TRANSOM_PITCH_M):
        hall.box(
            f"facade_mullion_{n}", (0, 0.1, z), (L / 2, 0.12, 0.05), "steel", WHITE
        )
        n += 1
    hall.box(
        "ceiling_canopy",
        (0, -CANOPY_M / 2, H + 0.1),
        (L / 2, CANOPY_M / 2, 0.1),
        "ceiling",
    )
    hall.box(
        "outdoor_pavement",
        (0, -PAVEMENT_M / 2 - 0.2, -0.05),
        (L / 2, PAVEMENT_M / 2, 0.05),
        "stone_floor",
    )
    far = 3 * CANOPY_M
    hall.box(
        "outdoor_road",
        (0, -PAVEMENT_M - 0.2 - far / 2, -0.2),
        (L / 2 + far, far / 2, 0.05),
        "asphalt",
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
            )
            n += 1


def _subtract(y0: float, y1: float, holes: list[tuple[float, float]]):
    """[y0, y1] less the sorted holes, as a list of intervals."""
    parts, start = [], y0
    for h0, h1 in holes:
        if h1 <= start or h0 >= y1:
            continue
        if h0 > start:
            parts.append((start, h0))
        start = max(start, h1)
    if start < y1:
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
            )
    # The glazing's grid, white against the sky.
    n = 0
    W = BOAT_HALF_WIDTH_M
    for d in terminal._frange(-W, W + 1e-6, MULLION_PITCH_M):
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
        )
        n += 1


def _oar_xs(hall: Hall) -> list[float]:
    """The oars inside the hall: 13 a side at OAR_PITCH_M, centred."""
    xs = [OAR_PITCH_M * (k - 6) for k in range(13)]
    return [x for x in xs if abs(x) < hall.length / 2 - 2]


def _oar_openings(hall: Hall) -> list[tuple[float, float, float, float]]:
    """(x0, x1, y0, y1) of each oar's opening in the roof: landside a wide
    blade over the islands' zone and a narrow shaft on to the boat's cove;
    airside only the shaft, on to security."""
    A, W = BOAT_AXIS_Y, COVE_WIDTH_M
    out = []
    for x in _oar_xs(hall):
        edge = _boat_half(x)
        blade_y0, blade_y1 = OAR_BLADE_Y
        for y0, y1, width in (
            (blade_y0, blade_y1, OAR_BLADE_WIDTH_M),
            (blade_y1, A - edge - W, OAR_SHAFT_WIDTH_M),
            (A + edge + W, SECURITY_Y - 2, OAR_SHAFT_WIDTH_M),
        ):
            out.append((x - width / 2, x + width / 2, y0, y1))
    return out


def oars(hall: Hall) -> None:
    """The 13 strip skylights a side, the boat's oars (photos 36, 51, 285):
    openings in the roof, each filled with a white grille of slats along it
    and cross members, through which the daylight comes (photo 51)."""
    H = hall.height
    n = w = 0
    zc, hz = H + OAR_WELL_M / 2, OAR_WELL_M / 2
    for x0, x1, y0, y1 in _oar_openings(hall):
        width = x1 - x0
        for centre, half in (
            ((x0 - 0.05, (y0 + y1) / 2, zc), (0.05, (y1 - y0) / 2, hz)),
            ((x1 + 0.05, (y0 + y1) / 2, zc), (0.05, (y1 - y0) / 2, hz)),
            (((x0 + x1) / 2, y0 - 0.05, zc), (width / 2 + 0.1, 0.05, hz)),
            (((x0 + x1) / 2, y1 + 0.05, zc), (width / 2 + 0.1, 0.05, hz)),
        ):
            hall.box(f"ceiling_well_{w}", centre, half, "ceiling")
            w += 1
        hall.box(
            f"ceiling_led_{w}",
            (x1 + 0.12, (y0 + y1) / 2, H - 0.01),
            (OAR_LED_M / 2, (y1 - y0) / 2, 0.01),
            "linear_led",
        )
        w += 1
        count = max(2, round(width / GRILLE_PITCH_M))
        for i in range(count + 1):
            hall.box(
                f"ceiling_slat_{n}",
                (x0 + width * i / count, (y0 + y1) / 2, H + 0.1),
                (0.02, (y1 - y0) / 2, GRILLE_DEPTH_M / 2),
                "plaster",
                WHITE,
            )
            n += 1
        for y in terminal._frange(y0, y1 + 1e-6, GRILLE_CROSS_PITCH_M):
            hall.box(
                f"ceiling_slat_{n}",
                ((x0 + x1) / 2, y, H + 0.1),
                (width / 2, 0.03, GRILLE_DEPTH_M / 2),
                "plaster",
                WHITE,
            )
            n += 1


def _ring_ends() -> tuple[float, float, float]:
    """The ring's half width and the y of its landside and far arcs' centres."""
    half_w = COUNTER_FACE_M + RING_MARGIN_M
    return half_w, POD_Y, ISLAND_Y0 + ISLAND_LENGTH_M - half_w + 0.4


def _under_island(x: float, y: float) -> bool:
    """Whether (x, y) is under an island's ring soffit, a band from just
    inside the screen out to the brim's edge."""
    half_w, ya, yb = _ring_ends()
    inner, outer = half_w - RING_SOFFIT_INNER_M, half_w + RING_BRIM_M
    for cx in island_positions():
        dy = max(ya - y, 0.0, y - yb)
        if inner < math.hypot(x - cx, dy) < outer:
            return True
    return False


def island(hall: Hall, k: int, cx: float) -> None:
    """Counters either side of a white spine, the pod, kiosks and the ring."""
    y0, span = ISLAND_Y0, ISLAND_LENGTH_M
    cy = y0 + span / 2
    hall.box(f"island_{k}_belt", (cx, cy, 0.35), (0.6, span / 2, 0.35), "rubber")
    hall.box(
        f"island_{k}_backboard", (cx, cy, 1.9), (0.15, span / 2, 1.9), "panel", WHITE
    )
    for side in (-1, 1):
        face = cx + side * COUNTER_FACE_M
        hall.box(
            f"island_{k}_bulkhead_{SIDE[side]}",
            (face - side * 0.5, cy, 3.05),
            (0.5, span / 2, 0.35),
            "panel",
            WHITE,
        )
        ys = terminal.counter_ys(hall, y0)
        if side > 0:
            ys = ys[: COUNTERS - len(ys)]
        for n, y in enumerate(ys):
            _counter(hall, k, side, n, face, y)
        _queue(hall, k, side, face)
    hall.cylinder(
        f"island_{k}_pod_plinth",
        cx,
        POD_Y,
        POD_RADIUS_M - 0.04,
        POD_PLINTH_M,
        "oak",
    )
    hall.cylinder(
        f"island_{k}_pod",
        cx,
        POD_Y,
        POD_RADIUS_M,
        POD_COUNTER_M - POD_PLINTH_M - 0.04,
        "laminate",
        WHITE,
        z0=POD_PLINTH_M,
    )
    hall.cylinder(  # the counter top, a little proud
        f"island_{k}_pod_top",
        cx,
        POD_Y,
        POD_RADIUS_M + 0.05,
        0.04,
        "laminate",
        WHITE,
        z0=POD_COUNTER_M - 0.04,
    )
    core_top = RING_Z[0] - RING_SOFFIT_M - POD_GAP_M
    hall.cylinder(
        f"island_{k}_pod_wall",
        cx,
        POD_Y,
        POD_WALL_RADIUS_M,
        core_top,
        "plaster",
        WHITE,
    )
    hall.cylinder(
        f"island_{k}_pod_grille",
        cx,
        POD_Y,
        POD_WALL_RADIUS_M + 0.02,
        POD_GRILLE_M,
        "shutter",
        z0=POD_COUNTER_M,
    )
    seams = round(2 * math.pi * POD_WALL_RADIUS_M / POD_PANEL_M)
    for i in range(seams):
        angle = 2 * math.pi * i / seams
        r = POD_WALL_RADIUS_M + 0.002
        hall.box(  # a panel joint: a dark hairline from counter to gap
            f"island_{k}_pod_seam_{i}",
            (
                cx + r * math.cos(angle),
                POD_Y + r * math.sin(angle),
                (POD_COUNTER_M + core_top) / 2,
            ),
            (0.004, 0.003, (core_top - POD_COUNTER_M) / 2),
            "sign",
            SIGN_BLACK,
            yaw_deg=round(math.degrees(angle), 3),
        )
    hall.cylinder(
        f"island_{k}_pod_gap",
        cx,
        POD_Y,
        POD_WALL_RADIUS_M - 0.15,
        POD_GAP_M,
        "sign",
        SIGN_BLACK,
        z0=core_top,
    )
    # In the ring's soffit band round the landside arc, the half of the core
    # passengers face; each leans in to the middle of the wall between
    # grille and gap.
    washer_r = _ring_ends()[0] - RING_SOFFIT_INNER_M + POD_WASHER_INSET_M
    offset = washer_r - POD_WALL_RADIUS_M
    count = round(math.pi * washer_r / POD_WASHER_PITCH_M)
    washer_z = RING_Z[0] - RING_SOFFIT_M - 0.02
    drop = washer_z - (POD_COUNTER_M + POD_GRILLE_M + core_top) / 2
    for i in range(count):
        angle = math.pi + math.pi * (i + 0.5) / count
        c, s = math.cos(angle), math.sin(angle)
        hall.downlight(
            (cx + washer_r * c, POD_Y + washer_r * s, washer_z),
            POD_WASHER_LM,
            RING_DOWNLIGHT_BEAM_DEG,
            aim=(-offset * c, -offset * s, -drop),
        )
    hall.box(  # the flight-information screen on the core's landside face
        f"island_{k}_pod_screen",
        (cx, POD_Y - POD_WALL_RADIUS_M - 0.05, 2.45),
        (0.55, 0.03, 0.75),
        "led_screen",
        "0.05 0.12 0.30 1",
        screen={"content": "fids", "width_m": 1.1, "height_m": 1.5},
    )
    n = 0
    for side in (-1, 1):
        for i in range(KIOSKS_PER_SIDE):
            x = cx + side * (POD_RADIUS_M + 1.2 + i * KIOSK_PITCH_M)
            _kiosk(hall, k, n, x, y0 - 1.0)
            n += 1
    totem_x = cx - POD_RADIUS_M - 1.2 - KIOSKS_PER_SIDE * KIOSK_PITCH_M
    hall.box(
        f"island_{k}_totem",
        (totem_x, y0 - 1.0, 1.25),
        (0.3, 0.08, 1.25),
        "sign",
        SIGN_BLACK,
    )
    hall.box(  # its lit face (photo 442: "自助值机 Self Check-in")
        f"island_{k}_totem_face",
        (totem_x, y0 - 1.09, 1.25),
        (0.28, 0.01, 1.2),
        "display",
        SIGN_BLACK,
        screen={"content": "totem", "width_m": 0.56, "height_m": 2.4},
    )
    ring(hall, k, cx)


def _counter(hall: Hall, k: int, side: int, n: int, face: float, y: float) -> None:
    s = SIDE[side]
    hall.box(
        f"island_{k}_desk_{s}_{n}",
        (face - side * 0.9, y, 0.53),
        (0.9, 0.55, 0.53),
        "laminate",
        WHITE,
    )
    hall.box(
        f"island_{k}_scale_{s}_{n}",
        (face - side * 0.45, y + 0.97, 0.18),
        (0.45, 0.4, 0.18),
        "rubber",
    )
    hall.box(
        f"island_{k}_screen_{s}_{n}",
        (face - side * 1.5, y, 1.25),
        (0.03, 0.25, 0.18),
        "screen",
    )
    number = n + 1 + (COUNTERS_WEST if side > 0 else 0)
    hall.box(  # the counter's number over it, facing the passengers
        f"island_{k}_display_{s}_{n}",
        (face - side * 0.05, y, 2.45),
        (0.45, 0.04, 0.25),
        "display",
        yaw_deg=90.0 * side,
        screen={
            "content": "counter",
            "label": f"{ISLAND_LETTERS[k]}{number}",
            "width_m": 0.9,
            "height_m": 0.5,
        },
    )
    # Light-oak posts between counter positions, desk line to bulkhead.
    hall.box(
        f"island_{k}_oak_{s}_{n}",
        (face - side * 1.75, y + COUNTER_PITCH_M / 2, 1.35),
        (0.15, 0.15, 1.35),
        "oak",
    )


def _queue(hall: Hall, k: int, side: int, face: float) -> None:
    s = SIDE[side]
    y0, span = ISLAND_Y0, ISLAND_LENGTH_M
    posts = list(terminal._frange(y0 + 1, y0 + span - 0.9, 2.0))
    for r, offset in enumerate(terminal.maze_rows(hall)):
        qx = face + side * offset
        for n, y in enumerate(posts):
            hall.cylinder(f"island_{k}_post_{s}_{r}_{n}", qx, y, 0.035, 1.0, "steel")
        y_a, y_b = posts[0], posts[-1]
        if r % 2 == 0:
            y_a += 2.0
        else:
            y_b -= 2.0
        hall.box(
            f"island_{k}_tape_{s}_{r}",
            (qx, (y_a + y_b) / 2, 0.95),
            (0.01, (y_b - y_a) / 2, 0.03),
            "fabric",
            QUEUE_BELT_BLUE,
        )


def _kiosk(hall: Hall, k: int, n: int, x: float, y: float) -> None:
    """A slim white kiosk (photos 39, 41, 442): a round foot, a narrow
    waist, a deeper head about 1.6 m tall whose screen leans back toward
    the passenger. Proportions measured against the 1 m spacing in 39."""
    hall.cylinder(f"island_{k}_kiosk_base_{n}", x, y, 0.24, 0.04, "laminate", WHITE)
    hall.box(
        f"island_{k}_kiosk_stem_{n}",
        (x, y + 0.03, 0.5),
        (0.15, 0.11, 0.46),
        "laminate",
        WHITE,
    )
    hall.box(
        f"island_{k}_kiosk_{n}", (x, y, 1.27), (0.23, 0.17, 0.33), "laminate", WHITE
    )
    hall.box(
        f"island_{k}_kiosk_screen_{n}",
        (x, y - 0.19, 1.36),
        (0.19, 0.01, 0.17),
        "led_screen",
        "0.20 0.45 0.85 1",
        euler_deg=(-20.0, 0.0, 0.0),
        screen={"content": "kiosk", "width_m": 0.38, "height_m": 0.34},
    )


def ring(hall: Hall, k: int, cx: float) -> None:
    """The 360-degree LED ring: a stadium round the island and its pod.

    Segments run counter-clockwise seen from above, each yawed along its
    tangent, so a segment's -y face looks out and +x runs on round the ring:
    one picture wraps the whole ring, read left to right from outside. A
    dark back panel hides the inner face.
    """
    half_w, ya, yb = _ring_ends()  # the landside arc centred on the pod
    z0, z1 = RING_Z
    side = (yb - ya) / 2
    chord = 2 * half_w * math.sin(math.pi / (2 * RING_END_SEGMENTS))
    segments = [((cx + half_w, (ya + yb) / 2), side, 90.0)]  # east, going north
    for yc, start in ((yb, 0.0), (ya, math.pi)):
        for i in range(RING_END_SEGMENTS):
            angle = start + math.pi * (i + 0.5) / RING_END_SEGMENTS
            point = (cx + half_w * math.cos(angle), yc + half_w * math.sin(angle))
            segments.append((point, chord / 2, math.degrees(angle) + 90))
        if yc == yb:
            segments.append(((cx - half_w, (ya + yb) / 2), side, -90.0))  # west
    # The picture starts where the ring faces landside, mid landside arc,
    # so its first panel greets arrivals there (photo 36).
    front = len(segments) - RING_END_SEGMENTS // 2
    segments = segments[front:] + segments[:front]
    perimeter = sum(2 * half_len for _, half_len, _ in segments)
    letter = ISLAND_LETTERS[k]
    s = 0.0
    for n, ((x, y), half_len, heading) in enumerate(segments):
        out = (math.sin(math.radians(heading)), -math.cos(math.radians(heading)))
        yaw = round(heading, 3)
        hall.box(
            f"island_{k}_ring_back_{n}",
            (x, y, (z0 + z1) / 2),
            (half_len, RING_BACK_M / 2, (z1 - z0) / 2),
            "sign",
            SIGN_BLACK,
            yaw_deg=yaw,
        )
        offset = (RING_BACK_M + RING_SCREEN_M) / 2
        hall.box(
            f"island_{k}_ring_{n}",
            (x + offset * out[0], y + offset * out[1], (z0 + z1) / 2),
            (half_len, RING_SCREEN_M / 2, (z1 - z0) / 2),
            "led_screen" if RING_LIT else "screen",
            RING_COLOURS[(n + k) % len(RING_COLOURS)] if RING_LIT else None,
            yaw_deg=yaw,
            screen={
                "content": "ring",
                "label": letter,
                "width_m": round(perimeter, 3),
                "height_m": z1 - z0,
                "u0": round(s / perimeter, 6),
                "u1": round((s + 2 * half_len) / perimeter, 6),
            }
            if RING_LIT
            else None,
        )
        s += 2 * half_len
        hall.box(
            f"island_{k}_ring_fascia_{n}",
            (x, y, z1 + RING_FASCIA_M / 2),
            (half_len, 0.06, RING_FASCIA_M / 2),
            "steel",
            RING_FASCIA,
            yaw_deg=yaw,
        )
    # A white soffit band under the ring, open in the middle (photos 36,
    # 51, 209), on the screen's segments. An arc's segments overlap at the
    # band's inner edge; every other one stands 2 mm proud above and below,
    # as coplanar faces that overlap render black in Cycles.
    soffit_z, depth = z0 - RING_SOFFIT_M, RING_SOFFIT_M
    inner, outer = half_w - RING_SOFFIT_INNER_M, half_w + RING_BRIM_M
    middle, width = (inner + outer) / 2, outer - inner
    for n, ((x, y), half_len, heading) in enumerate(segments):
        out = (math.sin(math.radians(heading)), -math.cos(math.radians(heading)))
        shift = middle - half_w
        half_len = half_len * outer / half_w if half_len < side else half_len
        proud = 0.002 * (n % 2)
        hall.box(
            f"island_{k}_soffit_{n}",
            (x + shift * out[0], y + shift * out[1], soffit_z + depth / 2),
            (half_len, width / 2, depth / 2 + proud),
            "plaster",
            WHITE,
            yaw_deg=round(heading, 3),
        )
    # Downlights along the middle of the brim, all the way round.
    r = half_w + RING_BRIM_M / 2 - 0.2
    z = soffit_z - 0.02
    for side in (-1, 1):
        for y in terminal._frange(ya, yb, RING_DOWNLIGHT_PITCH_M):
            hall.downlight(
                (cx + side * r, y, z), RING_DOWNLIGHT_LM, RING_DOWNLIGHT_BEAM_DEG
            )
    for yc, start in ((yb, 0.0), (ya, math.pi)):
        count = round(math.pi * r / RING_DOWNLIGHT_PITCH_M)
        for i in range(1, count):
            angle = start + math.pi * i / count
            hall.downlight(
                (cx + r * math.cos(angle), yc + r * math.sin(angle), z),
                RING_DOWNLIGHT_LM,
                RING_DOWNLIGHT_BEAM_DEG,
            )
    # Cables from the column through the pod to the ring's landside end.
    for n in range(RING_CABLES):
        angle = math.pi + math.pi * (n + 0.5) / RING_CABLES
        hall.strut(
            f"island_{k}_cable_{n}",
            (cx, ya, RING_CABLE_Z),
            (cx + half_w * math.cos(angle), ya + half_w * math.sin(angle), z1),
            0.015,
            "steel",
        )
    # The island's letter on a black cube over the head, inside the ring.
    face_y = ya - LETTER_FACE_FROM_POD_M
    hall.box(
        f"island_{k}_letter",
        (cx, face_y + LETTER_HALF_M, LETTER_Z_M),
        (LETTER_HALF_M, LETTER_HALF_M, LETTER_HALF_M),
        "sign",
        SIGN_BLACK,
    )
    hall.box(
        f"island_{k}_letter_face",
        (cx, face_y - 0.02, LETTER_Z_M),
        (LETTER_HALF_M - 0.1, 0.02, LETTER_HALF_M - 0.1),
        "display",
        SIGN_GREEN,
        screen={
            "content": "letter",
            "label": letter,
            "width_m": 2 * (LETTER_HALF_M - 0.1),
            "height_m": 2 * (LETTER_HALF_M - 0.1),
        },
    )


def columns(hall: Hall, island_xs: list[float]) -> None:
    """White cylinders on the island lines; along the boat's gunwales, tree
    columns on the island lines and plain ones between."""
    for i, x in enumerate(island_xs):
        for j, y in enumerate(COLUMN_YS):
            hall.cylinder(f"column_{i}_{j}", x, y, 0.5, hall.height, "plaster", WHITE)
    lines = sorted(island_xs + [(a + b) / 2 for a, b in itertools.pairwise(island_xs)])
    lines = [lines[0] - ISLAND_PITCH_M / 2, *lines, lines[-1] + ISLAND_PITCH_M / 2]
    first = len(island_xs) + len(lines)  # numbered after the gunwale's
    for i, (x, y) in enumerate(MEASURED_COLUMNS):
        name = f"column_{first + i}_0"
        hall.cylinder(name, x, y, 0.5, hall.height, "plaster", WHITE)
    for i, x in enumerate(lines):
        for j, side in enumerate((-1, 1)):
            name = f"column_{len(island_xs) + i}_{j}"
            y = BOAT_AXIS_Y + side * TREE_COLUMN_DY
            if x in island_xs:
                _boat_tree(hall, name, x, side)
            elif abs(x) < hall.length / 2 - 1:
                hall.cylinder(name, x, y, 0.5, hall.height, "plaster", WHITE)


def _boat_tree(hall: Hall, name: str, x: float, side: int) -> None:
    """A white trunk forking under the gunwale into four branches that rise
    along the boat and in toward its axis to meet the louvres (photo 172)."""
    d = TREE_COLUMN_DY
    y = BOAT_AXIS_Y + side * d
    radius = terminal.FLOWER_TRUNK_RADIUS_M
    hall.cylinder(name, x, y, radius, TREE_FORK_Z_M, "plaster", WHITE)
    b = 0
    for along, inward in TREE_BRANCH_TIPS:
        for sign in (-1, 1):
            tip_x, tip_d = x + sign * along, d - inward
            hall.strut(
                f"{name}_branch_{b}",
                (x, y, TREE_FORK_Z_M - 0.3),
                (tip_x, BOAT_AXIS_Y + side * tip_d, _hull_z(hall, tip_d, tip_x)),
                terminal.FLOWER_BRANCH_RADIUS_M,
                "plaster",
                WHITE,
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
            )
        hall.box(
            f"gate_{n}_top",
            (x - 0.45, SECURITY_Y - 0.55, 1.35),
            (0.04, 0.04, 0.35),
            "steel",
        )
    width = SECURITY_HALF_WIDTH_M
    hall.box(
        "security_banner",
        (0, SECURITY_Y + 0.5, 5.2),
        (width, 0.08, 1.2),
        "led_screen",
        "0.80 0.88 0.97 1",
        screen={"content": "banner", "width_m": 2 * width, "height_m": 2.4},
    )
    for n, x in enumerate((-6.0, -2.0, 2.0, 6.0)):
        hall.box(f"xray_{n}", (x, SECURITY_Y + 4.0, 0.65), (0.55, 2.2, 0.65), "machine")
    hall.box(
        "security_screen",
        (0, SECURITY_Y + 7.0, 2.0),
        (width, 0.2, 2.0),
        "wall",
        "0.92 0.92 0.92 1",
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
        )
        n += 1
        rise, proud = DOCK_COPING_M
        hall.box(
            f"wall_dock_{n}",
            ((x0 + x1) / 2, DOCK_Y + 0.25 - proud / 2, MEZZANINE_Z - rise / 2),
            ((x1 - x0) / 2, 0.25 + proud / 2, rise / 2),
            "granite_wall",
            " ".join(f"{v * 1.08:.3f}" for v in DOCK_STONE_RGB) + " 1",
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
    )
    for k, (x0, x1) in enumerate(((-L / 2, -gap), (-gap, gap), (gap, L / 2))):
        hall.box(
            f"mezzanine_balustrade_{k}",
            ((x0 + x1) / 2, DOCK_Y + 0.1, MEZZANINE_Z + BALUSTRADE_M / 2),
            ((x1 - x0) / 2, 0.01, BALUSTRADE_M / 2),
            "glass",
            CLEAR_GLASS,
        )
        hall.box(
            f"mezzanine_rail_{k}",
            ((x0 + x1) / 2, DOCK_Y + 0.1, MEZZANINE_Z + BALUSTRADE_M),
            ((x1 - x0) / 2, 0.03, 0.03),
            "steel",
        )
        for i, x in enumerate(terminal._frange(x0, x1 + 1e-6, BALUSTRADE_POST_PITCH_M)):
            hall.box(
                f"mezzanine_rail_{(k + 1) * 1000 + i}",
                (x, DOCK_Y + 0.1, MEZZANINE_Z + BALUSTRADE_M / 2),
                (0.025, 0.025, BALUSTRADE_M / 2),
                "steel",
            )
    # The mezzanine is lit as the hall is, from the roof (photo 31): the
    # hall's grid, which hangs under the slab there, repeated over it.
    flux = terminal.luminaire_flux_lm(
        terminal.DEPARTURE_HALL_LUX, terminal.LUMINAIRE_SPACING_M
    )
    half = terminal.LUMINAIRE_SPACING_M / 2
    for x in terminal._frange(-L / 2 + half, L / 2, terminal.LUMINAIRE_SPACING_M):
        for y in terminal._frange(half, D, terminal.LUMINAIRE_SPACING_M):
            if y <= DOCK_Y + 0.5:
                continue
            z = _roof_z(hall, x, y) - terminal.LUMINAIRE_DROP_M
            hall.downlight(
                (x, y, z), flux, terminal.beam_half_angle_deg(z - MEZZANINE_Z)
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
                    )
                    s += 1
                x += side * r


def _pavilion(hall: Hall, k: int, cx: float, cy: float) -> None:
    """A timber pavilion: posts, beams and a tiled gable roof whose ridge
    sweeps up at both ends into swallowtails (photo 31)."""
    length, depth = PAVILION_SIZE_M
    z0, eave = MEZZANINE_Z, MEZZANINE_Z + PAVILION_EAVE_M
    n = 0
    for x in terminal._frange(cx - length / 2, cx + length / 2 + 1e-6, length / 4):
        for y in (cy - depth / 2, cy + depth / 2):
            hall.box(
                f"pavilion_{k}_post_{n}",
                (x, y, (z0 + eave) / 2),
                (0.13, 0.13, (eave - z0) / 2),
                "oak",
                PAVILION_TIMBER_RGB,
            )
            n += 1
    for j, y in enumerate((cy - depth / 2, cy + depth / 2)):
        hall.box(
            f"pavilion_{k}_beam_{j}",
            (cx, y, eave - 0.2),
            (length / 2 + 0.3, 0.15, 0.2),
            "oak",
            PAVILION_TIMBER_RGB,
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
        )
        for i, x in enumerate(
            terminal._frange(
                cx - length / 2 - 0.9, cx + length / 2 + 1.0, RAFTER_PITCH_M
            )
        ):
            hall.box(
                f"pavilion_{k}_rafter_{j * 1000 + i}",
                (x, cy + side * run / 2, eave + rise / 2 - below - 0.06),
                (0.04, slope, 0.05),
                "oak",
                PAVILION_TIMBER_RGB,
                euler_deg=(round(-side * PAVILION_PITCH_DEG, 3), 0.0, 0.0),
            )
    ridge = eave + rise + 0.1
    hall.box(
        f"pavilion_{k}_ridge",
        (cx, cy, ridge),
        (length / 2 + 0.8, 0.15, 0.18),
        "roof_tile",
    )
    for j, side in enumerate((-1, 1)):
        end = cx + side * (length / 2 + 0.8)
        hall.strut(
            f"pavilion_{k}_swallowtail_{j}",
            (end, cy, ridge),
            (end + side * 1.4, cy, ridge + 0.9),
            0.12,
            "roof_tile",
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
        )
    hall.box(f"lift_{k}_roof", (cx, cy, top + 0.1), (half, half, 0.1), "steel")
    hall.box(
        f"lift_{k}_car", (cx, cy, 1.25), (half - 0.25, half - 0.25, 1.25), "machine"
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
    )
    for n, x in enumerate(terminal._frange(x0 + 0.15, x1, ENTRANCE_SLAT_PITCH_M)):
        hall.box(
            f"entrance_mezzanine_slat_{n}",
            (x, (y0 + y1) / 2, z - 0.1),
            (0.03, (y1 - y0) / 2, 0.1),
            "shutter",
        )
    hall.box(
        "entrance_mezzanine_rail",
        (x1, (y0 + y1) / 2, z + 1.2),
        (0.02, (y1 - y0) / 2, 0.55),
        "glass",
        CLEAR_GLASS,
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
        )
    gx0, gx1 = ENTRANCE_GREEN_WALL_X
    hall.box(
        "entrance_green_wall",
        ((gx0 + gx1) / 2, sy0, 2.25),
        ((gx1 - gx0) / 2, 0.15, 2.25),
        "leaf",
    )
    hall.box(
        "entrance_shopfront",
        ((gx1 + sx1) / 2, sy0, 1.5),
        ((sx1 - gx1) / 2, 0.02, 1.5),
        "glass",
        CLEAR_GLASS,
    )
    hall.box(
        "entrance_shop_fascia_0",
        ((sx0 + sx1) / 2, sy0, (3.0 + h) / 2),
        ((sx1 - sx0) / 2, 0.1, (h - 3.0) / 2),
        "plaster",
        WHITE,
    )
    fx, fy = ENTRANCE_FIDS
    hall.box("entrance_fids_0", (fx, fy, 2.2), (1.5, 0.08, 1.0), "display")
    for j, dx in enumerate((-1.3, 1.3)):
        hall.box(
            f"entrance_fids_0_leg_{j}", (fx + dx, fy, 0.6), (0.05, 0.05, 0.6), "steel"
        )
    lx0, lx1, ly0, ly1 = ENTRANCE_LIFT
    assets.glass_lift(
        hall,
        90,
        assets.Placement(
            ((lx0 + lx1) / 2, (ly0 + ly1) / 2), -90.0, ly1 - ly0, lx1 - lx0
        ),
        top=ENTRANCE_SOFFIT_Z + 0.65,
        doors=ENTRANCE_LIFT_DOORS,
    )
    sx, sy = ENTRANCE_SIGN
    hall.box("entrance_sign_0", (sx, sy, 4.65), (3.0, 0.05, 0.35), "sign", SIGN_BLACK)


def signs_and_bins(hall: Hall, island_xs: list[float]) -> None:
    """Black overhead signs with green pictograms; bins along the facade."""
    # A free-standing sign on two posts before each island (photo 284).
    w, h = SIGN_SIZE_M
    z = SIGN_BOTTOM_M + h / 2
    for k, x in enumerate(island_xs):
        letter = ISLAND_LETTERS[k]
        hall.box(
            f"wayfinding_{k}", (x, SIGN_Y, z), (w / 2, 0.06, h / 2), "sign", SIGN_BLACK
        )
        hall.box(
            f"wayfinding_icon_{k}",
            (x, SIGN_Y - 0.07, z),
            (w / 2, 0.01, h / 2),
            "display",
            SIGN_BLACK,
            screen={"content": "sign", "label": letter, "width_m": w, "height_m": h},
        )
        for j, dx in enumerate((-0.42, 0.42)):
            hall.cylinder(
                f"wayfinding_post_{k}_{j}",
                x + dx * w,
                SIGN_Y + 0.1,
                0.06,
                SIGN_BOTTOM_M + h,
                "steel",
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
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1.2, help="patrol speed (m/s)")
    parser.add_argument(
        "--max-seconds", type=float, help="truncate the route to this duration"
    )
    parser.add_argument(
        "--events",
        default=",".join(terminal.EVENT_TYPES),
        help="comma-separated events to stage (fall, fight, weapon), or none",
    )
    args = parser.parse_args()
    events = () if args.events == "none" else tuple(args.events.split(","))
    report = terminal.generate(
        args.out, args.seed, SCENE, args.speed, args.max_seconds, events
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
