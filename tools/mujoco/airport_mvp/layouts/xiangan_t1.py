"""Xiamen Xiang'an T1's departure hall, built from public photos and maps.

The scene the customer will recognise: check-in islands of 23 counters, each
under a 360-degree LED ring, running in from the landside facade towards the
dragon-boat skylight, which crosses the building parallel to the facade, with
domestic security beyond it. The satellite survey fixes the plan: the boat's
axis 104 m in from the facade, 13 strip skylights (the oars) a side at 18 m
pitch. H01 and H04 constrain the inner check-in bays. We model the 300 m facade,
all six islands A-F, and the boat, its tips cut by the end walls.

See xiangan-t1-survey-20261205.md for the original survey, where each figure
is marked stated, measured (from photos or satellite imagery) or assumed;
replace them with the drawings when we get them. The geometry is fixed; the
seed only places people and events and picks the lights' colour temperature.
scenario.py --layout xiangan-t1 plays a scenario in it.

Axes as hall.py's: +X along the facade, +Y from the landside facade (y = 0)
toward airside, +Z up, metres. x = 0 is the middle of the boat and of the
building.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import random
from dataclasses import dataclass
from pathlib import Path

import assets
import gallery_court
import lighting
import roof_liner
import timber_court
from hall import Hall, frange

# Plan, measured on satellite imagery (survey, "Site plan"). The landside
# roof edge is 129 m from the boat's axis, but its last 22 m is a canopy over
# the curb beyond a glazed band 100-106 m out: we take that band as the
# facade (inferred).
BOAT_AXIS_Y = 104.0  # from the facade
SECURITY_Y = BOAT_AXIS_Y + 24.0  # beyond the boat (photos 51, 173); assumed
HALL = {
    # The whole roof's length, about 300 m (measured). Photos show the hall
    # continuing towards E on F's right. Beyond the oars is still unknown.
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
# L04 and L06: broad transverse blades, divided into a few longitudinal
# runs. The depth and pitch are estimates, not roof survey measurements.
OAR = assets.OarSkylight(grille_pairs=2, grille_pitch=0.46, grille_depth=0.32)
# Retain the surveyed roof spacing and the F/E anchors. H04 shows the
# C/D bearing halfway between the centre mast and the next column, not
# one third of the way across. This is a visual estimate, not a survey.
ISLAND_PITCH_M = 2 * OAR_PITCH_M
INNER_BAY_M = 0.75 * ISLAND_PITCH_M
# The original boat section supplies the plan and base wave. timber_court
# fits both banks to the raised interior ridge and keeps all 602 stations.
# T04, T05 and T13 guide the framing. The section is not a measured survey.
# H03/H04: the daylight gap is several times the apparent batten width.
# Keep the rhythm and thin the section, including caps, rail seats and lamps.
BOAT = assets.DragonBoat(
    dip_pitch=ISLAND_PITCH_M,
    dip_x=ISLAND_PITCH_M / 2,
    batten_half=(0.072, 0.064),
    spine_half=0.84,
)
# All six, stated: the door-4 walk (BV16Y8C6eEWG) ends at F, so the
# reference views need it. F03, looking airside: F, E, D from left to right.
# Keep IDs alphabetical (F = 5) and navigation positions in ascending x.
ISLAND_LETTERS = "ABCDEF"
ISLANDS = len(ISLAND_LETTERS)
F_X = -ISLAND_PITCH_M * (ISLANDS - 1) / 2
COURT = gallery_court.plan(BOAT_AXIS_Y, F_X)
# The islands, as the check-in island asset's defaults (assets/checkin.py):
# 23 counters (stated), F03 points to F13-23 on the left. F05 shows
# F01-09 on the opposite side, starting by the facade. The 1.826 m pitch
# is a trial assumption, not a survey.
# Ring head width is 13.3 m (measured). The rounded service desk projects into
# the apron. Its return clears the first desk and the column passes through
# the core. Display, collision and the patrol share these dimensions.
ISLAND = assets.CheckinIsland(
    # Trial compact bays: 0.83 of the 2.2 m design along the row. Assumed.
    counter_pitch=1.826,
    compact_bays=True,
    counters_west=11,
    east_first=True,
    # F03/F04. Inferred counter radius, shared by the six occurrences.
    # Keep the glass capsule and carpet independent of the desk edge.
    pod=assets.Pod(
        y=-3.35,
        radius=6.12,
        wall_radius=2.52,
        grille_m=0.22,
        gap_m=0.21,
        # F02/F08/F09. The recessed foot rises at both ends of the arc.
        # Leave the lower service opening about 2.2 metres wide.
        return_rise_m=0.56,
        return_inset_m=0.070,
        bay_half_segments=3,
    ),
    # The island in 207/330 has a thin return and a dark raised lip.
    # F01/F09: the lit face takes up about half the visible assembly.
    # Fit within the door-4 SfM bounds (3.1 +/- 0.35, 4.0 +/- 0.4 m).
    # Keep the underside at 2.95 m and the blade clearance above the cap.
    ring=assets.Ring(
        lit=True,
        end_segments=48,
        # F01, F04 and F05 show the upper lip overhanging the LED face.
        # The slope is an estimate, not a surveyed dimension.
        tilt_deg=25.0,
        brim_m=0.08,
        rear_throw_m=2.5,
        z=(3.03, 3.68),
        letter_z_m=5.33,
        # A-E blades, turned about their poles (was a studio_f.py transform).
        letter_yaw_deg=math.degrees(-1.024),
        soffit_m=0.08,
        fascia_m=0.38,
        cables=0,
        downlight_pitch_m=1.28,
        # C02/C04/C05/F05/V20 trial: wider well, pier axes at +-3.391 (was
        # 1.831). Assumed, not measured.
        well_width_m=6.106,
        # G04/G05/L07: the rear arc moves airside to leave a long level
        # shoulder beside the glass, then a shorter ramp. The 3.2 m is an
        # estimate, not a survey; the patrol follows, the structural grid stays put.
        tail_extension_m=3.2,
    ),
    # F02/F05: carpet wraps the service desk, then ends inside the queue.
    # C01 is a D-island overhead. Shared outline and width are estimates.
    # Trial: 8.25 (was 6.85) with the deeper face and a 4.5 m queue (was 5.5).
    carpet_half_width=8.25,
    queue_depth=4.5,
    kiosk_pitch=1.13,
    service_fittings=True,
    # C04: open above the belt between the staggered supports. Height from
    # the existing Blender prototype.
    backboard_height_m=1.44,
    # Spacing of the alternating east/west upper supports, matching the trial bays.
    pier_pitch_m=1.826,
    # C02/C05 and the F studio trial. One cross-section for both banks.
    # Trial 5.75 (was 4.19), assumed.
    counter_face_m=5.75,
    # C02/C04/C05/F05/V20: continuous white shelf between the pier caps
    # (spine_deck_*), T1 only; the generic islands keep it off.
    spine_deck=True,
    # Printed-glass screen round the rear arc, from the F studio (T1 only).
    glazed_tail=True,
    low_intake=True,
    paired_intakes=True,
)
# F01-F05. Provisional offsets from the structural grid. Ring edges
# constrain the counter head independently of the visible drum.
F_ISLAND = dataclasses.replace(
    ISLAND,
    # F01/F02/F04: bring the lowered bay closer to the core. Keep the
    # flared tips, ring and column fixed. The inferred setback leaves
    # 1.49 m behind the slab. Its upper limit comes from chair clearance.
    # The bay's face sits 0.49 m behind the counter edge, and the shoulders
    # follow one cubic (shoulder_control) from the unchanged sectors to the tips.
    pod=dataclasses.replace(
        ISLAND.pod,
        head_forward_m=0.55,
        core_forward_m=1.55,
        wing_m=0.93,
        half_sweep_deg=96.2,
        desk_setback_m=0.37,
        bay_recess_m=0.49,
        shoulder_control=0.84,
    ),
    # F only: a thinner blade (half depth 0.062, was 0.082) 0.049 m higher and
    # turned -0.837 rad. The unrotated leading plane at 4.10 m with that depth
    # keeps the carrier centre where the 4.12 m, 0.082 m blade had it.
    ring=dataclasses.replace(
        ISLAND.ring,
        letter_face_from_pod_m=4.10,
        letter_half_depth_m=0.062,
        letter_z_m=5.33 + 0.049,
        letter_yaw_deg=math.degrees(-0.837),
    ),
)
ISLAND_LOOKS = assets.IslandLooks(queue_belt="0.038 0.135 0.445 1")
COUNTER_PITCH_M = ISLAND.counter_pitch
QUEUE_DEPTH_M = ISLAND.queue_depth
AISLE_WIDTH_M = 8.5
ISLAND_LENGTH_M = ISLAND.length
# Reference the islands to the structural grid. A deeper service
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
# H04, T05 and T13. Forks meet the spine. The outer pair of plain
# columns at each end and the patrol distance remain provisional.
COURT_EDGE_DY = 15.0
# H01/H02/G06: the two inner islands and central enclosure share the
# rear row. H04 constrains its depth independently of the glass return.
COLUMN_YS = tuple(POD_Y + 18.0 * k for k in (-2, -1, 0, 1))
INNER_TAIL_Y = 76.1  # fixed bearing line, measured from the facade


def pillar_stations(x: float) -> tuple[float, ...]:
    if abs(x) == INNER_BAY_M:
        return (*COLUMN_YS[:-1], INNER_TAIL_Y)
    return COLUMN_YS


# Columns measured where the plan above has none, by structure from motion
# on the door-4 walk (2026-12-06): SAM 3 masks of "column" in its 96
# frames, each a bearing from its camera, where they agree across frames
# and where the column's foot meets the floor. Placed in the scene by the
# reference registration. The walk moves mostly toward what it films, so
# most columns' distances stay unknown: only those both cues agree on.
MEASURED_COLUMNS = ((F_X - 20.0, 30.7),)

# G08/S02 show an open foreground under the sign. Device count, pitch
# and setback are a training hypothesis. No X-ray bank is evidenced here.
SECURITY = assets.SecurityCheckpoint(
    bay_half_width=14.0,
    e_gates=8,
    gate_pitch=1.25,
    gate_offset=3.35,
    xray_xs=(),
    detailed=True,
)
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
# H03, G08 and G09: the shop roofs west of the screen step forward
# from the lift. The facing arcade on the east is lower at its outer end.
# Setbacks are relative to the dock face, measured to the front posts.
GALLERY_SHOPS = (
    # x, setback, length, depth, eave height, pitch
    (-35.9, 6.78, 6.05, 1.17, 2.48, 19.0),
    (-25.6, 3.98, 5.88, 2.42, 2.16, 13.0),
    (-12.4, 2.75, 7.06, 2.85, 2.24, 15.0),
)
GALLERY_ARCADES = (
    # x, setback, bays, module scale
    (13.60, 4.35, 5, 0.675),
    (25.05, 2.75, 4, 0.615),
)
PAVILION = assets.Pavilion()  # freestanding outer pavilions
# S03 and S04: tilted, weathered granite slabs rise to about half the
# height of the wall in places. Length, depth and planting are estimates.
BOULDERS = assets.Boulders()
# The central wall is continuous. The transverse flights in S03 and
# S09 descend along its ends, separate from the light court below.
# Leave the inferred lateral wall setbacks clear of landscaping.
WALL_SETBACKS_X = (-22.0, 22.0)
# Recess under the two small lifts, based on the exposed deck in H03.
# The actual width and setback are unknown. No walkable route is assumed.
GALLERY_BAY = (34.25, 56.0)
# G09 / H14 show a return between the stone coping and the white fascia.
# Leave room for the enclosed ground-floor recess inside the rear wall.
GALLERY_INSET = 5.80
TERRACE_FLIGHT = gallery_court.TerraceFlight()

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

    @staticmethod
    def downlight_reach(x: float, y: float) -> float:
        """Keep the two low banks overlapping under the high central spine."""
        pitch = lighting.LUMINAIRE_SPACING_M
        if abs(y - BOAT_AXIS_Y) < BOAT.half(x):
            # Cover the midpoint between lamps in the adjacent row. Allow
            # 1% for the hard cone edge and angular rounding, at equal flux.
            return 1.01 * (pitch**2 + (pitch / 2) ** 2) ** 0.5
        return pitch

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
        for k, cx in enumerate(reversed(island_xs)):
            letter = ISLAND_LETTERS[k]
            assets.checkin_island(
                hall,
                k,
                assets.Pose(cx, ISLAND_Y0),
                F_ISLAND if letter == "F" else ISLAND,
                ISLAND_LOOKS,
                letter,
            )
        import enquiry_design

        centre = (island_xs[2] + island_xs[3]) / 2
        enquiry_design.build(hall, assets.Pose(centre, POD_Y + 0.42))
        columns(hall, island_xs)
        f_tail_pier(hall, island_xs[0])
        f_aisle_pier(hall, island_xs[0])
        security(hall)
        dock_wall(hall)
        signs_and_bins(hall, island_xs)
        entrance_zone(hall)
        gallery_court.fit(hall, COURT, BOAT_AXIS_Y)
        gallery_court.centre_enclosure(
            hall,
            centre,
            INNER_TAIL_Y,
            roof_liner.HEIGHT
            + roof_liner.rise(centre, INNER_TAIL_Y)
            - roof_liner.CENTRAL_DROP
            + 0.25,
        )
        east = hall.length / 2 - 6
        # The wider islands leave the 27 m gaps tight: keep the foot lane
        # at x-2.6..x-1.6 of the aisle centre, clear of the outer stanchion
        # row. Other gaps keep the default lane; the centre passage below.
        reach = ISLAND.counter_face_m + ISLAND.queue_depth
        lanes = {}
        for i, (a, b) in enumerate(itertools.pairwise(island_xs)):
            if b - a <= INNER_BAY_M + 1e-6:
                x = (a + b) / 2  # aisle_offsets is 0 for these gaps
                lane = (x - 2.6, x - 1.6)
                if not a + reach < lane[0] or not lane[1] < b - reach:
                    raise ValueError("Walking lane meets the queue envelope")
                lanes[i] = lane
        lanes[2] = (centre + 5.35, centre + 6.75)  # central special passage
        return {
            "island_xs": island_xs,
            # The C/D service counter interrupts the middle aisle.
            "aisle_offsets": {2: -5.6},
            # Give foot traffic the opposite passage, clear of the D kiosks.
            "walking_lanes": lanes,
            "island_y0": ISLAND_Y0,
            "y_main": Y_MAIN,
            # Preserve the cross-aisle clearance when the island grows.
            "y_far": BOAT_AXIS_Y - COURT_EDGE_DY - 5.0 + ISLAND.ring.tail_extension_m,
            "x_east": east,
            # The longer island tail moves the far cross patrol to y=87.2;
            # keep the east-end walkers clear of column_18_0 (x108, y89).
            "far_walk_offsets": (3.0, 3.9),
            # The patrol keeps to the islands, half an aisle past the
            # outer ones: the hall's 300 m runs on past them with nothing to
            # see (2026-12-06: the walk's first and last half minute).
            "route_start_x": island_xs[0] - ISLAND_PITCH_M / 4,
            "route_end_x": island_xs[-1] + ISLAND_PITCH_M / 4,
        }

    def operate(self, hall: Hall, layout: dict, profile: Path | str, seed: int) -> dict:
        """Put the built hall into an operating state; return its controls.

        profile is "sample" (drawn from the seed) or the path of a JSON
        state (t1_profile.resolve). The optional fixtures are fitted here,
        before anything is recorded, so every consumer sees the same hall.
        """
        import t1_profile
        from kiosk_rows import arrange

        controls = t1_profile.resolve(
            None if profile == "sample" else Path(profile), seed, ISLAND_LETTERS
        )
        t1_profile.apply(hall.objects, controls, ISLAND_LETTERS)
        arrange(hall, ISLAND_LETTERS, controls.get("kiosk_rows", {}))
        if "bridge_garden_seed" in controls:
            import bridge_garden

            bridge_garden.fit(hall, controls["bridge_garden_seed"])
        if controls.get("bridge_barriers"):
            import bridge_barriers

            bridge_barriers.fit(hall, controls["bridge_barriers"])
        # Both fitted bays add a column on the former centreline. Pass on
        # the inward side, away from the kiosk banks. Mirrored offsets
        # keep total travel and number of turns unchanged.
        layout["aisle_offsets"].update({0: 2.5, len(layout["island_xs"]) - 2: -2.5})
        return controls

    def aim_sun(self, daylight: dict, controls: dict) -> None:
        import t1_profile

        t1_profile.aim_sun(daylight, controls)


SCENE = XiangAnScene()


def _roof_z(hall: Hall, x: float, y: float) -> float:
    """The roof's underside at (x, y): the battens over the boat, the cove
    beside it, else the flat ceiling."""
    d, half = abs(y - BOAT_AXIS_Y), BOAT.half(x)
    if d < half:
        return timber_court.mount(x, y, BOAT_AXIS_Y, BOAT)
    if d < half + COVE_WIDTH_M:  # under the cove
        return hall.height - COVE_DROP_M * (half + COVE_WIDTH_M - d) / COVE_WIDTH_M
    return hall.height


def island_positions() -> list[float]:
    """Mirror the three distinct bearings about the central enquiry desk."""
    outer = abs(F_X)
    half = (INNER_BAY_M, outer - ISLAND_PITCH_M, outer)
    return [-x for x in reversed(half)] + list(half)


def departure_floor(hall: Hall) -> None:
    """Cut the entrance lightwell and central court in the recorded deck."""
    half, depth = hall.length / 2, hall.depth
    x0, x1, y0, y1 = ENTRANCE_VOID
    for key, left, right, near, far in (
        *COURT.slabs(half, y1, depth),
        ("floor_apron_front", -half, half, 0.0, y0),
        ("floor_apron_west", -half, x0, y0, y1),
        ("floor_apron_east", x1, half, y0, y1),
    ):
        if key == "floor_apron_link_2":  # the central bridge is an arch
            gallery_court.bridge_deck(hall, left, right, near, far)
            continue
        hall.box(
            key,
            ((left + right) / 2, (near + far) / 2, -0.41),
            ((right - left) / 2, (far - near) / 2, 0.41),
            "stone_floor",
            cls="floor",
        )


def shell(hall: Hall) -> None:
    L, D, H = hall.length, hall.depth, hall.height
    departure_floor(hall)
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
        (0, D / 2, timber_court.DECK),
        (L / 2, D / 2, 0.02),
        "skylight_glass",
        cls="skylight",
    )
    # Side daylight between the two balcony lines, seen across the hall
    # in H04. Only the span behind the gallery is inferred to be glazed.
    start, end = ENTRANCE_MEZZANINE[3], WEST_GALLERY_END
    sill, head = ENTRANCE_SOFFIT_Z + 2.03, WEST_GALLERY_UPPER - 0.3
    for key, y0, y1, z0, z1 in (
        ("west", 0, start, 0, H),
        ("west_rear", end, D, 0, H),
        ("west_below", start, end, 0, sill),
        ("west_above", start, end, head, H),
    ):
        hall.box(
            f"wall_{key}",
            (-L / 2 - 0.2, (y0 + y1) / 2, (z0 + z1) / 2),
            (0.2, (y1 - y0) / 2, (z1 - z0) / 2),
            "wall",
            cls="wall",
        )
    hall.box(
        "west_clerestory",
        (-L / 2 - 0.12, (start + end) / 2, (sill + head) / 2),
        (0.025, (end - start) / 2, (head - sill) / 2),
        "glass",
        cls="glass_facade",
    )
    for j in range(21):
        hall.box(
            f"west_mullion_{j}",
            (-L / 2, start + (end - start) * j / 20, (sill + head) / 2),
            (0.16, 0.054, (head - sill) / 2),
            "steel",
            WHITE,
            cls="beam",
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
                    "0.856 0.826 0.791 1",  # warm grey in daylight, F02-04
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
                "0.89 0.78 0.70 1",
                euler_deg=(round(tilt, 3), 0.0, 0.0),
                cls="ceiling",
            )
            n += 1

    # F02-04: a narrow service channel runs through the column heads up
    # to the end of each well. The fittings come in short groups, with a
    # long, mostly unlit run between them. Spacing estimated from F03.
    for i, oar in enumerate(o for o in _oars(hall) if o.tip < BOAT_AXIS_Y):
        span = oar.tip - 0.32
        if span <= 0:
            continue
        hall.box(
            f"apron_track_{i}",
            (oar.x, span / 2, H - 0.007),
            (0.071, span / 2, 0.007),
            "panel",
            ".48 .46 .43 1",
            cls="ceiling_slat",
        )
        for j, y in enumerate(frange(4, span - 0.9, 9)):
            if any(abs(y - yy) < 1.5 for yy in COLUMN_YS):
                continue
            for k in range(3):
                hall.box(
                    f"apron_recess_{i}_{j}_{k}",
                    (oar.x, y + (k - 1) * 0.30, H - 0.021),
                    (0.055, 0.128, 0.007),
                    "shutter",
                    ".135 .12 .107 1",
                    cls="ceiling_slat",
                )
                hall.box(
                    f"apron_glint_{i}_{j}_{k}",
                    (oar.x, y + (k - 1) * 0.30, H - 0.03),
                    (0.026, 0.094, 0.003),
                    "linear_led",
                    "1 .88 .73 1",
                    cls="luminaire",
                )
    # Short paired return slots in the opaque bays (door 4, 02:35).
    for i, x in enumerate(frange(-L / 2 + 2 * CEILING_BAND_M, L / 2, OAR_PITCH_M / 2)):
        if abs(x - round(x / OAR_PITCH_M) * OAR_PITCH_M) < OAR_PITCH_M / 4:
            continue
        end = A - BOAT.half(x) - W - 1
        for j, y in enumerate(frange(6, end - 4, 12)):
            for k, dx in enumerate((-0.051, 0.051)):
                hall.box(
                    f"vent_{i}_{j}_{k}",
                    (x + dx, y, H - 0.016),
                    (0.023, 0.87, 0.016),
                    "shutter",
                    ".20 .20 .19 1",
                    cls="ceiling_slat",
                )
            for k, dy in enumerate((-4.14, 4.14)):
                hall.cylinder(
                    f"roof_trim_{i}_{j}_{k}",
                    x,
                    y + dy,
                    0.078,
                    0.036,
                    "screen",
                    cls="luminaire",
                    z0=H - 0.036,
                )
                hall.cylinder(
                    f"roof_lens_{i}_{j}_{k}",
                    x,
                    y + dy,
                    0.055,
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
    timber_court.boat(hall, BOAT_AXIS_Y, BOAT, timber_court.FORK_AXES)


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
    return any(
        (F_ISLAND if cx == F_X else ISLAND).under_soffit(x - cx, y - ISLAND_Y0)
        for cx in island_positions()
    )


def _apron_column(
    hall: Hall, i: int, j: int, x: float, y: float, radius: float
) -> None:
    """A column with its ceiling collar and, on the exposed rows, its foot."""
    hall.cylinder(
        f"column_{i}_{j}",
        x,
        y,
        radius,
        hall.height,
        "plaster",
        WHITE,
        cls="column",
    )
    # Close the cut in the ceiling track or the underside of
    # the crossbars with the narrow annular shadow seen in L04.
    drop = OAR.grille_depth / 2 - 0.095 if _in_oar(hall, x, y) else 0.014
    hall.cylinder(
        f"apron_collar_{i}_{j}",
        x,
        y,
        radius + 0.048,
        0.032,
        "shutter",
        ".128 .115 .11 1",
        z0=hall.height - drop - 0.025,
        cls="ceiling_slat",
    )
    if y < POD_Y:
        # The 02:26 pan across F and E shows a reflective kick plate
        # on both rows of exposed columns. Height inferred from F04.
        hall.cylinder(
            f"apron_skirt_{i}_{j}", x, y, radius + 0.007, 0.28, "steel", cls="column"
        )
        hall.cylinder(
            f"apron_trim_{i}_{j}",
            x,
            y,
            radius + 0.009,
            0.016,
            "steel",
            ".23 .22 .20 1",
            cls="column",
            z0=0.28,
        )


def columns(hall: Hall, island_xs: list[float]) -> None:
    """Island columns and a single line of tree columns under the ridge."""
    for i, x in enumerate(island_xs):
        for j, y in enumerate(pillar_stations(x)):
            # F02-F04 suggest a wider shaft through the check-in canopy.
            # The exposed forecourt rows are separate bearings.
            radius = 0.60 if y >= POD_Y else 0.50
            _apron_column(hall, i, j, x, y, radius)
    lines = sorted(island_xs + [(a + b) / 2 for a, b in itertools.pairwise(island_xs)])
    lines = [lines[0] - ISLAND_PITCH_M / 2, *lines, lines[-1] + ISLAND_PITCH_M / 2]
    first = len(island_xs) + len(lines)  # numbered after the gunwale's
    for i, (x, y) in enumerate(MEASURED_COLUMNS):
        name = f"column_{first + i}_0"
        hall.cylinder(name, x, y, 0.5, hall.height, "plaster", WHITE, cls="column")
        # F04: a polished foot on the exposed approach column.
        hall.cylinder(f"skirt_{i}", x, y, 0.507, 0.28, "steel", cls="column")
    # Door 4 at 02:26 and 02:31 shows a second front-row column between F and
    # E. Its bearing and diameter are estimates for this bay alone.
    _apron_column(
        hall,
        first + len(MEASURED_COLUMNS),
        0,
        (island_xs[0] + island_xs[1]) / 2,
        COLUMN_YS[1],
        0.60,
    )
    for i, x in enumerate(lines):
        key = f"column_{len(island_xs) + i}"
        if x in island_xs:
            x = timber_court.FORK_AXES[island_xs.index(x)]
            over_void = any(b.left < x < b.right for b in COURT.bays)
            timber_court.fork(
                hall,
                key + "_0",
                x,
                BOAT_AXIS_Y,
                foot=-gallery_court.DROP if over_void else 0.0,
            )
        elif i in (0, len(lines) - 1):
            for j, side in enumerate((-1, 1)):
                if i == 0 and j == 0:
                    # Door 4 at 02:19/02:24 and F04 show the last west
                    # shaft meeting the soffit before the short well. A
                    # second post on the symmetric grid doubles it in F04.
                    px, py = f_aisle_axis(island_xs[0]), COLUMN_YS[-1] + 5.45
                    # Embed the full circular head into the sloping liner.
                    top = roof_liner.HEIGHT + roof_liner.rise(px, py) + 0.20
                    hall.cylinder(
                        f"{key}_{j}",
                        px,
                        py,
                        roof_liner.AISLE_RADIUS,
                        top,
                        "plaster",
                        WHITE,
                        cls="column",
                    )
                    continue
                y = BOAT_AXIS_Y + side * COURT_EDGE_DY
                hall.cylinder(
                    f"{key}_{j}", x, y, 0.5, hall.height, "plaster", WHITE, cls="column"
                )


F_TAIL_PIER_DX = -1.20
F_TAIL_PIER_DY = -0.345
F_TAIL_PIER_RADIUS = 0.60
F_TAIL_PIER_ABOVE_LINER = 0.216


def f_tail_pier(hall: Hall, fx: float) -> None:
    """F's rear structural pier, once Blender-only. F02/F04/F08; the offsets
    from the island's far canopy arc centre are estimates, not surveyed."""
    x = fx + F_TAIL_PIER_DX
    y = ISLAND_Y0 + F_ISLAND.ring_ends()[2] + F_TAIL_PIER_DY
    top = roof_liner.HEIGHT + roof_liner.rise(x, y) + F_TAIL_PIER_ABOVE_LINER
    hall.cylinder(
        "f_tail_pier",
        x,
        y,
        F_TAIL_PIER_RADIUS,
        top,
        "plaster",
        WHITE,
        cls="column",
    )


def f_aisle_axis(fx: float) -> float:
    # Shared by the mezzanine and both high bearings. The offset from
    # the skylight centreline is a multiview estimate, not a survey.
    return fx - ISLAND_PITCH_M / 2 - 0.35


def f_aisle_pier(hall: Hall, fx: float) -> None:
    """The middle west bearing sits beside the ceiling joint."""
    _, y = roof_liner.aisle_post(fx, pillar_stations(fx)[-1])
    x = f_aisle_axis(fx)
    hall.cylinder(
        "f_aisle_pier",
        x,
        y,
        roof_liner.AISLE_RADIUS,
        roof_liner.HEIGHT + roof_liner.rise(x, y),
        "plaster",
        WHITE,
        cls="column",
    )


def security(hall: Hall) -> None:
    """Domestic security beyond the boat: e-gates under a welcome banner."""
    assets.security_checkpoint(hall, assets.Pose(0.0, SECURITY_Y), SECURITY)


def gallery_recess(hall: Hall, side: int, start: float, end: float) -> None:
    """Recessed gallery, stepped parapet and transverse escalator pair."""

    def panel(key, lo, hi, front, back, base, top, material="plaster"):
        hall.box(
            f"gallery_recess_{'l' if side < 0 else 'r'}_{key}",
            (side * (lo + hi) / 2, DOCK_Y + (front + back) / 2, (base + top) / 2),
            ((hi - lo) / 2, (back - front) / 2, (top - base) / 2),
            material,
            cls="wall",
        )

    edge = GALLERY_INSET
    top = MEZZANINE_Z
    # H03/G09. Separate the lip and the beam with a shadow reveal. Move
    # the opening forward under the overhang, leaving a bounded alcove.
    panel("lip", start, end, edge, edge + 0.5, top - 1.02, top)
    panel("soffit", start, end, edge + 0.30, edge + 1.42, 3.55, top - 1.02)
    panel("head", start, end, edge + 0.13, edge + 1.42, 2.50, 3.55)
    panel("jamb", start, start + 10.80, edge + 0.13, edge + 1.42, 0, 2.50)
    panel("pier", end - 5.90, end - 5.44, edge + 0.13, edge + 1.42, 0, 2.50)
    panel("end", end - 0.9, end, edge + 0.13, edge + 1.42, 0, 2.50)
    mouth = start - TERRACE_FLIGHT.setback
    # Close the rear of the pocket and stop the cross wall beneath the
    # floor before the landing. Keep the stone face at the original edge.
    soffit = top - MEZZANINE_SLAB_M
    near, far = TERRACE_FLIGHT.opening
    panel("inner", mouth - 0.15, mouth, 0.50, edge + 2.35, 0, soffit, "granite_wall")
    panel("return", mouth, start, far, edge + 2.35, 0, soffit)
    panel("front", mouth, start, 0.50, near, 0, soffit)
    panel("outer", end - 0.15, end, 0, edge + 2.35, 0, top, "granite_wall")
    panel("back", start + 0.15, end - 0.15, edge + 2.15, edge + 2.35, 0, 3.55)
    # S03: the last course drops before the incline emerges. The upper
    # landing and its two rail ends share the opening in the deck guard.
    panel("cheek", start, start + 2.00, 0.02, 0.50, 0, top - 1.31, "granite_wall")
    panel(
        "cap", start, start + 2.04, -0.04, 0.56, top - 1.31, top - 1.06, "granite_wall"
    )
    TERRACE_FLIGHT.build(hall, side, mouth, DOCK_Y, top)


def _gallery_guard(hall, k, x0, y0, x1, y1):
    """Glazing, coping and posts follow the same stepped floor perimeter."""
    dx, dy = x1 - x0, y1 - y0
    mid = ((x0 + x1) / 2, (y0 + y1) / 2)
    z = MEZZANINE_Z + BALUSTRADE_M / 2
    hall.box(
        f"mezzanine_balustrade_{k}",
        (*mid, z),
        (abs(dx) / 2 or 0.01, abs(dy) / 2 or 0.01, BALUSTRADE_M / 2),
        "glass",
        CLEAR_GLASS,
        cls="railing",
    )
    hall.box(
        f"mezzanine_rail_{k}",
        (*mid, MEZZANINE_Z + BALUSTRADE_M),
        (abs(dx) / 2 or 0.03, abs(dy) / 2 or 0.03, 0.03),
        "steel",
        cls="railing",
    )
    n = math.ceil(math.hypot(dx, dy) / BALUSTRADE_POST_PITCH_M)
    # Each corner belongs to the following span.
    for i in range(n + int(x1 == hall.length / 2)):
        hall.box(
            f"mezzanine_rail_{(k + 1) * 1000 + i}",
            (x0 + dx * i / n, y0 + dy * i / n, z),
            (0.025, 0.025, BALUSTRADE_M / 2),
            "steel",
            cls="railing",
        )


def gallery_shops(hall: Hall) -> None:
    """Main silhouettes above the dock. H03 shows unlike left and right wings."""

    def at(x, setback):
        return assets.Pose(x, DOCK_Y + setback, MEZZANINE_Z)

    for k, (x, setback, length, depth, height, pitch) in enumerate(GALLERY_SHOPS, 4):
        spec = assets.Pavilion(
            length=length,
            depth=depth,
            eave=height,
            pitch_deg=pitch,
            overhang=0.39,
            tail_run=0.46,
            tail_rise=0.24,
            shop_back=True,
        )
        assets.pavilion(hall, k, at(x, setback + depth / 2), spec)
    for k, (x, setback, bays, scale) in enumerate(GALLERY_ARCADES):
        assets.arcade(
            hall,
            at(x, setback),
            bays,
            prefix=f"gallery_arch_{k}",
            tiers=1,
            scale=scale,
            fittings=False,
        )
    assets.swept_parapet(hall, "gallery_west", at(-19.18, 4.9), 5.87, 2.44, 0.48)
    assets.swept_parapet(hall, "gallery_east", at(35.9, 7.32), 8.76, 2.58, 0.52)


def dock_wall(hall: Hall) -> None:
    """The granite dock wall either side of security, the mezzanine behind
    and over it, its balustrade and pavilions."""
    L, D = hall.length, hall.depth
    gap = SECURITY_HALF_WIDTH_M
    a, b = GALLERY_BAY
    spans = [
        (-L / 2, -b, 0.0),
        (b, L / 2, 0.0),
        (-a, -gap, 0.0),
        (gap, a, 0.0),
        (-gap, gap, 4.0),
    ]
    for side in (-1, 1):
        gallery_recess(hall, side, a, b)
    wall = assets.Pose(0.0, DOCK_Y)
    # The wall's own pattern, the same every seed.
    assets.dock_wall(hall, wall, DOCK, spans, random.Random(31))
    # Split the slab rather than leaving its former leading edge hovering
    # across the two setbacks. Keep a single connected deck at the rear.
    front = DOCK_Y + 0.5
    rear = front + GALLERY_INSET
    if DOCK_Y + GALLERY_INSET + 2.35 >= D:
        raise ValueError("Gallery recess reaches past the rear wall")
    z = MEZZANINE_Z - MEZZANINE_SLAB_M / 2

    def slab(name, left, right, start, end):
        hall.box(
            name,
            ((left + right) / 2, (start + end) / 2, z),
            ((right - left) / 2, (end - start) / 2, MEZZANINE_SLAB_M / 2),
            "ceiling",
            cls="floor",
        )

    slab("mezzanine_slab", -L / 2, L / 2, rear, D)
    # The central slab stops at the landing. Fill the strips on both
    # sides of the escalator slot without covering the moving line.
    mouth = a - TERRACE_FLIGHT.setback
    near, far = TERRACE_FLIGHT.opening
    if not gap < mouth < a or not front < DOCK_Y + near < DOCK_Y + far < rear:
        raise ValueError("Terrace opening does not fit the central slab")
    for tag, (left, right) in (("l", (-a, -mouth)), ("r", (mouth, a))):
        slab(f"mezzanine_slab_{tag}_front", left, right, front, DOCK_Y + near)
        slab(f"mezzanine_slab_{tag}_rear", left, right, DOCK_Y + far, rear)
    for i, (left, right) in enumerate(((-L / 2, -b), (-mouth, mouth), (b, L / 2))):
        slab(f"mezzanine_slab_wing_{i}", left, right, front, rear)
    u, v = front - 0.4, rear - 0.4
    path = [
        (-L / 2, u),
        (-b, u),
        (-b, v),
        (-a, v),
        (-a, u),
        (-gap, u),
        (gap, u),
        (a, u),
        (a, v),
        (b, v),
        (b, u),
        (L / 2, u),
    ]
    for k, (p, q) in enumerate(itertools.pairwise(path)):
        if abs(p[0]) == a and p[0] == q[0]:
            near, far = TERRACE_FLIGHT.opening
            if not u < DOCK_Y + near < DOCK_Y + far < v:
                raise ValueError("Terrace flight does not fit the gallery return")
            _gallery_guard(hall, k, p[0], u, p[0], DOCK_Y + near)
            _gallery_guard(hall, k + len(path), p[0], DOCK_Y + far, p[0], v)
        else:
            _gallery_guard(hall, k, *p, *q)
    assets.ledge_plants(
        hall,
        assets.Pose(0.0, DOCK_Y, MEZZANINE_Z),
        [(-L / 2, -b), (-a, -gap), (gap, a), (b, L / 2)],
        random.Random(431),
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
    # S04 and S05 establish the facade style, not the location along the wall.
    assets.arcade(hall, assets.Pose(F_X + 1, DOCK_Y + 2.3, MEZZANINE_Z), bays=7)
    for k, x in ((0, -62.0), (3, 66.0)):
        at = assets.Pose(x, DOCK_Y + 1.5 + PAVILION.depth / 2, MEZZANINE_Z)
        assets.pavilion(hall, k, at, PAVILION)
    gallery_shops(hall)

    # Boulders along the wall foot from security out to the end walls.
    start, end = SECURITY_HALF_WIDTH_M + 1.5, L / 2 - 2.0
    runs = [(-start, -a), (start, a), (-b, -end), (b, end)]
    assets.boulders(hall, wall, BOULDERS, runs, random.Random(37), WALL_SETBACKS_X)


# Between door 4 and island F (references/xiangan_t1, 2026-12-06): SfM
# points under each element's label in the reference views, put in the
# scene by the reference registration; extents are their 10th-90th
# percentiles, rounded to 0.5 m. Measured: the extents below. Assumed: the
# lift's height, the shop's back, what holds the mezzanine up.
# A mezzanine, seen from below as grey linear slats (frames 0067, 0085). Its
# soffit reads 7.0 m at y 24 rising to 8.5 m at y 52; whether it slopes or
# the registration tilts is not known, so it is level at the mean.
# Preserve the door-4 registration relative to F, without flipping signs.
ENTRANCE_MEZZANINE = (F_X - 30, F_X - 22, 24.0, 54.0)  # x0, x1, y0, y1
ENTRANCE_SOFFIT_Z = 7.5
ENTRANCE_SLAT_PITCH_M = 0.3
WEST_GALLERY_END = BOAT_AXIS_Y - 10
WEST_GALLERY_UPPER = 13.25
# The exhibition gallery under its west part: white walls to 5.3 m, a planted green wall
# and a glazed front on its landside face (0067), measured at y 31-36. Its
# back is assumed 5 m behind to keep the aisle open.
ENTRANCE_SHOP = (F_X - 34.5, F_X - 25, 31.5, 36.5)
ENTRANCE_SHOP_Z = 5.3
ENTRANCE_GREEN_WALL_X = (F_X - 34.5, F_X - 32.5)
# A freestanding flight board, 3 m by 2 m from 1.2 m up, in front of the
# measured column (0067).
ENTRANCE_FIDS = (F_X - 20, 29.5)
# A glass lift by the walk (0059): 3-7 m left of F, y 17-25; its glass reads to
# 4.9 m where the frame cuts it. The wider shot at 02:14.7 shows one
# clear bay above the first beam. Its head height is estimated.
ENTRANCE_LIFT = (F_X - 7, F_X - 3, 17.0, 25.0)
# At 02:26-02:29 the top of the glass projects near y=28.7. Allow
# about half a metre for the ledge. The next bay suggests the length.
ENTRANCE_VOID = (ENTRANCE_LIFT[1], F_X + 21, ENTRANCE_LIFT[2], 28.2)
# Its front (7 m left of F) seen from 0059: two landing
# doors at y 21.1-23.6 and 17.0-19.5 (local 1.4-3.9 and 5.5-8.0 from y 25),
# their header signs 2.5-3.1 m up, the first box beam 3.4-4.0 m (heights
# read 0.2 m low against the floor and are raised by that).
ENTRANCE_LIFT_DOORS = (
    assets.Door(left=1.43, jamb=0.75, width=1.2, green=0.45, green_first=False),
    assets.Door(left=5.53, jamb=0.6, width=1.2, green=0.4, green_first=True),
)
# F04 and S07 resolve the two rows and the common support all the way
# down to the floor. Keep the registered 6 m span. Section sizes estimated.
ENTRANCE_SIGN = (F_X - 13, 44.0)


def f_gallery_extension(
    hall: Hall, x1: float, y0: float, y1: float, z: float
) -> tuple[float, float]:
    """F04's gallery beyond the measured slab's right edge x1, on a soffit
    and a pier; returns the new outer x and far y. All sizes estimated from
    F04, not surveyed."""
    centre = f_aisle_axis(F_X)
    right, far = centre + 0.662, y1 - 3.16
    top, bottom, soffit = z + 0.65, z - 0.01, z - 0.386
    hall.box(
        "f_gallery_slab",
        ((x1 + right) / 2, (y0 + far) / 2, (top + bottom) / 2),
        ((right - x1) / 2, (far - y0) / 2, (top - bottom) / 2),
        "panel",
        cls="floor",
    )
    inner = right - 0.04
    hall.box(
        "f_gallery_soffit",
        ((x1 + inner) / 2, (y0 + far) / 2, (bottom + soffit) / 2),
        ((inner - x1) / 2, (far - y0) / 2, (bottom - soffit) / 2),
        "panel",
        cls="ceiling_slat",
    )
    hall.cylinder(
        "f_gallery_pier",
        centre,
        far - 1.89,
        0.589,
        soffit,
        "plaster",
        WHITE,
        cls="column",
    )
    # Turn the guard back to the original slab before the west gallery.
    hall.box(
        "f_gallery_corner_guard",
        ((x1 + right) / 2, far, top + 0.55),
        ((right - x1) / 2, 0.02, 0.55),
        "glass",
        CLEAR_GLASS,
        cls="railing",
    )
    hall.box(
        "f_gallery_return_guard",
        (x1, (far + y1) / 2, top + 0.55),
        (0.02, (y1 - far) / 2, 0.55),
        "glass",
        CLEAR_GLASS,
        cls="railing",
    )
    return right, far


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
    edge, bend = f_gallery_extension(hall, x1, y0, y1, z)
    hall.box(
        "entrance_mezzanine_rail",
        (edge, (y0 + bend) / 2, z + 1.2),
        (0.02, (bend - y0) / 2, 0.55),
        "glass",
        CLEAR_GLASS,
        cls="railing",
    )
    # Keep the measured slab and its grille. Behind it the west return
    # continues towards the tapered end of the boat.
    for j, (bottom, height, color) in enumerate(
        ((-0.15, 0.22, WHITE), (0.07, 0.14, ".09 .085 .081 1"), (0.21, 0.48, WHITE))
    ):
        hall.box(
            f"entrance_mezzanine_edge_{j}",
            (edge + 0.07, (y0 + bend) / 2, z + bottom + height / 2),
            (0.07, (bend - y0) / 2, height / 2),
            "panel",
            color,
            cls="bulkhead",
        )
    # Interpolate between supports, not slab ends. The first post of
    # the return is inset 0.70 m, the one at the entrance 1.10 m.
    # The resulting two equal bays clear the transverse passenger aisle.
    first = y0 + 1.1
    for i, y in enumerate((first, (first + y1 + assets.GALLERY_INSET_M) / 2)):
        hall.cylinder(
            f"entrance_mezzanine_support_{i}",
            x1 - 0.71,
            y,
            0.49,
            z + 0.05,
            "plaster",
            WHITE,
            cls="column",
        )
        hall.cylinder(
            f"entrance_mezzanine_skirt_{i}",
            x1 - 0.71,
            y,
            0.497,
            0.28,
            "steel",
            cls="column",
        )
    assets.gallery_return(
        hall,
        assets.Pose(x1, y1, heading_deg=90),
        WEST_GALLERY_END - y1,
        HALL["length"] / 2 + x1,
        z,
        ENTRANCE_SLAT_PITCH_M,
        WEST_GALLERY_UPPER,
    )
    sx0, sx1, sy0, sy1 = ENTRANCE_SHOP
    gx0, gx1 = ENTRANCE_GREEN_WALL_X
    assets.exhibition_gallery(
        hall,
        assets.Pose(sx0, sy0),
        sx1 - sx0,
        sy1 - sy0,
        ENTRANCE_SHOP_Z,
        (gx0 - sx0, gx1 - sx0),
    )
    assets.entrance_board(hall, assets.Pose(*ENTRANCE_FIDS))
    lx0, lx1, ly0, ly1 = ENTRANCE_LIFT
    xs = island_positions()
    # Door 4 at 02:27-02:29 shows a second glazed bank with two cars.
    # Its apparent width (~190 px) puts an 8 m frame roughly 58 m away.
    # Estimate the centre between E and D and the doors on the unseen side.
    width, depth = ly1 - ly0, lx1 - lx0
    near = ((lx0 + lx1) / 2, (ly0 + ly1) / 2)
    far = ((xs[1] + xs[2]) / 2, ENTRANCE_VOID[3] - width / 2)
    for number, centre, heading in ((90, near, -90.0), (91, far, 90.0)):
        assets.glass_lift(
            hall,
            number,
            assets.Pose.footprint(centre, heading, width, depth),
            width=width,
            depth=depth,
            top=6.15,
            beams_z=((3.4, 3.88),),
            doors=ENTRANCE_LIFT_DOORS,
        )
    vx0, vx1, vy0, vy1 = ENTRANCE_VOID
    assets.lightwell(
        hall,
        assets.Pose(vx0, vy0),
        vx1 - vx0,
        vy1 - vy0,
        lx1 - lx0,
        lift_depth=ly1 - ly0,
    )
    sx, sy = ENTRANCE_SIGN
    top = 5.0
    for row, label in enumerate(("departures", "lounges")):
        z = top - 0.3 - row * 0.62
        hall.box(
            f"entrance_sign_{row}",
            (sx, sy, z),
            (3.0, 0.05, 0.3),
            "sign",
            SIGN_BLACK,
            cls="sign",
        )
        hall.box(
            "entrance_destination" if not row else "entrance_lounges",
            (sx, sy - 0.057, z),
            (2.973, 0.006, 0.285),
            "display",
            SIGN_BLACK,
            cls="sign",
            screen={
                "content": "overhead",
                "width_m": 5.946,
                "height_m": 0.57,
                "label": label,
            },
        )
        hall.box(
            f"entrance_sign_channel_{row}",
            (sx, sy + 0.077, z),
            (2.94, 0.027, 0.049),
            "steel",
            cls="sign",
        )
    hall.box(
        "entrance_sign_foot", (sx, sy, 0.023), (0.27, 0.23, 0.023), "steel", cls="sign"
    )
    hall.cylinder(
        "entrance_sign_socket", sx, sy, 0.121, 0.12, "steel", z0=0.046, cls="sign"
    )
    hall.cylinder(
        "entrance_sign_post", sx, sy, 0.093, top - 0.16, "steel", z0=0.166, cls="sign"
    )
    hall.cylinder(
        "entrance_sign_cap", sx, sy, 0.097, 0.013, "steel", z0=top + 0.006, cls="sign"
    )


def signs_and_bins(hall: Hall, island_xs: list[float]) -> None:
    """Black overhead signs with green pictograms; bins along the facade."""
    # A free-standing sign on two posts before each island (photo 284).
    for k, x in enumerate(reversed(island_xs)):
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
