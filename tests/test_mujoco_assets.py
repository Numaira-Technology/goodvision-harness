"""Modular assets: built once in their own frame, placed where and facing
where the layout says, each part with a declared semantic class."""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import math
import random
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "mujoco" / "airport_mvp"
sys.path.insert(0, str(TOOL))
assets = importlib.import_module("assets")
hall_mod = importlib.import_module("hall")
xiangan_t1 = importlib.import_module("layouts.xiangan_t1")


def _close(a, b) -> bool:
    return all(math.isclose(u, v, abs_tol=1e-9) for u, v in zip(a, b, strict=True))


def test_a_footprint_pose_turns_the_front_to_its_heading():
    at = assets.Pose.footprint((85.0, 21.0), -90.0, 8.0, 4.0)
    # Front-left corner, front-right corner, and the footprint's centre.
    assert _close(at.point((0, 0, 0)), (83.0, 25.0, 0))
    assert _close(at.point((8, 0, 0)), (83.0, 17.0, 0))
    assert _close(at.point((4, 2, 1)), (85.0, 21.0, 1))
    assert _close(at.direction((1, 0, 0)), (0.0, -1.0, 0))


def test_the_hall_refuses_a_part_without_a_known_class():
    hall = hall_mod.Hall()
    with pytest.raises(ValueError, match="SEMANTIC_CLASSES"):
        hall.box("thing", (0, 0, 0), (1, 1, 1), "steel", cls="gizmo")


def test_the_entrance_lift_stays_in_its_footprint_and_names_its_classes():
    hall = hall_mod.Hall()
    x0, x1, y0, y1 = xiangan_t1.ENTRANCE_LIFT
    assets.glass_lift(
        hall,
        90,
        assets.Pose.footprint(((x0 + x1) / 2, (y0 + y1) / 2), -90.0, y1 - y0, x1 - x0),
        width=y1 - y0,
        depth=x1 - x0,
        top=8.15,
        doors=xiangan_t1.ENTRANCE_LIFT_DOORS,
    )
    classes = {o["class"] for o in hall.objects}
    assert classes == {"elevator", "sign"}
    for o in hall.objects:
        x, y = o["pos"][:2]
        assert x0 - 0.3 < x < x1 + 0.3 and y0 - 0.3 < y < y1 + 0.3, o["name"]
    signs = [o for o in hall.objects if o["class"] == "sign"]
    assert len(signs) == 2 and all(o["screen"]["content"] == "lift" for o in signs)
    # The signs hang on the front, the face toward the hall's -x.
    assert all(o["pos"][0] < x0 for o in signs)

    parts = {o["name"]: o for o in hall.objects}
    assert len(parts) == len(hall.objects)
    for end in (0, 1):
        for edge in (0, 1):
            seal = parts[f"lift_90_edge_seal_{end}_{edge}"]
            for row in range(3):
                cap = parts[f"lift_90_corner_button_{end}_{row}_{edge}"]
                assert cap["pos"][:2] == pytest.approx(seal["pos"][:2], abs=0.002)
    for i in (0, 1):
        assert parts[f"lift_90_strip_{i}"]["screen"]["content"] == "lift_level"
        for leaf in (0, 1):
            lower = parts[f"lift_90_door_{i}_{leaf}"]
            pane = parts[f"lift_90_window_{i}_{leaf}"]
            assert pane["material"] == "glass"
            assert pane["pos"][2] - pane["size"][2] == pytest.approx(
                lower["pos"][2] + lower["size"][2], abs=0.002
            )
        support = parts[f"lift_90_support_{i}"]
        base = parts[f"lift_90_foot_{i}"]
        assert base["pos"][2] - base["size"][2] == pytest.approx(
            support["pos"][2] + support["size"][2], abs=0.002
        )


def test_glazed_lifts_have_opposite_landings_across_the_forecourt():
    hall = hall_mod.Hall()
    xiangan_t1.entrance_zone(hall)
    lifts = {}
    for n in (90, 91):
        prefix = f"lift_{n}_"
        lifts[n] = {
            o["name"].removeprefix(prefix): o
            for o in hall.objects
            if o["name"].startswith(prefix)
        }
    near, far = lifts[90], lifts[91]
    assert near.keys() == far.keys()
    assert near["door_0_0"]["pos"][0] < -97
    assert far["door_0_0"]["pos"][0] > -38.5
    for key, part in near.items():
        x, y, z = part["pos"]
        assert far[key]["pos"] == pytest.approx(
            (-40.5 - (x + 95), 24.2 - (y - 21), z), abs=0.002
        )
        assert far[key]["size"] == part["size"]


def test_departure_floor_wraps_the_lift_opening_without_shrinking_the_light_map():
    hall = hall_mod.Hall(**xiangan_t1.HALL)
    xiangan_t1.departure_floor(hall)
    x0, x1, y0, y1 = xiangan_t1.ENTRANCE_VOID
    area = 0
    court = xiangan_t1.COURT
    # Measure the union in plan. The curved span's sloped top faces
    # overlap a few mm at their joints and meet the flat approaches.
    spans = []
    for slab in hall.objects:
        x, y, z = slab["pos"]
        w, d, h = slab["size"]
        assert x + w <= x0 or x - w >= x1 or y + d <= y0 or y - d >= y1
        if (
            slab["name"].startswith("floor_apron_bridge_")
            or slab["name"] == "floor_apron_link_2"
        ):
            tilt = math.radians(slab.get("euler_deg", [0])[0])
            cy = y - h * math.sin(tilt)
            half = d * math.cos(tilt)
            assert x - w == pytest.approx(court.bays[1].right)
            assert x + w == pytest.approx(court.bays[2].left)
            spans.append((cy - half, cy + half))
        else:
            assert z + h == pytest.approx(0)
            area += 4 * w * d
    spans.sort()
    assert spans[0][0] == pytest.approx(court.front, abs=0.006)
    assert spans[-1][1] == pytest.approx(court.rear, abs=0.006)
    for (_, end), (start, _) in itertools.pairwise(spans):
        assert 0 <= end - start <= 0.012
    area += (court.bays[2].left - court.bays[1].right) * (court.rear - court.front)
    assert len(court.bays) == 4
    cut = sum(b.right - b.left for b in court.bays) * (court.rear - court.front)
    depth = importlib.import_module("gallery_court").NOTCH_DEPTH
    notches = [b.notch for b in court.bays if b.outward]
    assert len(notches) == 2
    cut += sum(right - left for left, right in notches) * depth
    assert area == pytest.approx(hall.length * hall.depth - (x1 - x0) * (y1 - y0) - cut)
    lip = round(court.front - depth, 3)
    for slab in hall.objects:
        x, y, _ = slab["pos"]
        w, d, _ = slab["size"]
        for left, right in notches:
            assert (
                x + w <= left + 1e-6
                or x - w >= right - 1e-6
                or y + d <= lip + 1e-6
                or y - d >= court.front - 1e-6
            ), slab["name"]
    for p in hall.objects:
        x, y, _ = p["pos"]
        w, d, _ = p["size"]
        if y + d > court.front + 1e-6 and y - d < court.rear - 1e-6:
            for b in court.bays:
                assert x + w <= b.left + 1e-6 or x - w >= b.right - 1e-6
    spill = importlib.import_module("screen_spill")
    assert spill.departure_bounds(hall.objects) == pytest.approx(
        [-hall.length / 2, 0, hall.length, hall.depth]
    )
    # Every horizontal seam adjoins the next slab instead of exposing
    # the void to the fixed camera, 11 m west of F during the approach.
    for y in (y0 - 0.2, y0 + 0.2, (y0 + y1) / 2, y1 - 0.2, y1 + 0.2):
        assert (
            sum(
                abs(xiangan_t1.F_X - 11 - p["pos"][0]) < p["size"][0]
                and abs(y - p["pos"][1]) < p["size"][1]
                for p in hall.objects
            )
            == 1
        )


def test_direction_sign_reaches_floor_and_gallery_clerestory_is_open():
    hall = hall_mod.Hall(**xiangan_t1.HALL)
    xiangan_t1.shell(hall)
    xiangan_t1.entrance_zone(hall)
    parts = {o["name"]: o for o in hall.objects}
    foot, socket, post, cap = [
        parts[f"entrance_sign_{key}"] for key in ("foot", "socket", "post", "cap")
    ]
    top = 0
    for part in (foot, socket, post, cap):
        assert part["pos"][:2] == pytest.approx(xiangan_t1.ENTRANCE_SIGN)
        assert part["pos"][2] - part["size"][-1] == pytest.approx(top, abs=0.001)
        top = part["pos"][2] + part["size"][-1]
    row = parts["entrance_sign_0"]
    assert top >= row["pos"][2] + row["size"][2]
    glass = parts["west_clerestory"]
    assert glass["class"] == "glass_facade"
    for side, sign in (("below", -1), ("above", 1)):
        wall = parts[f"wall_west_{side}"]
        assert wall["pos"][2] - sign * wall["size"][2] == pytest.approx(
            glass["pos"][2] + sign * glass["size"][2], abs=0.001
        )
    assert (
        parts["west_gallery_slab_0"]["pos"][2]
        == parts["entrance_mezzanine_slab"]["pos"][2]
    )


def test_lift_balustrade_meets_the_shaft_at_both_ends():
    hall = hall_mod.Hall(**xiangan_t1.HALL)
    xiangan_t1.entrance_zone(hall)
    west, _, y0, y1 = xiangan_t1.ENTRANCE_LIFT
    north = xiangan_t1.ENTRANCE_VOID[3]
    mullion = next(p for p in hall.objects if p["name"] == "lift_90_post_side_0")
    mid = mullion["pos"][0]
    posts = [p for p in hall.objects if p["name"].startswith("lift_void_post_")]
    assert posts[0]["pos"][:2] == pytest.approx((mid, y1))
    assert posts[-1]["pos"][:2] == pytest.approx((west, y0))
    for a, b in itertools.pairwise(posts):
        assert 0 < math.dist(a["pos"], b["pos"]) <= 1.402
    assert north > y1
    run = [p["pos"][1] for p in posts if abs(p["pos"][0] - mid) < 0.002]
    assert run[0] == pytest.approx(y1, abs=0.002)
    assert max(run) == pytest.approx(north + 0.52 - 1.32, abs=0.002)
    assert max(p["pos"][1] for p in posts) == pytest.approx(28.72, abs=0.002)
    assert any(
        p["name"] == "lift_void_landing" and p["pos"][2] < 0 for p in hall.objects
    )


@pytest.mark.parametrize("lift_depth", [0, -1.0, 8.01, math.nan])
def test_lightwell_rejects_a_lift_depth_outside_the_opening(lift_depth):
    hall = hall_mod.Hall()
    with pytest.raises(ValueError, match="lift_depth"):
        assets.lightwell(hall, assets.Pose(0.0, 0.0), 21, 8, 4, lift_depth=lift_depth)
    assert not hall.objects


def test_door_four_has_its_own_schedule_and_glazed_gallery():
    hall = hall_mod.Hall()
    xiangan_t1.entrance_zone(hall)
    parts = {o["name"]: o for o in hall.objects}
    assert len(parts) == len(hall.objects)
    assert all(min(o["size"]) > 0 for o in hall.objects)
    top = parts["entrance_fids_0"]
    lower = parts["entrance_fids_0_service"]
    assert top["screen"]["content"] == "entrance_fids"
    assert lower["screen"]["content"] == "entrance_service"
    assert top["pos"][:2] == lower["pos"][:2]
    assert top["pos"][2] - top["size"][2] > lower["pos"][2] + lower["size"][2]
    panes = [o for o in hall.objects if o["name"].startswith("entrance_shop_pane_")]
    assert all(o["material"] == "glass" for o in panes)
    assert len({o.get("yaw_deg", 0) for o in panes}) > 4


def _island(pose, spec=None, k=0) -> list[dict]:
    hall = hall_mod.Hall()
    spec = spec or assets.CheckinIsland()
    assets.checkin_island(hall, k, pose, spec, assets.IslandLooks(), "A")
    return hall.objects


def test_an_island_is_the_same_wherever_it_stands():
    here = _island(assets.Pose(0.0, 0.0))
    there = _island(assets.Pose(40.0, 12.0))
    assert [o["name"] for o in here] == [o["name"] for o in there]
    for a, b in zip(here, there, strict=True):
        assert a["class"] == b["class"] and a["size"] == b["size"], a["name"]
        assert math.isclose(b["pos"][0] - a["pos"][0], 40.0, abs_tol=2e-3)
        assert math.isclose(b["pos"][1] - a["pos"][1], 12.0, abs_tol=2e-3)


def test_a_turned_island_keeps_its_parts_where_they_belong():
    """Turned a quarter, the counters that ran along +y run along -x."""
    straight = {o["name"]: o for o in _island(assets.Pose(0.0, 0.0))}
    turned = {o["name"]: o for o in _island(assets.Pose(0.0, 0.0, 0.0, 90.0))}
    for name, a in straight.items():
        b = turned[name]
        assert math.isclose(b["pos"][0], -a["pos"][1], abs_tol=2e-3), name
        assert math.isclose(b["pos"][1], a["pos"][0], abs_tol=2e-3), name


def test_kiosk_service_doors_follow_the_sloped_housings():
    pose = assets.Pose(0.0, 0.0)
    assert not any("_kiosk_back_" in obj["name"] for obj in _island(pose))
    spec = assets.CheckinIsland(service_fittings=True)
    parts = {p["name"]: p for p in _island(pose, spec)}
    for i in range(2 * spec.kiosks_per_side):
        head = parts[f"island_0_kiosk_{i}"]
        door = parts[f"island_0_kiosk_back_door_{i}"]
        assert door["euler_deg"] == head["euler_deg"]
        tilt = math.radians(head["euler_deg"][0])
        dy = door["pos"][1] - head["pos"][1]
        dz = door["pos"][2] - head["pos"][2]
        offset = dy * math.cos(tilt) + dz * math.sin(tilt) - head["size"][1]
        assert 0 < offset < 0.01
        assert door["size"][0] < head["size"][0]
        assert door["size"][2] < head["size"][2]


@pytest.mark.parametrize(
    "variant",
    [
        {},
        {"pod": None},
        {"ring": None},
        {"counters": 16, "counters_west": 8, "length": 20.0, "counter_pitch": 2.4},
        {"kiosks_per_side": 0, "oak_posts": False},
    ],
)
def test_island_variants_keep_their_parts_on_the_island(variant):
    spec = dataclasses.replace(assets.CheckinIsland(), **variant)
    objects = _island(assets.Pose(0.0, 0.0), spec)
    desks = [o for o in objects if o["class"] == "checkin_counter"]
    assert len(desks) == spec.counters
    # The queue mazes reach out from the counters; the ring's brim may reach further.
    reach = spec.counter_face_m + spec.queue_depth
    if spec.ring:
        reach = max(reach, spec.ring.head_width / 2 + spec.ring.brim_m)
    for o in objects:
        x, y = o["pos"][:2]
        assert abs(x) < reach + 0.5, o["name"]
        assert -reach - 1.0 < y < spec.length + 1.0, o["name"]
    assert any(o["class"] == "led_screen" for o in objects) == (spec.ring is not None)
    assert any(o["class"] == "information_desk" for o in objects) == (
        spec.pod is not None
    )


# Each Xiang'an component an asset builds, as a function of where it stands.
BUILT = {
    "arcade": lambda hall, at: assets.arcade(hall, at, bays=3),
    "dragon_boat": lambda hall, at: assets.dragon_boat(
        hall, at, assets.DragonBoat(), 18.0, 150.0, [0.0, 18.0]
    ),
    "security_checkpoint": lambda hall, at: assets.security_checkpoint(
        hall, at, assets.SecurityCheckpoint()
    ),
    "pavilion": lambda hall, at: assets.pavilion(hall, 0, at, assets.Pavilion()),
    "wayfinding_sign": lambda hall, at: assets.wayfinding_sign(
        hall, 0, at, assets.WayfindingSign(), "F"
    ),
    "tree_column": lambda hall, at: assets.tree_column(
        hall, "column_0_0", at, assets.TreeColumn(), lambda dx, dy: 9.0
    ),
    "dock_wall": lambda hall, at: assets.dock_wall(
        hall,
        at,
        assets.DockWall(),
        [(-20.0, 20.0, 0.0)],
        random.Random(1),
    ),
    "lightwell": lambda hall, at: assets.lightwell(hall, at, 21, 8, 4),
    "ledge_plants": lambda hall, at: assets.ledge_plants(
        hall, at, [(-10.0, 10.0)], random.Random(8)
    ),
    "boulders": lambda hall, at: assets.boulders(
        hall,
        at,
        assets.Boulders(),
        [(-5.0, -30.0), (5.0, 30.0)],
        random.Random(1),
    ),
    "glass_shaft": lambda hall, at: assets.glass_shaft(hall, 0, at, 1.3, 8.2),
    "oar_skylights": lambda hall, at: assets.oar_skylights(
        hall, [assets.Oar(at.x, at.y, at.y - 40.0, at.y - 80.0)], 18.0
    ),
}


def _built(name: str, at) -> list[dict]:
    hall = hall_mod.Hall()
    BUILT[name](hall, at)
    return hall.objects


@pytest.mark.parametrize("name", sorted(BUILT))
def test_a_component_is_the_same_wherever_it_stands(name):
    here = _built(name, assets.Pose(0.0, 0.0))
    there = _built(name, assets.Pose(40.0, 12.0))
    assert here, f"{name} built nothing"
    assert [o["name"] for o in here] == [o["name"] for o in there]
    for a, b in zip(here, there, strict=True):
        assert a["class"] == b["class"] and a["size"] == b["size"], a["name"]
        assert math.isclose(b["pos"][0] - a["pos"][0], 40.0, abs_tol=2e-3), a["name"]
        assert math.isclose(b["pos"][1] - a["pos"][1], 12.0, abs_tol=2e-3), a["name"]


def test_an_oar_blade_is_as_wide_all_along_with_round_ends():
    spec = assets.OarSkylight()
    oar = assets.Oar(0.0, 0.0, -40.0, -80.0, spec)  # shaft 40 m, blade 40 m
    r = spec.blade_width / 2
    assert oar.half(-20.0) == pytest.approx(spec.shaft_width / 2), "the shaft"
    for y in (-40.0 - r, -60.0, -80.0 + r):
        assert oar.half(y) == pytest.approx(r), f"the blade at y {y}"
    assert oar.half(-40.0 - r / 4) < r and oar.half(-80.0 + r / 4) < r, "round ends"
    assert oar.half(-81.0) == 0.0 and oar.half(1.0) == 0.0, "nothing beyond it"
    assert oar.contains(0.0, -60.0) and not oar.contains(r + 0.1, -60.0)


def test_apron_tracks_stop_short_of_the_wells_and_lenses_clear_columns():
    hall = hall_mod.Hall(**xiangan_t1.HALL)
    xiangan_t1.ceiling(hall)
    wells = [o for o in xiangan_t1._oars(hall) if o.tip < xiangan_t1.BOAT_AXIS_Y]
    tracks = [o for o in hall.objects if o["name"].startswith("apron_track_")]
    assert len(tracks) == len(wells)
    for track, well in zip(tracks, wells, strict=True):
        x, y, _ = track["pos"]
        assert x == pytest.approx(well.x)
        assert y + track["size"][1] < well.tip
    lenses = [o for o in hall.objects if o["name"].startswith("apron_glint_")]
    assert lenses
    for lens in lenses:
        x, y, _ = lens["pos"]
        assert not xiangan_t1._in_oar(hall, x, y)
        assert all(abs(y - yy) > 0.5 + lens["size"][1] for yy in xiangan_t1.COLUMN_YS)


def test_the_boat_dips_to_its_gunwale_over_each_tree_column():
    boat = assets.DragonBoat()
    for x in (boat.dip_x, boat.dip_x - boat.dip_pitch):
        assert boat.gunwale_z(x) == pytest.approx(boat.gunwale_z_at_tree)
        assert boat.hull_z(boat.half(x), x, 18.0) == pytest.approx(
            boat.gunwale_z_at_tree
        )
    between = boat.dip_x + boat.dip_pitch / 2
    assert boat.gunwale_z(between) == pytest.approx(boat.gunwale_z_between)
    assert boat.hull_z(0.0, 0.0, 18.0) == pytest.approx(18.0 - boat.spine_drop)


def test_a_mirrored_tree_column_reaches_the_other_way():
    spec = assets.TreeColumn()
    assert all(dy > 0 for _, dy in spec.branch_tips)
    assert all(dy < 0 for _, dy in spec.mirrored().branch_tips)
    hall = hall_mod.Hall()
    assets.tree_column(hall, "column_9_0", assets.Pose(0.0, 0.0), spec.mirrored(),
                       lambda dx, dy: 9.0)  # fmt: skip
    assert hall.objects[0]["name"] == "column_9_0"
    assert len(hall.objects) == 1 + len(spec.branch_tips)


def test_xiangan_carpet_rounds_the_pod_and_stops_inside_the_queue():
    spec = xiangan_t1.ISLAND
    parts = _island(assets.Pose(0, 0), spec)
    surfaces = {p["name"]: p for p in parts if p["material"] == "island_carpet"}
    assert len(surfaces) == 3
    assert all(p["class"] == "floor" for p in surfaces.values())
    strip = surfaces["island_0_carpet"]
    r, half, _ = strip["size"]
    assert spec.pod.radius < r < spec.counter_face_m + spec.queue_depth
    for suffix, side in (("head", -1), ("tail", 1)):
        cap = surfaces["island_0_carpet_" + suffix]
        assert cap["size"][0] == r
        assert cap["pos"][1] == pytest.approx(strip["pos"][1] + side * half)
    assert surfaces["island_0_carpet_head"]["pos"][1] == spec.pod.y
    assert not any(p["material"] == "island_carpet" for p in _island(assets.Pose(0, 0)))


def test_xiangan_service_bay_is_recessed_and_its_sign_is_on_the_face():
    spec = xiangan_t1.ISLAND
    parts = {
        p["name"].removeprefix("island_0_"): p for p in _island(assets.Pose(0, 0), spec)
    }
    top = parts["pod_bay_top"]
    face = parts["pod_bay_face"]
    plaque = parts["pod_access"]
    assert top["material"] == face["material"] == "solid_surface"
    assert parts["pod_bay_toe"]["material"] == "champagne"
    assert top["pos"][2] + top["size"][2] == pytest.approx(spec.pod.counter_m - 0.32)
    assert top["pos"][2] - top["size"][2] == pytest.approx(
        face["pos"][2] + face["size"][2]
    )
    assert top["pos"][1] - top["size"][1] < face["pos"][1] - face["size"][1]
    assert plaque["pos"][1] + plaque["size"][1] == pytest.approx(
        face["pos"][1] - face["size"][1] - 0.001, abs=0.002
    )
    assert len([key for key in parts if key.startswith("pod_bay_cheek_")]) == 2


def test_xiangan_bay_slopes_up_to_the_counter_through_the_next_sector_each_side():
    spec = xiangan_t1.ISLAND
    pod = spec.pod
    parts = {
        p["name"].removeprefix("island_0_"): p for p in _island(assets.Pose(0, 0), spec)
    }
    bay = parts["pod_bay_top"]
    low = bay["pos"][2] + bay["size"][2]
    for side, tag in ((-1, "w"), (1, "e")):
        i = 32 + pod.bay_half_segments if side > 0 else 31 - pod.bay_half_segments
        top = parts[f"pod_top_{i}"]
        cheek = parts["pod_bay_cheek_" + tag]
        panel = parts[f"pod_panel_{i}"]
        neighbour = parts[f"pod_top_{i + side}"]
        along, _, up = _axes(top)
        assert side * along[2] > 0
        # The top shares its high edge with the next flat sector all the
        # way across the worktop. The low end tucks into the bay slab.
        assert top["euler_deg"][2] == pytest.approx(neighbour["yaw_deg"])
        assert top["size"][1] >= neighbour["size"][1]
        middle = top["pos"][2] + top["size"][2] * up[2]
        half_rise = top["size"][0] * abs(along[2])
        assert middle + half_rise == pytest.approx(pod.counter_m, abs=0.002)
        assert low - 2 * bay["size"][2] < middle - half_rise <= low
        assert cheek["euler_deg"] == top["euler_deg"]
        assert cheek["size"][1] < top["size"][1]
        bottom, upper = _extent(cheek, 2)
        assert pod.plinth_m < bottom < panel["pos"][2] + panel["size"][2] < upper
        assert upper < pod.counter_m


def test_t1_service_ribbon_sweeps_up_both_ends_and_leaves_the_bay_clear():
    spec = xiangan_t1.ISLAND
    pod = spec.pod
    parts = {
        p["name"].removeprefix("island_0_pod_"): p
        for p in _island(assets.Pose(0, 0), spec)
    }
    bay = parts["bay_top"]
    assert 2.1 < 2 * bay["size"][0] < 2.4
    assert pod.radius < spec.ring.head_width / 2 - spec.ring.inset
    height = pod.plinth_m
    for i in range(32 + pod.bay_half_segments, 64):
        foot, face = parts[f"plinth_{i}"], parts[f"panel_{i}"]
        other = parts[f"plinth_{63 - i}"]
        top = foot["pos"][2] + foot["size"][2]
        assert top >= height
        assert top == pytest.approx(face["pos"][2] - face["size"][2], abs=0.001)
        assert foot["size"] == other["size"]
        assert foot["pos"][0] == pytest.approx(-other["pos"][0])
        assert foot["pos"][1:] == other["pos"][1:]
        assert face["size"][1] > foot["size"][1]
        height = top
    assert 0.5 * pod.counter_m < height < 0.7 * pod.counter_m
    assert assets.Pod().base_section(1.9) == assets.Pod().base_section(0)


def test_f_service_counter_has_two_workstations_and_a_clear_top():
    spec = xiangan_t1.ISLAND
    hall = hall_mod.Hall()
    assets.checkin_island(hall, 0, assets.Pose(0, 0), spec, assets.IslandLooks(), "F")
    parts = {o["name"].removeprefix("island_0_"): o for o in hall.objects}
    assert not any(n.startswith("flowers_") for n in parts)
    board = parts["pod_screen_0"]
    assert 0.31 < board["screen"]["width_m"] / (2 * spec.pod.wall_radius) < 0.38
    assert board["pos"][2] + board["size"][2] < parts["pod_gap"]["pos"][2]
    assert parts["pod_portal_stripe_0_0"]["pos"][2] > spec.pod.counter_m
    assert any(n.startswith("edge_outlet_") for n in parts)
    for side in ("east", "west"):
        base = parts[f"pod_{side}_stand"]
        assert base["pos"][2] - base["size"][2] == pytest.approx(spec.pod.counter_m)
        assert parts[f"pod_{side}_leaflet"]["pos"][2] > spec.pod.counter_m
        assert parts[f"pod_{side}_terminal_vent_0"]["pos"][2] > spec.pod.counter_m


def test_head_lights_reach_the_service_face_without_extra_power():
    spec = xiangan_t1.ISLAND
    hall = hall_mod.Hall()
    assets.checkin_island(hall, 0, assets.Pose(0, 0), spec, assets.IslandLooks(), "F")
    hits = []
    for (x, y, z), lumens, _, (dx, dy, dz) in hall.fittings:
        if y >= spec.pod.y or not math.isclose(
            z, spec.ring.z[0] - spec.ring.soffit_m - 0.02
        ):
            continue
        if not math.isclose(lumens, spec.ring.downlight_lm):
            continue
        t = (spec.pod.counter_m * 0.60 - z) / dz
        hits.append(math.hypot(x + t * dx, y + t * dy - spec.pod.y))
    assert len(hits) >= 3
    assert all(r == pytest.approx(spec.pod.radius, abs=0.002) for r in hits)


@pytest.mark.parametrize(
    ("spec", "offset"),
    [
        (xiangan_t1.ISLAND, 0.4316),
        # Full-size bays still reach the tail disc, exercising its mount and clamp.
        (
            dataclasses.replace(
                xiangan_t1.ISLAND, compact_bays=False, counter_pitch=2.2
            ),
            0.52,
        ),
    ],
    ids=["xiangan", "full_size_tail"],
)
def test_desk_lighting_mounts_and_aim_follow_the_island(spec, offset):
    """The canopy lights hit both the worktops and the baggage lanes."""
    _, _, yb = spec.ring_ends()
    reaches_tail = any(y > yb for side in (-1, 1) for y in spec.row(side))
    assert reaches_tail is (not spec.compact_bays)
    hall = hall_mod.Hall()
    assets.checkin_island(hall, 0, assets.Pose(0, 0), spec, assets.IslandLooks(), "F")
    parts = {o["name"].removeprefix("island_0_"): o for o in hall.objects}
    canopy = parts["canopy_w"]
    bottom = canopy["pos"][2] - canopy["size"][2]
    lamps = [
        name.removeprefix("desk_lamp_")
        for name in parts
        if name.startswith("desk_lamp_")
    ]
    assert len(lamps) == spec.counters
    for key in lamps:
        support = parts[f"bracket_{key}"]
        housing = parts[f"housing_{key}"]
        screen = parts[f"display_{key}"]
        # Exact contact from the spec and the 95 mm bracket. Hall rounds centres
        # and half-sizes to the mm separately, so serialized faces get 1 mm.
        bracket_width = 0.095
        contact = spec.counter_face_m - 0.18
        assert (contact - bracket_width / 2) + bracket_width / 2 == pytest.approx(
            contact
        )
        support_outer = abs(support["pos"][0]) + support["size"][0]
        housing_inner = abs(housing["pos"][0]) - housing["size"][0]
        assert support_outer == pytest.approx(contact, abs=0.001001)
        assert housing_inner == pytest.approx(contact, abs=0.001001)
        assert support_outer == pytest.approx(housing_inner, abs=0.001001)
        assert abs(housing["pos"][0]) + housing["size"][0] == pytest.approx(
            abs(screen["pos"][0]) - screen["size"][1]
        )
        lamp = parts[f"desk_lamp_{key}"]
        x, y, z = lamp["pos"]
        side_key, n = key.split("_")
        desk_y = spec.row(-1 if side_key == "w" else 1)[int(n)]
        assert y == pytest.approx(
            desk_y + (-offset if int(n) % 2 else offset), abs=0.001
        )
        end = parts["canopy_end_1"]
        end_z = end["pos"][2] - end["size"][1]
        assert end_z > bottom
        mount = end_z if parts[f"desk_{key}"]["pos"][1] > end["pos"][1] else bottom
        assert z + lamp["size"][2] == pytest.approx(mount)
        if y > end["pos"][1]:
            far_x = abs(x - end["pos"][0]) + lamp["size"][0]
            far_y = y - end["pos"][1] + lamp["size"][1]
            assert math.hypot(far_x, far_y) <= end["size"][0], key
        lintel = parts[f"bulkhead_{key.split('_')[0]}"]
        rear = parts[f"desk_return_{key}"]
        assert rear["pos"][2] + rear["size"][2] == pytest.approx(
            lintel["pos"][2] - lintel["size"][2]
        )
        # On the tail disc the fitting's x is clamped unrounded, while Hall
        # rounds the lamp's x to the mm: match within half a mm.
        beams = [
            (p, aim)
            for p, _, _, aim in hall.fittings
            if math.isclose(p[0], x, abs_tol=0.000501)
            and abs(p[1] - y) < lamp["size"][1]
        ]
        assert len(beams) == 2
        for ((px, py, pz), (dx, dy, dz)), part, target in zip(
            beams, ("worktop", "scale"), (1.12, 1.36), strict=True
        ):
            t = (target - pz) / dz
            assert t > 0
            assert px + dx * t == pytest.approx(math.copysign(spec.counter_face_m, px))
            aim_y = desk_y if part == "worktop" else spec.lane_y(int(n), desk_y)
            assert py + dy * t == pytest.approx(aim_y)
            # Hall serializes geometry to millimetres, fittings keep full precision.
            assert round(aim_y, 3) == parts[f"{part}_{key}"]["pos"][1]


def _well_island(width: float):
    spec = xiangan_t1.ISLAND
    spec = dataclasses.replace(
        spec, ring=dataclasses.replace(spec.ring, well_width_m=width)
    )
    hall = hall_mod.Hall()
    assets.checkin_island(hall, 0, assets.Pose(0, 0), spec, assets.IslandLooks(), "F")
    return spec, hall


def _canopy_parts(hall) -> dict[str, dict]:
    parts = {o["name"].removeprefix("island_0_"): o for o in hall.objects}
    return {n: p for n, p in parts.items() if n.startswith("canopy")}


def _bounds(part) -> list[tuple[float, float]]:
    return [(p - s, p + s) for p, s in zip(part["pos"], part["size"], strict=True)]


def _assert_bounds(part, *expected):
    for actual, wanted in zip(_bounds(part), expected, strict=True):
        assert actual == pytest.approx(wanted, abs=0.002), part["name"]


@pytest.mark.parametrize("width", [1.5, 2.986, 4.2])
def test_roof_well_panels_and_reveals_bound_a_clear_opening(width):
    spec, hall = _well_island(width)
    parts = _canopy_parts(hall)
    sides = ("w", "e", "front", "rear")
    assert set(parts) == {
        *(f"canopy_{s}" for s in sides),
        *(f"canopy_jamb_{s}" for s in sides),
        "canopy_end_0",
        "canopy_end_1",
    }

    ring = spec.ring
    half_w, ya, yb = spec.ring_ends()
    mid, side = (ya + yb) / 2, (yb - ya) / 2
    outer = half_w - ring.soffit_inner_m - ring.inset + 0.02
    x, length = width / 2, side - outer - 0.415
    assert 0 < x < outer and 0 < length < side
    y0, y1 = mid - length, mid + length
    lower = (ring.canopy_z, ring.canopy_z + 0.16)
    _assert_bounds(parts["canopy_w"], (-outer, -x), (mid - side, mid + side), lower)
    _assert_bounds(parts["canopy_e"], (x, outer), (mid - side, mid + side), lower)
    _assert_bounds(parts["canopy_front"], (-x, x), (mid - side, y0), lower)
    _assert_bounds(parts["canopy_rear"], (-x, x), (y1, mid + side), lower)
    for s in sides:
        assert parts[f"canopy_{s}"]["class"] == "bulkhead"
        assert parts[f"canopy_{s}"]["material"] == "plaster"

    t = 0.046
    jambs = {s: _bounds(parts[f"canopy_jamb_{s}"]) for s in sides}
    height = (lower[1], ring.z[1] + ring.fascia_m)
    for box in jambs.values():
        assert box[2] == pytest.approx(height, abs=0.002)
    # The inside faces define the clear edges. Either pair may own the corners.
    for s, across in (("w", (-x - t, -x)), ("e", (x, x + t))):
        assert jambs[s][0] == pytest.approx(across, abs=0.002)
        assert y0 - t - 0.002 <= jambs[s][1][0] <= y0 + 0.002
        assert y1 - 0.002 <= jambs[s][1][1] <= y1 + t + 0.002
    for s, across in (("front", (y0 - t, y0)), ("rear", (y1, y1 + t))):
        assert jambs[s][1] == pytest.approx(across, abs=0.002)
        assert -x - t - 0.002 <= jambs[s][0][0] <= -x + 0.002
        assert x - 0.002 <= jambs[s][0][1] <= x + t + 0.002
    for a, b in itertools.combinations(jambs.values(), 2):
        overlap = [min(a[i][1], b[i][1]) - max(a[i][0], b[i][0]) for i in (0, 1)]
        assert min(overlap) <= 0.002

    # Nothing in the canopy intrudes on the rectangular opening.
    for s in sides:
        for name in (f"canopy_{s}", f"canopy_jamb_{s}"):
            (left, right), (near, far), _ = _bounds(parts[name])
            assert (
                right <= -x + 0.002
                or left >= x - 0.002
                or far <= y0 + 0.002
                or near >= y1 - 0.002
            ), name


def test_default_ring_keeps_the_legacy_closed_canopy():
    assert assets.CheckinIsland().ring.well_width_m == 0
    spec, hall = _well_island(0)
    parts = _canopy_parts(hall)
    assert set(parts) == {"canopy", "canopy_end_0", "canopy_end_1"}
    ring = spec.ring
    half_w, ya, yb = spec.ring_ends()
    outer = half_w - ring.soffit_inner_m - ring.inset + 0.02
    _assert_bounds(
        parts["canopy"],
        (-outer, outer),
        (ya, yb),
        (ring.canopy_z, ring.canopy_z + 0.16),
    )


@pytest.mark.parametrize("width", [1.5, 2.986, 4.2])
def test_roof_well_changes_only_the_rectangular_canopy(width):
    closed_spec, closed = _well_island(0)
    opened_spec, opened = _well_island(width)
    before, after = _canopy_parts(closed), _canopy_parts(opened)
    for i in (0, 1):
        assert after[f"canopy_end_{i}"] == before[f"canopy_end_{i}"]

    lateral = {
        f"island_0_{kind}_{key}"
        for _, _, key in _pier_stations()
        for kind in ("oak", "pier_cap")
    }
    deck = "island_0_spine_deck_"  # spans the piers' axes, so it follows the well

    def other(hall):
        return [
            o
            for o in hall.objects
            if not o["name"].removeprefix("island_0_").startswith("canopy")
            and o["name"] not in lateral
            and not o["name"].startswith(deck)
        ]

    assert other(opened) == other(closed)
    assert opened.fittings == closed.fittings
    _assert_pier_supports(closed_spec, closed)
    _assert_pier_supports(opened_spec, opened)


def _pier_stations() -> list[tuple[int, int, str]]:
    """Recorded supports alternate sides: even stations east, odd stations west."""
    sides = [1 if n % 2 == 0 else -1 for n in range(11)]
    return [(side, n, f"{hall_mod.SIDE[side]}_{n}") for n, side in enumerate(sides)]


def _assert_pier_supports(spec, hall):
    parts = {o["name"].removeprefix("island_0_"): o for o in hall.objects}
    stations = _pier_stations()
    for kind in ("oak", "pier_cap", "pier_seat"):
        assert {n for n in parts if n.startswith(f"{kind}_")} == {
            f"{kind}_{key}" for _, _, key in stations
        }

    base = spec.backboard_height_m + 0.19
    cap_bottom = base - 0.08
    for side, n, key in stations:
        x = side * (spec.ring.well_width_m / 2 + 0.338)
        y = spec.pod.y + 3.395 + n * 1.826
        outer = x + side * 0.246
        oak, cap, seat = (
            parts[f"{kind}_{key}"] for kind in ("oak", "pier_cap", "pier_seat")
        )
        _assert_bounds(
            oak,
            (x - 0.246, x + 0.246),
            (y - 0.2075, y + 0.2075),
            (base, spec.ring.canopy_z),
        )
        _assert_bounds(
            cap,
            (min(0, outer), max(0, outer)),
            (y - 0.21, y + 0.21),
            (cap_bottom, base),
        )
        _assert_bounds(
            seat,
            (-0.15, 0.15),
            (max(0, y - 0.21), y + 0.21),
            (spec.backboard_height_m, cap_bottom),
        )
        assert oak["material"] == "oak" and cap["material"] == "steel"
        assert {oak["class"], cap["class"], seat["class"]} == {"partition"}


@pytest.mark.parametrize("pod_y", [None, -3.3], ids=["recorded", "clamped_seat"])
def test_recorded_slot_has_staggered_supports(pod_y):
    spec = xiangan_t1.ISLAND
    assert spec.pier_pitch_m == spec.counter_pitch == 1.826
    assert spec.counters_west == 11
    if pod_y is not None:
        spec = dataclasses.replace(spec, pod=dataclasses.replace(spec.pod, y=pod_y))
        # Exercise the clamp: unclamped, the first seat would pass the backboard.
        assert spec.pod.y + 3.395 - 0.21 < 0
    hall = hall_mod.Hall()
    assets.checkin_island(hall, 0, assets.Pose(0, 0), spec, assets.IslandLooks(), "F")
    _assert_pier_supports(spec, hall)

    parts = {o["name"].removeprefix("island_0_"): o for o in hall.objects}
    stations = _pier_stations()
    # Each cap covers its post's footprint and meets both the post and its seat.
    for _, _, key in stations:
        oak, cap, seat = (
            _bounds(parts[f"{kind}_{key}"]) for kind in ("oak", "pier_cap", "pier_seat")
        )
        for axis in (0, 1):
            assert cap[axis][0] <= oak[axis][0] + 0.002
            assert cap[axis][1] >= oak[axis][1] - 0.002
        assert cap[2][1] == pytest.approx(oak[2][0], abs=0.002)
        assert seat[2][1] == pytest.approx(cap[2][0], abs=0.002)

    # Neighbouring stations are on opposite sides and clear one another.
    for (side_a, _, a), (side_b, _, b) in itertools.pairwise(stations):
        assert side_a == -side_b
        for kind in ("oak", "pier_cap", "pier_seat"):
            near = _bounds(parts[f"{kind}_{a}"])[1][1]
            far = _bounds(parts[f"{kind}_{b}"])[1][0]
            assert near < far, (kind, a, b)

    # Upper supports only: none descends through the baggage scales.
    scale_top = max(
        _bounds(p)[2][1] for p in parts.values() if p["class"] == "baggage_scale"
    )
    for kind in ("oak", "pier_cap", "pier_seat"):
        for _, _, key in stations:
            assert _bounds(parts[f"{kind}_{key}"])[2][0] > scale_top

    displays = [p for p in parts.values() if p["class"] == "display"]
    assert len(displays) == spec.counters == 23
    brackets = [p for name, p in parts.items() if name.startswith("bracket_")]
    assert len(brackets) == 23
    for bracket in brackets:
        key = bracket["name"].removeprefix("island_0_bracket_")
        x, y, z = _bounds(bracket)
        hx, hy, hz = _bounds(parts[f"housing_{key}"])
        # The bracket's outer face bears on the housing's actual rear face.
        assert max(map(abs, x)) == pytest.approx(min(map(abs, hx)), abs=0.001)
        assert hy[0] <= y[0] and y[1] <= hy[1]
        assert hz[0] < z[0] < hz[1]
        lintel = parts[f"bulkhead_{key.split('_')[0]}"]
        assert z[1] == pytest.approx(_bounds(lintel)[2][0], abs=0.002)


@pytest.mark.parametrize(
    "spec",
    [assets.CheckinIsland(), dataclasses.replace(xiangan_t1.ISLAND, pier_pitch_m=None)],
    ids=["default", "xiangan_without_pitch"],
)
def test_islands_without_a_pier_pitch_keep_the_generic_supports(spec):
    assert assets.CheckinIsland().pier_pitch_m is None
    parts = {
        p["name"].removeprefix("island_0_"): p for p in _island(assets.Pose(0, 0), spec)
    }
    assert not any(name.startswith(("pier_cap_", "pier_seat_")) for name in parts)
    keys = {
        f"{hall_mod.SIDE[side]}_{n}"
        for side in (-1, 1)
        for n in range(len(spec.row(side)))
    }
    assert len(keys) == 23
    assert {n for n in parts if n.startswith("oak_")} == {f"oak_{k}" for k in keys}
    base = 0.0 if spec.service_fittings else 1.12
    for key in keys:
        assert _bounds(parts[f"oak_{key}"])[2] == pytest.approx((base, 2.70), abs=0.002)
        assert _bounds(parts[f"bracket_{key}"])[2] == pytest.approx(
            (2.265, 2.375), abs=0.002
        )
        assert f"display_{key}" in parts


def test_all_six_xiangan_islands_have_the_roof_well():
    rng = random.Random(0)
    hall = xiangan_t1.SCENE.hall(rng)
    xiangan_t1.SCENE.build(hall, rng)
    parts = {o["name"]: o for o in hall.objects}
    centres = list(reversed(xiangan_t1.island_positions()))
    for k in range(6):
        prefix = f"island_{k}_canopy"
        assert prefix not in parts
        west = _bounds(parts[f"{prefix}_jamb_w"])[0][1]
        east = _bounds(parts[f"{prefix}_jamb_e"])[0][0]
        assert east - west == pytest.approx(6.106, abs=0.005)
        # The same shelf on every island: piers on the well's axes, one deck.
        for key in ("e_0", "w_1"):
            oak = parts[f"island_{k}_oak_{key}"]
            assert abs(oak["pos"][0] - centres[k]) == pytest.approx(3.391, abs=0.002)
        deck = [n for n in parts if n.startswith(f"island_{k}_spine_deck_")]
        assert deck, f"island {k} has no spine deck"
        xs = [_bounds(parts[n])[0] for n in deck]
        assert min(x[0] for x in xs) == pytest.approx(centres[k] - 3.637, abs=0.002)
        assert max(x[1] for x in xs) == pytest.approx(centres[k] + 3.637, abs=0.002)


@pytest.mark.parametrize(
    ("spec", "height"),
    [(assets.CheckinIsland(), 3.8), (xiangan_t1.ISLAND, 1.44)],
    ids=["default", "xiangan"],
)
def test_backboard_stands_on_the_floor_up_to_its_configured_top(spec, height):
    assert spec.backboard_height_m == height
    parts = {o["name"]: o for o in _island(assets.Pose(0, 0), spec)}
    bottom, top = _bounds(parts["island_0_backboard"])[2]
    assert bottom == pytest.approx(0, abs=0.002)
    assert top == pytest.approx(height, abs=0.002)


@pytest.mark.parametrize(
    "case",
    ["negative", "nan", "infinite", "too_wide", "too_short", "no_reveal", "nan_top"],
)
def test_invalid_roof_well_dimensions_are_rejected(case):
    spec = xiangan_t1.ISLAND
    ring = spec.ring
    half_w, ya, yb = spec.ring_ends()
    half_x = half_w - ring.soffit_inner_m - ring.inset + 0.02
    half_y = (yb - ya) / 2
    bottom = ring.canopy_z + 0.16
    changes = {
        "negative": {"well_width_m": -1.0},
        "nan": {"well_width_m": math.nan},
        "infinite": {"well_width_m": math.inf},
        "too_wide": {"well_width_m": 2 * half_x},
        "too_short": {},
        "no_reveal": {"fascia_m": bottom - ring.z[1] - 0.01},
        "nan_top": {"fascia_m": math.nan},
    }[case]
    if case == "too_short":
        half_y = half_x + 0.4
    checkin = importlib.import_module("assets.checkin")
    # Validation precedes any use of the builder, so none is needed.
    with pytest.raises(ValueError, match="daylight well"):
        checkin._canopy(
            None,
            dataclasses.replace(ring, **changes),
            assets.IslandLooks(),
            (ya + yb) / 2,
            half_x,
            half_y,
        )


def test_queue_study_tracks_the_recorded_desks_and_carpet():
    study = importlib.import_module("queue_study")
    hall = hall_mod.Hall()
    assets.checkin_island(
        hall, 5, assets.Pose(0, 0), xiangan_t1.ISLAND, xiangan_t1.ISLAND_LOOKS, "F"
    )
    parts = {o["name"]: o for o in hall.objects}
    parts["floor"] = dict(pos=[0, 0, -0.1], size=[100, 100, 0.1])
    cast = study.passengers(parts)
    assert cast == study.passengers(parts)
    assert {p["height"] for p in cast} == {0, 0.006}
    assert any(p["actor"].endswith("_hold") for p in cast)
    assert any(p["actor"].endswith("_read") for p in cast)
    for person in cast:
        if person["actor"].endswith("_hold"):
            assert person["tone"] is not None
        if person["actor"].endswith("_read"):
            assert person["tone"] is None
    # If the island moves, travellers and cases follow it without re-authoring.
    shifted = {
        k: dict(o, pos=[o["pos"][0] + 21, o["pos"][1] - 9, o["pos"][2]])
        for k, o in parts.items()
    }
    for p, q in zip(cast, study.passengers(shifted), strict=True):
        assert q["x"] == pytest.approx(p["x"] + 21)
        assert q["y"] == pytest.approx(p["y"] - 9)
        assert q["height"] == p["height"]


def test_seated_agents_face_the_occupied_desks_and_clear_the_belt():
    study = importlib.import_module("queue_study")
    hall = hall_mod.Hall()
    assets.checkin_island(
        hall, 5, assets.Pose(0, 0), xiangan_t1.ISLAND, xiangan_t1.ISLAND_LOOKS, "F"
    )
    parts = {o["name"]: o for o in hall.objects}
    parts["floor"] = dict(pos=[0, 0, -0.1], size=[100, 100, 0.1])
    cast = study.passengers(parts)
    agents = [p for p in cast if p["actor"].endswith("_service")]
    assert len(agents) == 13
    for p in agents:
        side = "w" if p["x"] < 0 else "e"
        assert p["yaw"] == (180 if side == "w" else 0)
        assert p["tone"] is None and p["scale"] == 1
        seat = next(
            o
            for name, o in parts.items()
            if name.startswith(f"island_5_operator_seat_{side}_")
            and tuple(o["pos"][:2]) == (p["x"], p["y"])
        )
        assert seat["pos"][2] + seat["size"][2] - p["height"] == pytest.approx(0.47)
        key = seat["name"].removeprefix("island_5_operator_seat_")
        desk = parts[f"island_5_desk_{key}"]
        assert abs(desk["pos"][0]) + desk["size"][0] == pytest.approx(
            xiangan_t1.ISLAND.counter_face_m
        )
        assert abs(desk["pos"][0] - p["x"]) - desk["size"][0] > 0.7
        assert abs(p["x"]) - seat["size"][0] > parts["island_5_belt"]["size"][0]
        assert any(
            abs(q["y"] - p["y"] - 0.08) < 0.001
            and abs(q["x"]) > 3
            and q["x"] * p["x"] > 0
            for q in cast
        )


@pytest.mark.parametrize(
    ("spec", "face"),
    [(assets.CheckinIsland(), hall_mod.COUNTER_FACE_M), (xiangan_t1.ISLAND, 5.75)],
    ids=["default", "xiangan"],
)
def test_counter_face_carries_desks_return_belts_and_queues(spec, face):
    assert spec.counter_face_m == face
    parts = {o["name"]: o for o in _island(assets.Pose(0, 0), spec)}
    belt = parts["island_0_belt"]
    belt_edge = belt["size"][0]
    for side in (-1, 1):
        prefix = f"island_0_desk_{hall_mod.SIDE[side]}_"
        keys = [n.removeprefix("island_0_desk_") for n in parts if n.startswith(prefix)]
        assert len(keys) == len(spec.row(side))
        for key in keys:
            desk = parts[f"island_0_desk_{key}"]
            assert abs(desk["pos"][0]) + desk["size"][0] == pytest.approx(
                face, abs=0.002
            )
            bed = parts.get(f"island_0_return_bed_{key}")
            if face == hall_mod.COUNTER_FACE_M:
                assert bed is None
                continue
            transfer = parts[f"island_0_transfer_{key}"]
            assert bed is not None
            assert side * bed["pos"][0] > 0
            inner = abs(bed["pos"][0]) - bed["size"][0]
            outer = abs(bed["pos"][0]) + bed["size"][0]
            assert inner == pytest.approx(belt_edge, abs=0.002)
            assert outer == pytest.approx(1.08, abs=0.002)
            assert _bounds(bed)[2] == pytest.approx((0.648, 0.70), abs=0.001)
            assert bed["pos"][1] == pytest.approx(transfer["pos"][1], abs=0.002)

            # Rotate the top corners into the island frame, as radial and z.
            theta = math.radians(transfer["euler_deg"][1])
            hx, _, hz = transfer["size"]
            top = sorted(
                (
                    side
                    * (transfer["pos"][0] + u * math.cos(theta) + hz * math.sin(theta)),
                    transfer["pos"][2] - u * math.sin(theta) + hz * math.cos(theta),
                )
                for u in (-hx, hx)
            )
            scale = _bounds(parts[f"island_0_scale_{key}"])
            back_edge = min(map(abs, scale[0]))
            assert top[0] == pytest.approx((outer, _bounds(bed)[2][1]), abs=0.002)
            assert top[1] == pytest.approx((back_edge, scale[2][1]), abs=0.002)
            assert 2 * hz == pytest.approx(0.052, abs=0.001)
            # Lowest corner of the rotated box stays above the floor.
            drop = hx * abs(math.sin(theta)) + hz * abs(math.cos(theta))
            assert transfer["pos"][2] - drop > 0

    # Low furniture out in front of the desks (the queues) moves with the face.
    delta = 0.3
    moved_spec = dataclasses.replace(spec, counter_face_m=face + delta)
    moved = {o["name"]: o for o in _island(assets.Pose(0, 0), moved_spec)}
    sides = set()
    for name, part in parts.items():
        x, y, z = part["pos"]
        if part["class"] != "stanchion" or y < 0 or z > 1.2 or abs(x) < face + 0.8:
            continue
        side = 1 if x > 0 else -1
        assert moved[name]["pos"][0] == pytest.approx(x + side * delta, abs=0.002), name
        sides.add(side)
    assert sides == {-1, 1}


def test_low_intake_is_opt_in_and_keeps_the_generic_transfer():
    assert not assets.CheckinIsland().low_intake
    assert xiangan_t1.ISLAND.low_intake
    spec = dataclasses.replace(xiangan_t1.ISLAND, low_intake=False)
    parts = {o["name"]: o for o in _island(assets.Pose(0, 0), spec)}
    for side in (-1, 1):
        key = f"{hall_mod.SIDE[side]}_0"
        transfer = parts[f"island_0_transfer_{key}"]
        assert abs(transfer["pos"][0]) == pytest.approx(5.75 - 1.705, abs=0.002)
        assert transfer["pos"][2] == pytest.approx(0.505, abs=0.002)
        assert transfer["size"][::2] == pytest.approx([0.525, 0.026], abs=0.001)
        assert transfer["euler_deg"][1] == pytest.approx(side * 19)
        scale = parts[f"island_0_scale_{key}"]
        assert _bounds(scale)[2] == pytest.approx((0, 0.36), abs=0.002)


def test_low_intake_shelf_rollers_and_front_fit_above_the_floor():
    parts = {o["name"]: o for o in _island(assets.Pose(0, 0), xiangan_t1.ISLAND)}
    for side in (-1, 1):
        for n in range(len(xiangan_t1.ISLAND.row(side))):
            key = f"{hall_mod.SIDE[side]}_{n}"
            scale = parts[f"island_0_scale_{key}"]
            bottom, top = _bounds(scale)[2]
            assert (bottom, top) == pytest.approx((0, 0.106), abs=0.001)
            for i in range(3):
                roller = parts[f"island_0_roller_{key}_{i}"]
                assert roller["pos"][2] == pytest.approx(0.084, abs=0.001)
                assert 0 < roller["pos"][2] + roller["size"][0] - top < 0.026
            for kind in ("scale_trim", "scale_lcd", "scale_ready", "status"):
                low, high = _bounds(parts[f"island_0_{kind}_{key}"])[2]
                assert 0 <= low < high <= top + 0.001, kind
            for tag, z in (("rail", 0.145), ("bumper", 0.255)):
                for end in ("w", "e") if tag == "rail" else ("l", "r"):
                    name = (
                        f"island_0_rail_{key}_{end}"
                        if tag == "rail"
                        else f"island_0_bumper_{end}_{key}"
                    )
                    assert parts[name]["pos"][2] == pytest.approx(z, abs=0.001)
    shells = [p for name, p in parts.items() if "_case_shell_" in name]
    assert shells
    for shell in shells:
        assert _bounds(shell)[2][0] == pytest.approx(0.107, abs=0.002)
    wheels = [p for name, p in parts.items() if "_case_wheel_" in name]
    assert wheels
    for wheel in wheels:
        assert min(abs(wheel["pos"][2] - z) for z in (0.152, 0.316)) < 0.002


def _paired_island(spec):
    hall = hall_mod.Hall()
    assets.checkin_island(hall, 0, assets.Pose(0, 0), spec, assets.IslandLooks(), "F")
    return {o["name"].removeprefix("island_0_"): o for o in hall.objects}


@pytest.mark.parametrize("compact", [True, False], ids=["xiangan", "full_size"])
@pytest.mark.parametrize("side", [-1, 1], ids=["west", "east"])
def test_paired_intakes_place_desks_lanes_returns_and_rollers(side, compact):
    assert not assets.CheckinIsland().compact_bays
    spec = xiangan_t1.ISLAND
    assert spec.paired_intakes and spec.compact_bays
    assert spec.counter_pitch == spec.pier_pitch_m == 1.826
    assert spec.counter_face_m == 5.75
    if compact:
        f, first, pitch = 0.83, 0.49, 1.826
    else:
        f, first, pitch = 1.0, 1.5, 2.2
        spec = dataclasses.replace(spec, compact_bays=False, counter_pitch=pitch)
    parts = _paired_island(spec)
    row = spec.row(side)
    assert len(row) == (11 if side < 0 else 12)
    assert row == pytest.approx(
        [first + pitch * n + (1.02 * f if n % 2 else 0) for n in range(len(row))]
    )
    gaps = [b - a for a, b in itertools.pairwise(row)]
    wide, narrow = (2.6726, 0.9794) if compact else (3.22, 1.18)
    assert gaps == pytest.approx(
        [narrow if n % 2 else wide for n in range(len(row) - 1)]
    )
    lanes = []
    for n, desk_y in enumerate(row):
        key = f"{hall_mod.SIDE[side]}_{n}"
        lane = desk_y + (-pitch / 2 if n % 2 else pitch / 2)
        lanes.append(lane)
        for kind, centre, half in (
            ("desk", desk_y, 0.55 * f),
            ("worktop", desk_y, 0.58 * f),
            ("plinth", desk_y, 0.54 * f),
            ("toe", desk_y, 0.54 * f),
            ("scale", lane, 0.4 * f),
            ("transfer", lane, (0.4 - 0.045) * f),
        ):
            part = parts[f"{kind}_{key}"]
            assert part["pos"][1] == pytest.approx(centre, abs=0.001), (kind, key)
            assert part["size"][1] == pytest.approx(half, abs=0.001), (kind, key)
        for kind in ("scale", "status", "transfer", "return_bed", "curtain"):
            assert parts[f"{kind}_{key}"]["pos"][1] == pytest.approx(lane, abs=0.001), (
                kind,
                key,
            )
        for i in range(3):
            roller = parts[f"roller_{key}_{i}"]
            assert roller["pos"][1] == pytest.approx(lane, abs=0.001)
            # A strut's size is (radius, half length); only its length runs in y.
            assert roller["size"] == pytest.approx([0.035, 0.36 * f], abs=0.001)
        for end, sign in (("w", -1), ("e", 1)):
            rail = parts[f"rail_{key}_{end}"]
            assert rail["pos"][1] == pytest.approx(lane + sign * 0.38 * f, abs=0.001)
            assert rail["size"][1] == pytest.approx(0.02 * f, abs=0.001)
        assert _bounds(parts[f"scale_{key}"])[2] == pytest.approx((0, 0.106), abs=0.001)

    # desk0 belt0 belt1 desk1 desk2 belt2 belt3 desk3, and so on.
    stations = sorted(
        [(y, "desk", n) for n, y in enumerate(row)]
        + [(y, "belt", n) for n, y in enumerate(lanes)]
    )
    expected = []
    for first in range(0, len(row), 2):
        expected += [("desk", first), ("belt", first)]
        if first + 1 < len(row):
            expected += [("belt", first + 1), ("desk", first + 1)]
    assert [(kind, n) for _, kind, n in stations] == expected
    if side < 0:
        assert expected[-2:] == [("desk", 10), ("belt", 10)]


@pytest.mark.parametrize("side", [-1, 1], ids=["west", "east"])
def test_paired_intake_jambs_clear_worktops_and_each_other(side):
    spec = xiangan_t1.ISLAND
    parts = _paired_island(spec)
    keys = [f"{hall_mod.SIDE[side]}_{n}" for n in range(len(spec.row(side)))]
    tops = [_bounds(parts[f"worktop_{key}"])[1] for key in keys]
    jambs = [_bounds(parts[f"belt_jamb_{j}_{key}"])[1] for key in keys for j in (0, 1)]
    for near, far in itertools.pairwise(sorted(tops)):
        assert near[1] <= far[0] + 0.002
    for near, far in itertools.pairwise(sorted(jambs)):
        assert near[1] <= far[0] + 0.002
    for jamb in jambs:
        for top in tops:
            assert min(jamb[1], top[1]) - max(jamb[0], top[0]) <= 0.002


def test_paired_intake_endpoints_stay_under_the_capsule():
    spec = xiangan_t1.ISLAND
    parts = _paired_island(spec)
    for side in (-1, 1):
        row = spec.row(side)
        assert row[0] == pytest.approx(0.49)
        for n in range(len(row)):
            key = f"{hall_mod.SIDE[side]}_{n}"
            for kind in ("worktop", "scale"):
                xs, ys, _ = _bounds(parts[f"{kind}_{key}"])
                for y in ys:
                    assert spec.under_soffit(side * spec.counter_face_m, y)
                for x, y in itertools.product(xs, ys):
                    assert spec.under_soffit(x, y), (kind, key, x, y)
        first = _bounds(parts[f"worktop_{hall_mod.SIDE[side]}_0"])[1]
        assert first == pytest.approx((0.49 - 0.4814, 0.49 + 0.4814), abs=0.002)
    last = _bounds(parts["worktop_e_11"])[1][1]
    assert last == pytest.approx(21.904, abs=0.002)


def test_t1_unpaired_intakes_keep_compact_constant_spacing():
    spec = dataclasses.replace(xiangan_t1.ISLAND, paired_intakes=False)
    assert spec.compact_bays and spec.counter_pitch == 1.826
    parts = _paired_island(spec)
    for side in (-1, 1):
        row = spec.row(side)
        assert len(row) == (11 if side < 0 else 12)
        assert row == pytest.approx([0.49 + 1.826 * n for n in range(len(row))])
        for n, y in enumerate(row):
            key = f"{hall_mod.SIDE[side]}_{n}"
            for kind, centre, half in (
                ("desk", y, 0.4565),
                ("worktop", y, 0.4814),
                ("scale", y + 0.913, 0.332),
            ):
                part = parts[f"{kind}_{key}"]
                assert part["pos"][1] == pytest.approx(centre, abs=0.001), (kind, key)
                assert part["size"][1] == pytest.approx(half, abs=0.001), (kind, key)


def test_t1_shared_section_carries_the_wide_shelf_dimensions():
    """Trial dimensions from C02/C04/C05/F05/V20: assumed, not measured."""
    spec = xiangan_t1.ISLAND
    assert spec.counter_face_m == 5.75
    assert spec.ring.well_width_m == 6.106
    assert spec.carpet_half_width == 8.25
    assert spec.queue_depth == 4.5
    # The piers stand on the well's axes; the roof, pod and bays do not move.
    assert spec.ring.well_width_m / 2 + 0.338 == pytest.approx(3.391)
    assert spec.ring.head_width / 2 == 6.65
    assert spec.pod.radius == 6.12 and spec.pod.y == -3.35
    assert spec.counter_pitch == spec.pier_pitch_m == 1.826
    assert spec.ring.z == (3.03, 3.68) and spec.backboard_height_m == 1.44
    parts = _paired_island(spec)
    for _, n, key in _pier_stations():
        assert abs(parts[f"oak_{key}"]["pos"][0]) == pytest.approx(3.391, abs=0.002)
        assert parts[f"oak_{key}"]["pos"][1] == pytest.approx(
            0.045 + 1.826 * n, abs=0.002
        )


def _lower_led_radius(spec) -> float:
    """The tilted LED face's lower edge recedes by ring.inset from the roof's 6.65."""
    return spec.ring.head_width / 2 - spec.ring.inset


def _plan_radius(spec, x: float, y: float) -> float:
    """Distance from the stadium's centre line, as the ring's plan is drawn."""
    _, ya, yb = spec.ring_ends()
    return math.hypot(x, max(ya - y, 0.0, y - yb))


def test_t1_desk_corners_stay_under_the_tilted_led_lower_edge():
    spec = xiangan_t1.ISLAND
    lower = _lower_led_radius(spec)
    assert lower == pytest.approx(6.65 - 0.65 * math.tan(math.radians(25)))
    parts = _paired_island(spec)
    for side in (-1, 1):
        for n in range(len(spec.row(side))):
            key = f"{hall_mod.SIDE[side]}_{n}"
            for kind in ("desk", "worktop", "plinth", "toe", "scale"):
                xs, ys, _ = _bounds(parts[f"{kind}_{key}"])
                for x, y in itertools.product(xs, ys):
                    assert _plan_radius(spec, x, y) < lower, (kind, key, x, y)


def test_t1_desk_lamps_hang_inside_the_canopy_and_clear_the_lintels():
    spec = xiangan_t1.ISLAND
    ring = spec.ring
    canopy = _lower_led_radius(spec) - ring.soffit_inner_m + 0.02
    parts = _paired_island(spec)
    for side in (-1, 1):
        lintel = _bounds(parts[f"bulkhead_{hall_mod.SIDE[side]}"])
        for n in range(len(spec.row(side))):
            key = f"{hall_mod.SIDE[side]}_{n}"
            for kind in ("desk_lamp", "desk_diffuser"):
                box = _bounds(parts[f"{kind}_{key}"])
                for x, y in itertools.product(box[0], box[1]):
                    assert _plan_radius(spec, x, y) <= canopy + 0.002, (kind, key)
                overlap = [
                    min(a[1], b[1]) - max(a[0], b[0])
                    for a, b in zip(box, lintel, strict=True)
                ]
                assert min(overlap) <= 0.002, (kind, key, "meets the lintel")


def _spine_deck_parts(parts):
    return {n: p for n, p in parts.items() if n.startswith("spine_deck_")}


def test_t1_spine_deck_fills_the_shelf_between_the_steel_caps():
    spec = xiangan_t1.ISLAND
    parts = _paired_island(spec)
    deck = _spine_deck_parts(parts)
    caps = {n: p for n, p in parts.items() if n.startswith("pier_cap_")}
    assert deck and len(caps) == 11
    half = spec.ring.well_width_m / 2 + 0.338 + 0.246
    assert half == pytest.approx(3.637)
    end = max(_bounds(p)[1][1] for n, p in parts.items() if n.startswith("worktop_"))
    assert end == pytest.approx(21.904, abs=0.002)
    z = (1.55, 1.63)  # the caps' own height
    tol = 0.002

    boxes = {}
    for name, part in deck.items():
        x, y, zz = _bounds(part)
        assert part["material"] == "laminate", name
        assert zz == pytest.approx(z, abs=tol), name
        assert -half - tol <= x[0] < x[1] <= half + tol, name
        assert -tol <= y[0] < y[1] <= end + tol, name
        boxes[name] = (x, y)
    for name, part in caps.items():
        x, y, zz = _bounds(part)
        assert zz == pytest.approx(z, abs=tol), name
        # The first cap overhangs the backboard's end; only the shelf counts.
        boxes[name] = (x, (max(y[0], 0.0), min(y[1], end)))

    # Nothing overlaps: any two pieces share at most an edge.
    for (a, (ax, ay)), (b, (bx, by)) in itertools.combinations(boxes.items(), 2):
        across = min(ax[1], bx[1]) - max(ax[0], bx[0])
        along = min(ay[1], by[1]) - max(ay[0], by[0])
        assert min(across, along) <= tol, (a, b)

    # Together they are the whole rectangle: area, and every sample point.
    area = sum((x[1] - x[0]) * (y[1] - y[0]) for x, y in boxes.values())
    assert area == pytest.approx(2 * half * end, rel=1e-3)
    for i in range(int(2 * half / 0.1)):
        px = -half + 0.05 + 0.1 * i
        for j in range(int(end / 0.1)):
            py = 0.05 + 0.1 * j
            assert any(
                x[0] - tol <= px <= x[1] + tol and y[0] - tol <= py <= y[1] + tol
                for x, y in boxes.values()
            ), f"uncovered shelf at ({px:.2f}, {py:.2f})"

    # Above the conveyors, clear of every baggage part.
    def top(p):
        if p["shape"] == "cylinder":
            return p["pos"][2] + math.hypot(*p["size"])
        hx, _, hz = p["size"]
        roll, pitch, _ = p.get("euler_deg", (0, 0, 0))
        assert roll == 0
        theta = math.radians(pitch)
        return p["pos"][2] + hx * abs(math.sin(theta)) + hz * abs(math.cos(theta))

    conveyor_top = max(
        top(p)
        for p in parts.values()
        if p["class"] in {"baggage_belt", "baggage_scale"}
    )
    assert conveyor_top < z[0] - tol


@pytest.mark.parametrize(
    "spec",
    [
        assets.CheckinIsland(),
        dataclasses.replace(xiangan_t1.ISLAND, compact_bays=False, counter_pitch=2.2),
    ],
    ids=["default", "t1_full_size"],
)
def test_spine_deck_is_only_for_compact_bays(spec):
    assert not spec.compact_bays
    assert not _spine_deck_parts(_paired_island(spec))


def test_paired_intake_numbering_follows_the_physical_desks():
    spec = xiangan_t1.ISLAND
    paired = _paired_island(spec)
    plain_spec = dataclasses.replace(spec, paired_intakes=False)
    plain = _paired_island(plain_spec)
    for side, first in ((1, 1), (-1, 13)):
        for n in range(len(spec.row(side))):
            display = paired[f"display_{hall_mod.SIDE[side]}_{n}"]
            assert display["screen"]["label"] == f"F{first + n}"
            assert display["pos"][1] == pytest.approx(spec.row(side)[n], abs=0.001)

    screen = paired["ring_0"]["screen"]
    u = dict(screen["counter_u"])
    old_u = dict(plain["ring_0"]["screen"]["counter_u"])
    assert set(u) == set(old_u) == set(range(1, 24))
    _, ya, yb = spec.ring_ends()
    for side, first in ((1, 1), (-1, 13)):
        row, old_row = spec.row(side), plain_spec.row(side)
        for n, (y, old_y) in enumerate(zip(row, old_row, strict=True)):
            if n % 2 == 0:
                assert u[first + n] == pytest.approx(old_u[first + n], abs=2e-6)
            else:
                assert ya < old_y < y < yb
                shift = (u[first + n] - old_u[first + n] + 0.5) % 1 - 0.5
                assert shift == pytest.approx(
                    side * 0.8466 / screen["width_m"], abs=2e-5
                )


def test_generic_intakes_remain_unpaired():
    spec = assets.CheckinIsland(service_fittings=True)
    assert not spec.paired_intakes
    parts = _paired_island(spec)
    for side in (-1, 1):
        row = spec.row(side)
        assert row == pytest.approx([1.5 + 2.2 * n for n in range(len(row))])
        for n, y in enumerate(row):
            key = f"{hall_mod.SIDE[side]}_{n}"
            assert parts[f"scale_{key}"]["pos"][1] == pytest.approx(y + 1.1, abs=0.001)
            assert parts[f"desk_lamp_{key}"]["pos"][1] == pytest.approx(
                y + 0.42, abs=0.001
            )


def test_low_intake_rejects_a_face_too_close_to_the_return_bed():
    spec = dataclasses.replace(
        xiangan_t1.ISLAND, counter_face_m=2.9, carpet_half_width=None
    )
    with pytest.raises(ValueError, match="low intake"):
        _island(assets.Pose(0, 0), spec)


def test_head_refinement_transports_animation_and_keeps_uv_seams():
    np = pytest.importorskip("numpy")
    refine = importlib.import_module("face_mesh").refine_head
    # Two triangles share a geometric edge. Their atlas islands are disjoint.
    tri = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]])
    uv = np.array(
        [
            [0, 0],
            [0.3, 0],
            [0, 0.3],
            [0.7, 0.7],
            [1, 0.7],
            [1, 1],
            [0, 0.1],
            [0.2, 0.1],
            [0, 0],
        ]
    )
    xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.3],
            [0.0, 1.0, 0.1],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 1.0, -1.0],
        ]
    )
    controls = np.zeros((7, 7))
    controls[1:3, 0] = 1
    data = {
        "materials": ["test_head", "test_body"],
        "tri": tri,
        "slots": np.array([0, 0, 1]),
        "uv": uv,
        "xyz": np.stack((xyz, xyz + np.array([1, 2, 3]))),
        "face_weights": controls,
        "head_weights": controls[:, :1],
        "jaw_delta": controls[:, :3],
        "visibility": 1 - controls[:, :1],
    }
    out = refine(data)
    assert out["xyz"].shape == (2, 12, 3)
    assert out["tri"].shape == (9, 3)
    np.testing.assert_array_equal(out["xyz"][:, :7], data["xyz"])
    np.testing.assert_allclose(out["xyz"][1] - [1, 2, 3], out["xyz"][0], atol=1e-6)
    np.testing.assert_array_equal(out["tri"][out["slots"] == 1], tri[2:])
    # Stencil weights for the edge between vertices 1 and 2 are 3/8 each.
    centre = np.flatnonzero(out["face_weights"][:, 0] == 0.75)
    assert len(centre) == 1
    np.testing.assert_allclose(out["head_weights"], out["face_weights"][:, :1])
    np.testing.assert_allclose(out["jaw_delta"], out["face_weights"][:, :3])
    np.testing.assert_allclose(out["visibility"], 1 - out["head_weights"])
    seam = out["uv"][out["tri"].ravel() == centre[0]]
    np.testing.assert_allclose(np.unique(seam, axis=0), [[0.15, 0.15], [0.85, 0.7]])
    assert len(seam) == 6


def test_setback_and_gate_count_do_not_resize_the_building():
    spec = assets.SecurityCheckpoint(
        bay_half_width=14,
        gate_offset=3.35,
        e_gates=8,
        gate_pitch=1.25,
        xray_xs=(),
        detailed=True,
    )
    rows = []
    for n in (8, 6):
        h = hall_mod.Hall()
        assets.security_checkpoint(
            h, assets.Pose(0, 128), dataclasses.replace(spec, e_gates=n)
        )
        parts = {o["name"]: o for o in h.objects}
        assert not any(k.startswith("xray_") for k in parts)
        assert parts["gate_0_l"]["pos"][1] == pytest.approx(131.35)
        assert parts["gate_0_l"]["pos"][0] == pytest.approx(
            -parts[f"gate_{n - 1}_r"]["pos"][0]
        )
        rows.append([parts["security_banner"], parts["security_screen"]])
    assert rows[0] == rows[1]


@pytest.mark.parametrize(
    "bad", [{"gate_pitch": 1.0}, {"bay_half_width": 4.0}, {"gate_offset": 6.7}]
)
def test_invalid_checkpoint_rejected_before_placing_any_parts(bad):
    h = hall_mod.Hall()
    with pytest.raises(ValueError):
        assets.security_checkpoint(
            h, assets.Pose(0, 0), assets.SecurityCheckpoint(**bad)
        )
    assert not h.objects


# Grounded portals over Xiang'an T1's baggage lanes (fixtures._portal_case).
def _t1_lanes():
    spec = xiangan_t1.ISLAND
    return [
        (side, n, f"{hall_mod.SIDE[side]}_{n}")
        for side in (-1, 1)
        for n in range(len(spec.row(side)))
    ]


def _section(part, side):
    """Rotated cross-section corners as (radial distance from spine, z)."""
    theta = math.radians(part["euler_deg"][1])
    hx, _, hz = part["size"]
    x, _, z = part["pos"]
    s, c = math.sin(theta), math.cos(theta)
    return sorted(
        (side * (x + u * c + w * s), z - u * s + w * c)
        for u in (-hx, hx)
        for w in (-hz, hz)
    )


def test_every_t1_lane_has_a_portal_and_nothing_else_owns_those_parts():
    lanes = _t1_lanes()
    parts = _paired_island(xiangan_t1.ISLAND)
    assert len(lanes) == 23
    keys = {key for _, _, key in lanes}
    tags = (
        "hood",
        "hood_back",
        "plinth_0",
        "plinth_1",
        "cheek_plinth_0",
        "cheek_plinth_1",
        "shoulder",
    )
    assert {n for n in parts if n.startswith("intake_case_")} == {
        f"intake_case_{tag}_{key}" for tag in tags for key in keys
    }


@pytest.mark.parametrize("side", [-1, 1], ids=["west", "east"])
def test_t1_hood_geometry_holds_on_both_banks_and_odd_lanes(side):
    spec = xiangan_t1.ISLAND
    parts = _paired_island(spec)
    shelf = max(
        max(map(abs, _bounds(p)[0]))
        for n, p in parts.items()
        if n.startswith(("spine_deck_", "pier_cap_"))
    )
    wide = 2 * (0.4 + 0.11) * spec.bay_scale
    for n in range(len(spec.row(side))):  # odd n mirror the lane offset
        key = f"{hall_mod.SIDE[side]}_{n}"
        lane = parts[f"scale_{key}"]["pos"][1]
        hood = parts[f"intake_case_hood_{key}"]
        span = _bounds(hood)[1]
        assert _bounds(parts[f"intake_case_hood_back_{key}"])[1] == pytest.approx(
            span, abs=0.002
        )
        assert sum(span) / 2 == pytest.approx(lane, abs=0.002), key
        assert span[1] - span[0] == pytest.approx(wide, abs=0.003), key
        jambs = [_bounds(parts[f"belt_jamb_{j}_{key}"])[1] for j in (0, 1)]
        assert min(j[0] for j in jambs) - 0.002 <= span[0], key
        assert span[1] <= max(j[1] for j in jambs) + 0.002, key

        pts = _section(hood, side)
        # Sorted by radius, each end contains the lower then the upper corner.
        _, (inner_r, inner_z), (_, foot), (outer_r, outer_z) = pts
        assert outer_r == pytest.approx(spec.counter_face_m - 1.425, abs=0.003)
        assert (inner_z - outer_z) / (outer_r - inner_r) == pytest.approx(
            0.19 / 0.545, abs=0.01
        )
        assert foot == pytest.approx(
            _bounds(parts[f"belt_header_{key}"])[2][1], abs=0.003
        )
        assert inner_z == pytest.approx(1.66, abs=0.04), key
        assert min(r for r, _ in pts) > shelf + 0.1, key


@pytest.mark.parametrize("side", [-1, 1], ids=["west", "east"])
def test_t1_curtain_clears_rails_belt_and_ends_below_the_hood_skirt(side):
    spec = xiangan_t1.ISLAND
    parts = _paired_island(spec)
    for n in range(len(spec.row(side))):
        key = f"{hall_mod.SIDE[side]}_{n}"
        curtain = _bounds(parts[f"curtain_{key}"])
        rails = sorted(_bounds(parts[f"rail_{key}_{e}"])[1] for e in "we")
        assert rails[0][1] <= curtain[1][0] + 0.002, key  # clear of both side rails
        assert curtain[1][1] <= rails[1][0] + 0.002, key
        belt_top = _bounds(parts[f"scale_{key}"])[2][1]
        roller_top = max(
            parts[f"roller_{key}_{i}"]["pos"][2] + parts[f"roller_{key}_{i}"]["size"][0]
            for i in range(3)
        )
        assert max(belt_top, roller_top) < curtain[2][0] < 0.14, key
        for i in range(1, 8):
            assert (
                max(belt_top, roller_top)
                < _bounds(parts[f"flap_{i}_{key}"])[2][0]
                < 0.14
            )
        for j in (0, 1):  # jambs and cheeks stand on the floor through flush plinths
            for foot, body in (("plinth", "belt_jamb"), ("cheek_plinth", "belt_cheek")):
                low = _bounds(parts[f"intake_case_{foot}_{j}_{key}"])
                high = _bounds(parts[f"{body}_{j}_{key}"])
                assert low[2][0] == pytest.approx(0, abs=0.002), (foot, key)
                assert low[2][1] == pytest.approx(high[2][0], abs=0.002), (foot, key)
                for i in (0, 1):
                    assert low[i] == pytest.approx(high[i], abs=0.002), (foot, key)


def test_t1_unpaired_final_lane_has_a_symmetric_hood_and_shoulder_outside_the_lane():
    parts = _paired_island(xiangan_t1.ISLAND)
    hood = _bounds(parts["intake_case_hood_w_10"])[1]
    assert sum(hood) / 2 == pytest.approx(parts["scale_w_10"]["pos"][1], abs=0.001)
    shoulder = _bounds(parts["intake_case_shoulder_w_10"])[1]
    assert shoulder[1] <= hood[0] + 0.002 and shoulder[1] - shoulder[0] > 0.1


@pytest.mark.parametrize(
    "spec",
    [
        assets.CheckinIsland(),
        assets.CheckinIsland(service_fittings=True),
        dataclasses.replace(xiangan_t1.ISLAND, paired_intakes=False),
        dataclasses.replace(xiangan_t1.ISLAND, low_intake=False),
        dataclasses.replace(xiangan_t1.ISLAND, pier_pitch_m=None),
        dataclasses.replace(xiangan_t1.ISLAND, compact_bays=False, counter_pitch=2.2),
    ],
    ids=["standard", "generic", "unpaired", "not_low", "no_piers", "full_size"],
)
def test_portals_are_only_built_for_the_t1_paired_low_staggered_compact_island(spec):
    assert not [n for n in _paired_island(spec) if n.startswith("intake_case_")]


TAIL_PITCH_RAD = (
    0.188  # Estimated arc pitch, posts at j = -6..6 on the canopy_end_1 arc
)


def _rear(pose, letter="F", spec=None):
    hall = hall_mod.Hall()
    spec = spec or xiangan_t1.ISLAND
    assets.checkin_island(hall, 0, pose, spec, assets.IslandLooks(), letter)
    return {o["name"].removeprefix("island_0_"): o for o in hall.objects}


def _chord(part):
    h = math.radians(part["yaw_deg"])
    d = (math.cos(h) * part["size"][0], math.sin(h) * part["size"][0])
    m = part["pos"]
    return (m[0] - d[0], m[1] - d[1]), (m[0] + d[0], m[1] + d[1])


@pytest.mark.parametrize("heading", [0.0, 90.0, 37.0])
def test_t1_rear_glass_chords_follow_the_arch_and_meet_edge_to_edge(heading):
    r = _rear(assets.Pose(0, 0))["canopy_end_1"]["size"][0] - 0.157
    pose = assets.Pose(5.0, 3.0, 0.0, heading)
    parts, h = _rear(pose), math.radians(heading)
    cx, cy = parts["canopy_end_1"]["pos"][:2]

    def post(j):
        a, b = r * math.sin(j * TAIL_PITCH_RAD), r * math.cos(j * TAIL_PITCH_RAD)
        return (
            cx + a * math.cos(h) - b * math.sin(h),
            cy + a * math.sin(h) + b * math.cos(h),
        )

    glass = [parts[f"tail_glass_{k}"] for k in range(12)]
    for k, g in enumerate(glass):
        j, (p, q) = k - 6, _chord(g)
        ends = sorted([p, q]), sorted([post(j), post(j + 1)])
        for got, want in zip(*ends, strict=True):
            assert got == pytest.approx(want, abs=0.006), (k, got)
        assert g["class"] == "partition"
        bottom = g["pos"][2] - g["size"][2]
        assert bottom == pytest.approx(2.514 if j == -1 else 0.009, abs=0.002), k
    for a, b in itertools.pairwise(glass):
        assert min(math.dist(u, v) for u in _chord(a) for v in _chord(b)) < 0.006


def test_t1_rear_door_is_a_clear_opening_under_the_transom():
    parts = _rear(assets.Pose(0, 0))
    door = parts["tail_glass_5"]
    assert 2 * door["size"][0] >= 0.9  # a door leaf fits the chord
    assert door["pos"][2] - door["size"][2] >= 2.1  # nothing hangs in the way
    assert all(
        parts[f"tail_glass_{k}"]["size"][0] == pytest.approx(door["size"][0], abs=0.003)
        for k in range(12)
    )


@pytest.mark.parametrize("letter", ["F", "A"])
def test_t1_rear_fittings_are_trimmed_inside_the_arch_without_moving_the_front(letter):
    old = dataclasses.replace(xiangan_t1.ISLAND, glazed_tail=False)
    new, was = _rear(assets.Pose(0, 0), letter), _rear(assets.Pose(0, 0), letter, old)
    cap, r = new["canopy_end_1"], new["canopy_end_1"]["size"][0] - 0.157
    rear = max(
        p["pos"][1] + p["size"][1] for n, p in new.items() if n.startswith("worktop_")
    )
    for name in ("belt", "backboard", "bulkhead_e", "bulkhead_w"):
        part = new[name]
        reach = abs(part["pos"][0] - cap["pos"][0]) + part["size"][0]
        limit = min(
            cap["pos"][1] + (r**2 - reach**2) ** 0.5 - 0.224,
            cap["pos"][1] + 0.414 if letter == "F" else rear + 0.41,
        )
        assert part["pos"][1] + part["size"][1] <= limit + 0.002, name
        assert part["pos"][1] - part["size"][1] == pytest.approx(
            was[name]["pos"][1] - was[name]["size"][1], abs=0.002
        ), name


@pytest.mark.parametrize(
    "spec",
    [assets.CheckinIsland(), dataclasses.replace(xiangan_t1.ISLAND, glazed_tail=False)],
    ids=["generic", "t1_unglazed"],
)
def test_islands_without_glazed_tail_have_no_rear_glass(spec):
    assert not assets.CheckinIsland().glazed_tail
    assert not [n for n in _paired_island(spec) if n.startswith("tail_glass_")]


EXTENSION_M = 3.2
SHOULDER_NAMES = {
    f"tail_{kind}_{side}"
    for kind in ("flat", "toe", "slope", "side")
    for side in ("e", "w")
}


def _extended(extension, **changes):
    ring = dataclasses.replace(xiangan_t1.ISLAND.ring, tail_extension_m=extension)
    return dataclasses.replace(xiangan_t1.ISLAND, ring=ring, **changes)


def _axes(part):
    """World directions of the box's local x, y and z (Rz @ Ry @ Rx)."""
    euler = part.get("euler_deg") or (0.0, 0.0, part.get("yaw_deg", 0.0))
    roll, pitch, yaw = (math.radians(a) for a in euler)
    cx, sx, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)
    return [
        (cz * cy, sz * cy, -sy),
        (cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx),
        (cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx),
    ]


def _extent(part, axis):
    """Min and max world coordinate (0 x, 1 y, 2 z) of a possibly rotated box."""
    if part["shape"] == "cylinder":
        half = part["size"][int(axis == 2)]
        return part["pos"][axis] - half, part["pos"][axis] + half
    reach = sum(
        abs(a[axis]) * h for a, h in zip(_axes(part), part["size"], strict=True)
    )
    return part["pos"][axis] - reach, part["pos"][axis] + reach


def _top_z(part, y):
    """Height of the upper face's plane at world y, from its normal."""
    thin = min(range(3), key=lambda i: part["size"][i])
    n = _axes(part)[thin]
    n = n if n[2] > 0 else tuple(-v for v in n)
    assert n[2] > 0.5, part["name"]  # a roof-like face, not a wall
    return part["pos"][2] + (part["size"][thin] - n[1] * (y - part["pos"][1])) / n[2]


def test_t1_tail_extension_moves_only_the_rear_arc_and_adds_the_shoulder_pieces():
    zero, spec = _extended(0.0), _extended(EXTENSION_M)
    assert spec.ring_ends()[:2] == zero.ring_ends()[:2]
    assert spec.ring_ends()[2] == pytest.approx(zero.ring_ends()[2] + EXTENSION_M)
    was, now = _rear(assets.Pose(0, 0), spec=zero), _rear(assets.Pose(0, 0), spec=spec)
    assert not SHOULDER_NAMES & was.keys()
    assert SHOULDER_NAMES <= now.keys() - was.keys()
    assert all(f"tail_fill_{side}_{i}" in now for side in ("e", "w") for i in range(6))
    # The arc shifts rigidly; the desks, their worktops and the weighing equipment
    # keep their positions.
    arc = {"canopy_end_1"} | {f"tail_glass_{k}" for k in range(12)}
    for name in arc:
        assert now[name]["pos"][0] == pytest.approx(was[name]["pos"][0]), name
        assert now[name]["pos"][1] == pytest.approx(was[name]["pos"][1] + EXTENSION_M)
        assert now[name]["pos"][2] == pytest.approx(was[name]["pos"][2]), name
        assert now[name]["size"] == pytest.approx(was[name]["size"]), name
    desks = [n for n in was if n.startswith(("worktop_", "scale_", "intake_case_"))]
    assert any(n.startswith("worktop_") for n in desks)
    for name in desks:
        assert now[name]["pos"] == pytest.approx(was[name]["pos"]), name
        assert now[name]["size"] == pytest.approx(was[name]["size"]), name


def test_t1_tail_shoulder_is_continuous_from_the_worktops_to_the_arc_nose():
    spec = _extended(EXTENSION_M)
    parts = _rear(assets.Pose(0, 0), spec=spec)
    cap = parts["canopy_end_1"]
    nose = cap["pos"][1] + (cap["size"][0] - 0.157) * math.cos(6 * TAIL_PITCH_RAD)
    start = (
        max(
            p["pos"][1] + p["size"][1]
            for n, p in parts.items()
            if n.startswith("worktop_")
        )
        + 0.38
    )
    knee = nose - 2.55
    assert nose == pytest.approx(
        spec.ring_ends()[2] + (cap["size"][0] - 0.157) * math.cos(6 * TAIL_PITCH_RAD)
    )
    for side in ("e", "w"):
        flat, toe = parts[f"tail_flat_{side}"], parts[f"tail_toe_{side}"]
        slope, glass = parts[f"tail_slope_{side}"], parts[f"tail_side_{side}"]
        assert _bounds(flat)[1] == pytest.approx((start, knee), abs=0.002)
        assert _bounds(toe)[1] == pytest.approx((knee, nose), abs=0.002)
        assert not any(flat.get("euler_deg") or (0,))  # level
        # One width and one centreline for every piece of the shoulder.
        for piece in (flat, toe, slope):
            low, high = _extent(piece, 0)
            assert high - low == pytest.approx(2.85, abs=0.002), piece["name"]
            assert (low + high) / 2 == pytest.approx(flat["pos"][0], abs=0.002)
        assert flat["pos"][0] == pytest.approx(toe["pos"][0], abs=0.002)
        # The level flat and the sloping piece meet at the knee; the slope's
        # upper face runs 1.071 -> 0.235 m over the last 2.55 m, 0.04 m thick.
        assert min(slope["size"]) == pytest.approx(0.02, abs=0.001)
        assert _top_z(slope, knee) == pytest.approx(1.071, abs=0.005)
        assert _top_z(slope, nose) == pytest.approx(0.235, abs=0.005)
        assert slope["pos"][1] == pytest.approx((knee + nose) / 2, abs=0.01)
        # The glass spans both pieces, from the start to the nose.
        assert _extent(glass, 1) == pytest.approx((start, nose), abs=0.01)
    east, west = parts["tail_flat_e"]["pos"][0], parts["tail_flat_w"]["pos"][0]
    assert east > 0 > west
    assert east == pytest.approx(-west)
    # Posts and piers stop before the shoulder starts.
    posts = [p for n, p in parts.items() if n.startswith(("post_", "pier"))]
    assert posts
    for part in posts:
        assert _extent(part, 1)[1] <= start + 0.002, part["name"]


@pytest.mark.parametrize(
    "extension,changes",
    [
        (0.0, {}),
        (EXTENSION_M, {"glazed_tail": False}),
        (EXTENSION_M, {"paired_intakes": False}),
        (EXTENSION_M, {"compact_bays": False, "counter_pitch": 2.2}),
    ],
    ids=["zero", "unglazed", "unpaired", "full_size"],
)
def test_only_the_t1_compact_paired_glazed_extension_gets_shoulder_pieces(
    extension, changes
):
    spec = _extended(extension, **changes)
    assert not SHOULDER_NAMES & _paired_island(spec).keys()
