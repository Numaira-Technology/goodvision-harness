"""Modular assets: built once in their own frame, placed where and facing
where the layout says, each part with a declared semantic class."""

from __future__ import annotations

import dataclasses
import importlib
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
    reach = hall_mod.COUNTER_FACE_M + spec.queue_depth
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
