"""Every case is rolled by a real character and must fail once it is spoiled."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(SOURCE))

import luggage_spec  # noqa: E402
import passenger_luggage  # noqa: E402
import passenger_tow  # noqa: E402
import tow_motion as tow  # noqa: E402

CASES = ["hard20-ivory", "hard24-navy", "hard24+backpack", "trunk28", "soft20-grey"]
BLENDER = os.environ.get("BLENDER")
READY = BLENDER and all(os.environ.get(k) for k in ("LUGGAGE", "F_TOW", "ROCKETBOX"))


def test_names_colours_and_a_bag_are_parsed():
    assert luggage_spec.parse("hard24-navy+backpack") == [
        ("hard24", "navy"),
        ("backpack", "navy"),
    ]
    assert luggage_spec.parse("hard20") == [("hard20", "grey")]


@pytest.mark.parametrize(
    "text", ["hard21", "hard20-pink", "backpack", "hard24+hard20", "soft20-navy"]
)
def test_unknown_luggage_is_rejected(text):
    with pytest.raises(ValueError):
        luggage_spec.parse(text)


@pytest.mark.parametrize("name", [n for n, s in luggage_spec.SPECS.items() if s.wheel])
def test_the_handle_locks_at_one_of_its_stops(name):
    spec = luggage_spec.SPECS[name]
    for elbow in np.arange(0.85, 1.25, 0.05):
        reach = passenger_luggage.handle_for(name, elbow)
        assert reach in luggage_spec.STOPS
        assert spec.size[2] + 0.1 < reach <= max(spec.reach, 1.02)


def test_a_castor_trails_behind_wherever_it_is_led():
    angle = np.linspace(0, math.pi / 2, 200)
    lead = np.column_stack([np.sin(angle), 1 - np.cos(angle)])
    # It starts the wrong way round, as after the case was pushed back.
    way = math.atan2(1, 0)
    axle, yaw, rolled = tow.trailer(lead, 0.013, way + 2.5, parts=16)
    step = np.diff(lead, axis=0)
    ahead = tow.ahead_of(yaw)[1:]
    cosine = (step * ahead).sum(1) / np.linalg.norm(step, axis=1)
    assert cosine[20:].min() > math.cos(math.radians(2))
    assert np.allclose(np.linalg.norm(lead - axle, axis=1), 0.013)
    assert rolled[-1] == pytest.approx(math.pi / 2, abs=0.05)


def test_a_castor_solved_in_long_steps_swings():
    lead = np.column_stack([np.linspace(0, 1, 40), np.linspace(0, 1, 40) ** 2 / 4])
    way = math.atan2(1, 0)
    fine = tow.trailer(lead, 0.013, way, parts=16)[1]
    coarse = tow.trailer(lead, 0.013, way)[1]
    assert np.abs(np.diff(fine)).max() < math.radians(2)
    assert np.abs(coarse - fine).max() > math.radians(5)


def test_a_touched_bar_is_not_a_held_one():
    case = tow.Case(0, 1, bar=(0.034, 0.022, 0.2))
    around = np.radians(np.arange(0, 360, 5))
    ring = np.column_stack(
        [0.025 * np.cos(around), 0 * around, 1 + 0.019 * np.sin(around)]
    )
    hook = ring[(around < math.radians(230))]
    frame, axle = np.eye(3), np.zeros(3)
    assert tow.bar_open(ring, frame, axle, case) < 15
    assert 100 < tow.bar_open(hook, frame, axle, case) < 180
    assert tow.bar_open(ring[:3], frame, axle, case) > 330
    assert tow.bar_open(np.add(ring, (0, 0.3, 0)), frame, axle, case) == 360


def rolled_wheels(slide=1.0, off=0.0):
    way = np.arange(20) * 0.07
    states = np.zeros((20, 4, 6))
    states[..., 0] = way[:, None]
    states[..., 2], states[..., 3] = math.cos(off), math.sin(off)
    states[..., 4], states[..., 5] = slide * way[:, None] / 0.03, 0.03
    return passenger_tow.rolling(states)


def test_rolling_tells_a_slipping_wheel_from_a_crooked_one():
    fine, slipping, crooked = (
        rolled_wheels(),
        rolled_wheels(slide=0.9),
        rolled_wheels(off=0.2),
    )
    assert fine["wheel_slip"] < 0.01 and fine["wheel_off_deg"] < 0.01
    assert slipping["wheel_slip"] == pytest.approx(7, abs=0.1)
    assert crooked["wheel_off_deg"] == pytest.approx(11.5, abs=0.1)


SPOIL = """
import copy, json, sys
sys.path.insert(0, {source!r})
import bpy, numpy as np
import passenger_tow as pt, tow_motion as tow

bpy.ops.wm.read_factory_settings(use_empty=True)
actor = pt.Actor({actor!r})
brought = pt.bring(actor, {case!r})
luggage = brought.load()
clips = np.load(pt.WORK / "clips.npz")
good = pt.plan(actor, {actor!r}, "straight", clips, brought.case)
ahead, left, _ = np.moveaxis(tow.case_turn(good["heading"], 0 * good["heading"]), -1, 0)


def spoiled(how):
    take = copy.deepcopy(good)
    if how == "sliding":
        take["rolled"] = take["rolled"] * 0.8
    elif how == "crooked":
        key = "castor" if "castor" in take else "case_yaw"
        take[key] = take[key] + 0.15
    elif how == "let go":
        # A finger tip still touches the bar of a case on castors.
        away = 0.06 if brought.case.upright else -0.06
        take["axle"] = take["axle"] + away * ahead
    elif how == "in the legs":
        # A towed case follows behind the legs and has to catch up with them.
        catch_up = 0 if brought.case.upright else 0.3
        take["axle"] = take["axle"] + 0.22 * left + catch_up * ahead
    elif how == "floating":
        take["axle"] = take["axle"] + (0, 0, 0.004)
    elif how == "sunk":
        take["axle"] = take["axle"] - (0, 0, 0.004)
    return take


for how in {hows!r}:
    figures, crossing = pt.measure(actor, luggage, spoiled(how), every=8)
    print("SPOILED", json.dumps([how, pt.verdict(figures, crossing)]))
"""
WANTED = {
    "nothing": None,
    "sliding": "wheel_slip",
    "crooked": "wheel_off_deg",
    "let go": "bar_open_deg",
    "in the legs": "body crosses the case",
    "floating": "wheel_gap",
    "sunk": "wheel_gap",
}


@pytest.mark.skipif(not READY, reason="Set BLENDER, LUGGAGE, F_TOW and ROCKETBOX")
@pytest.mark.parametrize("actor", ["m01", "f01"])
@pytest.mark.parametrize("case", CASES)
def test_each_fault_of_each_case_is_named(actor, case):
    script = SPOIL.format(source=str(SOURCE), actor=actor, case=case, hows=[*WANTED])
    command = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"]
    done = subprocess.run(
        [*command, "--python-expr", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-1500:]
    lines = [x[8:] for x in done.stdout.splitlines() if x.startswith("SPOILED ")]
    found = dict(json.loads(x) for x in lines)
    assert found.pop("nothing") == []
    assert found.keys() == WANTED.keys() - {"nothing"}
    for how, faults in found.items():
        assert any(WANTED[how] in f for f in faults), (how, faults)


@pytest.mark.skipif(not BLENDER, reason="Set BLENDER")
def test_passengers_who_come_close_are_measured():
    script = f"""
import sys
sys.path.insert(0, {str(SOURCE)!r})
import numpy as np
import passenger_tow as pt
one = np.random.default_rng(0).random((500, 3))
gaps = [pt.apart([one, one + (1 + d, 0, 0), one + (0, 9, 0)]) for d in (0.05, 0.2, 3)]
print("GAPS", *gaps)
"""
    command = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"]
    done = subprocess.run(
        [*command, "--python-expr", script], capture_output=True, text=True, timeout=60
    )
    line = next(x for x in done.stdout.splitlines() if x.startswith("GAPS"))
    close, near, far = (float(v) for v in line.split()[1:])
    assert 0.05 <= close < 0.15
    assert 0.2 <= near < 0.3
    assert far == 0.5
