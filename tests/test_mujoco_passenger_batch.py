"""Sending travellers to another machine: its command, tried in a local shell."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools/mujoco/airport_mvp"))
import passenger_batch as batch


@pytest.fixture
def machine(tmp_path):
    """A folder laid out like the other machine, with stand-ins that only copy names."""
    blender = tmp_path / "census/roots/blender/bin/blender"
    blender.parent.mkdir(parents=True)
    run = tmp_path / "drape/run-1"
    run.mkdir(parents=True)
    # run.sh CODE REGISTER ID KIT OUT ... ; traveller 13 cannot be posed
    (tmp_path / "census/run.sh").write_text(
        '#!/bin/sh\n[ "$3" = 13 ] && { echo no such pose; exit 1; }\n'
        'echo "$3 $*" > "$5"\n'
    )
    # blender ... -- IN OUT
    blender.write_text(
        '#!/bin/sh\nwhile [ "$1" != -- ]; do shift; done\ncp "$2" "$3"\n'
    )
    for tool in (tmp_path / "census/run.sh", blender):
        tool.chmod(0o755)
    return tmp_path, run


def go(machine, ids):
    root, run = machine
    line = batch.script(str(root), str(run), ids, 2.5, 4)
    return subprocess.run(["sh", "-c", line], capture_output=True, text=True).stdout


def test_everyone_gets_a_result_of_their_own(machine):
    go(machine, ["7", "8", "9"])
    run = machine[1]
    assert batch.missing(run, ["7", "8", "9"]) == []
    assert (run / "d8.npz").read_text().split()[0] == "8"
    assert "--seconds 2.5" in (run / "d8.npz").read_text()
    assert not list(run.glob("p*.npz"))


def test_one_who_fails_is_named_and_does_not_stop_the_others(machine):
    said = go(machine, ["7", "13", "9"])
    assert "13 failed" in said and "no such pose" in said
    assert batch.missing(machine[1], ["7", "13", "9"]) == ["13"]


def test_a_single_frame_is_asked_of_the_solver():
    line = batch.script("root", "run", ["7"], 2.5, 4, still=48)
    assert "d$1.npz 48 >>" in line
    assert "d$1.npz >>" in batch.script("root", "run", ["7"], 2.5, 4)


def test_with_ways_only_the_garments_come_back():
    line = batch.script("root", "run", ["7"], 2.5, 4, ways=True)
    assert "--ways ways.json" in line and "--seconds" not in line
    assert "d$1.npz cloth >>" in line
