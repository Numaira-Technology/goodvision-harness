"""The scripts around the repaint: the page shows the passengers who are painted, and
a download has no gap between its ranges."""

import importlib.util
import re
from pathlib import Path

RUN = Path(__file__).parents[1] / "tools/mujoco/airport_mvp/repaint_run"


def load(name):
    spec = importlib.util.spec_from_file_location(f"run_{name}", RUN / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def steps():
    text = (RUN / "six.sh").read_text(encoding="utf-8")
    return [
        line.split()[1:] for line in text.splitlines() if re.match(r"step \d", line)
    ]


def test_every_passenger_goes_over_the_one_before():
    order = [step[1] for step in steps()]
    before = [step[7] for step in steps() if len(step) > 7]
    assert before == [f"done-{name}" for name in order[:-1]]
    assert sorted(int(step[0]) for step in steps()) == [1, 2, 3, 4, 5, 6]


def test_the_page_shows_every_painted_passenger():
    page = (RUN / "page/index.html").read_text(encoding="utf-8")
    shown = re.findall(r"media/light-(\w+)\.mp4", page)
    assert sorted(shown) == sorted(step[1] for step in steps())


def test_ranges_cover_a_file_once():
    parts = load("weights").ranges(1000, step=300)
    assert parts == [(0, 299), (300, 599), (600, 899), (900, 999)]
