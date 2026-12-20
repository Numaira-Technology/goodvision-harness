"""Consumers look layout parts up by name: every such name must exist.

studio_f, the shared T1 geometry and the WebGL viewer find parts of the
recorded hall by literal name or prefix. Nothing else ties those strings to
the layout, and Blender is not available in CI, so a rename in an asset
would only fail in a render. This reads the names out of the source and
checks them against the names Xiang'an T1 produces. No Blender, no USD.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
scenario = importlib.import_module("scenario")
t1 = importlib.import_module("layouts.xiangan_t1")

# Fixtures an operating state can add; without them their names never occur.
EVERY_OPTION = {
    "bridge_garden_seed": 1,
    "bridge_barriers": [dict(x_m=-8, setback_m=4, yaw_deg=90, count=2)],
}
# A part name: lower snake case. Blender object names ("Head pier") are not.
PART = re.compile(r"[a-z][a-z0-9_]*")
PYTHON = sorted(p.name for p in TOOL.glob("*.py"))
SCRIPTS = ("xiangan_web/terminal.js",)


@pytest.fixture(scope="module")
def names(tmp_path_factory) -> set[str]:
    out = tmp_path_factory.mktemp("t1-names")
    profile = out / "every-option.json"
    profile.write_text(json.dumps(EVERY_OPTION), encoding="utf-8")
    found = set()
    for state in (None, profile):
        scenario.generate(
            out, 0, t1.SCENE, max_seconds=5.0, events=(), t1_profile=state
        )
        layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
        found |= {obj["name"] for obj in layout["objects"]}
    return found


def _pattern(node: ast.expr) -> str | None:
    """A regex for a literal or f-string name; None for anything computed."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return re.escape(node.value)
    if isinstance(node, ast.JoinedStr):
        return "".join(
            re.escape(v.value) if isinstance(v, ast.Constant) else ".+"
            for v in node.values
        )
    return None


def references(source: str) -> tuple[dict[str, int], dict[str, int]]:
    """Exact names (parts["x"], by_name["x"]) and prefixes
    (name.startswith("x")) in a module, each with its first line."""
    exact, prefixes = {}, {}
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("parts", "by_name")
        ):
            found = [(_pattern(node.slice), exact)]
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "startswith"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "name"
            and node.args
        ):
            first = node.args[0]
            options = first.elts if isinstance(first, ast.Tuple) else [first]
            found = [(_pattern(option), prefixes) for option in options]
        else:
            continue
        for pattern, group in found:
            if pattern and PART.match(pattern):
                group.setdefault(pattern, node.lineno)
    return exact, prefixes


def _missing(path: str, exact: dict, prefixes: dict, names: set[str]) -> list[str]:
    gone = [
        f"{path}:{line}: no part is named {pattern!r}"
        for pattern, line in exact.items()
        if not any(re.fullmatch(pattern, name) for name in names)
    ]
    gone += [
        f"{path}:{line}: no part name starts with {pattern!r}"
        for pattern, line in prefixes.items()
        if not any(re.match(pattern, name) for name in names)
    ]
    return gone


FIX = (
    "\nThe layout no longer produces these parts. Rename the reference to match "
    "the asset, or, if an operating state adds the part, turn that option on "
    "in EVERY_OPTION."
)


@pytest.mark.parametrize("module", PYTHON)
def test_python_consumers_name_parts_the_layout_produces(module, names):
    source = (TOOL / module).read_text(encoding="utf-8")
    gone = _missing(module, *references(source), names)
    assert not gone, "\n".join(gone) + FIX


@pytest.mark.parametrize("script", SCRIPTS)
def test_viewer_names_parts_the_layout_produces(script, names):
    exact, prefixes, suffixes = {}, {}, {}
    lines = (TOOL / script).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        for kind, group in (
            (r"\.name\.startsWith\(", prefixes),
            (r"\.name\.endsWith\(", suffixes),
            (r"\.name\s*===?\s*", exact),
        ):
            for name in re.findall(kind + r"""['"]([a-z0-9_]+)['"]""", line):
                group.setdefault(re.escape(name), number)
    assert exact and prefixes, f"{script}: the patterns above no longer match it"
    gone = _missing(script, exact, prefixes, names)
    gone += [
        f"{script}:{line}: no part name ends with {pattern!r}"
        for pattern, line in suffixes.items()
        if not any(re.search(pattern + "$", name) for name in names)
    ]
    assert not gone, "\n".join(gone) + FIX


def test_the_check_reads_every_form_it_claims_to():
    exact, prefixes = references(
        'a = parts["island_0_lamp_0"]\n'
        'b = by_name[f"island_{k}_desk_{side}_0"]\n'
        'c = [n for name in parts if name.startswith(("garden_", f"lift_{k}_"))]\n'
        'd = objs["Head pier"], name.startswith("Head pier"), key.startswith("oak")\n'
    )
    assert set(exact) == {"island_0_lamp_0", "island_.+_desk_.+_0"}
    assert set(prefixes) == {"garden_", "lift_.+_"}
    assert _missing("x.py", {"missing_part": 3}, {"no_such_": 4}, {"floor"}) == [
        "x.py:3: no part is named 'missing_part'",
        "x.py:4: no part name starts with 'no_such_'",
    ]


def test_studio_f_is_actually_covered(names):
    exact, prefixes = references((TOOL / "studio_f.py").read_text(encoding="utf-8"))
    assert len(exact) >= 30 and len(prefixes) >= 80
