"""The style check's scope and its two ways of failing."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_sim_style as style  # noqa: E402


@pytest.mark.parametrize(
    ("path", "checked"),
    [
        ("tools/mujoco/xiangan_cad.py", True),
        ("tools/mujoco/airport_mvp/assets/checkin.py", True),
        ("tests/test_mujoco_terminal.py", True),
        ("tests/mujoco_pipeline_stub.py", True),
        ("tools/mujoco/airport_mvp/xiangan_web/terminal.js", False),
        ("tools/check_repo_hygiene.py", False),
        ("tests/test_vlm_monitor.py", False),
        ("src/goodvision_harness/service.py", False),
    ],
)
def test_scope(path, checked):
    assert style.in_scope(path) is checked


def test_every_scope_pattern_matches_tracked_files():
    tracked = style.targets(staged=False)
    for pattern in style.SCOPE:
        assert any(style.fnmatch.fnmatchcase(name, pattern) for name in tracked), (
            f"{pattern} matches nothing: the check would pass without looking"
        )


@pytest.mark.skipif(not importlib.util.find_spec("ruff"), reason="needs ruff")
def test_a_rebound_import_used_as_a_decorator_is_reported(tmp_path):
    # studio_f.py once shipped this: the decorator raised TypeError on load.
    bad = tmp_path / "bad.py"
    bad.write_text(
        "from functools import cache\n\ncache = {}\n\n\n@cache\ndef f():\n    pass\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        [*style.ruff(), "check", "--config", str(ROOT / "pyproject.toml"), str(bad)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert done.returncode == 1 and "F811" in done.stdout
