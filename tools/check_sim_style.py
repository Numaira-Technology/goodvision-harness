"""Lint and format-check the simulation tools with the pinned ruff.

    python tools/check_sim_style.py            # everything in SCOPE (CI)
    python tools/check_sim_style.py --staged   # staged files only (pre-commit)

SCOPE is a ratchet: only paths that already pass are listed, so a new
finding is always the change's own. The rest of the repository does not pass
yet (437 files unformatted on 2026-12-18). Add a directory here once it does.
"""

from __future__ import annotations

import argparse
import fnmatch
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# fnmatch patterns: unlike a shell's, * also crosses "/", so the first one
# covers every depth under tools/mujoco.
SCOPE = (
    "tools/mujoco/*.py",
    "tests/test_mujoco_*.py",
    "tests/mujoco_*.py",
    "tools/check_sim_style.py",
    "tests/test_check_sim_style.py",
)


def in_scope(path: str) -> bool:
    """path: repository-relative, with forward slashes."""
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in SCOPE)


def _git(*args: str) -> list[str]:
    done = subprocess.run(
        ["git", *args, "-z"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    return [name for name in done.stdout.split("\0") if name]


def targets(staged: bool) -> list[str]:
    if staged:
        names = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR")
    else:
        names = _git("ls-files")
    return sorted(name for name in names if in_scope(name))


def ruff() -> list[str] | None:
    if importlib.util.find_spec("ruff"):
        return [sys.executable, "-m", "ruff"]
    found = shutil.which("ruff")
    return [found] if found else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    files = targets(args.staged)
    if not files:
        if args.staged:
            return 0
        print(f"No tracked file matches {SCOPE}; fix SCOPE in {__file__}")
        return 2
    command = ruff()
    if command is None:
        print('ruff is not installed. Install it with: python -m pip install ".[dev]"')
        # A missing tool must not block a local commit. CI installs it.
        return 0 if args.staged else 2
    failed = False
    for step, fix in (
        (["check"], ["check", "--fix"]),
        (["format", "--check"], ["format"]),
    ):
        if subprocess.run([*command, *step, *files], cwd=ROOT).returncode:
            failed = True
            where = files if args.staged else ["tools/mujoco", *SCOPE[1:]]
            print(f"\nFix with: ruff {' '.join([*fix, *where])}\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
