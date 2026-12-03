import json
import subprocess
from pathlib import Path

import pytest

from tools import pr_guard


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "guard@example.invalid")
    _git(repo, "config", "user.name", "guard")
    _git(repo, "config", "commit.gpgsign", "false")
    return repo


def _write(repo: Path, files: dict[str, str | None]) -> None:
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _commit(repo: Path, files: dict[str, str | None], message: str) -> str:
    _write(repo, files)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD").strip()


def _findings(repo, base, head="HEAD"):
    return pr_guard.run(repo, base, head)


TESTS_THREE = "def test_a():\n    pass\n\ndef test_b():\n    pass\n\nasync def test_c():\n    pass\n"
DOC = "".join(f"line {i}\n" for i in range(40))
QUEUE_OLD = "def drop(q, item):\n    q.remove(item)\n"
QUEUE_SWALLOW = (
    "def drop(q, item):\n"
    "    try:\n"
    "        q.remove(item)\n"
    "    except ValueError:\n"
    "        pass\n"
)


def _base(repo):
    return _commit(
        repo,
        {
            "tests/test_queue.py": TESTS_THREE,
            "tests/test_other.py": TESTS_THREE,
            "docs/guide.md": DOC,
            "README.md": DOC,
            "service/queue.py": QUEUE_OLD,
            "service/legacy.py": QUEUE_SWALLOW,
        },
        "base",
    )


def test_clean_change_reports_nothing(repo):
    base = _base(repo)
    _commit(
        repo,
        {
            "service/queue.py": QUEUE_OLD + "\ndef size(q):\n    return len(q)\n",
            "tests/test_queue.py": TESTS_THREE + "\ndef test_d():\n    pass\n",
            "docs/guide.md": DOC + "one more line\n",
        },
        "clean",
    )
    assert _findings(repo, base) == []
    assert "No tests removed" in pr_guard.render([])


def test_deleted_test_file_and_fewer_tests_are_flagged(repo):
    base = _base(repo)
    _commit(
        repo,
        {"tests/test_other.py": None, "tests/test_queue.py": "def test_a():\n    pass\n"},
        "drop tests",
    )
    found = {(f.path, f.detail) for f in _findings(repo, base) if f.rule == "tests"}
    assert ("tests/test_other.py", "test file deleted (3 test functions)") in found
    assert ("tests/test_queue.py", "test functions 3 -> 1 (-2)") in found


def test_test_file_moved_out_of_tests_is_flagged(repo):
    base = _base(repo)
    _git(repo, "mv", "tests/test_other.py", "attic.py")
    _git(repo, "commit", "-q", "-m", "move")
    found = [f for f in _findings(repo, base) if f.rule == "tests"]
    assert [f.path for f in found] == ["tests/test_other.py"]


def test_doc_deleted_or_rewritten_is_flagged(repo):
    base = _base(repo)
    rewritten = "".join(f"new {i}\n" for i in range(5))
    _commit(repo, {"docs/guide.md": None, "README.md": rewritten}, "docs")
    found = {f.path: f.detail for f in _findings(repo, base) if f.rule == "docs"}
    assert found["docs/guide.md"] == "doc deleted (40 lines)"
    assert "40 of 40 existing lines removed" in found["README.md"]


def test_small_doc_edit_and_non_root_markdown_are_ignored(repo):
    base = _base(repo)
    _commit(
        repo,
        {
            "README.md": DOC.replace("line 3\n", "line three\n"),
            "service/NOTES.md": "".join(f"x{i}\n" for i in range(400)),
        },
        "small",
    )
    assert [f for f in _findings(repo, base) if f.rule == "docs"] == []


def test_new_swallowed_error_is_flagged_but_old_one_is_not(repo):
    base = _base(repo)
    _commit(repo, {"service/queue.py": QUEUE_SWALLOW}, "swallow")
    found = [f for f in _findings(repo, base) if f.rule == "errors"]
    assert [(f.path, f.line) for f in found] == [("service/queue.py", 4)]
    assert "except ValueError" in found[0].detail
    # service/legacy.py has the same pattern but was not touched.


def test_bare_except_ellipsis_and_ignore_comment_are_flagged(repo):
    base = _base(repo)
    source = (
        "def a():\n"
        "    try:\n"
        "        run()\n"
        "    except:\n"
        "        log()\n"
        "\n"
        "def b():\n"
        "    try:\n"
        "        run()\n"
        "    except (OSError, ValueError):\n"
        "        ...\n"
        "\n"
        "def c():\n"
        "    run()  # if this fails, just ignore it\n"
        "    x = 1  # type: ignore[assignment]\n"
    )
    _commit(repo, {"service/new.py": source}, "new")
    found = [(f.line, f.detail) for f in _findings(repo, base) if f.rule == "errors"]
    assert found == [
        (4, "bare except: catches everything, including KeyboardInterrupt"),
        (10, "except (OSError, ValueError): error silently ignored (body is only pass/...)"),
        (14, "comment says to ignore an error"),
    ]


def test_ignore_text_inside_a_string_is_not_a_comment(repo):
    base = _base(repo)
    _commit(repo, {"service/text.py": 'HELP = "# if this fails, just ignore it"\n'}, "string")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []


def test_evidence_scripts_under_docs_are_not_checked_for_swallowed_errors(repo):
    base = _base(repo)
    _commit(repo, {"docs/evidence/start_run.py": QUEUE_SWALLOW}, "evidence")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []


def test_allow_marker_silences_a_deliberate_ignore(repo):
    base = _base(repo)
    source = QUEUE_SWALLOW.replace(
        "except ValueError:", "except ValueError:  # pr-guard: allow item may already be gone"
    )
    _commit(repo, {"service/queue.py": source}, "allowed")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []


def test_old_swallow_counts_only_when_its_except_lines_change(repo):
    base = _base(repo)
    _commit(repo, {"service/legacy.py": QUEUE_SWALLOW.replace("q.remove(item)", "q.discard(item)")}, "try body")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []
    _commit(repo, {"service/legacy.py": QUEUE_SWALLOW.replace("ValueError", "LookupError")}, "handler")
    found = [f for f in _findings(repo, base) if f.rule == "errors"]
    assert [(f.path, f.line) for f in found] == [("service/legacy.py", 4)]


def test_only_changes_since_merge_base_count(repo):
    base = _base(repo)
    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, {"service/feature.py": "x = 1\n"}, "feature")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, {"tests/test_other.py": None}, "main moves on")
    found = pr_guard.run(repo, "main", "feature")
    assert found == []
    assert base


def test_cli_writes_report_and_json(repo, tmp_path, monkeypatch):
    base = _base(repo)
    _commit(repo, {"tests/test_other.py": None}, "drop")
    monkeypatch.chdir(repo)
    md, js = tmp_path / "r.md", tmp_path / "r.json"
    assert pr_guard.main(["--base", base, "--markdown", str(md), "--json", str(js),
                          "--repo-url", "https://github.com/o/r"]) == 0
    report = md.read_text(encoding="utf-8")
    assert report.startswith(pr_guard.MARKER)
    assert "**Tests removed** (1)" in report
    assert "](https://github.com/o/r/blob/" in report
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["flagged"] is True
    assert data["findings"][0]["rule"] == "tests"
