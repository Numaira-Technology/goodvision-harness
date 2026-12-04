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


TESTS_THREE = (
    "def test_a():\n    pass\n\ndef test_b():\n    pass\n\n"
    "async def test_c():\n    pass\n"
)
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
        {
            "tests/test_other.py": None,
            "tests/test_queue.py": "def test_a():\n    pass\n",
        },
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
        (
            10,
            "except (OSError, ValueError): error silently ignored "
            "(body is only pass/...)",
        ),
        (14, "comment says to ignore an error"),
    ]


def test_ignore_text_inside_a_string_is_not_a_comment(repo):
    base = _base(repo)
    _commit(
        repo,
        {"service/text.py": 'HELP = "# if this fails, just ignore it"\n'},
        "string",
    )
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []


def test_evidence_scripts_under_docs_are_not_checked_for_swallowed_errors(repo):
    base = _base(repo)
    _commit(repo, {"docs/evidence/start_run.py": QUEUE_SWALLOW}, "evidence")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []


def test_allow_marker_silences_a_deliberate_ignore(repo):
    base = _base(repo)
    source = QUEUE_SWALLOW.replace(
        "except ValueError:",
        "except ValueError:  # pr-guard: allow item may already be gone",
    )
    _commit(repo, {"service/queue.py": source}, "allowed")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []


def test_old_swallow_counts_only_when_its_except_lines_change(repo):
    base = _base(repo)
    _commit(
        repo,
        {
            "service/legacy.py": QUEUE_SWALLOW.replace(
                "q.remove(item)", "q.discard(item)"
            )
        },
        "try body",
    )
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []
    _commit(
        repo,
        {"service/legacy.py": QUEUE_SWALLOW.replace("ValueError", "LookupError")},
        "handler",
    )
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
    assert (
        pr_guard.main(
            [
                "--base",
                base,
                "--markdown",
                str(md),
                "--json",
                str(js),
                "--repo-url",
                "https://github.com/o/r",
            ]
        )
        == 0
    )
    report = md.read_text(encoding="utf-8")
    assert report.startswith(pr_guard.MARKER)
    assert "**Tests removed** (1)" in report
    assert "](https://github.com/o/r/blob/" in report
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["flagged"] is True
    assert data["findings"][0]["rule"] == "tests"


def test_named_test_moved_outside_configured_testpaths_is_flagged(repo):
    base = _base(repo)
    _git(repo, "mv", "tests/test_other.py", "test_other.py")
    _git(repo, "commit", "-q", "-m", "move outside testpaths")
    assert any("moved out of tests" in f.detail for f in _findings(repo, base))


def test_renamed_doc_counts_actual_edits(repo):
    original = "".join(f"original line {i:03d}\n" for i in range(400))
    base = _commit(repo, {"docs/guide.md": original}, "base")
    _git(repo, "mv", "docs/guide.md", "docs/new-guide.md")
    _write(repo, {"docs/new-guide.md": original + "extra\n" * 150})
    _git(repo, "commit", "-qam", "rename and expand")
    found = [f for f in _findings(repo, base) if f.rule == "docs"]
    assert [(f.path, f.detail) for f in found] == [
        ("docs/new-guide.md", "large rewrite: +150/-0 lines")
    ]


def test_pure_doc_rename_does_not_count_as_rewrite(repo):
    base = _base(repo)
    _git(repo, "mv", "docs/guide.md", "docs/new-guide.md")
    _git(repo, "commit", "-qam", "rename")
    assert [f for f in _findings(repo, base) if f.rule == "docs"] == []


def test_unicode_doc_numstat(repo):
    name = "docs/操作指南.md"
    base = _commit(repo, {name: DOC}, "base")
    _commit(repo, {name: "replacement\n"}, "rewrite")
    found = [f for f in _findings(repo, base) if f.rule == "docs"]
    assert len(found) == 1
    assert "40 of 40" in found[0].detail


def test_deleting_logging_to_leave_existing_pass_is_flagged(repo):
    logging = QUEUE_SWALLOW.replace("        pass", "        log()\n        pass")
    base = _commit(repo, {"service/queue.py": logging}, "base")
    _commit(repo, {"service/queue.py": QUEUE_SWALLOW}, "remove logging")
    assert any(f.rule == "errors" for f in _findings(repo, base))


def test_allow_marker_requires_reason(repo):
    base = _base(repo)
    source = QUEUE_SWALLOW.replace(
        "except ValueError:", "except ValueError:  # pr-guard: allow"
    )
    _commit(repo, {"service/queue.py": source}, "no reason")
    assert any(f.rule == "errors" for f in _findings(repo, base))


def test_render_escapes_text_and_encodes_link_paths():
    report = pr_guard.render(
        [pr_guard.Finding("docs", "docs/guide (new).md", None, "rewrite <guide>")],
        repo_url="https://github.com/o/r",
        head="a" * 40,
    )
    assert "docs/guide%20%28new%29.md" in report
    assert "&lt;guide&gt;" in report


def test_render_stays_within_comment_budget():
    findings = [
        pr_guard.Finding("docs", f"docs/{'x' * 600}/{i}.md", None, "rewrite")
        for i in range(100)
    ]
    assert (
        len(pr_guard.render(findings, repo_url="https://github.com/o/r", head="a" * 40))
        < 60000
    )


def _workflow():
    import yaml

    return yaml.load(
        (Path(__file__).parents[1] / ".github/workflows/pr-guard.yml").read_text(
            encoding="utf-8"
        ),
        Loader=yaml.BaseLoader,
    )


def test_workflow_is_summary_only_and_uses_default_branch_scanner():
    workflow = _workflow()
    assert set(workflow["on"]) == {"pull_request"}
    assert workflow["permissions"] == {}
    assert set(workflow["jobs"]) == {"guard"}
    guard = workflow["jobs"]["guard"]
    assert guard["permissions"] == {"contents": "read"}
    assert "outputs" not in guard
    checkout = guard["steps"][0]["with"]
    assert checkout["ref"] == "${{ github.event.repository.default_branch }}"
    assert checkout["persist-credentials"] == "false"
    prepare = next(s for s in guard["steps"] if s.get("id") == "prepare")
    scan = next(s for s in guard["steps"] if s.get("id") == "scan")
    assert "if [ ! -f tools/pr_guard.py ]" in prepare["run"]
    assert "refs/remotes/pr-guard/head" in prepare["run"]
    assert "refs/remotes/pr-guard/base" in prepare["run"]
    assert "GH_TOKEN" in prepare["env"]
    assert "GH_TOKEN" not in scan["env"]
    assert "${{ steps.prepare.outputs.ready == 'true' }}" == scan["if"]
    assert "python -I tools/pr_guard.py" in scan["run"]
    assert 'cat "$RUNNER_TEMP/pr-guard.md" >> "$GITHUB_STEP_SUMMARY"' in scan["run"]
    assert "GITHUB_OUTPUT" not in scan["run"]
    assert "continue-on-error" not in guard
    for step in guard["steps"]:
        assert "continue-on-error" not in step
        assert "secrets." not in json.dumps(step)
        assert "${{" not in step.get("run", "")


@pytest.mark.parametrize(
    "case",
    [
        "clean",
        "flagged",
        "stacked",
        "stale",
        "missing-script",
        "fetch-failure",
        "scan-failure",
    ],
)
def test_workflow_shell_with_local_git_objects(repo, tmp_path, case):
    import os
    import shutil
    import sys

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is not installed")
    default = _base(repo)
    if case != "missing-script":
        default = _commit(
            repo,
            {"tools/pr_guard.py": Path(pr_guard.__file__).read_text(encoding="utf-8")},
            "default branch scanner",
        )
    _git(repo, "checkout", "-qb", "feature")
    base = default
    if case == "stacked":
        base = _commit(repo, {"service/base.py": "BASE = True\n"}, "stacked base")
    files = (
        {"tests/test_other.py": None}
        if case == "flagged"
        else {"service/new.py": "VALUE = 1\n"}
    )
    head = _commit(repo, files, "PR change")
    _git(repo, "update-ref", "refs/pull/1/head", head)
    _git(repo, "checkout", "-q", "main")
    work = tmp_path / "work"
    _git(tmp_path, "clone", "-q", "--no-local", str(repo), str(work))
    assert _git(work, "rev-parse", "HEAD").strip() == default

    summary, output = tmp_path / "summary", tmp_path / "output"
    env = {
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(tmp_path / "missing")
        if case == "scan-failure"
        else str(tmp_path),
        "BASE_SHA": "f" * 40 if case == "fetch-failure" else base,
        "HEAD_SHA": "f" * 40 if case == "stale" else head,
        "PR": "1",
        "REPO_URL": "https://github.com/example/repo",
    }
    # The origin is a local fixture; no credentials, network or PR code execution.
    steps = _workflow()["jobs"]["guard"]["steps"]
    prepare = next(s["run"] for s in steps if s.get("id") == "prepare")
    scan = next(s["run"] for s in steps if s.get("id") == "scan")
    for script in (prepare, scan):
        subprocess.run([bash, "-n", "-c", script], check=True, capture_output=True)
    result = subprocess.run(
        [bash, "-e", "-o", "pipefail", "-c", prepare],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    if case == "fetch-failure":
        assert result.returncode != 0
        assert not output.exists()
        assert not (tmp_path / "pr-guard.md").exists()
        return
    assert result.returncode == 0, result.stderr
    if case in {"stale", "missing-script"}:
        assert not output.exists()
        note = summary.read_text(encoding="utf-8")
        assert "No tests removed" not in note
        assert "changed during analysis" in note or "no analysis performed" in note
        return
    assert output.read_text(encoding="utf-8") == "ready=true\n"
    result = subprocess.run(
        [bash, "-e", "-o", "pipefail", "-c", scan],
        cwd=work,
        env=env,
        capture_output=True,
    )
    if case == "scan-failure":
        assert result.returncode != 0
        assert not summary.exists()
        return
    assert result.returncode == 0, result.stderr
    note = summary.read_text(encoding="utf-8")
    assert f"base `{base}`, head `{head}`, scanner `{default}`" in note
    data = json.loads((tmp_path / "pr-guard.json").read_text(encoding="utf-8"))
    assert data["flagged"] is (case == "flagged")
    assert ("**Tests removed** (1)" in note) is (case == "flagged")
    assert _git(work, "rev-parse", "HEAD").strip() == default
    assert _git(work, "status", "--porcelain") == ""
    assert output.read_text(encoding="utf-8") == "ready=true\n"


def test_pure_rename_does_not_flag_existing_silent_handler(repo):
    base = _base(repo)
    _git(repo, "mv", "service/legacy.py", "service/renamed.py")
    _git(repo, "commit", "-qam", "rename unchanged handler")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []
