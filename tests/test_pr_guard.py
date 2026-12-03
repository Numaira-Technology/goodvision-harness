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


def test_workflow_keeps_analysis_read_only_and_publisher_checkout_free():
    import yaml

    workflow = yaml.load(
        (Path(__file__).parents[1] / ".github/workflows/pr-guard.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    assert set(workflow["on"]) == {"pull_request"}
    assert workflow["permissions"] == {}
    guard = workflow["jobs"]["guard"]
    assert guard["permissions"] == {"contents": "read"}
    checkout = guard["steps"][0]["with"]
    assert checkout["ref"] == "${{ github.event.pull_request.base.sha }}"
    assert checkout["persist-credentials"] == "false"
    scan = next(s["run"] for s in guard["steps"] if s.get("id") == "scan")
    assert "if [ ! -f tools/pr_guard.py ]" in scan
    assert "python -I tools/pr_guard.py" in scan
    assert "refs/remotes/pr-guard/head" in scan
    publisher = workflow["jobs"]["publish"]
    assert publisher["needs"] == "guard"
    assert "github.event.pull_request.head.repo.full_name == github.repository" in publisher["if"]
    assert len(publisher["steps"]) == 1
    step = publisher["steps"][0]
    assert step["uses"] == "actions/github-script@v7"
    script = step["with"]["script"]
    assert "process.env.REPORT" in script
    assert "${{" not in script
    assert "pr.head.sha !== report.head" in script
    assert "pr.base.sha !== report.base" in script
    assert "c.user?.login === 'github-actions[bot]'" in script


@pytest.mark.parametrize(
    "case", ["flagged", "update", "clean", "clean-update", "stale", "draft"]
)
def test_publisher_with_mock_api(case):
    import shutil

    import yaml

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    workflow = yaml.load(
        (Path(__file__).parents[1] / ".github/workflows/pr-guard.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    script = workflow["jobs"]["publish"]["steps"][0]["with"]["script"]
    # Execute only the publisher's static trusted JS, with all APIs mocked.
    harness = r"""
const assert = require('node:assert/strict');
const input = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const mode = input.case;
const body = '<!-- pr-guard -->\n### PR guard\n';
process.env.REPORT = JSON.stringify({head: 'a'.repeat(40), base: 'b'.repeat(40),
  flagged: !mode.startsWith('clean'), body});
const calls = [];
const issues = {};
for (const name of ['createLabel', 'addLabels', 'removeLabel', 'updateComment',
                    'createComment', 'listComments']) {
  issues[name] = async args => { calls.push([name, args]); return {}; };
}
const existing = mode.endsWith('update') ? [
  {id: 1, body, user: {login: 'maintainer', type: 'User'}},
  {id: 2, body, user: {login: 'github-actions[bot]', type: 'Bot'}},
] : [];
const github = {rest: {issues, pulls: {get: async () => ({data: {
  state: 'open', draft: mode === 'draft',
  head: {sha: (mode === 'stale' ? 'c' : 'a').repeat(40)},
  base: {sha: 'b'.repeat(40)}
}})}}, paginate: async () => existing};
const context = {repo: {owner: 'o', repo: 'r'}, payload: {pull_request: {number: 1}}};
const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
(async () => {
  await new AsyncFunction('github', 'context', 'core', input.script)(
    github, context, {info: () => {}});
  if (mode === 'stale' || mode === 'draft') assert.equal(calls.length, 0);
  if (mode === 'flagged') assert.deepEqual(calls.map(c => c[0]),
    ['createLabel', 'addLabels', 'createComment']);
  if (mode === 'clean') assert.deepEqual(calls, []);
  assert.equal(calls.some(c => c[0] === 'removeLabel'), false);
  if (mode.endsWith('update')) {
    if (mode === 'clean-update') assert.deepEqual(
      calls.map(c => c[0]), ['updateComment']);
    const update = calls.find(c => c[0] === 'updateComment');
    assert.equal(update[1].comment_id, 2);
    assert.equal(update[1].body, body);
  }
})().catch(error => { console.error(error); process.exit(1); });
"""
    subprocess.run(
        [node, "-e", harness],
        input=json.dumps({"case": case, "script": script}),
        text=True,
        check=True,
        capture_output=True,
    )


def test_pure_rename_does_not_flag_existing_silent_handler(repo):
    base = _base(repo)
    _git(repo, "mv", "service/legacy.py", "service/renamed.py")
    _git(repo, "commit", "-qam", "rename unchanged handler")
    assert [f for f in _findings(repo, base) if f.rule == "errors"] == []


def test_bootstrap_without_trusted_script_publishes_nothing(tmp_path):
    import os
    import shutil

    import yaml

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is not installed")
    workflow = yaml.load(
        (Path(__file__).parents[1] / ".github/workflows/pr-guard.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    script = next(
        s["run"] for s in workflow["jobs"]["guard"]["steps"] if s.get("id") == "scan"
    )
    subprocess.run([bash, "-n", "-c", script], check=True, capture_output=True)
    summary, output = tmp_path / "summary", tmp_path / "output"
    subprocess.run(
        [bash, "-e", "-c", script],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_STEP_SUMMARY": str(summary),
            "GITHUB_OUTPUT": str(output),
        },
    )
    assert "unavailable on the trusted default branch" in summary.read_text()
    assert not output.exists()
