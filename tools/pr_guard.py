"""Flag pull-request changes that need a human look before merging.

Fixed rules, no AI. It only reports; it never fails the build. Checks the
change between two commits for:

1. Tests removed: a test file deleted (or moved out of ``tests/``), or fewer
   ``def test_...`` functions in a file than before.
2. Docs heavily changed: a doc file deleted, or a large rewrite of one. Docs
   are ``docs/**`` and the Markdown files at the repository root.
3. Errors swallowed: a new ``except ...:`` whose whole body is ``pass`` or
   ``...``, a new bare ``except:``, or a new comment telling readers to ignore
   an error. A line that is deliberate can say so with ``# pr-guard: allow``
   and a reason on the ``except`` line. Python under ``docs/`` (one-off
   evidence scripts) is not checked for this.

Only added lines and deletion boundaries are checked; untouched code is skipped.

    python tools/pr_guard.py --base origin/main --head HEAD
    # Optional report files: --markdown out.md --json out.json
"""

from __future__ import annotations

import argparse
import ast
import html
import io
import json
import re
import subprocess
import sys
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote

DOC_LINES_CHANGED = 150  # added + deleted lines in one doc file
DOC_SHARE_REMOVED = 0.5  # share of an existing doc's lines deleted
DOC_SHARE_MIN_LINES = 20  # ignore the share rule for tiny files
ALLOW_MARK = "pr-guard: allow"
MARKER = "<!-- pr-guard -->"

_TEST_DEF = re.compile(r"^\s*(?:async\s+)?def\s+test_\w*\s*\(", re.MULTILINE)
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_IGNORE_COMMENT = re.compile(
    r"#.*(?:"
    r"忽略|不用管|不管它|"
    r"\bignore (?:it|this|that|the error|errors|exceptions?|failures?)\b|"
    r"\b(?:safe|ok|fine) to ignore\b|\bswallow\w*\b|\bjust ignore\b"
    r")",
    re.IGNORECASE,
)


@dataclass
class Finding:
    rule: str  # tests | docs | errors
    path: str
    line: int | None
    detail: str


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, stdout=subprocess.PIPE
    ).stdout.decode("utf-8", errors="replace")


def _show(root: Path, ref: str, path: str) -> str | None:
    result = subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8", errors="replace")


def is_test_file(path: str) -> bool:
    p = PurePosixPath(path)
    if p.suffix != ".py":
        return False
    return (
        p.parts[0] == "tests"
        or p.name.startswith("test_")
        or p.name.endswith("_test.py")
    )


def is_doc_file(path: str) -> bool:
    p = PurePosixPath(path)
    if p.parts[0] == "docs":
        return True
    return len(p.parts) == 1 and p.suffix.lower() == ".md"


def changed_files(
    root: Path, base: str, head: str
) -> list[tuple[str, str, str | None]]:
    """(status letter, path in head or base, old path for renames)."""
    out = _git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--name-status",
        "-M",
        "-z",
        f"{base}...{head}",
    )
    parts = [p for p in out.split("\0") if p]
    files = []
    i = 0
    while i < len(parts):
        status = parts[i][0]
        if status in "RC":
            files.append((status, parts[i + 2], parts[i + 1]))
            i += 3
        else:
            files.append((status, parts[i + 1], None))
            i += 2
    return files


def added_lines(
    root: Path,
    base: str,
    head: str,
    path: str,
    *,
    old_path: str | None = None,
    include_deletions: bool = False,
) -> set[int]:
    out = _git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "-U0",
        "-M",
        "--no-color",
        f"{base}...{head}",
        "--",
        *dict.fromkeys([old_path or path, path]),
    )
    lines: set[int] = set()
    for row in out.splitlines():
        m = _HUNK.match(row)
        if m:
            start = int(m.group(1))
            count = int(m.group(2)) if m.group(2) is not None else 1
            lines.update(range(start, start + count))
            if include_deletions and count == 0:
                # A deletion can leave an existing pass as the only handler body.
                lines.add(start + 1)
    return lines


def numstat(root: Path, base: str, head: str) -> dict[str, tuple[int, int]]:
    # -z preserves non-ASCII names and tabs/newlines in paths. Rename-aware stats
    # count only the actual edits, not every line in the new path as an addition.
    out = _git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--numstat",
        "-M",
        "-z",
        f"{base}...{head}",
    )
    records = iter(out.split("\0"))
    stats = {}
    for row in records:
        if not row:
            continue
        added, deleted, path = row.split("\t", 2)
        if not path:
            next(records)  # old rename path
            path = next(records)
        if added != "-":
            stats[path] = (int(added), int(deleted))
    return stats


def count_tests(source: str | None) -> int:
    return len(_TEST_DEF.findall(source or ""))


def check_tests(files, read_base, read_head) -> list[Finding]:
    found = []
    for status, path, old in files:
        if status == "D" and is_test_file(path):
            n = count_tests(read_base(path))
            found.append(
                Finding("tests", path, None, f"test file deleted ({n} test functions)")
            )
            continue
        if (
            status == "R"
            and is_test_file(old)
            and (
                not is_test_file(path)
                or (
                    PurePosixPath(old).parts[0] == "tests"
                    and PurePosixPath(path).parts[0] != "tests"
                )
            )
        ):
            found.append(
                Finding("tests", old, None, f"test file moved out of tests: now {path}")
            )
            continue
        if status in "MR" and is_test_file(path):
            before = count_tests(read_base(old or path))
            after = count_tests(read_head(path))
            if after < before:
                found.append(
                    Finding(
                        "tests",
                        path,
                        None,
                        f"test functions {before} -> {after} ({after - before})",
                    )
                )
    return found


def check_docs(files, stats, read_base) -> list[Finding]:
    found = []
    for status, path, old in files:
        target = old if status == "R" else path
        if status == "D" and is_doc_file(path):
            n = len((read_base(path) or "").splitlines())
            found.append(Finding("docs", path, None, f"doc deleted ({n} lines)"))
            continue
        if status == "R" and is_doc_file(old) and not is_doc_file(path):
            found.append(
                Finding("docs", old, None, f"doc moved out of docs: now {path}")
            )
            continue
        if status not in "MR" or not is_doc_file(path):
            continue
        added, deleted = stats.get(path, (0, 0))
        base_lines = len((read_base(target) or "").splitlines())
        reasons = []
        if added + deleted >= DOC_LINES_CHANGED:
            reasons.append(f"+{added}/-{deleted} lines")
        if (
            base_lines >= DOC_SHARE_MIN_LINES
            and deleted / base_lines >= DOC_SHARE_REMOVED
        ):
            reasons.append(f"{deleted} of {base_lines} existing lines removed")
        if reasons:
            found.append(
                Finding("docs", path, None, "large rewrite: " + "; ".join(reasons))
            )
    return found


def _quiet_body(handler: ast.ExceptHandler) -> bool:
    body = handler.body
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, ast.Pass):
        return True
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _comments(source: str) -> list[tuple[int, str]]:
    """Real ``#`` comments only, so text inside strings never counts."""
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        return [
            (tok.start[0], tok.string) for tok in tokens if tok.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, SyntaxError):
        return []


def swallowed_errors(source: str, new_lines: set[int]) -> list[tuple[int, str]]:
    """(line, detail) for new silent excepts and ignore-comments in one file."""
    hits: list[tuple[int, str]] = []
    comments = dict(_comments(source))

    def allowed(lineno: int) -> bool:
        comment = comments.get(lineno, "")
        # An opt-out requires an actual comment and a nonempty explanation.
        return bool(re.search(r"#\s*pr-guard: allow\s+\S", comment))

    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            span = set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            if not span & new_lines or allowed(node.lineno):
                continue
            caught = ast.unparse(node.type) if node.type is not None else None
            if _quiet_body(node):
                what = f"except {caught}" if caught else "bare except"
                hits.append(
                    (
                        node.lineno,
                        f"{what}: error silently ignored (body is only pass/...)",
                    )
                )
            elif caught is None:
                hits.append(
                    (
                        node.lineno,
                        "bare except: catches everything, including KeyboardInterrupt",
                    )
                )
    for lineno, comment in _comments(source):
        if (
            lineno in new_lines
            and _IGNORE_COMMENT.search(comment)
            and not allowed(lineno)
        ):
            hits.append((lineno, "comment says to ignore an error"))
    hits.sort()
    return hits


def check_errors(root: Path, base: str, head: str, files, read_head) -> list[Finding]:
    found = []
    for status, path, old in files:
        if status not in "AMRC" or not path.endswith(".py"):
            continue
        if PurePosixPath(path).parts[0] == "docs":
            continue  # one-off evidence scripts kept next to their write-ups
        source = read_head(path)
        if source is None:
            continue
        new = added_lines(root, base, head, path, old_path=old, include_deletions=True)
        for lineno, detail in swallowed_errors(source, new):
            found.append(Finding("errors", path, lineno, detail))
    return found


TITLES = {
    "tests": "Tests removed",
    "docs": "Docs heavily changed",
    "errors": "Errors swallowed",
}


def _display(text: str) -> str:
    # PR filenames and exception expressions are untrusted Markdown, not markup.
    text = " ".join(text.split())
    if len(text) > 200:
        text = text[:197] + "..."
    text = html.escape(text, quote=True).replace("@", "&#64;")
    return re.sub(r"([\\`*_{}\[\]()!|])", r"\\\1", text)


def render(
    findings: list[Finding], *, repo_url: str | None = None, head: str | None = None
) -> str:
    out = [MARKER, "### PR guard"]
    if not findings:
        out.append("No tests removed, no large doc changes, no new swallowed errors.")
        return "\n".join(out) + "\n"
    out.append(
        "These changes need a person to look at them before merging. "
        "This check only reports; it does not block the merge."
    )
    for rule, title in TITLES.items():
        group = [f for f in findings if f.rule == rule]
        if not group:
            continue
        out.append(f"\n**{title}** ({len(group)})")
        for f in group[:40]:
            where = _display(f"{f.path}:{f.line}" if f.line else f.path)
            if repo_url and head:
                anchor = f"#L{f.line}" if f.line else ""
                url_path = quote(f.path, safe="/")
                where = f"[{where}]({repo_url}/blob/{head}/{url_path}{anchor})"
            item = f"- {where}: {_display(f.detail)}"
            if sum(len(row) + 1 for row in out) + len(item) > 55000:
                out.append("- Additional findings omitted; see the JSON report.")
                break
            out.append(item)
        if len(group) > 40:
            out.append(f"- ... and {len(group) - 40} more")
    out.append(
        "\nIf an ignored error is deliberate, add `# pr-guard: allow <reason>` "
        "on the `except` line "
        "so the reason is written down."
    )
    return "\n".join(out) + "\n"


def run(root: Path, base: str, head: str) -> list[Finding]:
    files = changed_files(root, base, head)
    merge_base = _git(root, "merge-base", base, head).strip()

    def read_base(path):
        return _show(root, merge_base, path)

    def read_head(path):
        return _show(root, head, path)

    stats = numstat(root, base, head)
    return (
        check_tests(files, read_base, read_head)
        + check_docs(files, stats, read_base)
        + check_errors(root, base, head, files, read_head)
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="base commit, e.g. origin/main")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--markdown", type=Path, help="write the report here")
    parser.add_argument("--json", type=Path, help="write findings as JSON here")
    parser.add_argument(
        "--repo-url", help="https://github.com/<owner>/<repo>, for links"
    )
    args = parser.parse_args(argv)
    root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    head_sha = _git(root, "rev-parse", args.head).strip()
    findings = run(root, args.base, args.head)
    report = render(findings, repo_url=args.repo_url, head=head_sha)
    print(report)
    if args.markdown:
        args.markdown.write_text(report, encoding="utf-8")
    if args.json:
        args.json.write_text(
            json.dumps(
                {"flagged": bool(findings), "findings": [asdict(f) for f in findings]},
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
