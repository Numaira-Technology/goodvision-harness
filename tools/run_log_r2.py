"""Opt-in, summary-only team run index. Raw logs always stay local.

Set GOODVISION_RUN_LOG_R2=1 and GOODVISION_RUN_LOG_BUCKET to an approved private
team bucket to share future runs. Credentials come only from explicit R2_*
environment variables, never a checkout .env. GOODVISION_RUN_LOG_OPERATOR is an
optional label deliberately chosen for sharing; local usernames are not copied.

The recorder calls upload_run; production I/O runs in a subprocess with a hard
deadline. This module never reads run_dir. Listing also accepts legacy rows but
projects them onto the same safe summary schema before printing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
PREFIX = "run-logs"
SCHEMA = "goodvision.shared_run_summary.v1"
_NEEDED = ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")
MAX_ROW_BYTES = 8192
UPLOAD_TIMEOUT = 10
MAX_LIST_PAGES = 10
MAX_ROWS = 1000
LIST_TIMEOUT = 60
_SCORE_FIELDS = ("accuracy", "final_unknown_questions", "final_missing_unique_units")


def enabled() -> bool:
    # Unknown values fail closed. Existing credentials are not consent to share.
    return os.environ.get("GOODVISION_RUN_LOG_R2", "").strip() == "1"


def _settings() -> dict | None:
    values = {name: os.environ.get(name, "").strip() for name in _NEEDED}
    values["R2_BUCKET"] = os.environ.get("GOODVISION_RUN_LOG_BUCKET", "").strip()
    if not all(values.values()):
        return None
    if any(len(value) > 4096 for value in values.values()):
        raise ValueError("R2 configuration value too long")
    endpoint = urlsplit(values["R2_ENDPOINT"])
    if (
        endpoint.scheme != "https"
        or not endpoint.hostname
        or endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
        or endpoint.path not in ("", "/")
    ):
        raise ValueError("R2 endpoint must be an HTTPS origin without credentials")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", values["R2_BUCKET"]):
        raise ValueError("invalid shared bucket name")
    return values


def _client(settings: dict):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=settings["R2_ENDPOINT"],
        aws_access_key_id=settings["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=settings["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(
            connect_timeout=2,
            read_timeout=5,
            retries={"total_max_attempts": 1, "mode": "standard"},
        ),
    )


def _label(value, maximum=64) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > maximum
        or not value.isprintable()
        or any(c in value for c in "/\\:@=")
    ):
        return "unknown"
    # Reuse the recorder's secret detection, not a competing copy of it.
    try:
        from tools.vast_run_log import redact
    except ImportError:
        from vast_run_log import redact
    return value if redact(value) == value else "unknown"


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "unknown"
    return value if 0 <= value <= 1e12 and math.isfinite(value) else "unknown"


def _timestamp(value):
    if not isinstance(value, str) or len(value) > 40:
        return "unknown"
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            return "unknown"
        return stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, OverflowError):
        return "unknown"


def run_prefix(alias: str, run_id: str) -> str:
    if (
        not isinstance(alias, str)
        or not _SAFE.fullmatch(alias)
        or _label(alias, 128) == "unknown"
        or not isinstance(run_id, str)
        or not _RUN_ID.fullmatch(run_id)
    ):
        raise ValueError("alias or run id is not a safe key part")
    return f"{PREFIX}/{alias}/{run_id}/"


def shared_row(alias: str, run_id: str, row: dict, *, operator=None) -> dict:
    """A bounded allowlist; never includes local identity, paths or raw output."""
    run_prefix(alias, run_id)
    if not isinstance(row, dict):
        raise ValueError("invalid summary")
    gpu = row.get("gpu") if isinstance(row.get("gpu"), dict) else {}
    score = row.get("score") if isinstance(row.get("score"), dict) else {}
    commit = row.get("git_commit")
    out = {
        "schema": SCHEMA,
        "run_id": run_id,
        "alias": alias,
        "status": row.get("status")
        if row.get("status") in ("rented", "not_rented")
        else "unknown",
        "time": _timestamp(row.get("time")),
        "rent_start_utc": _timestamp(row.get("rent_start_utc")),
        "release_utc": _timestamp(row.get("release_utc")),
        "git_commit": commit
        if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)
        else "unknown",
        "gpu": {
            "gpu_name": _label(gpu.get("gpu_name")),
            "dph_total": _number(gpu.get("dph_total")),
        },
        "score": {
            split: {key: _number(score[split].get(key)) for key in _SCORE_FIELDS}
            if isinstance(score.get(split), dict)
            else "unknown"
            for split in ("validation", "test")
        },
    }
    if operator is not None and _label(operator) != "unknown":
        out["operator_label"] = _label(operator)
    return out


def _body(row: dict) -> bytes:
    body = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    if len(body) > MAX_ROW_BYTES:
        raise ValueError("shared summary too large")
    return body


def _put_row(client, bucket, row: dict) -> str:
    prefix = run_prefix(row["alias"], row["run_id"])
    client.put_object(
        Bucket=bucket,
        Key=prefix + "row.json",
        Body=_body(row),
        ContentType="application/json",
    )
    return f"uploaded summary to r2://{bucket}/{prefix}row.json"


def upload_run(
    run_dir: Path, alias: str, run_id: str, row: dict, *, client=None, bucket=None
) -> str:
    """Share a minimal summary only. run_dir is retained for API compatibility."""
    try:
        if not enabled():
            return "R2 upload off (set GOODVISION_RUN_LOG_R2=1 to opt in)"
        summary = shared_row(
            alias, run_id, row, operator=os.environ.get("GOODVISION_RUN_LOG_OPERATOR")
        )
        if client is not None:  # dependency injection for offline tests only
            return _put_row(client, bucket, summary)
        if _settings() is None:
            return (
                "R2 upload skipped (explicit credentials and shared bucket required); "
                "log stays local"
            )
        # A DNS stall or SDK import cannot hold the launcher's cleanup forever.
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "_upload"],
            input=_body(summary),
            capture_output=True,
            timeout=UPLOAD_TIMEOUT,
            check=False,
            cwd=REPO,
        )
        if result.returncode:
            return "R2 upload failed; log stays local"
        return (
            result.stdout.decode("utf-8", "replace").strip()[:512]
            or "R2 upload failed; log stays local"
        )
    except subprocess.TimeoutExpired:
        return "R2 upload timed out (10 seconds); log stays local"
    except Exception as exc:
        # Exception payloads may contain URLs, credentials or server-controlled text.
        return f"R2 upload failed ({type(exc).__name__}); log stays local"


def list_rows(*, client=None, bucket=None, alias: str | None = None) -> list[dict]:
    if alias is not None and (
        not _SAFE.fullmatch(alias) or _label(alias, 128) == "unknown"
    ):
        raise ValueError("invalid alias")
    if client is None:
        settings = _settings()
        if settings is None:
            raise ValueError(
                "explicit R2 credentials and GOODVISION_RUN_LOG_BUCKET required"
            )
        command = [sys.executable, str(Path(__file__).resolve()), "_list"]
        if alias is not None:
            command.extend(["--alias", alias])
        # Includes SDK/DNS/response-body stalls, not just time between requests.
        result = subprocess.run(
            command, capture_output=True, timeout=LIST_TIMEOUT, check=False, cwd=REPO
        )
        if result.returncode or len(result.stdout) > MAX_ROWS * MAX_ROW_BYTES:
            raise ValueError("shared summary listing failed")
        rows = json.loads(result.stdout)
        if not isinstance(rows, list) or len(rows) > MAX_ROWS:
            raise ValueError("invalid listing response")
        return [
            shared_row(r["alias"], r["run_id"], r, operator=r.get("operator_label"))
            for r in rows
        ]
    prefix = f"{PREFIX}/{alias}/" if alias else f"{PREFIX}/"
    keys, seen, token = [], set(), None
    deadline = time.monotonic() + LIST_TIMEOUT
    for _ in range(MAX_LIST_PAGES):
        if time.monotonic() >= deadline:
            raise ValueError("listing time limit reached; narrow --alias")
        kwargs = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        for item in page.get("Contents", []):
            key = item.get("Key", "")
            if (
                isinstance(key, str)
                and key.startswith(prefix)
                and key.endswith("/row.json")
            ):
                keys.append(key)
                if len(keys) > MAX_ROWS:
                    raise ValueError("too many run summaries; narrow --alias")
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
        if not isinstance(token, str) or not token or token in seen:
            raise ValueError("invalid listing pagination")
        seen.add(token)
    else:
        raise ValueError("listing page limit reached; narrow --alias")
    rows = []
    for key in keys:
        if time.monotonic() >= deadline:
            raise ValueError("listing time limit reached; narrow --alias")
        parts = key.split("/")
        if len(parts) != 4:
            continue
        stream = None
        try:
            stream = client.get_object(Bucket=bucket, Key=key)["Body"]
            body = stream.read(MAX_ROW_BYTES + 1)
            if len(body) > MAX_ROW_BYTES:
                continue
            raw = json.loads(body)
            if not isinstance(raw, dict):
                continue
            if raw.get("alias", parts[1]) != parts[1] or raw.get("run_id") != parts[2]:
                continue
            operator = (
                raw.get("operator_label") if raw.get("schema") == SCHEMA else None
            )
            rows.append(shared_row(parts[1], parts[2], raw, operator=operator))
        except (ValueError, TypeError, KeyError, OSError):
            continue
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
    return sorted(rows, key=lambda r: r["time"])


def _hours(row: dict):
    start, end = (
        _timestamp(row.get("rent_start_utc")),
        _timestamp(row.get("release_utc")),
    )
    if "unknown" in (start, end):
        return None
    seconds = (
        datetime.fromisoformat(end.replace("Z", "+00:00"))
        - datetime.fromisoformat(start.replace("Z", "+00:00"))
    ).total_seconds()
    return seconds / 3600 if seconds >= 0 else None


def format_table(rows: list[dict]) -> str:
    header = (
        "time (UTC)",
        "operator label",
        "alias",
        "status",
        "gpu",
        "$/h",
        "hours",
        "est. cost $",
        "score",
    )
    lines, total = [header], 0.0
    for raw in rows:
        row = shared_row(
            raw["alias"],
            raw["run_id"],
            raw,
            operator=raw.get("operator_label") if raw.get("schema") == SCHEMA else None,
        )
        gpu = row["gpu"]
        price, hours = _number(gpu["dph_total"]), _hours(row)
        cost = price * hours if price != "unknown" and hours is not None else None
        if cost is not None:
            total += cost
        lines.append(
            (
                row["time"][:16].replace("T", " "),
                row.get("operator_label", "unknown"),
                row["alias"],
                row["status"],
                gpu["gpu_name"],
                f"{price:.3f}" if price != "unknown" else "?",
                f"{hours:.2f}" if hours is not None else "?",
                f"{cost:.2f}" if cost is not None else "?",
                json.dumps(row["score"], ensure_ascii=False),
            )
        )
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    out = [
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)).rstrip()
        for line in lines
    ]
    out.insert(1, "  ".join("-" * width for width in widths))
    out.append(
        f"{len(rows)} run(s); known estimated cost ${total:.2f} (not an invoice)"
    )
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="List opt-in team run summaries in R2."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="one line per shared run; raw logs remain local")
    ls.add_argument("--alias")
    ls.add_argument("--since", help="UTC date (YYYY-MM-DD)")
    ls.add_argument(
        "--all", action="store_true", help="include attempts that never rented"
    )
    ls.add_argument("--json", action="store_true")
    sub.add_parser("_upload", help=argparse.SUPPRESS)
    internal_list = sub.add_parser("_list", help=argparse.SUPPRESS)
    internal_list.add_argument("--alias")
    args = parser.parse_args(argv)
    if args.command == "_list":
        try:
            settings = _settings()
            if settings is None:
                return 1
            rows = list_rows(
                client=_client(settings), bucket=settings["R2_BUCKET"], alias=args.alias
            )
            print(json.dumps(rows, ensure_ascii=False, allow_nan=False))
            return 0
        except Exception:
            return 1
    if args.command == "_upload":
        try:
            if not enabled():
                return 1
            settings = _settings()
            if settings is None:
                return 1
            body = sys.stdin.buffer.read(MAX_ROW_BYTES + 1)
            if len(body) > MAX_ROW_BYTES:
                return 1
            raw = json.loads(body)
            row = shared_row(
                raw["alias"],
                raw["run_id"],
                raw,
                operator=os.environ.get("GOODVISION_RUN_LOG_OPERATOR"),
            )
            print(_put_row(_client(settings), settings["R2_BUCKET"], row))
            return 0
        except Exception:
            return 1
    if args.alias and (
        not _SAFE.fullmatch(args.alias) or _label(args.alias, 128) == "unknown"
    ):
        parser.error("--alias must be a plain name")
    if args.since:
        try:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.since):
                raise ValueError
            date.fromisoformat(args.since)
        except ValueError:
            parser.error("--since must be a valid YYYY-MM-DD date")
    try:
        rows = list_rows(alias=args.alias)
    except Exception as exc:
        print(
            f"Run listing failed ({type(exc).__name__}); "
            "narrow --alias or check access.",
            file=sys.stderr,
        )
        return 1
    if args.since:
        rows = [
            r for r in rows if r["time"] != "unknown" and r["time"][:10] >= args.since
        ]
    if not args.all:
        rows = [r for r in rows if r["status"] == "rented"]
    print(
        json.dumps(rows, ensure_ascii=False, indent=2)
        if args.json
        else format_table(rows)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
