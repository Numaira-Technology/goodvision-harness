"""Share run logs through R2 so the team sees every GPU run in one place.

``tools/vast_run_log.py`` calls :func:`upload_run` once a run finishes. It
copies that run's files to ``run-logs/<alias>/<run-id>/`` in the R2 bucket,
plus a small ``row.json`` that the listing reads. The upload is best-effort:
missing credentials, a refused key, or a network error prints one line and
never changes the rental, the eval, or the exit code.

List what the team has run::

    python -m tools.run_log_r2 list [--alias videojev_sweep] [--since 2026-11-01] [--all]

Credentials are the usual ``R2_ENDPOINT``, ``R2_BUCKET``, ``R2_ACCESS_KEY_ID``
and ``R2_SECRET_ACCESS_KEY``, from the environment or the checkout's ``.env``
(read, not loaded into the process). ``GOODVISION_RUN_LOG_BUCKET`` picks
another bucket; ``GOODVISION_RUN_LOG_R2=0`` turns the upload off.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PREFIX = "run-logs"
_NEEDED = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_OFF = {"0", "off", "false", "no"}


def enabled() -> bool:
    return os.environ.get("GOODVISION_RUN_LOG_R2", "").strip().lower() not in _OFF


def _settings() -> dict | None:
    values = {name: os.environ.get(name, "").strip() for name in _NEEDED}
    if not all(values.values()):
        env_file = REPO / ".env"
        if env_file.is_file():
            try:
                from dotenv import dotenv_values

                found = dotenv_values(env_file)
            except Exception:
                found = {}
            for name in _NEEDED:
                if not values[name]:
                    values[name] = str(found.get(name) or "").strip()
    if not all(values.values()):
        return None
    bucket = os.environ.get("GOODVISION_RUN_LOG_BUCKET", "").strip()
    if bucket:
        values["R2_BUCKET"] = bucket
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
            connect_timeout=5,
            read_timeout=20,
            retries={"max_attempts": 2, "mode": "standard"},
        ),
    )


def run_prefix(alias: str, run_id: str) -> str:
    if not _SAFE.match(alias) or not _SAFE.match(run_id):
        raise ValueError("alias or run id is not a safe key part")
    return f"{PREFIX}/{alias}/{run_id}/"


def upload_run(run_dir: Path, alias: str, run_id: str, row: dict, *, client=None, bucket=None) -> str:
    """Copy one run's files to R2. Returns a one-line status; never raises."""
    try:
        if not enabled():
            return "R2 upload off (GOODVISION_RUN_LOG_R2)"
        if client is None:
            settings = _settings()
            if settings is None:
                return "R2 upload skipped (no R2 credentials); log stays local"
            client = _client(settings)
            bucket = settings["R2_BUCKET"]
        prefix = run_prefix(alias, run_id)
        files = sorted(
            path for path in Path(run_dir).iterdir()
            if path.is_file() and _SAFE.match(path.name)
        )
        for path in files:
            content_type = "application/json" if path.suffix == ".json" else "text/plain"
            client.put_object(
                Bucket=bucket,
                Key=prefix + path.name,
                Body=path.read_bytes(),
                ContentType=content_type,
            )
        # Written last: a listed run always has its files.
        client.put_object(
            Bucket=bucket,
            Key=prefix + "row.json",
            Body=json.dumps({**row, "alias": alias}, ensure_ascii=False, sort_keys=True).encode(),
            ContentType="application/json",
        )
        return f"uploaded to r2://{bucket}/{prefix}"
    except Exception as exc:
        code = ""
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            code = str(response.get("Error", {}).get("Code") or "")
        detail = f"{type(exc).__name__}{' ' + code if code else ''}"
        return f"R2 upload failed ({detail}); log stays local"


def list_rows(*, client=None, bucket=None, alias: str | None = None) -> list[dict]:
    if client is None:
        settings = _settings()
        if settings is None:
            raise SystemExit("No R2 credentials (R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY).")
        client = _client(settings)
        bucket = settings["R2_BUCKET"]
    prefix = f"{PREFIX}/{alias}/" if alias else f"{PREFIX}/"
    keys = []
    token = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith("/row.json")]
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    rows = []
    for key in keys:
        try:
            body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
            rows.append(json.loads(body))
        except Exception:
            continue
    rows.sort(key=lambda r: str(r.get("time", "")))
    return rows


def _hours(row: dict):
    start, end = row.get("rent_start_utc"), row.get("release_utc")
    try:
        a = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        b = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    except ValueError:
        return None
    seconds = (b - a).total_seconds()
    return seconds / 3600 if seconds >= 0 else None


def _who(row: dict) -> str:
    who = row.get("who")
    if isinstance(who, dict):
        return str(who.get("display") or who.get("operator") or "unknown")
    return str(who or "unknown")


def format_table(rows: list[dict]) -> str:
    header = ("time (UTC)", "who", "alias", "status", "gpu", "where", "$/h", "hours", "cost $", "score")
    lines = [header]
    total = 0.0
    for row in rows:
        gpu = row.get("gpu") if isinstance(row.get("gpu"), dict) else {}
        price = gpu.get("dph_total")
        hours = _hours(row)
        cost = None
        if isinstance(price, (int, float)) and hours is not None:
            cost = price * hours
            total += cost
        score = row.get("score")
        lines.append((
            str(row.get("time", "?"))[:16].replace("T", " "),
            _who(row),
            str(row.get("alias", "?")),
            str(row.get("status", "?")),
            str(gpu.get("gpu_name", "unknown")),
            str(gpu.get("geolocation", "unknown"))[:18],
            f"{price:.3f}" if isinstance(price, (int, float)) else "?",
            f"{hours:.2f}" if hours is not None else "?",
            f"{cost:.2f}" if cost is not None else "?",
            json.dumps(score, ensure_ascii=False) if isinstance(score, (dict, list)) else str(score),
        ))
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    out = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)).rstrip() for line in lines]
    out.insert(1, "  ".join("-" * w for w in widths))
    out.append(f"{len(rows)} run(s); known cost ${total:.2f}")
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="List team GPU run logs stored in R2.")
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="one line per run")
    ls.add_argument("--alias", help="only this alias, e.g. videojev_sweep")
    ls.add_argument("--since", help="only runs on or after this date (YYYY-MM-DD)")
    ls.add_argument("--all", action="store_true", help="include attempts that never rented")
    ls.add_argument("--json", action="store_true", help="print the rows as JSON")
    args = parser.parse_args(argv)
    if args.alias and not _SAFE.match(args.alias):
        parser.error("--alias must be a plain name")
    rows = list_rows(alias=args.alias)
    if args.since:
        rows = [r for r in rows if str(r.get("time", "")) >= args.since]
    if not args.all:
        rows = [r for r in rows if r.get("status") == "rented"]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
