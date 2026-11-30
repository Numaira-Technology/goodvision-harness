from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import run_log_r2


class FakeS3:
    def __init__(self, fail=None):
        self.objects = {}
        self.fail = fail
        self.streams = []

    def put_object(self, Bucket, Key, Body, ContentType):
        if self.fail:
            raise self.fail
        self.objects[(Bucket, Key)] = Body

    def list_objects_v2(self, Bucket, Prefix, **kwargs):
        keys = sorted(
            k for b, k in self.objects if b == Bucket and k.startswith(Prefix)
        )
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def get_object(self, Bucket, Key):
        stream = io.BytesIO(self.objects[(Bucket, Key)])
        self.streams.append(stream)
        return {"Body": stream}


RUN_ID = "20261130T000000Z-abcd1234"
ROW = {
    "run_id": RUN_ID,
    "status": "rented",
    "time": "2026-11-30T10:00:00Z",
    "who": {"display": "inferred-name", "user": "os-login"},
    "gpu": {
        "machine_id": 7,
        "gpu_name": "RTX 4090",
        "dph_total": 0.5,
        "geolocation": "precise-host-location",
    },
    "score": {"validation": {"accuracy": 0.75}},
    "rent_start_utc": "2026-11-30T10:00:00Z",
    "release_utc": "2026-11-30T11:30:00Z",
    "git_commit": "a" * 40,
    "entry": "private-path",
    "samples": "private-path",
}


def _configured(monkeypatch):
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    for key, val in {
        "R2_ENDPOINT": "https://synthetic.invalid",
        "R2_ACCESS_KEY_ID": "fake",
        "R2_SECRET_ACCESS_KEY": "fake",
        "GOODVISION_RUN_LOG_BUCKET": "test-bucket",
    }.items():
        monkeypatch.setenv(key, val)


def test_upload_summary_only_does_not_read_files_or_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    monkeypatch.setenv("GOODVISION_RUN_LOG_OPERATOR", "team-label")
    (tmp_path / "private.txt").write_text("synthetic-sensitive-marker")
    run = tmp_path / "run"
    run.mkdir()
    (run / "linked.txt").symlink_to(tmp_path / "private.txt")
    (run / "entry.json").write_text("synthetic-sensitive-marker")
    # This catches any future attempt to inspect even an allowlisted file.
    monkeypatch.setattr(Path, "iterdir", lambda self: pytest.fail("read run directory"))
    monkeypatch.setattr(
        Path, "read_bytes", lambda self: pytest.fail("read log content")
    )
    s3 = FakeS3()
    status = run_log_r2.upload_run(run, "sam", RUN_ID, ROW, client=s3, bucket="b")
    key = f"run-logs/sam/{RUN_ID}/row.json"
    assert status == f"uploaded summary to r2://b/{key}"
    assert set(s3.objects) == {("b", key)}
    body = s3.objects[("b", key)]
    payload = json.loads(body)
    assert payload["operator_label"] == "team-label"
    for secret in (
        b"inferred-name",
        b"os-login",
        b"precise-host-location",
        b"private-path",
        b"synthetic-sensitive-marker",
        b"machine_id",
    ):
        assert secret not in body
    assert len(body) <= run_log_r2.MAX_ROW_BYTES


@pytest.mark.parametrize(
    "value", [None, "", "0", "off", "false", "true", "yes", "garbage"]
)
def test_disabled_is_default_and_does_not_read_settings_or_start_child(
    monkeypatch, value
):
    if value is None:
        monkeypatch.delenv("GOODVISION_RUN_LOG_R2", raising=False)
    else:
        monkeypatch.setenv("GOODVISION_RUN_LOG_R2", value)
    monkeypatch.setattr(run_log_r2, "_settings", lambda: pytest.fail("read settings"))
    monkeypatch.setattr(
        run_log_r2.subprocess, "run", lambda *a, **k: pytest.fail("spawned")
    )
    assert "off" in run_log_r2.upload_run(Path("missing"), "sam", RUN_ID, ROW)


def test_missing_credentials_skip_without_reading_dotenv(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    for name in (*run_log_r2._NEEDED, "GOODVISION_RUN_LOG_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text("R2_SECRET_ACCESS_KEY=not-authority\n")
    monkeypatch.setattr(run_log_r2, "REPO", tmp_path)
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: pytest.fail("read .env"))
    monkeypatch.setattr(
        run_log_r2.subprocess, "run", lambda *a, **k: pytest.fail("spawned")
    )
    assert "explicit credentials" in run_log_r2.upload_run(tmp_path, "sam", RUN_ID, ROW)


def test_general_r2_bucket_does_not_authorize_sharing(monkeypatch):
    _configured(monkeypatch)
    monkeypatch.delenv("GOODVISION_RUN_LOG_BUCKET")
    monkeypatch.setenv("R2_BUCKET", "general-existing-bucket")
    assert run_log_r2._settings() is None


def test_upload_errors_and_unsafe_keys_never_raise_or_leak(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    status = run_log_r2.upload_run(
        tmp_path,
        "sam",
        RUN_ID,
        ROW,
        client=FakeS3(OSError("secret-server-error")),
        bucket="b",
    )
    assert "failed (OSError)" in status and "secret" not in status
    for alias, rid in (("../x", RUN_ID), ("sam\n", RUN_ID), ("sam", "../x")):
        assert "failed (ValueError)" in run_log_r2.upload_run(
            tmp_path, alias, rid, ROW, client=FakeS3(), bucket="b"
        )


def test_production_upload_uses_bounded_subprocess(monkeypatch, tmp_path):
    _configured(monkeypatch)

    def fake_run(command, **kwargs):
        assert command[-1] == "_upload"
        assert kwargs["timeout"] == 10
        assert len(kwargs["input"]) <= run_log_r2.MAX_ROW_BYTES
        assert b"inferred-name" not in kwargs["input"]
        return SimpleNamespace(returncode=0, stdout=b"uploaded summary\n")

    monkeypatch.setattr(run_log_r2.subprocess, "run", fake_run)
    assert run_log_r2.upload_run(tmp_path, "sam", RUN_ID, ROW) == "uploaded summary"

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("fake", 10)

    monkeypatch.setattr(run_log_r2.subprocess, "run", timeout)
    assert "timed out" in run_log_r2.upload_run(tmp_path, "sam", RUN_ID, ROW)


def test_child_upload_entrypoint_with_mock_client(monkeypatch, capsys):
    _configured(monkeypatch)
    s3 = FakeS3()
    monkeypatch.setattr(run_log_r2, "_client", lambda _: s3)
    body = json.dumps({**ROW, "alias": "sam"}).encode()
    monkeypatch.setattr(
        run_log_r2.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(body))
    )
    assert run_log_r2.main(["_upload"]) == 0
    assert "uploaded summary" in capsys.readouterr().out
    assert len(s3.objects) == 1


def test_shared_row_bounds_redaction_and_numeric_validation(monkeypatch):
    row = {
        **ROW,
        "operator_label": "not-implicitly-trusted",
        "who": {"display": "private"},
        "gpu": {"gpu_name": "sk-live-abcdefghij", "dph_total": float("nan")},
        "score": {
            "validation": {
                "accuracy": "token-value",
                "final_unknown_questions": True,
                "final_missing_unique_units": float("inf"),
                "raw": "private",
            }
        },
        "release_utc": "2026-11-30T11:30:00",
        "extra": "private" * 10000,
    }
    shared = run_log_r2.shared_row("sam", RUN_ID, row, operator="token=secret")
    assert "operator_label" not in shared
    assert shared["gpu"] == {"gpu_name": "unknown", "dph_total": "unknown"}
    assert all(v == "unknown" for v in shared["score"]["validation"].values())
    assert shared["release_utc"] == "unknown"
    assert "private" not in json.dumps(shared)
    assert run_log_r2._number(10**1000) == "unknown"


def test_list_validates_legacy_rows_and_closes_streams(monkeypatch):
    s3 = FakeS3()
    key = f"run-logs/sam/{RUN_ID}/row.json"
    s3.objects[("b", key)] = json.dumps({**ROW, "alias": "sam"}).encode()
    for ix, value in enumerate(
        ([], {"run_id": "wrong"}, "x", {"run_id": RUN_ID, "extra": "x" * 9000})
    ):
        rid = f"20261130T000000Z-abcd123{ix}"
        s3.objects[("b", f"run-logs/sam/{rid}/row.json")] = json.dumps(value).encode()
    rows = run_log_r2.list_rows(client=s3, bucket="b")
    assert len(rows) == 1 and "operator_label" not in rows[0]
    assert all(stream.closed for stream in s3.streams)
    table = run_log_r2.format_table(rows)
    assert "RTX 4090" in table and "1.50" in table and "0.75" in table
    assert "not an invoice" in table
    assert "inferred-name" not in table and "precise-host-location" not in table


def test_listing_pagination_and_page_bound(monkeypatch):
    s3 = FakeS3()
    calls = []

    def pages(**kwargs):
        calls.append(kwargs)
        return {
            "Contents": [],
            "IsTruncated": len(calls) == 1,
            "NextContinuationToken": "next",
        }

    s3.list_objects_v2 = pages
    assert run_log_r2.list_rows(client=s3, bucket="b") == []
    assert calls[1]["ContinuationToken"] == "next"
    assert calls[0]["MaxKeys"] == 1000
    s3.list_objects_v2 = lambda **kwargs: {
        "IsTruncated": True,
        "NextContinuationToken": "repeated",
    }
    with pytest.raises(ValueError, match="pagination"):
        run_log_r2.list_rows(client=s3, bucket="b")
    monkeypatch.setattr(run_log_r2, "MAX_LIST_PAGES", 1)
    with pytest.raises(ValueError, match="page limit"):
        run_log_r2.list_rows(client=s3, bucket="b")


def test_list_cli_filters_and_bad_date_do_not_make_requests(monkeypatch, capsys):
    row = run_log_r2.shared_row("sam", RUN_ID, ROW, operator="shared-label")
    monkeypatch.setattr(
        run_log_r2, "list_rows", lambda **kwargs: [row, {**row, "status": "not_rented"}]
    )
    assert run_log_r2.main(["list", "--since", "2026-11-30", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    monkeypatch.setattr(
        run_log_r2, "list_rows", lambda **kwargs: pytest.fail("request")
    )
    with pytest.raises(SystemExit):
        run_log_r2.main(["list", "--since", "2026-99-99"])


def test_recorder_finish_shares_the_run(tmp_path, monkeypatch):
    from tools import vast_run_log

    monkeypatch.setenv("GOODVISION_RUN_LOG_ROOT", str(tmp_path / "logs"))
    calls = []

    def fake_upload(run_dir, alias, run_id, row):
        calls.append((alias, run_id, row))
        return "uploaded summary to r2://test/"

    monkeypatch.setattr(run_log_r2, "upload_run", fake_upload)
    session = vast_run_log.RunLog("tools.start_sam", "sam", "sam", False)
    session.finish_once()
    session.finish_once()
    assert len(calls) == 1
    alias, run_id, row = calls[0]
    assert alias == "sam" and run_id == session.run_id
    assert {"rent_start_utc", "release_utc", "git_commit", "status"} <= set(row)


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://host.invalid",
        "file:///tmp/x",
        "https://user:secret@host.invalid",
        "https://host.invalid/path",
        "https://host.invalid/?key=value",
        "https://host.invalid/#fragment",
    ],
)
def test_unsafe_endpoints_fail_before_io(monkeypatch, endpoint):
    _configured(monkeypatch)
    monkeypatch.setenv("R2_ENDPOINT", endpoint)
    monkeypatch.setattr(
        run_log_r2.subprocess, "run", lambda *a, **k: pytest.fail("spawned")
    )
    assert "failed (ValueError)" in run_log_r2.upload_run(
        Path("missing"), "sam", RUN_ID, ROW
    )


def test_sdk_has_one_attempt_and_short_timeouts(monkeypatch):
    import sys

    options = {}

    def config(**kwargs):
        options.update(kwargs)
        return kwargs

    monkeypatch.setitem(
        sys.modules, "boto3", SimpleNamespace(client=lambda *a, **kw: kw)
    )
    monkeypatch.setitem(sys.modules, "botocore.config", SimpleNamespace(Config=config))
    _configured(monkeypatch)
    client = run_log_r2._client(run_log_r2._settings())
    assert client["endpoint_url"] == "https://synthetic.invalid"
    assert options == {
        "connect_timeout": 2,
        "read_timeout": 5,
        "retries": {"total_max_attempts": 1, "mode": "standard"},
    }


def test_production_listing_deadline_and_safe_result(monkeypatch):
    _configured(monkeypatch)
    row = run_log_r2.shared_row("sam", RUN_ID, ROW, operator="deliberate-label")

    def fake_run(command, **kwargs):
        assert command[-3:] == ["_list", "--alias", "sam"]
        assert kwargs["timeout"] == 60
        return SimpleNamespace(returncode=0, stdout=json.dumps([row]).encode())

    monkeypatch.setattr(run_log_r2.subprocess, "run", fake_run)
    assert run_log_r2.list_rows(alias="sam") == [row]

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("fake", 60)

    monkeypatch.setattr(run_log_r2.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        run_log_r2.list_rows()


def test_child_listing_entrypoint_with_mock_client(monkeypatch, capsys):
    _configured(monkeypatch)
    s3 = FakeS3()
    s3.objects[("test-bucket", f"run-logs/sam/{RUN_ID}/row.json")] = json.dumps(
        ROW
    ).encode()
    monkeypatch.setattr(run_log_r2, "_client", lambda _: s3)
    assert run_log_r2.main(["_list", "--alias", "sam"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert "who" not in rows[0] and "operator_label" not in rows[0]


def test_listing_row_and_elapsed_caps(monkeypatch):
    s3 = FakeS3()
    s3.objects[("b", f"run-logs/sam/{RUN_ID}/row.json")] = json.dumps(ROW).encode()
    monkeypatch.setattr(run_log_r2, "MAX_ROWS", 0)
    with pytest.raises(ValueError, match="too many"):
        run_log_r2.list_rows(client=s3, bucket="b")
    monkeypatch.setattr(run_log_r2, "MAX_ROWS", 1000)
    ticks = iter((0, 61))
    monkeypatch.setattr(run_log_r2.time, "monotonic", lambda: next(ticks))
    with pytest.raises(ValueError, match="time limit"):
        run_log_r2.list_rows(client=s3, bucket="b")


def test_upload_kills_stalled_child_without_network(monkeypatch, tmp_path):
    _configured(monkeypatch)
    real_run = subprocess.run

    def stalled_child(*args, **kwargs):
        return real_run(
            [run_log_r2.sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=0.05,
            capture_output=True,
            check=False,
        )

    monkeypatch.setattr(run_log_r2.subprocess, "run", stalled_child)
    assert "timed out" in run_log_r2.upload_run(tmp_path, "sam", RUN_ID, ROW)


def test_script_entrypoints_with_fake_sdk_only(tmp_path):
    """Exercise production process/import boundaries without a network SDK."""
    import sys

    (tmp_path / "boto3.py").write_text(
        "class Client:\n"
        " def put_object(self, **kwargs):\n"
        "  assert kwargs['Bucket'] == 'test-bucket'\n"
        "  assert len(kwargs['Body']) <= 8192\n"
        "  assert b'inferred-name' not in kwargs['Body']\n"
        " def list_objects_v2(self, **kwargs):\n"
        "  return {'Contents': [], 'IsTruncated': False}\n"
        "def client(*args, **kwargs):\n"
        " assert kwargs['aws_access_key_id'] == 'fake'\n"
        " assert kwargs['aws_secret_access_key'] == 'fake'\n"
        " return Client()\n"
    )
    sdk = tmp_path / "botocore"
    sdk.mkdir()
    (sdk / "__init__.py").write_text("")
    (sdk / "config.py").write_text("def Config(**kwargs): return kwargs\n")
    env = {
        "PYTHONPATH": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "GOODVISION_RUN_LOG_R2": "1",
        "GOODVISION_RUN_LOG_BUCKET": "test-bucket",
        "R2_ENDPOINT": "https://synthetic.invalid",
        "R2_ACCESS_KEY_ID": "fake",
        "R2_SECRET_ACCESS_KEY": "fake",
    }
    script = str(Path(run_log_r2.__file__).resolve())
    upload = subprocess.run(
        [sys.executable, script, "_upload"],
        input=json.dumps({**ROW, "alias": "sam"}).encode(),
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert upload.returncode == 0, upload.stderr
    assert b"uploaded summary" in upload.stdout
    listing = subprocess.run(
        [sys.executable, script, "list", "--json"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert listing.returncode == 0, listing.stderr
    assert json.loads(listing.stdout) == []
