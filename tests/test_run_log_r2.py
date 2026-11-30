from __future__ import annotations

import json

import pytest

from tools import run_log_r2


class FakeS3:
    def __init__(self, fail=None):
        self.objects = {}
        self.fail = fail

    def put_object(self, Bucket, Key, Body, ContentType):
        if self.fail:
            raise self.fail
        self.objects[(Bucket, Key)] = Body

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def get_object(self, Bucket, Key):
        body = self.objects[(Bucket, Key)]

        class Stream:
            def read(self_inner):
                return body

        return {"Body": Stream()}


def _run_dir(tmp_path):
    run = tmp_path / "20261130T000000Z-abcd1234"
    run.mkdir()
    (run / "entry.json").write_text('{"run_id": "x"}')
    (run / "vast-offer.json").write_text('{"machine_id": 7}')
    (run / "gpu-samples.jsonl").write_text('{"t_unix": 1}\n')
    return run


ROW = {
    "run_id": "20261130T000000Z-abcd1234",
    "status": "rented",
    "time": "2026-11-30T10:00:00Z",
    "who": {"display": "tester"},
    "gpu": {"machine_id": 7, "gpu_name": "RTX 4090", "dph_total": 0.5, "geolocation": "Poland"},
    "score": "unknown",
    "rent_start_utc": "2026-11-30T10:00:00Z",
    "release_utc": "2026-11-30T11:30:00Z",
}


def test_upload_writes_files_then_row(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    s3 = FakeS3()
    status = run_log_r2.upload_run(
        _run_dir(tmp_path), "videojev_sweep", ROW["run_id"], ROW, client=s3, bucket="b"
    )
    prefix = "run-logs/videojev_sweep/20261130T000000Z-abcd1234/"
    assert status == f"uploaded to r2://b/{prefix}"
    assert set(k for _b, k in s3.objects) == {
        prefix + name
        for name in ("entry.json", "vast-offer.json", "gpu-samples.jsonl", "row.json")
    }
    assert json.loads(s3.objects[("b", prefix + "row.json")])["alias"] == "videojev_sweep"


def test_upload_off_and_failures_never_raise(tmp_path, monkeypatch):
    run = _run_dir(tmp_path)
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "0")
    assert "off" in run_log_r2.upload_run(run, "a", ROW["run_id"], ROW, client=FakeS3(), bucket="b")
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    status = run_log_r2.upload_run(
        run, "a", ROW["run_id"], ROW, client=FakeS3(fail=OSError("down")), bucket="b"
    )
    assert status.startswith("R2 upload failed (OSError)")
    status = run_log_r2.upload_run(run, "../x", ROW["run_id"], ROW, client=FakeS3(), bucket="b")
    assert status.startswith("R2 upload failed (ValueError)")


def test_missing_credentials_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    for name in run_log_r2._NEEDED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(run_log_r2, "REPO", tmp_path)  # no .env here
    status = run_log_r2.upload_run(_run_dir(tmp_path), "a", ROW["run_id"], ROW)
    assert "no R2 credentials" in status


def test_list_and_table(tmp_path, monkeypatch):
    monkeypatch.setenv("GOODVISION_RUN_LOG_R2", "1")
    s3 = FakeS3()
    run_log_r2.upload_run(_run_dir(tmp_path), "videojev_sweep", ROW["run_id"], ROW, client=s3, bucket="b")
    rows = run_log_r2.list_rows(client=s3, bucket="b")
    assert [r["alias"] for r in rows] == ["videojev_sweep"]
    table = run_log_r2.format_table(rows)
    assert "tester" in table and "RTX 4090" in table
    assert "1.50" in table and "0.75" in table  # 1.5 h at $0.50/h
    assert table.endswith("1 run(s); known cost $0.75")


def test_recorder_finish_shares_the_run(tmp_path, monkeypatch):
    from tools import vast_run_log

    monkeypatch.setenv("GOODVISION_RUN_LOG_ROOT", str(tmp_path / "logs"))
    calls = []

    def fake_upload(run_dir, alias, run_id, row):
        calls.append((alias, run_id, row))
        return "uploaded to r2://test/"

    import tools.run_log_r2 as module

    monkeypatch.setattr(module, "upload_run", fake_upload)
    session = vast_run_log.RunLog("tools.start_sam", "sam", "sam", False)
    session.finish_once()
    assert len(calls) == 1
    alias, run_id, row = calls[0]
    assert alias == "sam" and run_id == session.run_id
    assert row["launcher"] == "tools.start_sam"
    assert {"rent_start_utc", "release_utc", "git_commit", "status"} <= set(row)
