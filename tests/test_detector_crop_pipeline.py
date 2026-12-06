"""Experimental crop entrypoints: synthetic media, mocked inference, no paid API."""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace

import numpy as np
import pytest

from tools.detector_benchmark import pipeline as pl
from tools.detector_benchmark import videojev_crop as vc


def pipeline_args(tmp_path, arms="detector", detector="yolo26-s"):
    media = tmp_path / "media"
    media.mkdir(exist_ok=True)
    (media / "sample.mp4").write_bytes(b"synthetic-media-placeholder")
    samples = tmp_path / "samples.json"
    samples.write_text(
        json.dumps(
            [
                {
                    "number": 1,
                    "filename": "sample.mp4",
                    "event": "smoking",
                    "question": "Is smoking present?",
                    "proposed_answer": "yes",
                }
            ]
        ),
        encoding="utf-8",
    )
    return [
        "--samples",
        str(samples),
        "--media-dir",
        str(media),
        "--events",
        "smoking",
        "--event-classes",
        '{"smoking":["cigarette"]}',
        "--detector",
        detector,
        "--weights",
        "unused.pt",
        "--arms",
        arms,
        "--output",
        str(tmp_path / "out"),
    ]


def fake_pl(monkeypatch):
    monkeypatch.setattr(
        pl,
        "Proposer",
        lambda args: SimpleNamespace(
            identity={"model": "fake"},
            boxes=lambda image: [("cigarette", 0.8, [2, 2, 6, 6])],
        ),
    )
    monkeypatch.setattr(pl.rv, "probe_duration", lambda path: 1.0)
    monkeypatch.setattr(
        pl, "decode_full", lambda path, t: np.zeros((8, 8, 3), np.uint8)
    )
    monkeypatch.setattr(
        pl.rv, "frame_uri", lambda path, t: "data:image/jpeg;base64,AA=="
    )


def test_pipeline_detector_only_needs_no_hosted_key(tmp_path, monkeypatch):
    args = pipeline_args(tmp_path)
    fake_pl(monkeypatch)
    monkeypatch.setattr(pl, "api_key", lambda *args: pytest.fail("no API key needed"))
    assert pl.main(args) == 0
    run = json.loads((tmp_path / "out/results.json").read_text(encoding="utf-8"))
    assert run["summary"]["detector/smoking"]["tp"] == 1
    assert run["summary"]["detector/smoking"]["vlm_calls"] == 0
    assert run["media"]["sample.mp4"]["sha256"]


@pytest.mark.parametrize(
    "arms,detector", [("whole", "yolo26-s"), ("detector", "vlm1-2b")]
)
def test_pipeline_remote_opt_in_before_media_or_key(
    tmp_path, monkeypatch, arms, detector
):
    args = pipeline_args(tmp_path, arms, detector)
    monkeypatch.setattr(
        pl.det, "load_samples", lambda *a: pytest.fail("must fail early")
    )
    with pytest.raises(SystemExit):
        pl.main(args)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--workers", "0"),
        ("--pad", "nan"),
        ("--min-crop", "0"),
        ("--proposal-conf", "0"),
        ("--proposal-conf", "inf"),
    ],
)
def test_pipeline_invalid_options_leave_no_output(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        pl.main([*pipeline_args(tmp_path), flag, value])
    assert not (tmp_path / "out").exists()


def test_pipeline_arms_offline_and_retry_audit(tmp_path, monkeypatch):
    args = pipeline_args(tmp_path, "whole,crop,whole+crop,detector")
    fake_pl(monkeypatch)
    monkeypatch.setattr(pl, "api_key", lambda *a: "fake-key")
    monkeypatch.setattr(pl.time, "sleep", lambda s: None)
    bodies = []

    def post(url, body, key):
        bodies.append(body)
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"answer":true}'}}
            ],
            "usage": {"cost": 0.1},
        }

    monkeypatch.setattr(pl.rv, "_post", post)
    assert pl.main([*args, "--allow-remote-media"]) == 0
    run = json.loads((tmp_path / "out/results.json").read_text(encoding="utf-8"))
    assert len(bodies) == 3
    assert all(value["tp"] == 1 for value in run["summary"].values())
    for arm in ("whole", "crop", "whole+crop"):
        audit = run["questions"][f"{arm}/smoking"][0]["frames"][0]["attempts"][0]
        assert audit["ok"] and len(audit["request_sha256"]) == 64


def test_retry_after_dates_and_bad_values():
    assert pl.retry_delay("3", 2) == 3
    assert (
        0
        <= pl.retry_delay(
            format_datetime(datetime.now(timezone.utc) + timedelta(seconds=8)), 2
        )
        <= 8
    )
    assert pl.retry_delay("nonsense", 2) == 2
    assert pl.retry_delay("nan", 2) == 2
    assert pl.retry_delay("10000", 2) == 60


@pytest.mark.parametrize(
    "box", [(1, 1, 1, 2), (float("nan"), 1, 2, 3), (20, 20, 30, 30)]
)
def test_bad_detector_box_rejected(box):
    with pytest.raises(ValueError):
        pl.crop_box(box, 8, 8, 1, 2)


def proposal_file(tmp_path, events=("smoking",), crop=None):
    media = tmp_path / "media"
    media.mkdir(exist_ok=True)
    source = media / "sample.mp4"
    source.write_bytes(b"synthetic-source")
    run = {
        "protocol": pl.PROTOCOL,
        "detector": {"model": "fake"},
        "pad": 1,
        "min_crop": 4,
        "samples_sha256": "x" * 64,
        "media": {
            "sample.mp4": {
                "path": "/do/not/read/embedded.mp4",
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        },
        "questions": {
            f"detector/{event}": [
                {
                    "number": 1,
                    "filename": "sample.mp4",
                    "reference": "yes",
                    "frames": [
                        {
                            "time_s": 0.5,
                            "proposal": None if crop is None else {"crop": crop},
                        }
                    ],
                }
            ]
            for event in events
        },
    }
    path = tmp_path / "proposals.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    return path, media, run


def replay_args(tmp_path, path, media, events="smoking"):
    return [
        "--proposals",
        str(path),
        "--media-dir",
        str(media),
        "--events",
        events,
        "--output",
        str(tmp_path / "replay"),
    ]


def fake_scorer(monkeypatch, fail_first=False, missing_p=False, fail_all=False):
    from goodvision_harness.videojev_core import MODEL, REVISION

    calls = []
    monkeypatch.setattr(
        pl, "decode_full", lambda path, t: np.zeros((8, 8, 3), np.uint8)
    )
    monkeypatch.setattr(vc.time, "sleep", lambda s: None)

    def post(url, *, json, timeout, trust_env):
        calls.append(json)
        if fail_all or (fail_first and len(calls) == 1):
            raise OSError("provider body must not leak secret")
        raw = [
            {
                "id": q["id"],
                "task": "choice",
                "answer_index": 0,
                "answer": q["options"][0],
            }
            for q in json["questions"]
        ]
        if not missing_p:
            for r in raw:
                r["probabilities"] = [0.98, 0.01, 0.01]
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "model": MODEL,
                "revision": REVISION,
                "request_id": json["request_id"],
                "raw": raw,
                "timings": {"test": 0.01},
            },
        )

    import httpx

    monkeypatch.setattr(httpx, "post", post)
    return calls


def test_replay_entrypoint_hashes_audit_unique_calls_and_missing_proposal(
    tmp_path, monkeypatch
):
    path, media, _ = proposal_file(tmp_path, events=("smoking", "bag_alcohol_bottle"))
    calls = fake_scorer(monkeypatch)
    assert (
        vc.main(replay_args(tmp_path, path, media, "smoking,bag_alcohol_bottle")) == 0
    )
    run = json.loads((tmp_path / "replay/results.json").read_text(encoding="utf-8"))
    assert run["requests"] == len(calls) == 1
    assert run["requests_by_arm"] == {"whole": 1, "crop": 0}
    assert len(run["request_records"]) == 1
    assert run["request_records"][0]["ok"]
    assert run["request_records"][0]["attempts"][0]["ok"]
    assert run["failed_requests"] == []
    assert run["summary"]["whole/smoking/native"]["tp"] == 1
    assert run["summary"]["crop/smoking/native"]["fn"] == 1


def test_replay_missing_probability_remains_unknown(tmp_path, monkeypatch):
    path, media, _ = proposal_file(tmp_path, crop=[0, 0, 8, 8])
    fake_scorer(monkeypatch, missing_p=True)
    assert vc.main(replay_args(tmp_path, path, media)) == 0
    run = json.loads((tmp_path / "replay/results.json").read_text(encoding="utf-8"))
    assert run["summary"]["whole/smoking/native"]["unknown"] == 1
    assert run["summary"]["whole/smoking/gate0.95"]["unknown"] == 1
    assert vc.gated_verdict(True, None) is None
    assert vc.gated_verdict(True, 0.98) is True
    assert vc.gated_verdict(True, 0.8) is False


def test_success_after_retry_keeps_all_attempts(monkeypatch):
    calls = fake_scorer(monkeypatch, fail_first=True)
    records = []
    assert vc.score_window("http://localhost", "fake", 0.5, None, "test", records)
    assert len(calls) == 2 and len(records) == 1 and records[0]["ok"]
    assert [a["ok"] for a in records[0]["attempts"]] == [False, True]
    assert "secret" not in json.dumps(records)


def test_failure_trace_and_unknown_result(monkeypatch):
    calls = fake_scorer(monkeypatch, fail_all=True)
    records = []
    assert (
        vc.score_window("http://localhost", "fake", 0.5, None, "test", records) is None
    )
    assert len(calls) == 3 and len(records) == 1 and not records[0]["ok"]
    assert len(records[0]["attempts"]) == 3


def test_replay_changed_media_fails_before_decode_or_post(tmp_path, monkeypatch):
    path, media, _ = proposal_file(tmp_path)
    (media / "sample.mp4").write_bytes(b"changed")
    monkeypatch.setattr(
        vc, "score_window", lambda *a: pytest.fail("must fail before requests")
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        vc.main(replay_args(tmp_path, path, media))
    assert not (tmp_path / "replay").exists()


@pytest.mark.parametrize("name", ["../outside.mp4", "/tmp/outside.mp4"])
def test_media_path_rejects_escape(tmp_path, name):
    media = tmp_path / "media"
    media.mkdir()
    (tmp_path / "outside.mp4").write_bytes(b"outside")
    with pytest.raises((ValueError, FileNotFoundError)):
        pl.media_path(media, name)


def test_media_path_rejects_external_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (root / "linked.mp4").symlink_to(outside)
    with pytest.raises(ValueError):
        pl.media_path(root, "linked.mp4")


def test_remote_endpoint_needs_explicit_permission(tmp_path):
    path, media, _ = proposal_file(tmp_path)
    with pytest.raises(ValueError, match="allow-remote-media"):
        vc.main(
            [
                *replay_args(tmp_path, path, media),
                "--endpoint",
                "https://example.invalid",
            ]
        )
    vc.validate_endpoint("https://example.invalid", True)
    vc.validate_endpoint("http://127.0.0.1:8093", False)
    vc.validate_endpoint("http://[::1]:8093", False)
    with pytest.raises(ValueError):
        vc.validate_endpoint("https://name:secret@example.invalid", True)


@pytest.mark.parametrize("crop", [[0, 0, 0, 4], [-1, 0, 4, 4], [0.1, 0, 4, 4]])
def test_bad_proposal_rectangle_fails_early(tmp_path, crop):
    path, _, _ = proposal_file(tmp_path, crop=crop)
    with pytest.raises(ValueError):
        vc.load_proposals(path, ["smoking"])


def test_saved_crop_bounds_do_not_silently_clip():
    with pytest.raises(ValueError, match="dimensions"):
        vc.encode(np.zeros((8, 8, 3), np.uint8), (0, 0, 9, 9))


def test_synthetic_ffmpeg_pipeline_to_replay(tmp_path, monkeypatch):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required for real synthetic video decoding")
    args = pipeline_args(tmp_path)
    source = tmp_path / "media/sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=32x24:r=10:d=2",
            "-c:v",
            "mpeg4",
            str(source),
        ],
        check=True,
        timeout=30,
    )
    monkeypatch.setattr(
        pl,
        "Proposer",
        lambda args: SimpleNamespace(
            identity={"model": "synthetic"},
            boxes=lambda image: [("cigarette", 0.8, [4, 4, 16, 16])],
        ),
    )
    assert pl.main(args) == 0
    real_decode = pl.decode_full
    calls = fake_scorer(monkeypatch)
    monkeypatch.setattr(pl, "decode_full", real_decode)
    path = tmp_path / "out/results.json"
    assert vc.main(replay_args(tmp_path, path, source.parent)) == 0
    result = json.loads((tmp_path / "replay/results.json").read_text(encoding="utf-8"))
    assert result["requests"] == len(calls) == 4
    assert not result["failed_requests"]
    assert len(result["request_records"]) == 4
    assert all(row["ok"] for row in result["request_records"])


@pytest.mark.parametrize(
    "content",
    [
        "OPENROUTER_API_KEY=",
        "OPENROUTER_API_KEY=''",
        "OPENROUTER_API_KEY=' '",
        "OTHER=x",
    ],
)
def test_empty_or_missing_key_rejected(tmp_path, content):
    path = tmp_path / "test.env"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        pl.api_key(path)


def test_hosted_proposer_refuses_redirect(monkeypatch, tmp_path):
    import requests

    path = tmp_path / "test.env"
    path.write_text("ULTRALYTICS_API_KEY=fake", encoding="utf-8")
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs["allow_redirects"]))
        return SimpleNamespace(
            status_code=307, headers={"Location": "https://other.invalid"}
        )

    monkeypatch.setattr(requests, "post", post)
    proposer = pl.Vlm1Proposer(
        SimpleNamespace(detector="vlm1-2b", env_file=path), {"person"}
    )
    with pytest.raises(ValueError, match="redirects"):
        proposer.boxes(np.zeros((8, 8, 3), np.uint8))
    assert calls == [(pl.VLM1_URL, False)]
