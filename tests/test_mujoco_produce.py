"""Resume bookkeeping only: dummy files, no scenes, models or rendering."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from mujoco_pipeline_stub import Pipeline

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
produce = importlib.import_module("produce")


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    stub = Pipeline()
    monkeypatch.setattr(produce, "_run", stub)
    monkeypatch.setattr(produce, "_source_digest", lambda: "source-a")
    return stub.calls, tmp_path / "generated-0"


def test_cast_images_survive_publish_and_missing_images_rebuild(
    tmp_path, pipeline, monkeypatch
):
    calls, folder = pipeline
    original = produce._run
    cast = tmp_path / "cast.json"
    cast.write_text("{}", encoding="utf-8")

    def dressed(step, *args):
        if step == "record_world.py":
            assert args[-2:] == ("--cast", cast)
            args = args[:-2]
            images = args[0] / "avatars"
            images.mkdir()
            (images / "skin.png").write_bytes(b"texture")
        original(step, *args)

    monkeypatch.setattr(produce, "_run", dressed)
    for i in range(4):
        if i == 2:
            (folder / "avatars/skin.png").unlink()
        if i == 3:
            cast.write_text('{"walker":{"model":"example"}}', encoding="utf-8")
        produce.clip(tmp_path, "generated", 0, "train", False, cast=cast)
        assert (folder / "avatars/skin.png").read_bytes() == b"texture"
        assert sum(step == "record_world.py" for step, _ in calls) == (1, 1, 2, 3)[i]


def test_same_completed_request_is_reused(tmp_path, pipeline):
    calls, _ = pipeline
    a = produce.clip(tmp_path, "generated", 0, "train", False)
    b = produce.clip(tmp_path, "generated", 0, "train", False)
    assert len(calls) == 3 and a == b


def test_mode_change_rebuilds_instead_of_relabelling_old_variation(tmp_path, pipeline):
    calls, _ = pipeline
    produce.clip(tmp_path, "generated", 0, "demo", False)
    entry = produce.clip(tmp_path, "generated", 0, "train", False)
    assert len(calls) == 6
    assert entry["mode"] == entry["variation"]["profile"] == "train"


def test_labels_only_then_video_rebuilds_and_has_real_artifact(tmp_path, pipeline):
    calls, _ = pipeline
    labels = produce.clip(tmp_path, "generated", 0, "train", True)
    assert labels["clip"] is None
    entry = produce.clip(tmp_path, "generated", 0, "train", False)
    assert len(calls) == 6
    assert (tmp_path / entry["clip"]).is_file()


@pytest.mark.parametrize(
    "missing", ["run/walk.mp4", "run/labels.json", "pipeline-request.json"]
)
def test_missing_artifact_or_legacy_cache_rebuilds(tmp_path, pipeline, missing):
    calls, folder = pipeline
    produce.clip(tmp_path, "generated", 0, "train", False)
    (folder / missing).unlink()
    produce.clip(tmp_path, "generated", 0, "train", False)
    assert len(calls) == 6


def test_changed_source_rebuilds(tmp_path, pipeline, monkeypatch):
    calls, _ = pipeline
    produce.clip(tmp_path, "generated", 0, "train", False)
    monkeypatch.setattr(produce, "_source_digest", lambda: "source-b")
    produce.clip(tmp_path, "generated", 0, "train", False)
    assert len(calls) == 6


def test_corrupt_marker_rebuilds(tmp_path, pipeline):
    calls, folder = pipeline
    produce.clip(tmp_path, "generated", 0, "train", False)
    (folder / "pipeline-request.json").write_text("partial JSON", encoding="utf-8")
    produce.clip(tmp_path, "generated", 0, "train", False)
    assert len(calls) == 6


def test_failed_rebuild_preserves_the_previous_cache(tmp_path, pipeline, monkeypatch):
    _, folder = pipeline
    produce.clip(tmp_path, "generated", 0, "demo", False)

    def fail(*args):
        raise RuntimeError("simulated infrastructure failure")

    monkeypatch.setattr(produce, "_run", fail)
    with pytest.raises(RuntimeError, match="infrastructure failure"):
        produce.clip(tmp_path, "generated", 0, "train", False)
    assert (
        json.loads((folder / "pipeline-request.json").read_text(encoding="utf-8"))[
            "mode"
        ]
        == "demo"
    )


@pytest.mark.parametrize("missing", ["result.json", "labels.json", "walk.mp4"])
def test_old_output_cannot_satisfy_new_build(tmp_path, pipeline, monkeypatch, missing):
    _, folder = pipeline
    produce.clip(tmp_path, "generated", 0, "demo", False)
    sidecar = folder / "run" / "review-notes.txt"
    sidecar.write_text("keep me", encoding="utf-8")
    original = produce._run

    def omit(step, *args):
        original(step, *args)
        if step == "render_route.py":
            (args[args.index("--out") + 1] / missing).unlink()

    monkeypatch.setattr(produce, "_run", omit)
    with pytest.raises(RuntimeError, match=f"run/{missing}"):
        produce.clip(tmp_path, "generated", 0, "train", False)
    assert (folder / "run" / missing).is_file()
    assert sidecar.read_text(encoding="utf-8") == "keep me"
    assert (
        json.loads((folder / "pipeline-request.json").read_text(encoding="utf-8"))[
            "mode"
        ]
        == "demo"
    )
    monkeypatch.setattr(produce, "_run", original)
    produce.clip(tmp_path, "generated", 0, "train", False)
    assert sidecar.read_text(encoding="utf-8") == "keep me"
    assert (
        json.loads((folder / "pipeline-request.json").read_text(encoding="utf-8"))[
            "mode"
        ]
        == "train"
    )


def test_source_fingerprint_tracks_code_and_schema_not_output(monkeypatch, tmp_path):
    monkeypatch.setattr(produce, "TOOL", tmp_path)
    source = tmp_path / "module.py"
    source.write_text("value = 1\n", encoding="utf-8")
    first = produce._source_digest()
    for out in (tmp_path, tmp_path / "outputs", tmp_path / "usd_schema"):
        results = out / "generated-0" / "run"
        results.mkdir(parents=True)
        (results / "labels.json").write_text("{}", encoding="utf-8")
        (results / "preview.usda").write_text("dummy", encoding="utf-8")
        (out / "manifest.jsonl").write_text("{}", encoding="utf-8")
    assert produce._source_digest() == first
    source.write_text("value = 2\n", encoding="utf-8")
    second = produce._source_digest()
    assert second != first
    schema = tmp_path / "usd_schema"
    schema.mkdir(exist_ok=True)
    (schema / "plugInfo.json").write_text("{}", encoding="utf-8")
    assert produce._source_digest() != second


@pytest.mark.parametrize(
    "filename", ["brace.csv", "shoelaces.csv", "stumble.csv", "trip.csv", "tumble.csv"]
)
def test_source_fingerprint_tracks_authored_traveler_motion(
    monkeypatch, tmp_path, filename
):
    monkeypatch.setattr(produce, "TOOL", tmp_path)
    travelers = tmp_path / "travelers"
    travelers.mkdir()
    motion = travelers / filename
    motion.write_text("time_ms,x,y,z\n0,0,0,0\n", encoding="utf-8")
    before = produce._source_digest()
    motion.write_text("time_ms,x,y,z\n0,1,0,0\n", encoding="utf-8")
    assert produce._source_digest() != before


def test_duplicate_cli_inputs_are_built_once(tmp_path, monkeypatch):
    calls = []

    def fake_clip(out, layout, seed, mode, labels_only, web, stills):
        calls.append((layout, seed))
        return {"layout": layout, "seed": seed}

    monkeypatch.setattr(produce, "clip", fake_clip)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "produce.py",
            "--out",
            str(tmp_path),
            "--layouts",
            "generated,generated",
            "--seeds",
            "0,0,1",
            "--jobs",
            "2",
        ],
    )
    produce.main()
    assert sorted(calls) == [("generated", 0), ("generated", 1)]
