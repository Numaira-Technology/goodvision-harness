"""YOLOE-26 worker engine and detector benchmark: offline, no ultralytics needed."""

import hashlib
import json
import sys
import types
from typing import ClassVar

import numpy as np
import pytest

from tools.detector_benchmark import run as bench
from workers.detector_rich_label import detectors


class _Tensor(list):
    def tolist(self):
        return list(self)


class _Box:
    def __init__(self, cls, conf, xyxy):
        self.cls = [cls]
        self.conf = [conf]
        self.xyxy = [_Tensor(xyxy)]


class _FakeYoloe:
    loaded: ClassVar[list] = []

    def __init__(self, weights):
        self.weights = weights
        self.names = {0: "person", 1: "knife", 2: "bottle"}

    def load_prompt_embeddings(self, path):
        _FakeYoloe.loaded.append(path)

    def predict(self, image, **kwargs):
        boxes = [
            _Box(0, 0.9, [1, 1, 20, 40]),
            _Box(1, 0.6, [5, 5, 15, 15]),
            _Box(2, 0.1, [2, 2, 8, 8]),
        ]
        return [types.SimpleNamespace(boxes=boxes)]


@pytest.fixture
def fake_ultralytics(monkeypatch):
    module = types.ModuleType("ultralytics")
    module.YOLOE = _FakeYoloe
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    _FakeYoloe.loaded = []
    return module


@pytest.fixture
def prompts(tmp_path):
    path = tmp_path / "bag.npz"
    path.write_bytes(b"npz-bytes")
    return path


def test_registry_and_build_need_prompts(monkeypatch, tmp_path):
    assert detectors.MODEL_REGISTRY["yoloe26-s"] == ("yoloe", "yoloe-26s-seg.pt")
    monkeypatch.delenv("DETECTOR_PROMPTS", raising=False)
    with pytest.raises(ValueError, match="DETECTOR_PROMPTS"):
        detectors.build_detector("yoloe26-s")


def test_default_labels_keep_person_contract(
    fake_ultralytics, monkeypatch, prompts, tmp_path
):
    weights = tmp_path / "yoloe-26s-seg.pt"
    weights.write_bytes(b"w")
    monkeypatch.setenv("DETECTOR_PROMPTS", str(prompts))
    monkeypatch.setenv("DETECTOR_WEIGHTS", str(weights))
    monkeypatch.setenv("DETECTOR_CONF", "0.2")
    monkeypatch.delenv("DETECTOR_LABELS", raising=False)
    detector = detectors.build_detector("yoloe26-s")
    found = detector.detect(np.zeros((50, 50, 3), dtype=np.uint8))
    assert [d.label for d in found] == ["person"]
    assert _FakeYoloe.loaded == [str(prompts)]


def test_opt_in_labels_and_conf_floor(fake_ultralytics, prompts, tmp_path):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    detector = detectors.YoloeDetector(
        "yoloe26-s",
        str(weights),
        "cpu",
        0.2,
        str(prompts),
        labels=frozenset({"person", "knife", "bottle"}),
    )
    found = detector.detect(np.zeros((50, 50, 3), dtype=np.uint8))
    # bottle (0.1) is below the 0.2 confidence threshold.
    assert [(d.label, d.confidence) for d in found] == [("person", 0.9), ("knife", 0.6)]


def test_unknown_label_and_sha_mismatch_fail_closed(
    fake_ultralytics, prompts, tmp_path
):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    unknown = detectors.YoloeDetector(
        "yoloe26-s", str(weights), "cpu", 0.2, str(prompts), labels=frozenset({"gun"})
    )
    with pytest.raises(ValueError, match="not in prompt classes"):
        unknown.detect(image)
    wrong = detectors.YoloeDetector(
        "yoloe26-s", str(weights), "cpu", 0.2, str(prompts), prompts_sha256="0" * 64
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        wrong.detect(image)
    right = detectors.YoloeDetector(
        "yoloe26-s",
        str(weights),
        "cpu",
        0.2,
        str(prompts),
        prompts_sha256=hashlib.sha256(prompts.read_bytes()).hexdigest(),
    )
    assert right.detect(image)


def test_sample_times_is_start_of_second():
    times = [i / 10 for i in range(35)]  # 10 fps, 3.4 s
    assert bench.sample_times(times) == [0, 10, 20, 30]
    # A gap skips the missed seconds rather than back-filling them.
    assert bench.sample_times([0.0, 0.5, 2.6, 2.9, 3.0]) == [0, 2, 4]


def test_frame_margins_and_auc():
    margins = bench.frame_margins(
        [("knife", 0.3), ("knife", 0.7), ("bottle", 0.2)],
        {"bag_knife": ["knife"], "bag_alcohol_bottle": ["wine bottle"]},
    )
    assert margins == {"bag_knife": 0.7, "bag_alcohol_bottle": 0.0}
    rows = [
        {"reference": "yes", "margin": 0.9},
        {"reference": "yes", "margin": 0.2},
        {"reference": "no", "margin": 0.2},
        {"reference": "no", "margin": 0.1},
        {"reference": "no", "margin": None},
    ]
    result = bench.auc(rows)
    assert result["auc"] == pytest.approx((2 + 1.5) / 4)
    assert result["excluded_unknown"] == 1


def test_event_classes_must_match_events():
    with pytest.raises(ValueError):
        bench.load_event_classes(
            '{"bag_knife": ["knife"]}', ["bag_knife", "bag_alcohol_bottle"]
        )
    with pytest.raises(ValueError):
        bench.load_event_classes('{"bag_knife": []}', ["bag_knife"])


def _bundle(tmp_path, split, margins):
    samples = [
        {
            "number": i,
            "filename": f"v{i}.mp4",
            "event": "bag_knife",
            "proposed_answer": answer,
        }
        for i, (answer, _) in enumerate(margins)
    ]
    samples_path = tmp_path / f"{split}-samples.json"
    samples_path.write_text(json.dumps(samples), encoding="utf-8")
    bundle = tmp_path / split
    bundle.mkdir()
    with (bundle / "records.jsonl").open("w", encoding="utf-8") as handle:
        for i, (_, value) in enumerate(margins):
            handle.write(
                json.dumps(
                    {
                        "filename": f"v{i}.mp4",
                        "quality_reference": True,
                        "errors": None,
                        "predictions": {"bag_knife": {"margin": value}},
                        "last_frame_ingress": 1.0,
                        "classification_ready": 1.05,
                    }
                )
                + "\n"
            )
    run = {
        "protocol": bench.PROTOCOL,
        "split": split,
        "events": ["bag_knife"],
        "event_classes": {"bag_knife": ["knife"]},
        "samples_sha256": bench.sha256_file(samples_path),
        "detector": {
            "model": "yoloe26-s",
            "weights_sha256": "w",
            "prompts_sha256": "p",
        },
        "per_frame_infer_seconds": {},
        "host": {},
        "git_head": None,
    }
    (bundle / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return bundle, samples_path


def test_select_on_validation_then_report_test(tmp_path):
    val = [
        ("yes", 0.8),
        ("yes", 0.6),
        ("yes", 0.5),
        ("no", 0.3),
        ("no", 0.2),
        ("no", 0.1),
    ]
    bundle, samples = _bundle(tmp_path, "validation", val)
    out = tmp_path / "thresholds.json"
    assert (
        bench.main(
            [
                "select",
                "--bundle",
                str(bundle),
                "--samples",
                str(samples),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    frozen = json.loads(out.read_text(encoding="utf-8"))
    assert frozen["thresholds"]["bag_knife"] == pytest.approx(0.4)

    test_bundle, test_samples = _bundle(tmp_path, "test", [("yes", 0.45), ("no", 0.35)])
    with pytest.raises(ValueError, match="validation records only"):
        bench.main(
            [
                "select",
                "--bundle",
                str(test_bundle),
                "--samples",
                str(test_samples),
                "--output",
                str(tmp_path / "bad.json"),
            ]
        )
    report = tmp_path / "report"
    assert (
        bench.main(
            [
                "report",
                "--bundle",
                str(test_bundle),
                "--samples",
                str(test_samples),
                "--thresholds",
                str(out),
                "--output",
                str(report),
            ]
        )
        == 0
    )
    summary = json.loads((report / "detector-summary.json").read_text(encoding="utf-8"))
    knife = summary["by_event"]["bag_knife"]
    assert (knife["tp"], knife["tn"], knife["auc"]) == (1, 1, 1.0)
    assert summary["calibration"]["status"] == "validation_selected"


def test_report_fixed_threshold_is_marked_uncalibrated(tmp_path):
    bundle, samples = _bundle(tmp_path, "test", [("yes", 0.45), ("no", 0.35)])
    report = tmp_path / "fixed"
    bench.main(
        [
            "report",
            "--bundle",
            str(bundle),
            "--samples",
            str(samples),
            "--fixed-threshold",
            "0.4",
            "--output",
            str(report),
        ]
    )
    summary = json.loads((report / "detector-summary.json").read_text(encoding="utf-8"))
    assert summary["calibration"]["status"] == "fixed_pre_declared_uncalibrated"
    with pytest.raises(FileExistsError):
        bench.main(
            [
                "report",
                "--bundle",
                str(bundle),
                "--samples",
                str(samples),
                "--fixed-threshold",
                "0.4",
                "--output",
                str(report),
            ]
        )
