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


def test_worker_and_client_accept_warmed_cpu_yoloe(monkeypatch):
    import httpx

    from goodvision_harness.rich_labeling import RichLabelHTTPClient
    from workers.detector_rich_label.app import DetectorEngine

    detector = detectors.YoloeDetector("yoloe26-s", "unused.pt", "cpu", 0.2, "p.npz")
    monkeypatch.setattr(detector, "detect", lambda image: ())
    engine = DetectorEngine()
    monkeypatch.setattr(engine, "_get_detector", lambda key: detector)
    health = engine.health("yoloe26-s")
    assert health["ready"] is True
    assert health["gpu_ready"] is False
    assert health["provider_ready"] is True
    assert health["runtime"] == "ultralytics-yoloe"
    with RichLabelHTTPClient(
        "http://worker/v1/labels",
        mode="tracks",
        headers={"X-GoodVision-Detector-Model": "yoloe26-s"},
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=health)),
    ) as client:
        assert client.tracking_ready()
        health["runtime"] = "ultralytics"
        assert not client.tracking_ready()
        health["runtime"] = "ultralytics-yoloe"
        health["model"] = "yolo26-s"
        assert not client.tracking_ready()


def test_supplied_manifest_requires_every_selected_media(tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"fixture")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest is missing"):
        bench.verify_media([{"filename": "v.mp4"}], tmp_path, manifest)
    assert not bench.verify_media([{"filename": "v.mp4"}], tmp_path, None)["v.mp4"][
        "manifest_verified"
    ]


def test_stream_decoder_preserves_vfr_times_without_buffering(monkeypatch):
    import cv2

    class Capture:
        read_count = 0
        released = False
        timestamps = (0.0, 0.1, 0.9, 1.2, 2.4)

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 10.0
            return self.timestamps[self.read_count - 1] * 1000

        def read(self):
            if self.read_count == len(self.timestamps):
                return False, None
            self.read_count += 1
            return True, self.read_count

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    metadata = {}
    frames = bench.decode_frames("vfr.mp4", metadata)
    assert next(frames) == (0, 1, 0.0)
    assert capture.read_count == 1  # no whole-video buffering before inference
    assert list(frames) == [(3, 4, 1.2), (4, 5, 2.4)]
    assert capture.released
    assert metadata["frames"] == 5
    assert metadata["timestamp_fallback_frames"] == 0


@pytest.mark.parametrize(
    "mutation", ["protocol", "validation", "event", "imgsz", "nan"]
)
def test_frozen_thresholds_fail_closed(tmp_path, mutation):
    val, samples = _bundle(
        tmp_path,
        "validation",
        [
            ("yes", 0.8),
            ("yes", 0.6),
            ("yes", 0.5),
            ("no", 0.3),
            ("no", 0.2),
            ("no", 0.1),
        ],
    )
    thresholds = tmp_path / "thresholds.json"
    bench.main(
        [
            "select",
            "--bundle",
            str(val),
            "--samples",
            str(samples),
            "--output",
            str(thresholds),
        ]
    )
    test, test_samples = _bundle(tmp_path, "test", [("yes", 0.45), ("no", 0.35)])
    frozen = json.loads(thresholds.read_text(encoding="utf-8"))
    if mutation == "protocol":
        frozen["protocol"] = "another-protocol"
    elif mutation == "validation":
        frozen["validation_only"] = False
    elif mutation == "event":
        frozen["thresholds"] = {}
    elif mutation == "imgsz":
        frozen["detector"]["imgsz"] = 320
    else:
        frozen["thresholds"]["bag_knife"] = float("nan")
    thresholds.write_text(json.dumps(frozen), encoding="utf-8")
    output = tmp_path / "rejected-report"
    with pytest.raises(ValueError):
        bench.main(
            [
                "report",
                "--bundle",
                str(test),
                "--samples",
                str(test_samples),
                "--thresholds",
                str(thresholds),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


def test_older_ultralytics_has_actionable_error(fake_ultralytics, prompts, tmp_path):
    fake_ultralytics.YOLOE = type("OlderYoloe", (), {})
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    detector = detectors.YoloeDetector(
        "yoloe26-s", str(weights), "cpu", 0.2, str(prompts)
    )
    with pytest.raises(RuntimeError, match=r"ultralytics>=8\.4\.116"):
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_fixed_threshold_nonfinite_does_not_create_report(tmp_path, value):
    bundle, samples = _bundle(tmp_path, "test", [("yes", 0.5)])
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="finite"):
        bench.main(
            [
                "report",
                "--bundle",
                str(bundle),
                "--samples",
                str(samples),
                f"--fixed-threshold={value}",
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


def test_pipeline_crop_box_pads_and_clamps():
    from tools.detector_benchmark import pipeline

    # 20x20 box padded by its size on each side -> 60x60, kept inside the image.
    assert pipeline.crop_box((40, 40, 60, 60), 200, 100, 1.0, 10) == (20, 20, 80, 80)
    # Near the corner the window shifts inward instead of shrinking.
    assert pipeline.crop_box((0, 0, 10, 10), 200, 100, 1.0, 64) == (0, 0, 64, 64)
    # Never larger than the image.
    assert pipeline.crop_box((0, 0, 190, 90), 200, 100, 1.0, 10) == (0, 0, 200, 100)


def test_vlm1_proposer_parses_boxes_and_retries(monkeypatch, tmp_path):
    from tools.detector_benchmark import pipeline

    env = tmp_path / ".env"
    env.write_text("ULTRALYTICS_API_KEY=ul_test\n", encoding="utf-8")
    calls = []

    class _Response:
        def __init__(self, status, payload=None):
            self.status_code, self._payload, self.headers = status, payload, {}

        def raise_for_status(self):
            assert self.status_code == 200

        def json(self):
            return self._payload

    replies = [
        _Response(429),
        _Response(
            200,
            {
                "images": [
                    {
                        "results": [
                            {
                                "name": "knife",
                                "class": 0,
                                "box": {"x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0},
                            }
                        ]
                    }
                ]
            },
        ),
    ]

    def post(url, headers, data, files, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((url, headers["Authorization"], data))
        return replies.pop(0)

    monkeypatch.setitem(
        sys.modules,
        "requests",
        types.SimpleNamespace(post=post, RequestException=OSError),
    )
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    args = types.SimpleNamespace(detector="vlm1-2b", env_file=env)
    proposer = pipeline.Vlm1Proposer(args, {"knife", "alcohol bottle"})
    boxes = proposer.boxes(np.zeros((8, 8, 3), dtype=np.uint8))
    assert boxes == [("knife", 1.0, [1.0, 2.0, 3.0, 4.0])]
    assert len(calls) == 2
    assert calls[0][1] == "Bearer ul_test"
    assert calls[0][2] == {"model": "vlm-2b", "classes": ["alcohol bottle", "knife"]}


def test_videojev_crop_window_and_decision():
    from tools.detector_benchmark import videojev_crop as vc

    assert vc.window_times(2.0) == [0.8, 1.2, 1.6, 2.0]
    assert vc.window_times(0.5) == [0.1, 0.5]
    with pytest.raises(ValueError):
        vc.window_times(0.2)
    assert vc.decide([{"v": False}, {"v": True}], "v") == "yes"
    assert vc.decide([{"v": None}, {"v": None}], "v") == "unknown"
    assert vc.decide([{"v": None}, {"v": False}], "v") == "no"
