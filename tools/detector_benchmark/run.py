"""Score single-frame detectors (YOLO26 COCO, YOLOE-26 text prompts) on the
object questions of the current-frame benchmark.

Protocol ``detector-1fps-maxconf-v1``: decode each original video, take the
first frame at or after every whole second (1 FPS start-of-second, like the
native CLIP runner), run the detector at a low confidence floor, and give each
frame one score per event: the highest confidence among that event's mapped
classes (0.0 when none fired). A question's score is the maximum over its
frames, and it is positive when ``score > threshold`` (strict, as CLIP).

Records reuse the CLIP record format, so question scoring, quality and latency
come from ``tools.clip_benchmark.scoring`` unchanged.

Phases (each refuses to overwrite its output):

    collect  decode + detect one split, write records.jsonl and run.json
    select   pick per-event thresholds from VALIDATION records only
             (CLIP's widest-optimal-interval midpoint rule)
    report   score records with frozen thresholds from ``select`` or with a
             fixed pre-declared --fixed-threshold; adds per-event AUC

Never select on test records. A fixed threshold is reported as uncalibrated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.clip_benchmark import scoring  # noqa: E402

PROTOCOL = "detector-1fps-maxconf-v1"
CONF_FLOOR = 0.01
INTERVAL_SECONDS = 1.0
MODELS = {
    # key -> (engine, default weight file)
    "yolo26-s": ("yolo", "yolo26s.pt"),
    "yoloe26-s": ("yoloe", "yoloe-26s-seg.pt"),
    "yoloe26-m": ("yoloe", "yoloe-26m-seg.pt"),
}


# ---------------------------------------------------------------- utilities
def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


def git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_samples(path: Path, events: list[str]) -> list[dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("samples")
    if not isinstance(rows, list):
        raise ValueError("samples file must be a list or {'samples': [...]}")
    unknown = set(events) - set(scoring.EVENTS)
    if unknown:
        raise ValueError(f"unknown events: {sorted(unknown)}")
    selected = [row for row in rows if row.get("event") in events]
    if not selected:
        raise ValueError("no samples for the selected events")
    return selected


def load_event_classes(text: str, events: list[str]) -> dict[str, list[str]]:
    mapping = json.loads(text)
    if not isinstance(mapping, dict) or set(mapping) != set(events):
        raise ValueError("event classes must map exactly the selected events")
    for event, names in mapping.items():
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(n, str) or not n.strip() for n in names)
        ):
            raise ValueError(f"event {event}: classes must be non-empty strings")
    return {event: [n.strip() for n in names] for event, names in mapping.items()}


def verify_media(samples: list[dict], media_dir: Path, manifest: Path | None) -> dict:
    expected = {}
    if manifest is not None:
        raw = json.loads(Path(manifest).read_text(encoding="utf-8"))
        entries = (
            raw if isinstance(raw, list) else raw.get("files", raw.get("videos", []))
        )
        for entry in entries:
            if (
                isinstance(entry, dict)
                and entry.get("filename")
                and entry.get("sha256")
            ):
                expected[entry["filename"]] = entry["sha256"].lower()
    media = {}
    for name in sorted({row["filename"] for row in samples}):
        if manifest is not None and name not in expected:
            raise ValueError(f"manifest is missing a SHA-256 entry for {name}")
        path = Path(media_dir) / name
        if not path.is_file():
            raise FileNotFoundError(f"missing media: {path}")
        actual = sha256_file(path)
        if name in expected and expected[name] != actual:
            raise ValueError(f"sha256 mismatch for {name}")
        media[name] = {
            "path": str(path),
            "sha256": actual,
            "manifest_verified": name in expected,
        }
    return media


def sample_times(
    frame_times: list[float], interval: float = INTERVAL_SECONDS
) -> list[int]:
    """Indices of the first frame at or after each multiple of ``interval``."""
    picked, next_sample = [], 0.0
    for index, timestamp in enumerate(frame_times):
        if timestamp + 1e-8 < next_sample:
            continue
        picked.append(index)
        next_sample += (
            math.floor((timestamp - next_sample) / interval + 1e-8) + 1
        ) * interval
    return picked


def frame_margins(
    detections: list[tuple[str, float]], event_classes: dict[str, list[str]]
) -> dict[str, float]:
    """Per event: highest confidence among the mapped classes, else 0.0."""
    margins = {}
    for event, names in event_classes.items():
        wanted = set(names)
        scores = [conf for label, conf in detections if label in wanted]
        margins[event] = max(scores) if scores else 0.0
    return margins


def auc(rows: list[dict]) -> dict:
    """Mann-Whitney AUC over question scores; unknown scores are excluded."""
    pos = [
        r["margin"]
        for r in rows
        if r.get("reference") == "yes" and r.get("margin") is not None
    ]
    neg = [
        r["margin"]
        for r in rows
        if r.get("reference") == "no" and r.get("margin") is not None
    ]
    excluded = sum(r.get("margin") is None for r in rows)
    if not pos or not neg:
        return {
            "auc": None,
            "positives": len(pos),
            "negatives": len(neg),
            "excluded_unknown": excluded,
        }
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return {
        "auc": wins / (len(pos) * len(neg)),
        "positives": len(pos),
        "negatives": len(neg),
        "excluded_unknown": excluded,
    }


# ------------------------------------------------------------------ models
class Detector:
    """Thin ultralytics wrapper returning (label, conf) per box."""

    def __init__(
        self,
        key: str,
        weights: Path,
        device: str,
        prompts: Path | None,
        imgsz: int = 640,
    ) -> None:
        engine, _ = MODELS[key]
        import torch
        import ultralytics

        if engine == "yoloe":
            if prompts is None:
                raise ValueError(
                    f"{key} needs --prompts (NPZ from tools/yoloe_prompts.py)"
                )
            from ultralytics import YOLOE

            if not callable(getattr(YOLOE, "load_prompt_embeddings", None)):
                raise RuntimeError(
                    "YOLOE prompt NPZ support requires ultralytics>=8.4.116"
                )
            self.model = YOLOE(str(weights))
            self.model.load_prompt_embeddings(str(prompts))
        else:
            if prompts is not None:
                raise ValueError(f"{key} is a closed-vocabulary model; drop --prompts")
            from ultralytics import YOLO

            self.model = YOLO(str(weights))
        names = self.model.names
        self.names = (
            [names[i] for i in sorted(names)]
            if isinstance(names, dict)
            else list(names)
        )
        self.device, self.imgsz = device, imgsz
        self.identity = {
            "model": key,
            "engine": engine,
            "weights": Path(weights).name,
            "weights_sha256": sha256_file(weights),
            "prompts_sha256": sha256_file(prompts) if prompts else None,
            "classes": self.names if engine == "yoloe" else None,
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "device": device,
            "imgsz": imgsz,
            "conf_floor": CONF_FLOOR,
            "torch_threads": torch.get_num_threads(),
        }

    def __call__(self, image_bgr) -> list[tuple[str, float]]:
        result = self.model.predict(
            image_bgr,
            imgsz=self.imgsz,
            conf=CONF_FLOOR,
            device=self.device,
            verbose=False,
        )[0]
        if result.boxes is None:
            return []
        return [
            (self.names[int(c)], float(s))
            for c, s in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(), strict=True
            )
        ]


def decode_frames(path: str, metadata: dict):
    """Stream selected frames, preserving presentation timestamps when available.

    OpenCV backends without timestamps fall back to FPS metadata. Record that
    fallback explicitly; never retain an entire decoded video in memory.
    """
    import cv2

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"cannot open {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    metadata.update(frames=0, source_fps=fps, timestamp_fallback_frames=0)
    next_sample = 0.0
    previous = -1.0
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            msec = capture.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = msec / 1000.0
            if not math.isfinite(timestamp) or (index > 0 and timestamp == 0):
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError(f"no usable timestamps or FPS for {path}")
                timestamp = index / fps
                metadata["timestamp_fallback_frames"] += 1
            if timestamp < 0 or timestamp < previous:
                raise ValueError(f"non-monotonic video timestamps for {path}")
            previous = timestamp
            metadata["frames"] += 1
            if timestamp + 1e-8 >= next_sample:
                next_sample += (
                    math.floor((timestamp - next_sample) / INTERVAL_SECONDS + 1e-8) + 1
                ) * INTERVAL_SECONDS
                yield index, frame, timestamp
            index += 1
    finally:
        capture.release()


# ------------------------------------------------------------------ phases
def collect(args) -> int:
    events = args.events.split(",")
    samples = load_samples(args.samples, events)
    event_classes = load_event_classes(args.event_classes, events)
    media = verify_media(samples, args.media_dir, args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    detector = Detector(args.model, args.weights, args.device, args.prompts, args.imgsz)
    missing = {n for names in event_classes.values() for n in names} - set(
        detector.names
    )
    if missing:
        raise ValueError(f"event classes not in model vocabulary: {sorted(missing)}")
    import numpy as np

    detector(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8))  # warmup
    started = time.monotonic()
    infer_seconds = []
    with (args.output / "records.jsonl").open("x", encoding="utf-8") as handle:
        for name, info in media.items():
            for index, frame, timestamp in decode_frames(info["path"], info):
                ingress = time.monotonic()
                try:
                    detections = detector(frame)
                    ready = time.monotonic()
                    margins = frame_margins(detections, event_classes)
                    row = {
                        "predictions": {e: {"margin": m} for e, m in margins.items()},
                        "detections": sorted(detections, key=lambda d: -d[1])[:20],
                        "errors": None,
                        "classification_ready": ready,
                    }
                    infer_seconds.append(ready - ingress)
                except Exception as error:  # recorded, never filled in
                    row = {
                        "predictions": None,
                        "errors": str(error),
                        "classification_ready": None,
                    }
                handle.write(
                    json.dumps(
                        {
                            "filename": name,
                            "quality_reference": True,
                            "frame_index": index,
                            "timestamp_seconds": timestamp,
                            "source_times": [timestamp],
                            "last_frame_ingress": ingress,
                            **row,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
    run = {
        "protocol": PROTOCOL,
        "phase": "collect",
        "split": args.split,
        "recorded_at": now(),
        "git_head": git_head(),
        "detector": detector.identity,
        "events": events,
        "event_classes": event_classes,
        "interval_seconds": INTERVAL_SECONDS,
        "samples_file": str(args.samples),
        "samples_sha256": sha256_file(args.samples),
        "question_count": len(samples),
        "media": media,
        "wall_seconds": time.monotonic() - started,
        "per_frame_infer_seconds": scoring._distribution(infer_seconds),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "limits": [
            "Offline sequential decode: no paced multi-stream load.",
            "Per-frame time is detector predict only (pre/post-processing "
            "included), not end-to-end.",
        ],
    }
    write_new(args.output / "run.json", run)
    print(
        json.dumps(
            {
                "records": str(args.output / "records.jsonl"),
                "frames": len(infer_seconds),
                "p50_ms": round(run["per_frame_infer_seconds"]["p50"] * 1000, 1)
                if infer_seconds
                else None,
            }
        )
    )
    return 0


def _context(bundle: Path) -> tuple[dict, Path]:
    run = json.loads((bundle / "run.json").read_text(encoding="utf-8"))
    if run.get("protocol") != PROTOCOL:
        raise ValueError("bundle protocol mismatch")
    return run, bundle / "records.jsonl"


def select(args) -> int:
    run, records = _context(args.bundle)
    if run["split"] != "validation":
        raise ValueError("thresholds are selected on validation records only")
    samples = load_samples(args.samples, run["events"])
    if sha256_file(args.samples) != run["samples_sha256"]:
        raise ValueError("samples file differs from the collected bundle")
    rows, issues = scoring._read_records(records)
    if issues:
        raise ValueError("validation records unreadable")
    indexed = scoring._index(rows)
    thresholds, details = {}, {}
    for event in run["events"]:
        subset = [s for s in samples if s["event"] == event]
        tau, interval, intervals, _ = scoring._optimal_midpoint(
            subset, indexed, run["detector"]["model"]
        )
        thresholds[event] = tau
        details[event] = {
            "threshold": tau,
            "selected_interval": interval,
            "optimal_intervals": intervals,
            "validation_count": len(subset),
        }
    artifact = {
        "protocol": PROTOCOL,
        "selected_at": now(),
        "validation_only": True,
        "selection_rule": scoring.SELECTION_RULE,
        "detector": run["detector"],
        "event_classes": run["event_classes"],
        "thresholds": thresholds,
        "events": details,
        "validation_bundle": str(args.bundle),
    }
    write_new(args.output, artifact)
    print(json.dumps({"thresholds": thresholds, "sha256": sha256_file(args.output)}))
    return 0


def report(args) -> int:
    run, records = _context(args.bundle)
    samples = load_samples(args.samples, run["events"])
    if sha256_file(args.samples) != run["samples_sha256"]:
        raise ValueError("samples file differs from the collected bundle")
    if (args.thresholds is None) == (args.fixed_threshold is None):
        raise ValueError("give exactly one of --thresholds or --fixed-threshold")
    if args.thresholds is not None:
        frozen = json.loads(args.thresholds.read_text(encoding="utf-8"))
        if (
            frozen.get("protocol") != PROTOCOL
            or frozen.get("validation_only") is not True
            or frozen.get("selection_rule") != scoring.SELECTION_RULE
        ):
            raise ValueError(
                "frozen thresholds must be selected by this validation protocol"
            )
        if (
            frozen.get("detector", {}).get("weights_sha256")
            != run["detector"]["weights_sha256"]
            or frozen.get("detector", {}).get("prompts_sha256")
            != run["detector"]["prompts_sha256"]
            or frozen.get("event_classes") != run["event_classes"]
        ):
            raise ValueError(
                "frozen thresholds belong to a different detector or prompt set"
            )
        # Thresholds are specific to the inference configuration, not just weights.
        for key in (
            "model",
            "engine",
            "classes",
            "imgsz",
            "conf_floor",
            "device",
            "ultralytics",
            "torch",
        ):
            if frozen["detector"].get(key) != run["detector"].get(key):
                raise ValueError(f"frozen thresholds use a different detector {key}")
        chosen = frozen["thresholds"]
        if not isinstance(chosen, dict) or set(chosen) != set(run["events"]):
            raise ValueError(
                "frozen thresholds must contain exactly the selected events"
            )
        if any(
            type(v) not in (int, float) or not math.isfinite(v) for v in chosen.values()
        ):
            raise ValueError("frozen thresholds must be finite numbers")
        calibration = {
            "status": "validation_selected",
            "thresholds_sha256": sha256_file(args.thresholds),
        }
    else:
        if not math.isfinite(args.fixed_threshold):
            raise ValueError("fixed threshold must be finite")
        chosen = dict.fromkeys(run["events"], float(args.fixed_threshold))
        calibration = {
            "status": "fixed_pre_declared_uncalibrated",
            "note": "Not selected on validation; do not compare with tuned "
            "models as calibrated.",
        }
    thresholds = {event: float(chosen.get(event, 0.0)) for event in scoring.EVENTS}
    args.output.mkdir(parents=True, exist_ok=False)
    summary = scoring.evaluate(
        records, samples, thresholds, args.output, run["detector"]["model"]
    )
    per_question = json.loads(
        (args.output / "per-question.json").read_text(encoding="utf-8")
    )["questions"]
    extra = {
        "protocol": PROTOCOL,
        "split": run["split"],
        "detector": run["detector"],
        "event_classes": run["event_classes"],
        "calibration": calibration,
        "thresholds": {e: thresholds[e] for e in run["events"]},
        "by_event": {
            e: {
                **summary["by_event"][e],
                **auc([r for r in per_question if r["event"] == e]),
            }
            for e in run["events"]
        },
        "per_frame_infer_seconds": run["per_frame_infer_seconds"],
        "host": run["host"],
        "git_head": run["git_head"],
    }
    write_new(args.output / "detector-summary.json", extra)
    print(
        json.dumps(
            {
                e: {
                    k: extra["by_event"][e][k]
                    for k in (
                        "auc",
                        "tp",
                        "fp",
                        "fn",
                        "tn",
                        "precision",
                        "recall",
                        "accuracy",
                    )
                }
                for e in run["events"]
            },
            indent=1,
        )
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="phase", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--split", choices=("validation", "test"), required=True)
    c.add_argument("--samples", type=Path, required=True)
    c.add_argument("--media-dir", type=Path, required=True)
    c.add_argument("--manifest", type=Path)
    c.add_argument("--events", default="bag_knife,bag_alcohol_bottle")
    c.add_argument(
        "--event-classes",
        required=True,
        help='JSON, e.g. {"bag_knife":["knife"],"bag_alcohol_bottle":["bottle"]}',
    )
    c.add_argument("--model", choices=sorted(MODELS), required=True)
    c.add_argument("--weights", type=Path, required=True)
    c.add_argument("--prompts", type=Path)
    c.add_argument("--device", default="cpu")
    c.add_argument("--imgsz", type=int, default=640)
    c.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("select")
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--samples", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--bundle", type=Path, required=True)
    r.add_argument("--samples", type=Path, required=True)
    r.add_argument("--thresholds", type=Path)
    r.add_argument("--fixed-threshold", type=float)
    r.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args, "output", None) is not None and args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    return {"collect": collect, "select": select, "report": report}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
