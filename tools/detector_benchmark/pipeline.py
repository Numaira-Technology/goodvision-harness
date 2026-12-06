"""Detector as a front-end: does a YOLO crop help a VLM answer the object question?

Protocol ``detector-crop-vlm-v1``. Every arm uses the same frames, the same
model and the frozen language envelope of ``tools/event_benchmark/run_eval.py``
(question core + compact JSON boolean, temperature 0, 1 FPS midpoint frames,
max-frame score >= 0.5). Arms:

    whole       the VLM sees the 720-px whole frame (reference arm)
    crop        the detector proposes the best box of the event's classes; the VLM
                sees only that crop. A frame with no box above --proposal-conf
                scores 0 without a VLM call (this is the cost saving).
    whole+crop  the VLM sees the whole frame and the crop; frames with no box
                fall back to the whole frame alone.
    detector    no VLM: a frame scores 1 when the detector proposed a box of
                the event's classes (detector-only answer, for reference).

--detector also accepts the hosted Ultralytics VLM1 (vlm1-4b / vlm1-2b, key
ULTRALYTICS_API_KEY in --env-file). VLM1 returns boxes without confidence, so
every returned box counts as a proposal. Frames are uploaded to Ultralytics.
Hosted proposers or VLM arms require --allow-remote-media after verifying that
you are authorized to send the selected media to those providers.

The detector runs once per frame, on the full-resolution frame. Crops are the box
expanded by --pad times its size on every side, at least --min-crop px, then
resized to at most 720 px wide. Results and crops go to --output only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.detector_benchmark import run as det  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "frozen_run_eval", ROOT / "tools" / "event_benchmark" / "run_eval.py"
)
rv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rv)

PROTOCOL = "detector-crop-vlm-v1"
ARMS = ("whole", "crop", "whole+crop", "detector")
VLM1 = {"vlm1-4b": "vlm-4b", "vlm1-2b": "vlm-2b"}
VLM1_URL = "https://api.ultralytics.com/v1/predict"
CROP_NOTE = "Second image: a zoomed crop of a candidate region from the same frame."


def api_key(env_file: Path, name: str = "OPENROUTER_API_KEY") -> str:
    for line in Path(env_file).read_text(encoding="utf-8").splitlines():
        if line.startswith(name + "="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value.strip():
                return value
            break
    raise SystemExit(f"{name} not found in {env_file}")


def media_path(media_dir: Path, name: str) -> Path:
    """Resolve only local media explicitly selected beneath --media-dir."""
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("media filename must be relative to --media-dir")
    root = Path(media_dir).resolve(strict=True)
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("media must be a file beneath --media-dir")
    return path


def retry_delay(value, fallback):
    """Retry-After supports both delta seconds and HTTP dates; cap stalled runs."""
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            delay = (date - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            delay = fallback
    return min(max(delay, 0), 60) if math.isfinite(delay) else fallback


def decode_full(path: Path, t: float):
    import cv2
    import numpy as np

    raw = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            str(t),
            "-i",
            str(path),
            "-vframes",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=rv.TIMEOUT,
    ).stdout
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("decode failed")
    return image


def crop_box(xyxy, width, height, pad, min_crop):
    """Square-ish crop around a box, padded, clamped to the image."""
    x1, y1, x2, y2 = xyxy
    if (
        not all(math.isfinite(v) for v in (x1, y1, x2, y2, pad))
        or x2 <= x1
        or y2 <= y1
        or width <= 0
        or height <= 0
        or pad < 0
        or min_crop < 1
        or x2 <= 0
        or y2 <= 0
        or x1 >= width
        or y1 >= height
    ):
        raise ValueError("invalid proposal box or crop dimensions")
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = max(bw * (1 + 2 * pad), min_crop)
    h = max(bh * (1 + 2 * pad), min_crop)
    w, h = min(w, width), min(h, height)
    left = min(max(cx - w / 2, 0), width - w)
    top = min(max(cy - h / 2, 0), height - h)
    return int(left), int(top), int(left + w), int(top + h)


def jpeg_uri(image, max_width=rv.FRAME_WIDTH):
    import cv2

    h, w = image.shape[:2]
    if w > max_width:
        image = cv2.resize(
            image, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("jpeg encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), buf


def two_image_body(model, qcore, whole_uri, crop_uri):
    _, body = rv.build_request("language", model, qcore, whole_uri)
    body["messages"][0]["content"] += [
        {"type": "text", "text": CROP_NOTE},
        {"type": "image_url", "image_url": {"url": crop_uri}},
    ]
    return body


def score_body(body, key, attempts):
    """run_eval's retry policy, for a body we built ourselves."""
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    for index in range(rv.RETRIES):
        record = {"attempt": index + 1, "request_sha256": digest, "ok": False}
        started = time.perf_counter()
        try:
            payload = rv._post(rv.CHAT_URL, body, key)
            score = rv.parse_answer(payload, "language")
            usage = payload.get("usage") or {}
            record.update(
                ok=True,
                score=score,
                provider=payload.get("provider"),
                prompt_tokens=usage.get("prompt_tokens"),
                cost=usage.get("cost"),
            )
            return score
        except Exception as error:
            record["error"] = (
                "http_" + str(error.code)
                if hasattr(error, "code")
                else type(error).__name__
            )
        finally:
            record["elapsed_s"] = time.perf_counter() - started
            attempts.append(record)
        time.sleep(1)
    return None


def plan_frames(args, samples, media, detector, event_classes):
    """Decode + detect once per (video, time); build crops per event.

    Frames run on --proposer-workers threads (hosted proposers only; a local
    model runs one frame at a time). Crops are built only for the events the
    video is actually asked about.
    """
    crops_dir = args.output / "crops"
    crops_dir.mkdir(parents=True)
    asked = {}
    for sample in samples:
        asked.setdefault(sample["filename"], set()).add(sample["event"])
    tasks = []
    for name, info in media.items():
        path = Path(info["path"])
        for t in rv.frame_times(rv.probe_duration(path), 1.0):
            tasks.append((name, path, t))

    def job(task):
        name, path, t = task
        image = decode_full(path, t)
        h, w = image.shape[:2]
        started = time.perf_counter()
        boxes = detector.boxes(image)
        detect_s = time.perf_counter() - started
        whole_uri = rv.frame_uri(path, t)
        per_event = {}
        for event, names in event_classes.items():
            if event not in asked.get(name, ()):
                continue
            cands = [b for b in boxes if b[0] in names and b[1] >= args.proposal_conf]
            if not cands:
                per_event[event] = None
                continue
            label, conf, xyxy = max(cands, key=lambda b: b[1])
            box = crop_box(xyxy, w, h, args.pad, args.min_crop)
            uri, buf = jpeg_uri(image[box[1] : box[3], box[0] : box[2]])
            token = hashlib.sha256(f"{name}/{event}/{t!r}".encode()).hexdigest()[:24]
            file = crops_dir / f"{token}.jpg"
            file.write_bytes(buf.tobytes())
            per_event[event] = {
                "label": label,
                "conf": conf,
                "box": list(xyxy),
                "crop": list(box),
                "uri": uri,
                "file": file.name,
            }
        return (name, t), {
            "whole_uri": whole_uri,
            "events": per_event,
            "detect_s": detect_s,
            "boxes": [[b[0], b[1]] for b in boxes],
        }

    frames = {}
    done = 0
    with ThreadPoolExecutor(max_workers=args.proposer_workers) as pool:
        for key, value in pool.map(job, tasks):
            frames[key] = value
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(f"proposals {done}/{len(tasks)}", file=sys.stderr, flush=True)
    return frames


class Proposer:
    def __init__(self, args):
        self.inner = det.Detector(
            args.detector, args.weights, args.device, args.prompts, args.imgsz
        )
        self.identity = self.inner.identity

    def boxes(self, image):
        result = self.inner.model.predict(
            image,
            imgsz=self.inner.imgsz,
            conf=det.CONF_FLOOR,
            device=self.inner.device,
            verbose=False,
        )[0]
        if result.boxes is None:
            return []
        return [
            (self.inner.names[int(c)], float(s), [float(v) for v in xyxy])
            for c, s, xyxy in zip(
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
                strict=True,
            )
        ]


class Vlm1Proposer:
    """Hosted Ultralytics VLM1: class names in, pixel boxes out, no confidence."""

    def __init__(self, args, classes):
        self.model = VLM1[args.detector]
        self.classes = sorted(classes)
        self.key = api_key(args.env_file, "ULTRALYTICS_API_KEY")
        self.request_seconds = []
        self.identity = {
            "model": args.detector,
            "engine": "ultralytics-vlm1",
            "api_model": self.model,
            "classes": self.classes,
            "endpoint": VLM1_URL,
            "confidence": "none (every box = 1.0)",
        }

    def boxes(self, image):
        import cv2
        import requests

        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("jpeg encode failed")
        for attempt in range(5):
            started = time.perf_counter()
            try:
                response = requests.post(
                    VLM1_URL,
                    headers={"Authorization": "Bearer " + self.key},
                    data={"model": self.model, "classes": self.classes},
                    files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
                    timeout=(10, 15),
                    allow_redirects=False,
                )
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
                continue
            if response.status_code in (429, 503) and attempt < 4:
                time.sleep(retry_delay(response.headers.get("Retry-After"), 2**attempt))
                continue
            if 300 <= response.status_code < 400:
                raise ValueError("VLM1 redirects are disabled")
            response.raise_for_status()
            self.request_seconds.append(time.perf_counter() - started)
            out = []
            for item in response.json()["images"][0].get("results", []):
                box = item["box"]
                out.append(
                    (item["name"], 1.0, [box["x1"], box["y1"], box["x2"], box["y2"]])
                )
            return out
        raise RuntimeError("VLM1 request kept failing")


def run_arm(arm, sample, times, frames, model, key):
    qcore = rv.question_core(sample["question"])
    event, name = sample["event"], sample["filename"]
    out = []
    for t in times:
        frame = frames[(name, t)]
        cand = frame["events"][event]
        row = {
            "time_s": t,
            "attempts": [],
            "called": True,
            "proposal": None
            if cand is None
            else {k: cand[k] for k in ("label", "conf", "box", "crop", "file")},
        }
        if arm == "detector":
            row.update(called=False, score=1.0 if cand is not None else 0.0)
            out.append(row)
            continue
        if arm == "whole" or (arm == "whole+crop" and cand is None):
            _, body = rv.build_request("language", model, qcore, frame["whole_uri"])
        elif arm == "crop":
            if cand is None:
                row.update(called=False, score=0.0)
                out.append(row)
                continue
            _, body = rv.build_request("language", model, qcore, cand["uri"])
        else:
            body = two_image_body(model, qcore, frame["whole_uri"], cand["uri"])
        row["score"] = score_body(body, key, row["attempts"])
        out.append(row)
    return out


def summarize(results):
    table = {}
    for (arm, event), rows in sorted(results.items()):
        counts = dict(tp=0, fp=0, fn=0, tn=0, unknown=0)
        calls = frames = cost = 0
        for row in rows:
            frames += len(row["frames"])
            calls += sum(f["called"] for f in row["frames"])
            cost += sum(
                (a.get("cost") or 0) for f in row["frames"] for a in f["attempts"]
            )
            if row["pred"] == "unknown":
                counts["unknown"] += 1
                continue
            yes, ref = row["pred"] == "yes", row["reference"] == "yes"
            counts["tp" if yes and ref else "fp" if yes else "fn" if ref else "tn"] += 1
        table[f"{arm}/{event}"] = {
            **counts,
            "questions": len(rows),
            "frames": frames,
            "vlm_calls": calls,
            "reported_cost_usd": cost,
        }
    return table


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--media-dir", type=Path, required=True)
    p.add_argument("--events", default="bag_knife,bag_alcohol_bottle")
    p.add_argument("--event-classes", required=True)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--detector", choices=sorted([*det.MODELS, *VLM1]), required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--prompts", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--proposal-conf", type=float, default=0.05)
    p.add_argument("--pad", type=float, default=1.0)
    p.add_argument("--min-crop", type=int, default=256)
    p.add_argument("--model", default=rv.CANDIDATES["qwen"][0])
    p.add_argument("--env-file", type=Path, default=ROOT / ".env")
    p.add_argument("--workers", type=int, default=4, help="parallel VLM questions")
    p.add_argument(
        "--proposer-workers",
        type=int,
        default=1,
        help="parallel frames for a hosted proposer (VLM1); local models use 1",
    )
    p.add_argument(
        "--allow-remote-media",
        action="store_true",
        help="confirm authorization to upload selected frames to hosted providers",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    arms = args.arms.split(",")
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError(f"arms must be among {ARMS}")
    if (
        args.workers < 1
        or args.proposer_workers < 1
        or args.imgsz < 1
        or args.min_crop < 1
        or not math.isfinite(args.pad)
        or args.pad < 0
        or not math.isfinite(args.proposal_conf)
        or not 0 <= args.proposal_conf <= 1
    ):
        p.error("invalid worker count, image/crop size, padding or confidence")
    hosted = args.detector in VLM1
    needs_vlm = any(arm != "detector" for arm in arms)
    if (hosted or needs_vlm) and not args.allow_remote_media:
        p.error("hosted inference requires --allow-remote-media for authorized media")
    if not hosted:
        if args.weights is None:
            p.error("--weights is required for local detectors")
        if args.proposer_workers != 1:
            p.error("--proposer-workers applies to hosted proposers only")
        if args.proposal_conf < det.CONF_FLOOR:
            p.error(
                "--proposal-conf cannot be below the local detector confidence floor"
            )
    events = args.events.split(",")
    if len(set(events)) != len(events):
        p.error("duplicate events")
    samples = det.load_samples(args.samples, events)
    event_classes = det.load_event_classes(args.event_classes, events)
    for sample in samples:
        media_path(args.media_dir, sample["filename"])
    media = det.verify_media(samples, args.media_dir, args.manifest)
    key = api_key(args.env_file) if needs_vlm else None
    if args.detector in VLM1:
        classes = {n for names in event_classes.values() for n in names}
        detector = Vlm1Proposer(args, classes)
    else:
        detector = Proposer(args)
    args.output.mkdir(parents=True)
    frames = plan_frames(args, samples, media, detector, event_classes)
    times_by_video = {}
    for name, t in frames:
        times_by_video.setdefault(name, []).append(t)

    jobs = [(arm, s) for arm in arms for s in samples]
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                run_arm,
                arm,
                s,
                sorted(times_by_video[s["filename"]]),
                frames,
                args.model,
                key,
            ): (arm, s)
            for arm, s in jobs
        }
        results = {}
        for future, (arm, s) in futures.items():
            rows = future.result()
            scores = [r["score"] for r in rows]
            failed = any(v is None for v in scores)
            best = max((v for v in scores if v is not None), default=0.0)
            pred = "unknown" if failed else "yes" if best >= rv.GATE else "no"
            results.setdefault((arm, s["event"]), []).append(
                {
                    "number": s.get("number"),
                    "filename": s["filename"],
                    "reference": s["proposed_answer"],
                    "score": best,
                    "pred": pred,
                    "frames": rows,
                }
            )
    summary = summarize(results)
    det.write_new(
        args.output / "results.json",
        {
            "protocol": PROTOCOL,
            "recorded_at": det.now(),
            "git_head": det.git_head(),
            "model": args.model,
            "arms": arms,
            "detector": detector.identity,
            "event_classes": event_classes,
            "proposal_conf": args.proposal_conf,
            "pad": args.pad,
            "min_crop": args.min_crop,
            "gate": rv.GATE,
            "samples_sha256": det.sha256_file(args.samples),
            "media": media,
            "wall_seconds": time.monotonic() - started,
            "detect_seconds": det.scoring._distribution(
                [f["detect_s"] for f in frames.values()]
            ),
            "summary": summary,
            "questions": {f"{a}/{e}": rows for (a, e), rows in results.items()},
        },
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
