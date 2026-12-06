"""Detector crop -> native VideoJev: does a VLM1/YOLO crop help VideoJev?

Protocol ``detector-crop-videojev-v1``. Experiment only, not a benchmark row.
It reuses the boxes of a finished ``pipeline.py`` run (``--proposals``), so the
crop arm reuses the final-frame rectangle, and no detector is called. The
VideoJev input is NOT identical to the single-frame VLM input: it also includes
earlier frames with the same rectangle (no tracking), and uses its native
question envelope and independent JPEG encoding.

For every frame time t of that run, VideoJev gets a 4-frame window ending at t
(2.5 FPS spacing: t-1.2, t-0.8, t-0.4, t; times below 0 are dropped). Arms:

    whole   720-px whole frames; one request answers every event of the frame
    crop    the frame-t proposal rectangle, applied to all window frames,
            resized to at most 720 px wide. No proposal: the frame scores
            "absent" without a call.

Questions are the six native scene questions plus the two 翻包 demo questions
(tools/bag_demo/videojev_bag.py). Event -> question id: weapon -> scene/weapon,
smoking -> scene/smoking, bag_knife -> scene/bag_knife, bag_alcohol_bottle ->
scene/bag_alcohol. Frame verdict is VideoJev's native choice (present / absent /
insufficient), no threshold. A question is yes when any frame is present,
unknown when every frame failed or was insufficient, otherwise no. The option-A
probability is recorded per frame, and a 0.95-gated variant is reported (the
demo's knife gate, uncalibrated).

Needs the native scorer on --endpoint (tools/start_bag_demo.py tunnels :8093).
--media-dir explicitly selects local source files; saved paths are not trusted,
and every selected file must match its saved SHA-256 before decoding or sending.
Non-loopback endpoints require --allow-remote-media for authorized media.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tools.detector_benchmark import pipeline as pl  # noqa: E402
from tools.detector_benchmark import run as det  # noqa: E402

PROTOCOL = "detector-crop-videojev-v1"
ARMS = ("whole", "crop")
QUESTION_ID = {
    "weapon": "scene/weapon",
    "smoking": "scene/smoking",
    "bag_knife": "scene/bag_knife",
    "bag_alcohol_bottle": "scene/bag_alcohol",
}
SPACING = 0.4  # the scorer pins fps == 2.5
WINDOW = 4
GATE = 0.95


def window_times(t):
    if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
        raise ValueError("frame time must be finite and nonnegative")
    times = [round(t - SPACING * k, 6) for k in range(WINDOW - 1, -1, -1)]
    times = [x for x in times if x >= 0]
    if len(times) < 2:
        raise ValueError(f"frame time {t} leaves fewer than 2 window frames")
    return times


def encode(image, crop=None):
    if crop is not None:
        left, top, right, bottom = crop
        height, width = image.shape[:2]
        if not 0 <= left < right <= width or not 0 <= top < bottom <= height:
            raise ValueError("saved crop exceeds source frame dimensions")
        image = image[top:bottom, left:right]
    _, buf = pl.jpeg_uri(image)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def load_proposals(path, events):
    """(video, t) -> {event: crop rectangle or None}, from a pipeline.py run."""
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    if run.get("protocol") != pl.PROTOCOL:
        raise ValueError("--proposals must be a detector-crop-vlm-v1 results.json")
    frames = {}
    questions = {}
    for event in events:
        rows = run["questions"].get(f"detector/{event}")
        if rows is None:
            raise ValueError(f"proposal run has no detector arm for {event}")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"proposal run has no questions for {event}")
        questions[event] = rows
        seen = set()
        for row in rows:
            if row["reference"] not in ("yes", "no") or not row["frames"]:
                raise ValueError("invalid reference or empty proposal frames")
            if row["filename"] in seen:
                raise ValueError("duplicate video question in proposal run")
            seen.add(row["filename"])
            seen_times = set()
            for f in row["frames"]:
                t = f["time_s"]
                window_times(t)
                if t in seen_times:
                    raise ValueError("duplicate proposal frame time")
                seen_times.add(t)
                prop = f["proposal"]
                crop = None if prop is None else prop["crop"]
                if crop is not None and (
                    not isinstance(crop, list)
                    or len(crop) != 4
                    or any(type(v) is not int for v in crop)
                    or not 0 <= crop[0] < crop[2]
                    or not 0 <= crop[1] < crop[3]
                ):
                    raise ValueError("invalid proposal crop rectangle")
                frames.setdefault((row["filename"], t), {})[event] = crop
    return run, frames, questions


def frame_verdict(raw, questions, qid):
    from tools.bag_demo.videojev_bag import _present_probability
    from tools.videojev_probe.contract import parse_choices

    return parse_choices(raw, questions)[qid], _present_probability(raw, qid)


def verified_media(run, videos, media_dir):
    """Ignore embedded paths; verify all selected bytes before any network call."""
    media = {}
    for name in videos:
        path = pl.media_path(media_dir, name)
        expected = run["media"][name].get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"missing media SHA-256 for {name}")
        if det.sha256_file(path) != expected.lower():
            raise ValueError(f"media SHA-256 mismatch for {name}")
        media[name] = path
    return media


def validate_endpoint(endpoint, allow_remote_media):
    url = urlsplit(endpoint)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("endpoint must be an HTTP(S) URL without credentials/query")
    try:
        local = ipaddress.ip_address(url.hostname).is_loopback
    except ValueError:
        local = url.hostname.lower() == "localhost"
    if not local and not allow_remote_media:
        raise ValueError("remote endpoint requires --allow-remote-media")


def score_window(endpoint, path, t, crop, session, records):
    """One logical request; audit successful, retried and failed requests alike."""
    import httpx

    from goodvision_harness.videojev_core import MODEL, REVISION
    from tools.bag_demo.videojev_bag import build_questions, request_body, window_for

    request_id = uuid4().hex
    record = {"request_id": request_id, "ok": False, "attempts": []}
    started = time.perf_counter()
    try:
        times = window_times(t)
        record["times"] = times
        images = [encode(pl.decode_full(path, x), crop) for x in times]
        questions = build_questions(window_for(times))
        body = request_body(images, questions, request_id=request_id, session=session)
        record["request_sha256"] = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()
        ).hexdigest()
        for attempt in range(3):
            trace = {"attempt": attempt + 1, "ok": False}
            attempt_started = time.perf_counter()
            try:
                response = httpx.post(
                    f"{endpoint.rstrip('/')}/predict",
                    json=body,
                    timeout=120.0,
                    trust_env=False,
                )
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or (
                    payload.get("model"),
                    payload.get("revision"),
                    payload.get("request_id"),
                ) != (MODEL, REVISION, request_id):
                    raise ValueError("scorer response identity mismatch")
                json.dumps(payload, allow_nan=False)
                out = {
                    q["id"]: frame_verdict(payload["raw"], questions, q["id"])
                    for q in questions
                }
                for _, probability in out.values():
                    if probability is not None and not 0 <= probability <= 1:
                        raise ValueError("invalid present probability")
                trace["ok"] = True
                record.update(
                    ok=True,
                    timings=payload.get("timings"),
                    model=MODEL,
                    revision=REVISION,
                )
                return out
            except Exception as error:  # Audit only types; never echo provider bodies.
                trace["error"] = type(error).__name__
            finally:
                trace["elapsed_s"] = time.perf_counter() - attempt_started
                record["attempts"].append(trace)
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    except Exception as error:  # Decode/encoding failures are explicit unknowns too.
        record["error"] = type(error).__name__
    finally:
        record["elapsed_s"] = time.perf_counter() - started
        records.append(record)
    return None


def gated_verdict(verdict, probability):
    if verdict is not True:
        return verdict
    if probability is None:
        return None
    return probability >= GATE


def decide(frames, key):
    verdicts = [f[key] for f in frames]
    if any(v is True for v in verdicts):
        return "yes"
    if all(v is None for v in verdicts):
        return "unknown"
    return "no"


def summarize(results):
    table = {}
    for (arm, event), rows in sorted(results.items()):
        for variant, key in (("native", "pred"), ("gate0.95", "pred_gated")):
            counts = dict(tp=0, fp=0, fn=0, tn=0, unknown=0)
            for row in rows:
                pred = row[key]
                if pred == "unknown":
                    counts["unknown"] += 1
                    continue
                yes, ref = pred == "yes", row["reference"] == "yes"
                counts[
                    "tp" if yes and ref else "fp" if yes else "fn" if ref else "tn"
                ] += 1
            table[f"{arm}/{event}/{variant}"] = {
                **counts,
                "questions": len(rows),
                # A whole-frame request answers several events; not additive API calls.
                "question_frame_evaluations": sum(
                    f["called"] for r in rows for f in r["frames"]
                ),
            }
    return table


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--proposals", type=Path, required=True)
    p.add_argument("--media-dir", type=Path, required=True)
    p.add_argument(
        "--allow-remote-media",
        action="store_true",
        help="confirm authorization to send selected media to remote scorer",
    )
    p.add_argument("--events", default=",".join(QUESTION_ID))
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--endpoint", default="http://127.0.0.1:8093")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit-videos", type=int, help="smoke test: first N videos")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    arms, events = args.arms.split(","), args.events.split(",")
    if (
        set(arms) - set(ARMS)
        or set(events) - set(QUESTION_ID)
        or len(set(arms)) != len(arms)
        or len(set(events)) != len(events)
    ):
        raise ValueError("unknown arm or event")
    if args.workers < 1 or (args.limit_videos is not None and args.limit_videos < 1):
        p.error("workers and limit-videos must be positive")
    validate_endpoint(args.endpoint, args.allow_remote_media)
    proposals_sha = det.sha256_file(args.proposals)
    run, frames, questions = load_proposals(args.proposals, events)
    videos = sorted({name for name, _ in frames})
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    media = verified_media(run, videos, args.media_dir)
    keep = set(videos)
    session = f"vlm1-videojev-{uuid4().hex[:8]}"
    requests = []

    # Work items: whole = one per frame; crop = one per (frame, event with a box).
    jobs = []
    for (name, t), per_event in sorted(frames.items()):
        if name not in keep:
            continue
        if "whole" in arms:
            jobs.append(("whole", name, t, None, None))
        if "crop" in arms:
            for event, crop in per_event.items():
                if crop is not None:
                    jobs.append(("crop", name, t, event, tuple(crop)))
    print(f"{len(jobs)} VideoJev requests", file=sys.stderr, flush=True)

    def job(item):
        arm, name, t, event, crop = item
        records = []
        out = score_window(args.endpoint, media[name], t, crop, session, records)
        for record in records:
            record.update(arm=arm, filename=name, time_s=t, event=event, crop=crop)
            requests.append(record)
        return item, out

    answers = {}
    started = time.monotonic()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for item, out in pool.map(job, jobs):
            answers[item[:4]] = out
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"videojev {done}/{len(jobs)}", file=sys.stderr, flush=True)
    wall = time.monotonic() - started

    results = {}
    for arm in arms:
        for event in events:
            qid = QUESTION_ID[event]
            for row in questions[event]:
                if row["filename"] not in keep:
                    continue
                out_frames = []
                for f in row["frames"]:
                    t = f["time_s"]
                    crop = frames[(row["filename"], t)][event]
                    if arm == "crop" and crop is None:
                        out_frames.append(
                            dict(time_s=t, called=False, verdict=False, p=None)
                        )
                        continue
                    out = answers.get(
                        (arm, row["filename"], t, event if arm == "crop" else None)
                    )
                    verdict, prob = (None, None) if out is None else out[qid]
                    out_frames.append(
                        dict(time_s=t, called=True, verdict=verdict, p=prob, crop=crop)
                    )
                for f in out_frames:
                    f["gated"] = gated_verdict(f["verdict"], f["p"])
                results.setdefault((arm, event), []).append(
                    {
                        "number": row["number"],
                        "filename": row["filename"],
                        "reference": row["reference"],
                        "pred": decide(out_frames, "verdict"),
                        "pred_gated": decide(out_frames, "gated"),
                        "max_p": max(
                            (f["p"] for f in out_frames if f["p"] is not None),
                            default=None,
                        ),
                        "frames": out_frames,
                    }
                )
    summary = summarize(results)
    args.output.mkdir(parents=True)
    det.write_new(
        args.output / "results.json",
        {
            "protocol": PROTOCOL,
            "recorded_at": det.now(),
            "git_head": det.git_head(),
            "proposals": {
                "path": str(args.proposals),
                "sha256": proposals_sha,
                "detector": run["detector"],
                "pad": run["pad"],
                "min_crop": run["min_crop"],
                "samples_sha256": run["samples_sha256"],
            },
            "window": {"frames": WINDOW, "spacing_s": SPACING},
            "question_ids": {e: QUESTION_ID[e] for e in events},
            "gate_variant": GATE,
            "arms": arms,
            "videos": len(videos),
            "requests": len(jobs),
            "requests_by_arm": {
                arm: sum(item[0] == arm for item in jobs) for arm in arms
            },
            "request_records": sorted(
                requests,
                key=lambda r: (r["arm"], r["filename"], r["time_s"], r["event"] or ""),
            ),
            "failed_requests": [record for record in requests if not record["ok"]],
            "media": {
                name: {"sha256": run["media"][name]["sha256"], "verified": True}
                for name in videos
            },
            "wall_seconds": wall,
            "summary": summary,
            "questions": {f"{a}/{e}": rows for (a, e), rows in results.items()},
        },
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
