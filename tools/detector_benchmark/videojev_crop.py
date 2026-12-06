"""Detector crop -> native VideoJev: does a VLM1/YOLO crop help VideoJev?

Protocol ``detector-crop-videojev-v1``. Experiment only, not a benchmark row.
It reuses the boxes of a finished ``pipeline.py`` run (``--proposals``), so the
crop arm sees exactly the crops the qwen crop arm saw, and no detector is called.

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
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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
    times = [round(t - SPACING * k, 6) for k in range(WINDOW - 1, -1, -1)]
    times = [x for x in times if x >= 0]
    if len(times) < 2:
        raise ValueError(f"frame time {t} leaves fewer than 2 window frames")
    return times


def encode(image, crop=None):
    if crop is not None:
        left, top, right, bottom = crop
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
        questions[event] = rows
        for row in rows:
            for f in row["frames"]:
                prop = f["proposal"]
                frames.setdefault((row["filename"], f["time_s"]), {})[event] = (
                    None if prop is None else prop["crop"]
                )
    return run, frames, questions


def frame_verdict(raw, questions, qid):
    from tools.bag_demo.videojev_bag import _present_probability
    from tools.videojev_probe.contract import parse_choices

    return parse_choices(raw, questions)[qid], _present_probability(raw, qid)


def score_window(endpoint, path, t, crop, session, records):
    """One VideoJev request; returns {question id: (verdict, p_present)}."""
    import httpx

    from goodvision_harness.videojev_core import MODEL, REVISION
    from tools.bag_demo.videojev_bag import build_questions, request_body, window_for

    times = window_times(t)
    images = [encode(pl.decode_full(path, x), crop) for x in times]
    questions = build_questions(window_for(times))
    request_id = uuid4().hex
    body = request_body(images, questions, request_id=request_id, session=session)
    record = {"times": times, "request_id": request_id, "ok": False}
    started = time.perf_counter()
    for attempt in range(3):
        try:
            response = httpx.post(
                f"{endpoint.rstrip('/')}/predict",
                json=body,
                timeout=120.0,
                trust_env=False,
            )
            response.raise_for_status()
            payload = response.json()
            if (
                payload.get("model"),
                payload.get("revision"),
                payload.get("request_id"),
            ) != (MODEL, REVISION, request_id):
                raise ValueError("scorer response identity mismatch")
            out = {}
            for q in questions:
                out[q["id"]] = frame_verdict(payload["raw"], questions, q["id"])
            record.update(ok=True, attempts=attempt + 1, timings=payload.get("timings"))
            return out
        except Exception as error:  # recorded, retried, then the frame is unknown
            record["error"] = type(error).__name__ + ": " + str(error)[:200]
            time.sleep(2 * (attempt + 1))
        finally:
            record["elapsed_s"] = time.perf_counter() - started
    records.append(record)
    return None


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
                "calls": sum(f["called"] for r in rows for f in r["frames"]),
            }
    return table


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--proposals", type=Path, required=True)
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
    if set(arms) - set(ARMS) or set(events) - set(QUESTION_ID):
        raise ValueError("unknown arm or event")
    run, frames, questions = load_proposals(args.proposals, events)
    media = {name: Path(info["path"]) for name, info in run["media"].items()}
    videos = sorted({name for name, _ in frames})
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    keep = set(videos)
    session = f"vlm1-videojev-{uuid4().hex[:8]}"
    failures = []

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
        _arm, name, t, _event, crop = item
        return item, score_window(
            args.endpoint, media[name], t, crop, session, failures
        )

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
                    f["gated"] = (
                        f["verdict"]
                        if f["verdict"] is not True
                        else bool(f["p"] is not None and f["p"] >= GATE)
                    )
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
                "sha256": det.sha256_file(args.proposals),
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
            "failed_requests": failures,
            "wall_seconds": wall,
            "summary": summary,
            "questions": {f"{a}/{e}": rows for (a, e), rows in results.items()},
        },
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
