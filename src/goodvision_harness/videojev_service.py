"""Loopback-only native scoring with bounded CPU preparation and one GPU worker."""

import argparse
import base64
import binascii
import io
import json
import math
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import CancelledError, Future, TimeoutError
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path

from .event_sensitivity import EVENT_SENSITIVITY_DEFAULTS
from .videojev_contract import (
    CONTEXT,
    QuestionTemplate,
    parse_choices,
    scene_question_template,
)
from .videojev_core import COMPILE_MODES, QUANTIZATION_MODES
from .videojev_runtime import VideoJevRuntime

MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 48 * 1024 * 1024


class WindowError(Exception):
    """A terminal request status, without inventing an event observation."""

    def __init__(self, code, detail="", *, raw=None, timings=None):
        super().__init__(detail or code)
        self.code = code
        self.raw = raw
        self.timings = timings


@dataclass(eq=False)
class _Work:
    body: dict
    arrival: float
    question_template: QuestionTemplate
    future: Future = field(default_factory=Future)
    state: str = "pending"
    # Prepared windows hold tensors; printing them element by element is slow.
    prepared: object = field(default=None, repr=False)
    preprocess_start: float | None = None
    preprocess_end: float | None = None
    gpu_start: float | None = None
    client_timed_out: bool = False
    finished: bool = False

    @property
    def key(self):
        return self.body["session"], self.body["request_id"]


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _json_safe(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return repr(value)


def _question_rows(questions):
    if not isinstance(questions, list) or not 1 <= len(questions) <= 64:
        raise ValueError("invalid question group size")
    ids, rows = [], []
    for question in questions:
        if (
            not isinstance(question, dict)
            or not isinstance(question.get("id"), str)
            or not 0 < len(question["id"]) <= 512
            or question.get("task") != "choice"
            or not isinstance(question.get("options"), list)
            or len(question["options"]) != 3
            or any(
                not isinstance(option, str) or not 0 < len(option) <= 4096
                for option in question["options"]
            )
        ):
            raise ValueError("invalid three-choice question")
        parts = question.get("query_parts")
        if (
            not isinstance(parts, list) or len(parts) != 2
            or any(not isinstance(part, str) for part in parts)
            or not 0 < sum(len(part) for part in parts) <= 65536
        ):
            raise ValueError("invalid source-time question template")
        rows.append({
            "id": question["id"], "task": question["task"],
            "options": list(question["options"]), "query_parts": tuple(parts),
        })
        ids.append(question["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question IDs")
    return tuple(rows)


def _request(body):
    if not isinstance(body, dict):
        raise ValueError("request must be an object")
    if any(
        not isinstance(body.get(key), str) or not 0 < len(body[key]) <= 512
        for key in ("request_id", "session")
    ):
        raise ValueError("invalid request_id or session")
    fps = body.get("fps")
    images, times = body.get("images"), body.get("frame_times")
    if not _number(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if (
        not isinstance(images, list)
        or not 2 <= len(images) <= 4
        or any(
            not isinstance(image, str)
            or not image
            or len(image) > 4 * ((MAX_IMAGE_BYTES + 2) // 3)
            for image in images
        )
        or sum(len(image) for image in images) > MAX_BODY_BYTES
    ):
        raise ValueError("invalid image count or encoded image size")
    if (
        not isinstance(times, list)
        or len(times) != len(images)
        or any(not _number(value) for value in times)
        or any(left >= right for left, right in zip(times, times[1:]))
    ):
        raise ValueError("frame_times must match images and strictly increase")
    return {
        "request_id": body["request_id"],
        "session": body["session"],
        "fps": fps,
        "frame_times": list(times),
        "images": list(images),
        "question_template": (
            _question_rows(body["question_template"])
            if "question_template" in body else None
        ),
    }


def _shared_cuda_failure(exc):
    detail = str(exc).lower()
    return any(
        marker in detail
        for marker in (
            "illegal memory access",
            "device-side assert",
            "unspecified launch failure",
            "driver shutting down",
            "cuda driver error",
            "cuda driver version is insufficient",
            "cuda initialization error",
            "cuda error: initialization error",
            "cuda error: unknown error",
            "context is destroyed",
            "device has been lost",
            "device lost",
            "device is lost",
            "launch timed out and was terminated",
            "all cuda-capable devices are busy or unavailable",
            "no cuda-capable device is detected",
            "no cuda gpus are available",
        )
    )


class Scorer:
    """Shared window transport and scheduling for prepared VLM runtimes.

    A runtime owns CPU preparation, response validation and model metadata.
    Optional batch prediction consumes already-ready independent windows; it
    does not require prefix caching or wait for more camera input.
    Fixed questions bind through QuestionTemplate on the CPU preparation path.
    Native tokenization, attention, positions and GPU state remain runtime-owned.
    """

    def __init__(
        self,
        runtime_factory,
        result_log,
        *,
        request_timeout=20.0,
        queue_age=19.5,
        queue_capacity=48,
        ready_capacity=2,
        gpu_batch_size=2,
        context=CONTEXT,
        max_pixels=409600,
    ):
        if (
            not _number(request_timeout)
            or request_timeout <= 0
            or not _number(queue_age)
            or queue_age <= 0
            or any(
                type(value) is not int or value <= 0
                for value in (queue_capacity, ready_capacity, gpu_batch_size, context, max_pixels)
            )
        ):
            raise ValueError("invalid scorer configuration")
        self.runtime = None
        self._runtime_factory = runtime_factory
        self.result_log = Path(result_log)
        self.result_log.parent.mkdir(parents=True, exist_ok=True)
        self.request_timeout, self.queue_age = request_timeout, queue_age
        self.queue_capacity, self.ready_capacity = queue_capacity, ready_capacity
        self.gpu_batch_size = gpu_batch_size
        self.context, self.max_pixels = context, max_pixels
        self._condition = threading.Condition()
        self._log_lock = threading.Lock()
        self._pending = OrderedDict()
        self._pipeline = deque()
        self._active_sessions = {}
        self._jobs = {}
        self._requests_received = 0
        self._recent = OrderedDict()
        self._question_templates = OrderedDict()
        self._last_template = None
        self._gpu_work = ()
        self._loaded = False
        self._accepting = True
        self._stopping = False
        self._failure = None
        self._log_failed = False
        self._gpu_thread = threading.Thread(
            target=self._gpu_loop, name="videojev-gpu", daemon=True
        )
        self._cpu_thread = threading.Thread(
            target=self._cpu_loop, name="videojev-cpu", daemon=True
        )
        self._gpu_thread.start()
        self._cpu_thread.start()

    @property
    def healthy(self):
        with self._condition:
            return self._loaded and self._accepting and self._gpu_thread.is_alive()

    def wait_ready(self):
        with self._condition:
            self._condition.wait_for(lambda: self._loaded or self._stopping)
            if self._stopping:
                if self._failure is not None:
                    raise WindowError(self._failure.code, str(self._failure))
                raise WindowError("service_stopped")

    def snapshot(self):
        with self._condition:
            metadata = {} if self.runtime is None else self.runtime.metadata
            return {
                "ready": self.healthy,
                "queue": len(self._pending),
                "preparing": sum(work.state == "preparing" for work in self._pipeline),
                "prepared": sum(work.state == "ready" for work in self._pipeline),
                "gpu_busy": bool(self._gpu_work),
                "queue_policy": "latest-per-stream",
                "requests_received": self._requests_received,
                "queue_age": self.queue_age,
                "queue_capacity": self.queue_capacity,
                "ready_capacity": self.ready_capacity,
                "request_timeout": self.request_timeout,
                "context": self.context,
                "max_pixels": self.max_pixels,
                "gpu_batch_size": self.gpu_batch_size,
                "model": metadata.get("model"),
                "revision": metadata.get("revision"),
                "runtime": metadata,
                "error": None if self._failure is None else self._failure.code,
            }

    def submit(self, body):
        body = _request(body)
        replaced = None
        rejected = False
        with self._condition:
            self._requests_received += 1
            key = body["session"], body["request_id"]
            existing = self._jobs.get(key)
            if existing is not None:
                return existing.future
            if key in self._recent:
                value, error = self._recent[key]
                future = Future()
                if error is None:
                    future.set_result(value)
                else:
                    future.set_exception(
                        WindowError(
                            error.code, str(error), raw=error.raw,
                            timings=dict(error.timings or {}),
                        )
                    )
                return future
            if not self._loaded or not self._accepting:
                if self._failure is not None:
                    raise WindowError(self._failure.code, str(self._failure))
                raise WindowError("service_unavailable")
            rows = body.pop("question_template")
            session = body["session"]
            question_template = self._question_templates.get(session)
            if rows is not None:
                if question_template is None or rows != question_template.rows:
                    if self._last_template is not None and rows == self._last_template.rows:
                        question_template = self._last_template
                    else:
                        question_template = QuestionTemplate(rows)
                self._question_templates[session] = question_template
                self._last_template = question_template
            elif question_template is None:
                raise WindowError("template_missing")
            self._question_templates.move_to_end(session)
            while len(self._question_templates) > 64:
                self._question_templates.popitem(last=False)
            work = _Work(body, time.monotonic(), question_template)
            replaced = self._pending.get(session)
            if replaced is None and len(self._pending) >= self.queue_capacity:
                rejected = True
            else:
                # Replacing a candidate preserves this session's waiting position.
                self._pending[session] = work
            self._jobs[key] = work
            self._condition.notify_all()
        if replaced is not None:
            self._finish(replaced, error=WindowError("superseded"))
        if rejected:
            self._finish(work, error=WindowError("queue_full"))
        return work.future

    def client_timeout(self, future):
        waiting = None
        with self._condition:
            for work in self._jobs.values():
                if work.future is future:
                    work.client_timed_out = True
                    if work.state == "pending":
                        self._remove_pending(work)
                        waiting = work
                    break
        if waiting is not None:
            self._finish(waiting, error=WindowError("client_timeout_before_start"))

    def _remove_pending(self, work):
        if self._pending.get(work.body["session"]) is work:
            del self._pending[work.body["session"]]

    def _drop_from_pipeline(self, work):
        # Usually _take_ready has already removed this work. deque.remove would
        # then build its ValueError message from repr(work), formatting every
        # prepared tensor on the GPU thread (~46 ms per batch with bound
        # questions). Match by identity instead.
        for index, item in enumerate(self._pipeline):
            if item is work:
                del self._pipeline[index]
                return

    def _claim_pending(self):
        for session, work in self._pending.items():
            if session not in self._active_sessions:
                del self._pending[session]
                return work
        return None

    def _cpu_loop(self):
        try:
            self._prepare_loop()
        except BaseException as exc:
            self._stop_shared(WindowError("cpu_worker_stopped", str(exc)))

    def _prepare_loop(self):
        while True:
            with self._condition:
                work = None
                while work is None:
                    if self._stopping:
                        return
                    if self._loaded and len(self._pipeline) < self.ready_capacity:
                        work = self._claim_pending()
                    if work is None:
                        self._condition.wait()
                started = time.monotonic()
                expired = started - work.arrival >= self.queue_age
                claimed = not expired and work.future.set_running_or_notify_cancel()
                if claimed:
                    work.state = "preparing"
                    work.preprocess_start = started
                    self._active_sessions[work.body["session"]] = work
                    self._pipeline.append(work)
            if expired or not claimed:
                self._finish(
                    work,
                    error=WindowError(
                        "expired_before_preprocess" if expired else "cancelled_before_start"
                    ),
                )
                continue
            try:
                images = []
                total = 0
                for encoded in work.body["images"]:
                    image = base64.b64decode(encoded, validate=True)
                    total += len(image)
                    if not image or len(image) > MAX_IMAGE_BYTES or total > MAX_TOTAL_IMAGE_BYTES:
                        raise ValueError("decoded image bytes exceed request bounds")
                    images.append(image)
                prepared = self.runtime.prepare(
                    images,
                    work.body["fps"],
                    context=self.context,
                    max_pixels=self.max_pixels,
                    question_template=work.question_template,
                    frame_times=work.body["frame_times"],
                )
                with self._condition:
                    work.preprocess_end = time.monotonic()
                    work.body["images"] = []
                    if not self._stopping:
                        work.prepared = prepared
                        work.state = "ready"
                        self._condition.notify_all()
                        continue
                self._finish(work, error=self._failure or WindowError("service_stopped"))
            except BaseException as exc:
                work.preprocess_end = time.monotonic()
                error = WindowError("preprocess_failed", f"{type(exc).__name__}: {exc}")
                if not isinstance(exc, Exception):
                    error.code = "cpu_worker_stopped"
                    self._stop_shared(error)
                self._finish(work, error=error)
                if not isinstance(exc, Exception):
                    return

    def _take_ready(self):
        works = [self._pipeline.popleft()]
        if (self.gpu_batch_size == 1
                or not callable(getattr(self.runtime, "predict_prepared_batch", None))
                or not getattr(self.runtime, "batch_enabled", True)):
            return works
        candidates = []
        for work in self._pipeline:
            if work.state != "ready" or work.question_template is not works[0].question_template:
                break
            candidates.append(work)
            if len(candidates) == self.gpu_batch_size:
                break
        count = min(self.gpu_batch_size - 1, len(candidates))
        selected = candidates[:count]
        sizes = [getattr(work.prepared, "record", {}).get("tokens")
                 for work in (works[0], *candidates)]
        if (len(candidates) > count
                and all(type(size) is int and size > 0 for size in sizes)):
            def padding(group):
                sizes = [work.prepared.record["tokens"] for work in (works[0], *group)]
                return len(sizes) * max(sizes) - sum(sizes)

            # Keep the oldest window; consider at most one extra ready candidate.
            selected = min(combinations(candidates, count), key=padding)
        for work in selected:
            self._pipeline.remove(work)
            works.append(work)
        return works

    def _gpu_loop(self):
        works = []
        try:
            self.runtime = self._runtime_factory()
            with self._condition:
                self._last_template = getattr(self.runtime, "startup_template", None)
                self._loaded = True
                self._condition.notify_all()
            while True:
                with self._condition:
                    while not self._stopping and (
                        not self._pipeline or self._pipeline[0].state != "ready"
                    ):
                        self._condition.wait()
                    if self._stopping:
                        return
                    # Take only already-ready compatible windows; never wait to fill a batch.
                    works = self._take_ready()
                    started = time.monotonic()
                    for work in works:
                        work.state = "gpu"
                        work.gpu_start = started
                    self._gpu_work = tuple(works)
                    self._condition.notify_all()
                for work in works:
                    if started - work.arrival >= self.queue_age:
                        self._finish(work, error=WindowError("expired_before_gpu"))
                ready = [work for work in works if not work.finished]
                if len(ready) == 1:
                    self._score_one(ready[0])
                elif ready:
                    self._score_batch(ready)
        except BaseException as exc:
            error = WindowError("gpu_worker_stopped", f"{type(exc).__name__}: {exc}")
            self._stop_shared(error)
            for work in works:
                self._finish(work, error=error)
        finally:
            with self._condition:
                self._loaded = False
                self._condition.notify_all()

    def _score_one(self, work):
        raw = None
        work.gpu_start = time.monotonic()
        if work.gpu_start - work.arrival >= self.queue_age:
            self._finish(work, error=WindowError("expired_before_gpu"))
            return
        timings = self._timings(work)
        try:
            raw, native_timings = self.runtime.predict_prepared(
                work.prepared,
                question_template=work.question_template,
                frame_times=work.body["frame_times"],
            )
            self._complete_prediction(work, raw, {**native_timings, "gpu_batch_size": 1})
        except Exception as exc:
            timings.update(self._timings(work))
            timings["server_gpu_seconds"] = time.monotonic() - work.gpu_start
            self._finish(work, error=self._gpu_error(exc, raw=raw, timings=timings))

    def _score_batch(self, works):
        recovered_ooms = []
        try:
            for outcome in self.runtime.predict_prepared_batch([
                {"prepared": work.prepared, "question_template": work.question_template,
                 "frame_times": work.body["frame_times"]}
                for work in works
            ]):
                if outcome is None:
                    for work in works:
                        if self._stopping:
                            return
                        if not work.finished:
                            self._score_one(work)
                    return
                index, result = outcome
                work = works[index]
                if isinstance(result, Exception):
                    self._finish(work, error=self._gpu_error(result, recovered_ooms=recovered_ooms))
                else:
                    self._complete_prediction(work, *result)
                if self._stopping:
                    return
        except Exception as exc:
            for work in works:
                if not work.finished:
                    self._finish(work, error=self._gpu_error(exc, recovered_ooms=recovered_ooms))
        finally:
            if self._stopping:
                for work in works:
                    if not work.finished:
                        self._finish(work, error=self._failure or WindowError("service_stopped"))

    def _complete_prediction(self, work, raw, native_timings):
        timings = {**native_timings, **self._timings(work)}
        timings["server_gpu_seconds"] = time.monotonic() - work.gpu_start
        try:
            validate = getattr(self.runtime, "validate_response", parse_choices)
            validate(raw, work.question_template.rows)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            self._finish(work, error=WindowError("invalid_response", str(exc), raw=raw, timings=timings))
            return
        self._finish(work, value={
            "model": self.runtime.metadata.get("model"),
            "revision": self.runtime.metadata.get("revision"),
            "request_id": work.body["request_id"], "raw": raw, "timings": timings,
        })

    def _gpu_error(self, exc, *, raw=None, timings=None, recovered_ooms=None):
        if getattr(exc, "raw", None) is not None:
            raw = exc.raw
        timings = {**(timings or {}), **(getattr(exc, "timings", None) or {})}
        error = WindowError(
            exc.code if isinstance(exc, WindowError) else "window_failed",
            f"{type(exc).__name__}: {exc}", raw=raw, timings=timings,
        )
        if (_shared_cuda_failure(exc)
                or getattr(exc, "code", None) == "cuda_recovery_failed"):
            error.code = "cuda_shared_failure"
            self._stop_shared(error)
        elif "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError":
            error.code = "cuda_out_of_memory"
            if recovered_ooms is not None:
                # A failed shared forward yields the same exception for each window.
                if any(previous is exc for previous in recovered_ooms):
                    return error
                recovered_ooms.append(exc)
            try:
                self.runtime.torch.cuda.empty_cache()
                self.runtime.torch.cuda.synchronize()
            except Exception as recovery:
                self._stop_shared(WindowError("cuda_recovery_failed", str(recovery)))
        return error

    def _timings(self, work):
        now = time.monotonic()
        timings = {"server_elapsed_seconds": now - work.arrival}
        if work.preprocess_start is not None:
            timings["cpu_queue_seconds"] = work.preprocess_start - work.arrival
        if work.preprocess_end is not None:
            timings["server_preprocess_seconds"] = work.preprocess_end - work.preprocess_start
        if work.gpu_start is not None and work.preprocess_end is not None:
            timings["gpu_queue_seconds"] = work.gpu_start - work.preprocess_end
            timings["server_queue_seconds"] = (
                timings["cpu_queue_seconds"] + timings["gpu_queue_seconds"]
            )
        return timings

    def _finish(self, work, *, value=None, error=None, write_log=True):
        with self._condition:
            if work.finished:
                return
            work.finished = True
        if error is not None:
            error = WindowError(
                error.code, str(error), raw=error.raw, timings=dict(error.timings or {})
            )
        timings = self._timings(work)
        if value is not None:
            value["timings"].update(timings)
        elif error is not None:
            error.timings = {**(error.timings or {}), **timings}
        record = {
            "request_id": work.body["request_id"],
            "session": work.body["session"],
            "fps": work.body["fps"],
            "frame_times": work.body["frame_times"],
            "question_count": len(work.question_template.rows),
            "status": "completed" if error is None else error.code,
            "client_deadline_elapsed": work.client_timed_out,
            "timings": value["timings"] if value is not None else error.timings,
        }
        if value is not None:
            record["raw"] = value["raw"]
        elif error is not None:
            record.update(error=type(error).__name__, detail=str(error)[:1200])
            if error.raw is not None:
                record["raw"] = error.raw
        if write_log and not self._log_failed:
            # Invalid model values remain a window error, not a storage outage.
            try:
                line = json.dumps(record, allow_nan=False)
            except (TypeError, ValueError):
                record["raw_serialization"] = "non-JSON values represented verbatim as text"
                line = json.dumps(_json_safe(record), allow_nan=False)
            try:
                with self._log_lock:
                    with self.result_log.open("a", encoding="utf-8") as stream:
                        stream.write(line + "\n")
                        stream.flush()
            except Exception as exc:
                self._log_failed = True
                error = WindowError("result_log_failure", str(exc))
                self._stop_shared(error, write_log=False)
        with self._condition:
            self._remove_pending(work)
            self._drop_from_pipeline(work)
            self._gpu_work = tuple(item for item in self._gpu_work if item is not work)
            if self._active_sessions.get(work.body["session"]) is work:
                del self._active_sessions[work.body["session"]]
            work.prepared = None
            work.body["images"] = []
            work.state = "done"
            if not work.future.done():
                if error is None:
                    work.future.set_result(value)
                else:
                    work.future.set_exception(error)
            self._jobs.pop(work.key, None)
            # Cache detached outcomes, not raised exceptions and HTTP stack frames.
            self._recent[work.key] = (
                value,
                None if error is None else WindowError(
                    error.code, str(error), raw=error.raw, timings=dict(error.timings or {})
                ),
            )
            while len(self._recent) > 256:
                self._recent.popitem(last=False)
            self._condition.notify_all()

    def _stop_shared(self, error, *, write_log=True):
        with self._condition:
            if self._stopping:
                return
            self._failure = WindowError(error.code, str(error))
            self._accepting = False
            self._stopping = True
            waiting = [
                work for work in self._jobs.values()
                if work.state in ("pending", "ready") and not work.finished
            ]
            self._pending.clear()
            for work in self._jobs.values():
                if not work.future.done():
                    work.future.set_exception(
                        WindowError(
                            error.code,
                            str(error),
                            raw=error.raw if len(self._gpu_work) == 1 and work in self._gpu_work else None,
                            timings=(dict(error.timings or {})
                                     if len(self._gpu_work) == 1 and work in self._gpu_work else None),
                        )
                    )
            self._condition.notify_all()
        for work in waiting:
            self._finish(
                work, error=WindowError(error.code, str(error)), write_log=write_log
            )

    def shutdown(self, wait=True):
        self._stop_shared(WindowError("service_shutdown"))
        if wait:
            self._cpu_thread.join()
            self._gpu_thread.join()


def handler(scorer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = scorer.request_timeout
        disable_nagle_algorithm = True

        def log_message(self, *args):
            pass

        def respond(self, status, value):
            try:
                data = json.dumps(value, allow_nan=False).encode()
            except (TypeError, ValueError):
                data = json.dumps(_json_safe(value), allow_nan=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if status >= 400 or self.command != "POST":
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_HEAD(self):
            self.send_response(200 if scorer.healthy else 503)
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self):
            self.respond(200 if scorer.healthy else 503, scorer.snapshot())

        def do_POST(self):
            if self.path != "/predict":
                self.respond(404, {})
                return
            future = None
            request_id = None
            started = time.monotonic()
            try:
                lengths = self.headers.get_all("Content-Length", [])
                if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
                    raise ValueError("expected a single content length")
                size = int(lengths[0])
                if not 0 < size <= MAX_BODY_BYTES:
                    raise ValueError("body size")
                payload = self.rfile.read(size)
                if len(payload) != size:
                    raise ValueError("incomplete body")
                body = json.loads(payload)
                if isinstance(body, dict):
                    request_id = body.get("request_id")
                future = scorer.submit(body)
                remaining = max(0, scorer.request_timeout - (time.monotonic() - started))
                value = future.result(timeout=remaining)
                self.respond(200, value)
            except WindowError as exc:
                status = 503 if exc.code in (
                    "queue_full", "service_unavailable", "service_shutdown",
                    "cuda_shared_failure", "cuda_recovery_failed", "result_log_failure",
                    "gpu_worker_stopped", "cpu_worker_stopped",
                ) else 409 if exc.code in ("superseded", "template_missing") else 504 if (
                    exc.code.startswith("expired_") or exc.code == "client_timeout_before_start"
                ) else 500
                value = {"request_id": request_id, "error": exc.code, "detail": str(exc)[:1200]}
                if exc.raw is not None:
                    value["raw"] = exc.raw
                if exc.timings is not None:
                    value["timings"] = exc.timings
                self.respond(status, value)
            except TimeoutError:
                if future is not None:
                    scorer.client_timeout(future)
                self.respond(504, {"request_id": request_id, "error": "request_deadline"})
            except CancelledError:
                self.respond(409, {"request_id": request_id, "error": "cancelled_before_start"})
            except (ValueError, binascii.Error):
                self.respond(400, {"request_id": request_id, "error": "invalid_request"})
            except Exception as exc:
                self.respond(500, {"request_id": request_id, "error": "scorer_failure", "detail": str(exc)[:1200]})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", choices=("videojev", "decision3"), default="videojev")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--result-log", required=True)
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--request-timeout", type=float, default=20.0)
    parser.add_argument("--queue-age", type=float, default=19.5)
    parser.add_argument("--queue-capacity", type=int, default=48)
    parser.add_argument("--ready-capacity", type=int, default=2)
    parser.add_argument("--gpu-batch-size", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--max-pixels", type=int)
    parser.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--d3-shared-window-state", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--quantization", choices=QUANTIZATION_MODES, default="bf16",
        help="language-model weight precision; fp8 is a latency experiment (sm_89+, torchao)",
    )
    parser.add_argument(
        "--compile", choices=COMPILE_MODES, default="off",
        help="torch.compile scope for latency experiments; off in production",
    )
    args = parser.parse_args()
    if args.quantization != "bf16" and args.runtime != "videojev":
        parser.error("--quantization fp8 is only implemented for --runtime videojev")
    if args.compile != "off" and args.runtime != "videojev":
        parser.error("--compile is only implemented for --runtime videojev")
    if args.max_pixels is None:
        args.max_pixels = 200704 if args.runtime == "decision3" else 409600
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least 1")

    import torch

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(4)

    def runtime_factory():
        from PIL import Image

        if args.runtime == "decision3":
            from .decision3_runtime import Decision3Runtime

            runtime = Decision3Runtime(args.cache_dir, shared_window_state=args.d3_shared_window_state)
        else:
            runtime = VideoJevRuntime(
                args.cache_dir, prefix_cache=args.prefix_cache, quantization=args.quantization,
                compile_mode=args.compile,
            )
        started = time.perf_counter()
        template = QuestionTemplate(scene_question_template(
            labels=tuple(EVENT_SENSITIVITY_DEFAULTS),
        ))
        windows = []
        for size in ((640, 360), (720, 405)):
            jpeg = io.BytesIO()
            Image.new("RGB", size, (127, 127, 127)).save(jpeg, format="JPEG")
            windows.append({
                "prepared": runtime.prepare(
                    [jpeg.getvalue()] * 2, 2.0,
                    context=args.context, max_pixels=args.max_pixels,
                    question_template=template, frame_times=[0.0, 0.5],
                ),
                "question_template": template, "frame_times": [0.0, 0.5],
            })
        # Initialize native kernels and fixed text before accepting camera windows.
        # These predictions are discarded, not published as event observations.
        def check_warmup(result):
            validate = getattr(runtime, "validate_warmup", None)
            if validate is not None:
                validate(result[0], template.rows)

        for window in windows:
            check_warmup(runtime.predict_prepared(**window))
        batch_limit = min(args.gpu_batch_size, args.ready_capacity) if getattr(
            runtime, "batch_enabled", runtime.prefix_cache,
        ) else 1
        for count in range(2, batch_limit + 1):
            batches = [[window] * count for window in windows]
            batches.append([windows[index % len(windows)] for index in range(count)])
            for batch in batches:
                completed = set()
                for outcome in runtime.predict_prepared_batch(batch):
                    if outcome is None:
                        for index, window in enumerate(batch):
                            if index not in completed:
                                check_warmup(runtime.predict_prepared(**window))
                                completed.add(index)
                        break
                    index, result = outcome
                    if isinstance(result, Exception):
                        raise result
                    if type(index) is not int or not 0 <= index < count or index in completed:
                        raise ValueError("invalid warmup batch result index")
                    check_warmup(result)
                    completed.add(index)
                if len(completed) != count:
                    raise ValueError("incomplete warmup batch results")

        runtime.startup_template = template
        runtime.metadata["startup_prepare_seconds"] = time.perf_counter() - started
        return runtime

    scorer = Scorer(
        runtime_factory,
        args.result_log,
        request_timeout=args.request_timeout,
        queue_age=args.queue_age,
        queue_capacity=args.queue_capacity,
        ready_capacity=args.ready_capacity,
        gpu_batch_size=args.gpu_batch_size,
        context=args.context,
        max_pixels=args.max_pixels,
    )
    server = None
    try:
        scorer.wait_ready()
        server = ThreadingHTTPServer((args.host, args.port), handler(scorer))
        print(json.dumps(scorer.snapshot()), flush=True)
        server.serve_forever()
    finally:
        scorer.shutdown(wait=False)
        if server is not None:
            server.server_close()
        scorer.shutdown()


if __name__ == "__main__":
    main()
