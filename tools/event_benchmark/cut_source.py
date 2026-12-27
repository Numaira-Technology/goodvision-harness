"""Cut the reviewed robot clips out of the original recording.

    python tools/event_benchmark/cut_source.py RECORDING.webm OUT_DIR

The published clips need access to a private Drive folder. The recordings they
were cut from are in Slack, and samples_robot41.json keeps every interval. Each
clip gets the left and the right camera as separate videos, because their
agreement is the yardstick for simulated copies, and a sheet of one left frame
per second to choose clips by eye.

These are fresh encodes, not the published files: their digests differ from
manifest_robot41.json, so do not report results on them as robot41 results.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

SAMPLES = Path(__file__).parent / "datasets" / "samples_robot41.json"
# The recorder writes uneven frame times. Milliseconds keep them.
TICK = Fraction(1, 1000)
SHEET_WIDTH, SHEET_COLUMNS = 480, 4


def split(frame):
    """The left and the right camera, cropped without leaving YUV.

    A round trip through RGB darkens the picture by about 1 %.
    """
    flat = frame.to_ndarray(format="yuv420p").reshape(-1)
    w, h = frame.width, frame.height
    middle = w // 4 * 2  # Chroma has half the columns.
    y, u, v = np.split(flat, [w * h, w * h * 5 // 4])
    planes = [y.reshape(h, w), u.reshape(h // 2, -1), v.reshape(h // 2, -1)]
    halves = {}
    for side, start in ("left", 0), ("right", middle):
        parts = [
            plane[:, start // k : (start + middle) // k].reshape(-1)
            for plane, k in zip(planes, (1, 2, 2), strict=True)
        ]
        half = av.VideoFrame.from_ndarray(
            np.concatenate(parts).reshape(h * 3 // 2, middle), format="yuv420p"
        )
        half.colorspace, half.color_range = frame.colorspace, frame.color_range
        halves[side] = half
    return halves


class Clip:
    def __init__(self, sample, out):
        self.name = sample["sample_id"]
        self.start, self.end = sample["source_interval_seconds"]
        self.out = out
        self.views = {}
        self.sheet = []

    def add(self, time, halves):
        for side, half in halves.items():
            if side not in self.views:
                self.views[side] = self._open(side, half)
            container, stream = self.views[side]
            half.pts = round((time - self.start) / TICK)
            half.time_base = TICK
            container.mux(stream.encode(half))
        # The benchmark samples the middle of every second.
        if time - self.start >= len(self.sheet) + 0.5:
            image = halves["left"].to_ndarray(format="bgr24")
            self.sheet.append(self._thumbnail(image, time - self.start))

    def _open(self, side, half):
        container = av.open(str(self.out / f"{self.name}_{side}.mp4"), "w")
        stream = container.add_stream("libx264", rate=30, options={"crf": "12"})
        stream.width, stream.height = half.width, half.height
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = TICK
        return container, stream

    @staticmethod
    def _thumbnail(image, time):
        h, w = image.shape[:2]
        small = cv2.resize(image, (SHEET_WIDTH, round(h * SHEET_WIDTH / w)))
        for colour, thickness in ((0, 0, 0), 4), ((255, 255, 255), 1):
            cv2.putText(small, f"{time:.1f}s", (8, 24), 0, 0.7, colour, thickness)
        return small

    def close(self):
        for container, stream in self.views.values():
            container.mux(stream.encode())
            container.close()
        if self.sheet:
            blank = np.zeros_like(self.sheet[0])
            cells = self.sheet + [blank] * (-len(self.sheet) % SHEET_COLUMNS)
            rows = [
                np.hstack(cells[i : i + SHEET_COLUMNS])
                for i in range(0, len(cells), SHEET_COLUMNS)
            ]
            ok, data = cv2.imencode(".jpg", np.vstack(rows))
            assert ok
            # cv2.imwrite cannot open non-ASCII paths on Windows.
            (self.out / f"{self.name}_sheet.jpg").write_bytes(data.tobytes())


def cut(recording: Path, out: Path, samples: list[dict]) -> list[str]:
    clips = [Clip(s, out) for s in samples if s["source_group"] == recording.name]
    if not clips:
        raise ValueError(f"No reviewed clip was cut from {recording.name}")
    out.mkdir(parents=True, exist_ok=True)
    last = max(clip.end for clip in clips)
    try:
        # From the start, without seeking: a browser's recording has no index.
        with av.open(str(recording)) as source:
            for frame in source.decode(video=0):
                if frame.time >= last:
                    break
                now = [c for c in clips if c.start <= frame.time < c.end]
                if now:
                    halves = split(frame)
                    for clip in now:
                        clip.add(frame.time, halves)
    finally:
        for clip in clips:
            clip.close()
    missing = [clip.name for clip in clips if not clip.views]
    if missing:
        raise ValueError(f"The recording ends before {', '.join(missing)}")
    return [clip.name for clip in clips]


if __name__ == "__main__":
    recording, out = map(Path, sys.argv[1:])
    dataset = json.loads(SAMPLES.read_text(encoding="utf-8"))
    names = cut(recording, out, dataset["samples"])
    print(f"{len(names)} clips in {out}")
