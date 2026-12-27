from fractions import Fraction

import numpy as np
import pytest

av = pytest.importorskip("av")

from tools.event_benchmark.cut_source import cut  # noqa: E402

# Uneven frame times, as a browser records them.
TIMES = [t / 1000 for t in range(0, 6000, 50) if t % 350]


def sample(name, start, end, source="robot.webm"):
    return {
        "sample_id": name,
        "source_group": source,
        "source_interval_seconds": [start, end],
    }


@pytest.fixture
def recording(tmp_path):
    """Left half brightens with time, right half stays black."""
    path = tmp_path / "robot.webm"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libvpx", rate=20)
        stream.width, stream.height, stream.pix_fmt = 128, 48, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for time in TIMES:
            image = np.zeros((48, 128, 3), np.uint8)
            image[:, :64] = 40 + round(time * 30)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = round(time * 1000), Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def brightness(path):
    """Mean luma of the left 64 columns of every frame, by time."""
    with av.open(str(path)) as video:
        return [
            (f.time, f.to_ndarray(format="yuv420p")[: f.height, :64].mean())
            for f in video.decode(video=0)
        ]


def test_clip_keeps_frame_times_and_splits_the_cameras(recording, tmp_path):
    out = tmp_path / "out"
    samples = [sample("a", 1, 3), sample("b", 2.5, 5), sample("c", 0, 1, "other")]
    assert cut(recording, out, samples) == ["a", "b"]
    source = brightness(recording)
    for name, start, end in ("a", 1, 3), ("b", 2.5, 5):
        left, right = (
            brightness(out / f"{name}_{side}.mp4") for side in ("left", "right")
        )
        expected = [(t, v) for t, v in source if start <= t < end]
        times, values = zip(*expected, strict=True)
        assert [t + start for t, _ in left] == pytest.approx(times, abs=0.002)
        assert [v for _, v in left] == pytest.approx(values, abs=1)
        assert max(v for _, v in right) < 18  # Black is 16.
        assert (out / f"{name}_sheet.jpg").stat().st_size


def test_short_or_unknown_recording_is_refused(recording, tmp_path):
    with pytest.raises(ValueError, match="ends before late"):
        cut(recording, tmp_path / "out", [sample("a", 1, 2), sample("late", 50, 60)])
    with pytest.raises(ValueError, match="No reviewed clip"):
        cut(recording, tmp_path / "out", [sample("a", 1, 2, "other")])
