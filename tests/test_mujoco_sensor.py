"""The camera model, the per-clip variation and the production driver's
seed list: what changes between clips is reproducible from the seed."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools" / "mujoco" / "airport_mvp"
sys.path.insert(0, str(TOOL))
sensor = importlib.import_module("sensor")
variation = importlib.import_module("variation")
produce = importlib.import_module("produce")


def _frame(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(20, 230, (48, 64, 3), np.uint8)


def test_an_ideal_camera_leaves_the_frame_alone():
    frame = _frame()
    assert np.array_equal(sensor.Camera(sensor.IDEAL)(frame), frame)


def test_exposure_brightens_and_white_balance_tints():
    frame = _frame()
    brighter = sensor.Camera(sensor.Sensor(exposure_ev=1.0))(frame)
    assert brighter.mean() > frame.mean() + 10
    warm = sensor.Camera(sensor.Sensor(white_balance=(1.2, 1.0, 0.8)))(frame)
    assert warm[..., 0].mean() > frame[..., 0].mean()
    assert warm[..., 2].mean() < frame[..., 2].mean()


def _linear(frame: np.ndarray) -> np.ndarray:
    return (frame.astype(float) / 255.0) ** 2.2


def test_blur_keeps_the_light_and_lowers_the_detail():
    """Blur spreads light in linear units, so their mean stays."""
    frame = _frame()
    blurred = sensor.Camera(sensor.Sensor(blur_px=1.5))(frame).astype(float)
    assert abs(_linear(blurred).mean() - _linear(frame).mean()) < 0.01
    assert (
        np.abs(np.diff(blurred, axis=1)).mean()
        < np.abs(np.diff(frame.astype(float), axis=1)).mean() / 2
    )


def test_noise_is_the_same_for_the_same_seed():
    noisy = sensor.Sensor(noise=3.0)
    a = sensor.Camera(noisy, seed=4)(_frame())
    b = sensor.Camera(noisy, seed=4)(_frame())
    c = sensor.Camera(noisy, seed=5)(_frame())
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_a_sensor_survives_json():
    s = variation.sample(3).sensor
    assert sensor.Sensor.from_json(json.loads(json.dumps(s.to_json()))) == s


def test_a_variation_is_drawn_from_its_seed_alone():
    assert variation.sample(7) == variation.sample(7)
    assert variation.sample(7) != variation.sample(8)
    assert variation.DEMO.sensor == sensor.IDEAL


def test_seed_lists():
    assert produce.seeds("0-3,7") == [0, 1, 2, 3, 7]
    assert produce.seeds("5") == [5]
