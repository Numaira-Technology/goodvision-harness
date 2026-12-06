"""Xiang'an T1's layout must agree with the dimensions measured on the hall.

references/xiangan_t1/landmarks.json holds each measurement with its source,
method and uncertainty; landmarks.py reads the same quantity off layout.json.
A landmark the model does not meet yet is a strict xfail naming why: when the
model is fixed the test passes, the xfail fails, and the mark must go.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
generator = importlib.import_module("generate_terminal")
xiangan = importlib.import_module("xiangan_t1")
landmarks = importlib.import_module("landmarks")

# The ring was sized from photo 36, which shows the information desk's ring,
# not an island's (frames 0114, 0134 of BV16Y8C6eEWG; 2026-12-06).
DESK_SIZED = "island rings still sized from the information desk's"
NOT_YET = {
    "ring_head_width_m": DESK_SIZED,
    "ring_screen_bottom_m": DESK_SIZED,
    "ring_screen_top_m": DESK_SIZED,
    "ring_width_over_screen_bottom": DESK_SIZED,
}
MEASURED = landmarks.load("xiangan-t1")


def _known_gap(name: str) -> list:
    if name not in NOT_YET:
        return []
    return [pytest.mark.xfail(strict=True, reason=NOT_YET[name])]


@pytest.fixture(scope="module")
def objects(tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
    out = tmp_path_factory.mktemp("xiangan-t1")
    generator.generate(out, seed=0, scene=xiangan.SCENE)
    return json.loads((out / "layout.json").read_text())["objects"]


@pytest.mark.parametrize(
    "landmark",
    [pytest.param(m, id=m["name"], marks=_known_gap(m["name"])) for m in MEASURED],
)
def test_layout_agrees_with_measurement(objects: list[dict], landmark: dict) -> None:
    (row,) = landmarks.compare(objects, [landmark])
    assert row["agrees"], (
        f"{row['name']}: model {row['model']} vs measured {row['measured']} "
        f"+-{row['uncertainty']} ({landmark['source']}); change xiangan_t1.py, "
        "or re-measure and update references/xiangan_t1/landmarks.json "
        "with the evidence"
    )


def test_every_landmark_cites_its_evidence() -> None:
    for m in MEASURED:
        assert m["uncertainty"] > 0, f"{m['name']}: a measurement needs its uncertainty"
        assert len(m["method"]) > 40, f"{m['name']}: say how it was measured"


def test_an_unknown_measure_says_how_to_add_one(tmp_path: Path, monkeypatch) -> None:
    scene = tmp_path / "x"
    scene.mkdir()
    (scene / "landmarks.json").write_text(
        json.dumps(
            {
                "schema": "goodvision.landmarks",
                "version": 1,
                "landmarks": [
                    {
                        "name": "n",
                        "measure": "nope",
                        "value": 1,
                        "uncertainty": 1,
                        "unit": "m",
                        "source": "s",
                        "method": "m",
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(landmarks, "REFERENCES", tmp_path)
    with pytest.raises(ValueError, match=r"landmarks\.MEASURES"):
        landmarks.load("x")
