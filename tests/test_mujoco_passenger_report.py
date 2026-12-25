import sys
from pathlib import Path

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_report as report  # noqa: E402


def told(video, count):
    return [
        {
            **{"id": f"{video}-0m00/{i}", "clip": f"{video}-0m00", "same_as": None},
            **{"who": "adult", "sex": "fm"[i % 2], "age": "adult", "sleeve": "short"},
            **{"top_tone": "dark", "bottom": "trousers", "bottom_tone": "dark"},
            **{"hat": False, "bags": ["backpack"], "party": 1, "pictures": 1 + i % 3},
            **{"same": [2] if i % 3 else [], "hair": "short", "shoes": "sneakers"},
        }
        for i in range(count)
    ]


def test_a_dropped_video_is_named_and_not_counted():
    seen = {"date": "2025", "basis": "", "url": "u", "seconds": 60, "near": 1}
    videos = {
        "01": seen | {"place": "A", "tracks": 30},
        "02": seen | {"place": "B", "tracks": 30},
        "03": seen | {"place": "C", "tracks": 777, "dropped": "winter"},
    }
    rows = told("01", 20) + told("02", 20) + told("03", 20)
    hems = {r["id"]: 0.4 for r in rows}
    page = report.page(rows, videos, [], hems)
    assert "<b>40 位成年旅客</b>" in page
    assert "60 个编号" in page and "winter" in page and "777" not in page
    assert page.count("0.40") == 10


def test_two_labellers_agree_where_both_saw_an_answer():
    rows = told("01", 10)
    second = [dict(r) for r in rows]
    for r in second[:5]:
        r["sleeve"] = "long"
    second[9]["hair"] = "unknown"
    asked = len([1 for yes in report.QUESTIONS.values() if yes(rows[0]) is not None])
    known = 10 * asked - 2  # Two questions look at the hair.
    assert report.agree(rows, second) == 1 - 5 / known
    assert report.agree(rows, []) is None


def test_numbers_that_hold_two_people_are_reported():
    videos = {
        v: {"date": "2025", "basis": "", "url": "u", "seconds": 60, "near": 1}
        | {"place": v, "tracks": 30}
        for v in ("01", "02")
    }
    page = report.page(told("01", 9) + told("02", 9), videos, [], {})
    assert "12 个有多张" in page and "有 6 个。" in page
