import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_register as register  # noqa: E402


def labels(count=400):
    """Men in dark shorts with a backpack, women in light skirts with a suitcase."""
    rng = np.random.default_rng(3)
    out = []
    for i in range(count):
        man = bool(rng.random() < 0.5)
        out.append(
            {"id": str(i), "sex": "m" if man else "f", "age": "young", "hat": False}
            | {"sleeve": "short", "party": int(rng.integers(1, 4))}
            | {"bottom": rng.choice(["trousers", "shorts" if man else "skirt"])}
            | {"bottom_tone": "dark" if man else "light", "top_tone": "light"}
            | {"bags": ["backpack"] if man else ["suitcase", "trolley"]}
            | {"hair": "short" if man else ("long", "bun")[i % 2]}
            | {"hair_tone": "black" if man else "brown"}
            | {"shoes": "sneakers", "shoe_tone": "light" if man else "dark"}
        )
    return out


@pytest.fixture(scope="module")
def rows():
    hems = {str(i): 0.4 for i in range(400)}
    return register.register(labels(), hems, people=3000, seed=0)


def test_the_published_shares_are_met(rows):
    assert len(rows) == 3000
    for name, share, got in register.shares(rows):
        assert got == pytest.approx(share, abs=0.012), name


def test_nobody_impossible(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    for members in groups.values():
        ages = [r["age"] for r in members]
        assert max(ages) >= 18
        assert len(members) == members[0]["party"]
        assert sum("trolley" in r["bags"] for r in members) <= 1
        assert len({r["pace"] for r in members}) == 1
    for r in rows:
        assert not (r["sex"] == "m" and r["bottom"] in ("skirt", "dress"))
        assert not (r["age"] < 13 and "suitcase" in r["bags"])
        assert 85 < r["height_cm"] < 200
        assert 12 < r["weight_kg"] / (r["height_cm"] / 100) ** 2 < 36


def test_a_child_is_a_generation_younger_than_a_parent(rows):
    for r in rows:
        if r["kind"] in ("family", "parent") and r["age"] < 18:
            grown = [
                q["age"] for q in rows if q["group"] == r["group"] and q["age"] > 23
            ]
            assert min(abs(g - r["age"]) for g in grown) >= 15


def test_bodies_have_the_survey_mean_for_their_age(rows):
    for sex, tall in (("m", 170.9), ("f", 158.9)):
        some = [r for r in rows if r["sex"] == sex and 30 <= r["age"] <= 39]
        assert np.mean([r["height_cm"] for r in some]) == pytest.approx(tall, abs=1.1)


def test_clothes_follow_the_labels_of_the_same_sex(rows):
    men = [r for r in rows if r["sex"] == "m" and r["age"] > 18]
    women = [r for r in rows if r["sex"] == "f" and r["age"] > 18]
    assert np.mean([r["bottom_tone"] == "dark" for r in men]) > 0.9
    assert np.mean([r["bottom_tone"] == "light" for r in women]) > 0.9
    assert np.mean([r["bottom"] == "skirt" for r in women]) == pytest.approx(
        0.5, abs=0.08
    )


def test_hair_and_shoes_follow_the_labels(rows):
    women = [r for r in rows if r["sex"] == "f"]
    buns = np.mean([r["hair"] == "ponytail01" for r in women])
    assert buns == pytest.approx(0.5, abs=0.08)
    assert np.mean([r["shoes"] == "shoes05" for r in rows if r["sex"] == "m"]) > 0.9
    assert {r["hair_tone"] for r in women if 17 < r["age"] < 50} == {"brown"}


def test_as_much_grey_hair_as_counted_and_only_on_the_old():
    told = [
        r | ({"hair_tone": "grey"} if i % 25 == 0 else {})
        for i, r in enumerate(labels())
    ]
    rows = register.register(told, None, 3000, 0)
    grey = [r["age"] for r in rows if r["hair_tone"] == "grey"]
    assert min(grey) >= 60
    assert len(grey) / len(rows) == pytest.approx(0.04, abs=0.012)


def test_only_trousers_have_a_hem_and_it_was_measured(rows):
    assert all(("hem" in r) == (r["bottom"] == "trousers") for r in rows)
    assert np.mean([r["hem"] for r in rows if "hem" in r]) == pytest.approx(
        0.4, abs=0.01
    )


def test_the_same_seed_gives_the_same_people():
    one, two = (register.register(labels(80), people=200, seed=5) for _ in range(2))
    assert one == two


def test_colours_come_from_people_with_the_same_tone_and_wrong_ones_are_dropped():
    tones = ("dark", "light", "colour")
    told = [r | {"top_tone": tones[i % 3]} for i, r in enumerate(labels())]
    of = {
        "dark": [0.02, 0.02, 0.03],
        "light": [0.5, 0.5, 0.45],
        "colour": [0.1, 0.2, 0.3],
    }
    seen = {
        r["id"]: {"top": of.get(r["top_tone"]), "low": of.get(r["bottom_tone"])}
        for r in told
    }
    odd = next(r["id"] for r in told if r["top_tone"] == "dark")
    seen[odd]["top"] = [0.8, 0.8, 0.8]  # A white bag before a black shirt.
    rows = register.register(told, None, 300, 0, seen)
    for r in rows:
        rgb = [float(x) for x in r["top_rgb"].split()]
        assert rgb == pytest.approx(of[r["top_tone"]], rel=0.4)
        if r["bottom"] == "dress":
            assert r["low_rgb"] == r["top_rgb"]


def test_bags_look_like_the_counted_ones_and_change_nobody():
    bags = [
        {"kind": "backpack", "seen": True, "where": "back"} | looks
        for looks in (
            {"colour": "black", "size": "unknown"},
            {"colour": "unknown", "size": "medium"},
        )
    ]
    bags += [bags[0] | {"seen": False, "colour": "red"}]
    plain = register.register(labels(), None, 200, 0)
    rows = register.register(labels(), None, 200, 0, None, bags)
    for before, after in zip(plain, rows, strict=True):
        assert {**before, "bag_looks": ""} == {**after, "bag_looks": ""}
        if after["bags"] == ("backpack",):
            assert after["bag_looks"] == "black:medium:back"


def test_people_whose_age_was_not_seen_count_as_well():
    """The young ones all wear shorts, and the rest is what was counted, too."""
    told = [
        r
        | {"clip": f"{i % 20:02d}-0m00", "sex": "m", "bags": [], "hat": False}
        | ({"bottom": "shorts"} if i % 5 == 0 else {"bottom": "trousers"})
        | {"age": "young" if i % 5 == 0 else "unknown"}
        for i, r in enumerate(labels())
    ]
    rows = register.register(told, None, 3000, 0)
    found = {name: (told, got) for name, told, _, got in register.against(told, rows)}
    assert found["短裤"][1] == pytest.approx(found["短裤"][0], abs=0.03)
