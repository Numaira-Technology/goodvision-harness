import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "passenger_census", ROOT / "passenger_census.py"
)
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)

SIZE = (1920, 1080)


def person(x, tall, foot=1000.0):
    return np.array([x - 0.2 * tall, foot - tall, x + 0.2 * tall, foot])


def test_two_people_who_pass_each_other_stay_two():
    frames = [
        [person(300 + 30 * n, 400), person(1500 - 30 * n, 500)] for n in range(40)
    ]
    assert sorted(len(t) for t in census.follow(frames)) == [40, 40]


RED, BLUE = (np.array([[c, 40, 40], [30, 30, 30]]) for c in (200, 20))


def test_whoever_steps_in_front_gets_a_number_of_their_own():
    """The detector sees only the one in front, right where the other one stood."""
    frames = [[person(600 + 4 * n, 480 if n < 20 else 500)] for n in range(40)]
    looks = [[RED if n < 20 else BLUE] for n in range(40)]
    assert len(census.follow(frames)) == 1  # What went wrong in the summer count.
    assert [len(t) for t in census.follow(frames, looks)] == [20, 20]


def test_a_shadow_does_not_make_somebody_new():
    frames = [[person(600 + 4 * n, 480)] for n in range(40)]
    looks = [[RED * (0.75 if 15 < n < 25 else 1)] for n in range(40)]
    assert len(census.follow(frames, looks)) == 1


def test_clothes_are_the_shirt_and_the_thighs():
    picture = np.zeros((1080, 1920, 3), np.uint8)
    box = person(900, 600)
    picture[500:700, 700:1100] = (200, 10, 10)
    picture[700:1000, 700:1100] = (10, 10, 90)
    assert census.clothes(picture, box).tolist() == [[200, 10, 10], [10, 10, 90]]
    assert census.differ(census.clothes(picture, box), np.zeros((2, 3))) > 70


def test_pictures_of_somebody_else_are_never_handed_out(tmp_path):
    from PIL import Image

    (tmp_path / "01-0m00").mkdir()
    for k in (1, 2, 3):
        name = tmp_path / f"01-0m00/007-{k}.jpg"
        Image.new("RGB", (100 * k, 420)).save(name)
    row = {"id": "01-0m00/007", "same": [3]}
    assert [p.shape[1] for p in census.pictures(tmp_path, row)] == [100, 300]


def test_somebody_hidden_for_a_second_is_not_counted_twice():
    frames = [[person(300 + 20 * n, 400)] if not 10 < n < 17 else [] for n in range(40)]
    assert len(census.follow(frames)) == 1


def test_a_newcomer_much_later_is_somebody_else():
    frames = [[person(600, 400)] if n < 10 or n > 25 else [] for n in range(40)]
    assert len(census.follow(frames)) == 2


@pytest.mark.parametrize(
    "start, end, told",
    [
        (150, 600, "towards"),
        (600, 150, "away"),
        (200, 220, "along"),
        (500, 520, "along"),
    ],
)
def test_how_somebody_moved_past_a_walking_camera(start, end, told):
    track = [(n, person(900, t)) for n, t in enumerate(np.linspace(start, end, 30))]
    assert census.how(track, 1080) == told


def test_views_are_whole_alone_and_apart():
    track = [(n, person(900, 300 + 5 * n)) for n in range(60)]
    beside = person(960, 560)
    others = {n: [beside] if n > 50 else [] for n in range(60)}
    seen = [n for n, _ in census.views(track, others, SIZE)]
    assert seen[0] == max(seen)  # The largest leads: it says who is meant.
    assert len(seen) == census.VIEWS
    assert max(seen) <= 50
    assert min(np.diff(sorted(seen))) >= 3


def test_no_view_of_somebody_cut_off_by_the_frame():
    track = [(n, person(900, 700, foot=1079.0)) for n in range(20)]
    assert census.views(track, {n: [] for n in range(20)}, SIZE) == []


def halpe(crown, neck, sure=0.9):
    points = np.zeros((26, 3))
    points[census.CROWN] = (*crown, sure)
    points[census.NECK] = (*neck, sure)
    points[census.NOSE] = (
        (crown[0] + neck[0]) / 2,
        (crown[1] + neck[1]) / 2 + 10,
        sure,
    )
    return points


def test_the_face_is_gone_and_the_clothes_are_not():
    rng = np.random.default_rng(1)
    picture = rng.integers(0, 255, (1080, 1920, 3), np.uint8)
    before = picture.copy()
    box = person(900, 600)  # From 400 down; the crown is 40 lower than the box says.
    census.hide(picture, census.face(halpe((900, 440), (900, 530)), box))
    assert picture[470:520, 870:930].std() < 0.3 * before[470:520, 870:930].std()
    assert (picture[545:] == before[545:]).all()


def test_the_whole_face_goes_where_only_the_upper_body_shows():
    box = person(900, 600)  # The chin is a third of the way down.
    x0, y0, x1, y1 = census.face(halpe((900, 410), (900, 610)), box)
    assert y0 <= 450 and y1 >= 610 and x1 - x0 >= 200


def test_a_head_the_pose_model_missed_is_hidden_generously():
    box = person(900, 600)
    x0, y0, x1, y1 = census.face(halpe((0, 0), (0, 0), sure=0.1), box)
    assert y0 <= 400 and y1 >= 500 and x0 <= 840 and x1 >= 960


def rows(per_video):
    return [
        {"id": f"{v}/{i}", "clip": f"{v}-0m00", "bag": i < yes}
        for v, (yes, n) in per_video.items()
        for i in range(n)
    ]


def bag(row):
    return row["bag"]


def test_many_videos_say_more_than_many_people():
    many = {f"{v:02d}": (14, 20) if v % 2 else (6, 20) for v in range(20)}
    few = {f"{v:02d}": (70, 100) if v % 2 else (30, 100) for v in range(4)}
    a, b = census.share(rows(many), bag), census.share(rows(few), bag)
    assert a["people"] == b["people"] == 400
    assert a["share"] == b["share"] == pytest.approx(0.5)
    assert b["half"] > 2.5 * a["half"]


def test_two_clips_of_one_video_are_one_cluster():
    told = [
        {"clip": "07-2m55", "bag": True},
        {"clip": "07-8m05", "bag": True},
        {"clip": "09-3m55", "bag": False},
    ]
    assert census.share(told, bag)["videos"] == 2


def test_who_cannot_be_judged_is_not_a_no():
    told = [{"clip": "01-a", "bag": True}, {"clip": "02-a", "bag": None}]
    assert census.share(told, bag)["share"] == 1


def test_a_person_checking_a_sample_moves_the_share():
    said = rows({"01": (45, 100), "02": (45, 100)})
    audit = [dict(r) for r in said[40:50] + said[140:150]]
    for r in audit[5:7]:
        r["bag"] = True  # The labeller missed two bags among twenty.
    assert census.corrected(said, audit, bag)["share"] == pytest.approx(0.55)


def test_checking_few_people_widens_the_interval():
    def bag(r):
        return r["bag"]

    said = [
        {"id": str(i), "clip": f"{i % 10:02d}-0m00", "bag": i % 3 == 0}
        for i in range(300)
    ]
    audit = [dict(r) for r in said[:40]]
    before = census.share(said, bag)["half"]
    assert census.corrected(said, audit, bag)["half"] == pytest.approx(before)
    for r in audit[:8]:
        r["bag"] = not r["bag"]
    assert census.corrected(said, audit, bag)["half"] > before + 0.05


def test_a_video_from_another_season_stands_out():
    rows = [
        {"clip": f"{v:02d}-0m00", "short": v != 7 and i % 4 > 0}
        for v in range(10)
        for i in range(20)
    ]
    found = census.odd(rows, {"short sleeves": lambda r: r["short"]})
    assert [(v, share) for v, _, share, _ in found] == [("07", 0.0)]


def test_every_video_gives_the_same_number_and_those_who_came_near_first():
    people = [
        {
            "id": f"{v}-{c}/{i:03d}",
            "clip": f"{v}-{c}",
            "how": "towards" if i < 8 else "along",
        }
        for v, clips in {"01": ("0m00", "9m00"), "02": ("0m00",)}.items()
        for c in clips
        for i in range(30)
    ]
    picked = census.choose(people, 12)
    first = [p for p in picked if census.video(p["clip"]) == "01"]
    second = [p for p in picked if census.video(p["clip"]) == "02"]
    assert len(first) == len(second) == 12
    assert all(p["how"] == "towards" for p in first)
    assert sum(p["how"] == "towards" for p in second) == 8


def test_staff_children_and_repeats_are_not_travellers():
    told = [
        {"id": "a", "who": "adult", "same_as": None},
        {"id": "b", "who": "adult", "same_as": "a"},
        {"id": "c", "who": "staff"},
        {"id": "d", "who": "child"},
    ]
    assert [r["id"] for r in census.travellers(told)] == ["a"]


def test_no_bags_is_a_no_and_unseen_bags_are_not():
    yes = census.carries("backpack")
    assert yes({"bags": ["suitcase", "backpack"]}) is True
    assert yes({"bags": []}) is False
    assert yes({"bags": None}) is None
