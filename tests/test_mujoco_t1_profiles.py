"""A T1 lighting or media change must not shift fixed architecture."""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp")
)
profile = importlib.import_module("t1_profile")
t1 = importlib.import_module("layouts.xiangan_t1")
demo = importlib.import_module("variation").DEMO


def test_repeatable():
    seed = 73
    a = profile.resolve(None, seed, "ABCDEF")
    assert a == profile.resolve(None, seed, "ABCDEF")
    assert a != profile.resolve(None, seed + 1, "ABCDEF")
    assert a["islands"]["F"] == profile.resolve(None, seed, "F")["islands"]["F"]


def test_groups(tmp_path):
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    before = {o["name"]: list(o["pos"]) for o in h.objects}
    path = tmp_path / "night.json"
    path.write_text(
        json.dumps(
            dict(daylight=0, islands={"F": {"queue_m": 0.32, "program": "shandong"}})
        ),
        encoding="utf-8",
    )
    c = profile.resolve(path, 0, t1.ISLAND_LETTERS)
    profile.apply(h.objects, c, t1.ISLAND_LETTERS)
    n = 0
    programs = []
    for o in h.objects:
        x, y, z = before[o["name"]]
        if o["name"].startswith("island_5_"):
            if o["class"] in ("queue_belt", "stanchion"):
                y += 0.32
                n += 1
            screen = o.get("screen", {})
            if screen.get("content") in ("ring", "counter"):
                programs.append(screen["program"])
        assert o["pos"] == [x, y, z]
    assert n > 0 and programs == ["shandong"] * (
        2 * t1.ISLAND.ring.end_segments + 2 + t1.ISLAND.counters
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"daylight": -1},
        {"stone_seed": True},
        {"stone_seed": -1},
        {"stone_seed": 2**32},
        {"polish": 1.41},
        {"electric": True},
        {"islands": {"Z": {}}},
        {"islands": {"F": {"program": "foo"}}},
        {"islands": {"F": {"queue_m": 0.9}}},
    ],
)
def test_reject_invalid(tmp_path, bad):
    file = tmp_path / "bad.json"
    file.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        profile.resolve(file, 0, "ABCDEF")


def test_custom_art(tmp_path):
    img = pytest.importorskip("PIL.Image")
    pytest.importorskip("numpy")
    media = importlib.import_module("screen_content")
    s = dict(content="ring", label="F", width_m=10, height_m=1)
    picture = tmp_path / "strip.png"
    img.new("RGB", media.pixel_size(s), "blue").save(picture)
    f = tmp_path / "config.json"
    f.write_text(
        json.dumps({"islands": {"F": {"artwork": "strip.png"}}}), encoding="utf-8"
    )
    control = profile.resolve(f, 0, "F")
    profile.apply(
        [dict(name="island_0_ring_0", screen=s, **{"class": "led_screen"})],
        control,
        "F",
    )
    off = dict(content="ring", label="F", width_m=10, height_m=1, program="off")
    blank = media.image(tmp_path, off)
    asset = media.image(tmp_path, s)
    assert asset != blank and picture.read_bytes() == asset.read_bytes()
    with img.open(blank) as im:
        assert im.getbbox() is None
    img.new("RGB", (20, 10), "red").save(picture)
    with pytest.raises(ValueError):
        media.image(tmp_path, dict(s, label="D"))


@pytest.mark.parametrize(
    "el,az,expected",
    [
        (0, 0, [-1, 0, 0]),
        (0, 90, [0, -1, 0]),
        (30, 180, [3**0.5 / 2, 0, -0.5]),
        (90, 259, [0, 0, -1]),
    ],
)
def test_t1_solar_angles(tmp_path, el, az, expected):
    path = tmp_path / "sun.json"
    path.write_text(
        json.dumps(dict(sun_elevation_deg=el, sun_azimuth_deg=az, direct=1.7)),
        encoding="utf-8",
    )
    controls = profile.resolve(path, 0, "F")
    env = dict(sky_lux=4000, sun_lux=10000)
    profile.aim_sun(env, controls)
    assert env["sun_direction"] == pytest.approx(expected)
    assert env["sky_lux"] == 4000
    assert env["sun_lux"] == 17000


@pytest.mark.parametrize(
    "field,bad",
    [
        ("sun_elevation_deg", -2),
        ("sun_elevation_deg", 90.01),
        ("sun_azimuth_deg", 361),
        ("sun_azimuth_deg", float("nan")),
        ("direct", True),
        ("direct", 3.1),
    ],
)
def test_solar_range(tmp_path, field, bad):
    path = tmp_path / "sun.json"
    path.write_text(json.dumps({field: bad}), encoding="utf-8")
    with pytest.raises(ValueError):
        profile.resolve(path, 0, "F")


def test_service_stations():
    flow = importlib.import_module("checkin_flow")
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    before = json.dumps(h.objects)
    stations = flow.xiangan_stations(h.objects)
    assert set(stations) == set(t1.ISLAND_LETTERS)
    assert json.dumps(h.objects) == before
    for k, bank in stations.items():
        printers = {item["id"] for item in bank["printers"]}
        assert len(printers) == 8
        assert [d["label"] for d in bank["drops"]] == [f"{k}{i}" for i in range(1, 24)]
        for d in bank["drops"]:
            one = d["plans"]["integrated"]
            two = d["plans"]["two_stage"]
            assert len(two) == 2 and len(one) == 1
            assert two[0]["station"] in printers
            assert two[-1]["station"] == one[-1]["station"] == d["id"]


def test_service_plans_do_not_require_t1_labels():
    flow = importlib.import_module("checkin_flow")
    q = dict(id="Q-12", xy=[1, 4])
    p = [dict(id="B", xy=[1, 7]), dict(id="A", xy=[-1, 4])]
    assert flow.service_steps("two_stage", q, p)[0]["station"] == "A"
    assert flow.service_steps("integrated", q, [])[0]["station"] == "Q-12"
    with pytest.raises(ValueError):
        flow.service_steps("two_stage", q, [])


def test_kiosk_banks_follow_recorded_pillars(tmp_path):
    import math

    rows = importlib.import_module("kiosk_rows")
    trial = dict(dx_m=-1.003, dy_m=-3.129, yaw_deg=-84.869, pitch_m=1.28)
    path = tmp_path / "banks.json"
    path.write_text(
        json.dumps(dict(kiosk_rows=dict(EF=trial, AB=trial))), encoding="utf-8"
    )
    controls = profile.resolve(path, 0, t1.ISLAND_LETTERS)
    rng = random.Random(8)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    rows.arrange(h, t1.ISLAND_LETTERS, controls["kiosk_rows"])
    obj = {o["name"]: o for o in h.objects}
    assert len(obj) == len(h.objects)
    for bay, sign in [("EF", 1), ("AB", -1)]:
        col = obj[f"aisle_support_{bay}"]["pos"]
        assert col[:2] == [-72 * sign, 50.42]
        keys = [
            o
            for o in obj.values()
            if "_kiosk_base_" in o["name"] and abs(o["pos"][0] - col[0]) < 3
        ]
        assert len(keys) == 5
        keys.sort(key=lambda o: o["pos"][1])
        assert keys[2]["pos"][:2] == pytest.approx(
            [col[0] + sign * trial["dx_m"], col[1] + trial["dy_m"]]
        )
        for a, b in itertools.pairwise(keys):
            assert math.dist(a["pos"], b["pos"]) == pytest.approx(1.28)
        for base in keys:
            panel = obj[base["name"].replace("_base_", "_screen_")]
            yaw = sign * trial["yaw_deg"]
            assert panel["euler_deg"] == [-10, 0, yaw]
            assert panel["pos"][:2] == pytest.approx(
                [
                    base["pos"][0] + 0.239 * math.sin(math.radians(yaw)),
                    base["pos"][1] - 0.239 * math.cos(math.radians(yaw)),
                ]
            )


@pytest.mark.parametrize(
    "bad",
    [{"EF": {}}, {"UX": {}}, {"AB": dict(yaw_deg=-90, dx_m=-1, dy_m=-4, pitch_m=0.35)}],
)
def test_reject_bad_kiosk_rows(tmp_path, bad):
    p = tmp_path / "kiosk.json"
    p.write_text(json.dumps({"kiosk_rows": bad}), encoding="utf-8")
    with pytest.raises(ValueError):
        profile.resolve(p, 0, "ABCDEF")


def test_pitch_and_angle_together_can_block_the_pillar():
    rows = importlib.import_module("kiosk_rows")
    cfg = dict(dx_m=-1.0, dy_m=-3.1, pitch_m=1.5, yaw_deg=-104)
    with pytest.raises(ValueError, match="support"):
        rows.validate({"EF": cfg}, "ABCDEF")


def test_enquiry_media_and_passage(tmp_path):
    scenario = importlib.import_module("scenario")
    h = t1.SCENE.hall(None)
    layout = t1.SCENE.build(h, None)
    assert scenario.corridors(h, layout)["aisle_xs"][2] == -5.6
    objects = [o for o in h.objects if o["name"].startswith("enquiry_")]
    anchor = {o["name"]: o["pos"].copy() for o in objects}
    path = tmp_path / "states.json"
    panels = [o["screen"] for o in objects if o["name"].startswith("enquiry_led_")]
    assert panels[0]["u0"] == 0 and panels[-1]["u1"] == 1
    assert all(a["u1"] == b["u0"] for a, b in itertools.pairwise(panels))
    for key in ("blue", "gradient", "off"):
        path.write_text(json.dumps(dict(enquiry_program=key)), encoding="utf-8")
        cfg = profile.resolve(path, 1, t1.ISLAND_LETTERS)
        profile.apply(objects, cfg, t1.ISLAND_LETTERS)
        assert {p["label"] for p in panels} == {key}
        assert {o["name"]: o["pos"] for o in objects} == anchor
    path.write_text('{"enquiry_program":"loop"}', encoding="utf-8")
    with pytest.raises(ValueError):
        profile.resolve(path, 1, t1.ISLAND_LETTERS)


def test_counter_reuse_and_inset():
    design = importlib.import_module("enquiry_design")
    pose = importlib.import_module("assets.kit").Pose
    cases = []
    for depth in (0, 0.54):
        h = t1.SCENE.hall(None)
        design.build(h, pose(12, 9, heading_deg=90), recess=depth)
        cases.append({o["name"]: o["pos"] for o in h.objects})
    assert cases[0]["enquiry_access"][0] - cases[1]["enquiry_access"][
        0
    ] == pytest.approx(0.54)
    for name, pos in cases[0].items():
        if name.startswith(("enquiry_shell_1_", "enquiry_plinth_1_", "enquiry_access")):
            continue
        assert pos == cases[1][name]
    with pytest.raises(ValueError):
        design.build(h, pose(0, 0), recess=1)


def test_diffuse_roof_is_independent_of_direct_sun(tmp_path):
    original = tmp_path / "light.json"
    original.write_text("{}", encoding="utf-8")
    assert profile.resolve(original, 42, "ABC")["skylight_diffuse"] == 1
    for gain in (0, 1, 4):
        original.write_text(
            json.dumps({"skylight_diffuse": gain, "direct": 0.7}), encoding="utf-8"
        )
        cfg = profile.resolve(original, 42, "ABC")
        sun = {"sun_lux": 1000, "sky_lux": 650}
        profile.aim_sun(sun, cfg)
        assert cfg["skylight_diffuse"] == gain
        assert sun["sun_lux"] == pytest.approx(700)
        assert sun["sky_lux"] == 650
    for value in (True, -0.01, 4.1, "sun"):
        original.write_text(json.dumps({"skylight_diffuse": value}), encoding="utf-8")
        with pytest.raises(ValueError, match="skylight_diffuse"):
            profile.resolve(original, 42, "ABC")


def test_periodic_stone_finish(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    stone = importlib.import_module("stone_finish")
    base = stone.field(1, 47, 256)
    assert np.array_equal(base, stone.field(1, 47, 256))
    assert not np.array_equal(base, stone.field(1, 86, 256))
    matte = stone.field(0.65, 47, 256)
    shiny = stone.field(1.4, 47, 256)
    assert np.all(matte >= base) and np.all(shiny <= base)
    assert matte.mean() > base.mean() > shiny.mean()
    # At both wrap edges and every internal 1.2 m seam, both adjacent
    # texels represent the joint. Elsewhere even the dullest slab is smoother.
    pitch = 256 // stone.FLOOR_ATLAS_TILES
    edge = np.arange(256) % pitch
    joint = (edge == 0) | (edge == pitch - 1)
    mask = joint[:, None] | joint[None, :]
    assert shiny[mask].min() > matte[~mask].max()
    config = {"stone_seed": 47, "polish": 1}
    path = stone.texture(tmp_path, config)
    original = path.read_bytes()
    path.write_bytes(b"broken")
    assert stone.texture(tmp_path, config).read_bytes() == original
    assert stone.texture(tmp_path, dict(config, stone_seed=86)) != path


def test_through_column_sockets_follow_column_radius_on_all_islands():
    roof = importlib.import_module("roof_liner")
    parts = _t1_parts()
    for i, j in itertools.product(range(6), (2, 3)):
        assert parts[f"column_{i}_{j}"]["size"][0] == pytest.approx(0.60)
        assert parts[f"apron_collar_{i}_{j}"]["size"][0] == pytest.approx(0.648)
        assert parts[f"apron_collar_{i}_{j - 2}"]["size"][0] == pytest.approx(0.548)
        assert parts[f"column_{i}_{j - 2}"]["size"][0] == pytest.approx(0.5)

    for radius in (0.60, 0.50):  # 0.50 is the previously recorded world
        sized = dict(parts)
        for i, j in itertools.product(range(6), (2, 3)):
            key = f"column_{i}_{j}"
            sized[key] = dict(parts[key], size=[radius, *parts[key]["size"][1:]])
        spec, found = roof.apron(sized), []
        for i, j in itertools.product(range(6), (2, 3)):
            x, y, _ = parts[f"column_{i}_{j}"]["pos"]
            found += [(x, y, r) for r in _socket_at(spec, x, y)]
        expected = {
            (w["x"], y)
            for w in spec["wells"]
            if abs(w["x"]) in (27, 54)
            for y in w["posts"]
        }
        assert (-54, 68) in expected
        assert len(found) == len(expected)
        assert {(x, y) for x, y, _ in found} == expected
        for x, y, rings in found:
            for k in range(64):
                d = [math.hypot(r[k][0] - x, r[k][1] - y) for r in rings[:4]]
                assert d[0] == pytest.approx(radius + 0.018)
                assert all(a < b for a, b in itertools.pairwise(d))
                assert max(abs(rings[3][k][0] - x), abs(rings[3][k][1] - y)) == (
                    pytest.approx(roof.CLEAR)
                )

    with pytest.raises(ValueError, match="increase CLEAR"):
        roof.socket_rings(-54, 68, None, roof.CLEAR)


def test_entrance_strip_joins_the_curtain_wall_grid():
    roof = importlib.import_module("roof_liner")
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    spec = roof.apron(parts)
    start, end = spec["entrance"]
    assert (start, end) == (14.8, 19.8)

    def bounds(box):
        _, (x, y, _), (w, d, _), _, _ = box
        return x - w / 2, x + w / 2, y - d / 2, y + d / 2

    strip = [b for b in spec["boxes"] if b[0].startswith("Entrance ")]
    beams = sorted(bounds(b) for b in strip if b[0] == "Entrance joist")
    axes = [beams[0][0], *((a + b) / 2 for a, b, _, _ in beams[1:-1]), beams[-1][1]]
    posts = sorted(
        p["pos"][0]
        for k, p in parts.items()
        if k.startswith("facade_mullion_")
        and p["size"][2] > p["size"][0]
        and abs(p["pos"][0]) <= 108
    )
    assert axes == pytest.approx(posts)
    assert len(beams) == 73
    assert sum(b[0] == "Entrance glazing" for b in strip) == 72
    rects = [bounds(b) for b in strip]
    for a, b, c, d in rects:
        assert -108.00001 <= a < b <= 108.00001 and start - 1e-6 <= c < d <= end + 1e-6
    for a, b in itertools.combinations(rects, 2):
        assert (
            min(a[1], b[1]) <= max(a[0], b[0]) + 1e-6
            or min(a[3], b[3]) <= max(a[2], b[2]) + 1e-6
        )
    assert sum((b - a) * (d - c) for a, b, c, d in rects) == pytest.approx(
        216 * (end - start)
    )
    for i in range(6):
        _, y, _ = parts[f"column_{i}_0"]["pos"]
        assert y + roof.CLEAR < start
    for x in (0, 27, 40.5, 54, 90):
        assert roof.offset(x, spec["datum"], end, spec["transition"]) == 0
        assert roof.offset(x, spec["datum"], 28, spec["transition"]) == roof.offset(
            x, spec["datum"]
        )
    old = roof.apron(
        {k: v for k, v in parts.items() if not k.startswith("facade_mullion_")}
    )
    assert old["entrance"] is old["transition"] is None
    assert not any(b[0].startswith("Entrance ") for b in old["boxes"])


def test_inner_roof_on_recorded_axes():
    roof = importlib.import_module("roof_liner")
    assert roof.apron({}) is None
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    spec = roof.apron(parts)
    assert roof.apron({k: v for k, v in parts.items() if k != "column_2_3"}) is None
    # The outside roof follows the surveyed grid. Inside, H01/H04
    # show a free strip between the central enquiry and C/D.
    assert t1._oar_xs(h) == list(range(-108, 109, 18))
    axes = [w["x"] for w in spec["wells"]]
    assert axes == [-108, -90, -72, -54, -27, -13.5, 0, 13.5, 27, 54, 72, 90, 108]
    assert roof.enquiry_support({}) is None
    for i in range(6):
        key = f"column_{i}_3"
        px, py, _ = parts[key]["pos"]
        collar = parts[f"apron_collar_{i}_3"]
        assert collar["pos"][:2] == parts[key]["pos"][:2]
        assert py == t1.pillar_stations(px)[-1]
        if i in (2, 3):
            well = next(w for w in spec["wells"] if w["x"] == px)
            assert well["posts"] == [t1.POD_Y]
            assert py - well["end"] > roof.CLEAR
            # H04. Use a common perspective for both rows, inferred from
            # the bridge and tree pillars. Coordinates are approximate.
            tail = py + t1.ISLAND.ring.tail_extension_m
            assert tail == pytest.approx(t1.ISLAND_Y0 + t1.ISLAND.ring_ends()[2])
            assert tail == pytest.approx(parts[f"island_{5 - i}_carpet_tail"]["pos"][1])
            for row, dx, top_y in ((py, 260, 464), (t1.POD_Y, 167, 544)):
                scale = 505 / (126.55 - row)
                assert abs(px) * scale == pytest.approx(dx, abs=12)
                cap = roof.HEIGHT + roof.rise(px, row) + roof.offset(px, spec["datum"])
                assert 610 - (cap - 1.72) * scale == pytest.approx(top_y, abs=10)
        else:
            assert py == 68
    assert spec["datum"] == (30, 51, roof.CENTRAL_DROP)
    assert spec["ridges"] == roof.RIDGES
    pier = parts["centre_pier"]
    x, y, z = pier["pos"]
    seat = roof.HEIGHT + roof.rise(x, y) - roof.CENTRAL_DROP
    assert z + pier["size"][1] == pytest.approx(seat + 0.25, abs=0.002)
    earlier = {**parts, "centre_pier": dict(pier, pos=(x, y, z - 1.1))}
    old = roof.apron(earlier)
    assert old["ridges"] == roof.fold_planes(raised=False)[0]
    assert old["cuts"] != spec["cuts"]
    # H11: all three inner mouths span roughly 150 px at 1000 px wide,
    # even though the side pair starts further from the camera.
    previous = {w["x"]: w["half"] for w in old["wells"]}
    for well in spec["wells"]:
        axis = well["x"]
        if abs(axis) <= 13.5:
            width = 2 * well["half"] * 382.5 / (well["y"] - 25.73)
            assert width == pytest.approx(150, abs=12)
        if abs(axis) == 13.5:
            assert well["half"] > previous[axis]
        else:
            assert well["half"] == previous[axis]
    for x in (0, 27, 30, 40.5, 51, 54, 90):
        assert roof.offset(x, spec["datum"]) == roof.offset(-x, spec["datum"])
        if x >= 51:
            assert roof.offset(x, spec["datum"]) == 0
    assert roof.offset(40.5, spec["datum"]) == pytest.approx(-roof.CENTRAL_DROP / 2)
    for name in ("centre_cabinet", "centre_pier"):
        assert parts[name]["pos"][1] == t1.INNER_TAIL_Y
    assert t1.INNER_TAIL_Y == pytest.approx(76.1)
    assert t1.ISLAND_Y0 + t1.ISLAND.pod.y == t1.POD_Y == 50.0
    legacy = parts.copy()
    for i in (2, 3):
        name = f"column_{i}_3"
        legacy[name] = dict(parts[name], pos=[parts[name]["pos"][0], 68, 9])
    assert roof.apron(legacy)["datum"] is None
    # Previously recorded worlds keep their old liner, including sockets.
    legacy = parts.copy()
    for i, sign in ((2, -1), (3, 1)):
        for j, station in enumerate((14, 32, 50, 76.1)):
            name = f"column_{i}_{j}"
            legacy[name] = dict(parts[name], pos=[sign * 18, station, 9])
    old = roof.apron(legacy)
    assert [w["x"] for w in old["wells"]] == list(range(-108, 109, 18))
    assert old["wells"][5]["posts"] == [50]
    suspension = spec["suspension"]
    foot, head, radius = suspension["mast"]
    collar = parts["enquiry_collar"]
    x, y, z = collar["pos"]
    assert foot == (x, y, 0)
    assert head[:2] == (x, y)
    assert head[2] > roof.HEIGHT + roof.rise(x, y) + roof.offset(x, spec["datum"])
    assert 0 < radius < collar["size"][0]
    assert len({a for a, _, _ in suspension["stays"]}) == 16
    for root, tip, r in suspension["stays"]:
        assert radius < math.dist(root[:2], foot[:2]) <= collar["size"][0]
        assert 0 < r < radius and abs(root[2] - z) < collar["size"][1]
        assert tip[2] < root[2] and math.dist(tip[:2], foot[:2]) > 4
    centers = [(w["x"], q) for w in spec["wells"] for q in w["posts"]]
    assert centers.count((x, y)) == 1
    assert len(centers) == len(spec["sockets"])
    socket = spec["sockets"][centers.index((x, y))]
    for ring in socket:
        assert len(ring) == 64
        for u, v, _ in ring:
            assert radius < math.hypot(u - x, v - y)
            assert max(abs(u - x), abs(v - y)) <= roof.CLEAR + 1e-6
    for label, pos, dims, _, _ in spec["boxes"]:
        if label in {
            "Mullion",
            "Crown bar",
            "Well rafter",
            "Daylight baffle",
            "Clerestory glass",
        }:
            assert (
                max(abs(pos[i] - foot[i]) - dims[i] / 2 for i in range(2))
                >= roof.CLEAR - 1e-6
            )
    assert roof.rise(0, 26) == 0
    assert roof.rise(0, 74) > 4
    assert roof.rise(-72, 62) == pytest.approx(roof.rise(72, 62))
    coverage = 0
    for label, pos, dims, _, tilt in spec["boxes"]:
        x, y, z = pos
        assert min(dims) > 0 and z - dims[2] / 2 > 13
        if label == "Apron liner":
            coverage += dims[0] * dims[1]
        if label == "Daylight baffle":
            w = min(spec["wells"], key=lambda o: abs(x - o["x"]))
            assert w["y"] < y < w["end"] and tilt > 0
            for post in w["posts"]:
                if abs(post - y) <= roof.CLEAR:
                    assert abs(x - w["x"]) - dims[0] / 2 >= roof.CLEAR - 1e-6
        if label == "Clerestory glass":
            panes = list(roof.split_pane(x, dims[0], spec["wells"], spec["centre"]))
            assert sum(q[1] for q in panes) == pytest.approx(dims[0])
            assert panes[-1][2]
            assert min(a - w / 2 for a, w, _ in panes) == pytest.approx(x - dims[0] / 2)
            assert max(a + w / 2 for a, w, _ in panes) == pytest.approx(x + dims[0] / 2)
    holes = sum(2 * w["half"] * (w["end"] - w["y"]) for w in spec["wells"])
    assert coverage + holes + 216 * 5 == pytest.approx(299.9 * spec["depth"])
    del parts["column_0_3"]
    assert roof.apron(parts) is None


def _t1_parts():
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    return {o["name"]: o for o in h.objects}


def _well(spec, x):
    return next(w for w in spec["wells"] if w["x"] == x)


def _covers(box, x, y, tol=1e-6):
    _, (bx, by, _), dims, _, _ = box
    return abs(x - bx) <= dims[0] / 2 + tol and abs(y - by) <= dims[1] / 2 + tol


def _socket_at(spec, x, y):
    return [
        r
        for r in spec["sockets"]
        if abs(sum(p[0] for p in r[0]) / 64 - x) < 1e-6
        and abs(sum(p[1] for p in r[0]) / 64 - y) < 1e-6
    ]


def test_inward_planes_bound_a_translated_convex_pentagon():
    roof = importlib.import_module("roof_liner")
    polygon = [(100, -40), (108, -40), (110, -36), (104, -32), (98, -36)]
    planes = roof.inward_planes(polygon)
    for (a, b, c), start, end in zip(
        planes, polygon, polygon[1:] + polygon[:1], strict=True
    ):
        assert math.hypot(a, b) == pytest.approx(1)
        for x, y in (start, end):
            assert a * x + b * y + c == pytest.approx(0)
        assert a * 104 - b * 36 + c > 0
    # Inside the bounding box, beyond the four sloping edges.
    for x, y in ((109, -39), (109, -33), (99, -33), (99, -39)):
        assert any(a * x + b * y + c < 0 for a, b, c in planes)


def test_outer_wells_reject_inconsistent_recorded_bearings():
    roof = importlib.import_module("roof_liner")
    parts = _t1_parts()
    spec = roof.apron(parts)
    for row, axis in ((1, -54), (4, 54)):
        tail = f"column_{row}_3"
        missing = parts.copy()
        del missing[tail]
        assert roof.apron(missing) is None
        x, y, z = parts[tail]["pos"]
        end = _well(spec, axis)["end"]
        for shifted in ([x + 0.1, y, z], [x, end, z]):
            moved = parts | {tail: parts[tail] | {"pos": shifted}}
            assert roof.apron(moved) is None


@pytest.mark.parametrize("column,x", [("column_1_2", -54), ("column_4_2", 54)])
def test_outer_check_in_mouths_follow_their_own_row(column, x):
    roof = importlib.import_module("roof_liner")
    parts = _t1_parts()
    base = roof.apron(parts)
    row = parts[column]["pos"]
    assert abs(row[0]) == 54
    assert _well(base, x)["y"] == pytest.approx(row[1] + 1.25)
    assert _well(base, x)["posts"] == [68]
    assert _well(base, x)["y"] > row[1] + roof.CLEAR
    # C/D keep the through column in their wells.
    for cd in (-27, 27):
        assert _well(base, cd)["posts"] == [t1.POD_Y]

    moved = dict(parts)
    moved[column] = dict(parts[column], pos=[row[0], row[1] + 0.4, row[2]])
    spec = roof.apron(moved)
    assert _well(spec, x)["y"] == pytest.approx(row[1] + 1.65)
    assert _well(spec, x)["posts"] == [68]
    for w in base["wells"]:
        if w["x"] != x:
            assert _well(spec, w["x"]) == w


@pytest.mark.parametrize("x", [-54, 54])
def test_outer_check_in_has_solid_liner_across_the_bay_line(x):
    roof = importlib.import_module("roof_liner")
    spec = roof.apron(_t1_parts())
    well = _well(spec, x)
    ys = [t1.POD_Y, t1.POD_Y + roof.CLEAR, well["y"] - 0.01]
    for y in ys:
        hits = [b[0] for b in spec["boxes"] if _covers(b, x, y)]
        assert "Apron liner" in hits
        assert not set(hits) & {
            "Clerestory glass",
            "Mullion",
            "Crown bar",
            "Daylight baffle",
            "Well rafter",
        }
    # Each transverse trim straddles its boundary. Glass and blades stay inside.
    for label, (bx, by, _), dims, _, _ in spec["boxes"]:
        if label.startswith("Entrance "):
            assert by + dims[1] / 2 <= spec["entrance"][1] + 1e-6 < t1.POD_Y
            continue
        if label == "Apron liner" or abs(bx - x) > well["half"]:
            continue
        if label in {"Apron bead", "Apron seam"}:
            assert by + dims[1] / 2 <= well["y"] - 3.823 + 1e-6
            continue
        if label == "Recess":
            assert by - dims[1] / 2 == pytest.approx(well["end"])
            assert by + dims[1] / 2 == pytest.approx(roof.DEPTH)
            continue
        if label == "Stop":
            assert min(abs(by - well[k]) for k in ("y", "end")) < 1e-6
            assert by - dims[1] / 2 > t1.POD_Y + roof.CLEAR
        else:
            assert by - dims[1] / 2 >= well["y"] - 1e-6
            assert by + dims[1] / 2 <= well["end"] + 1e-6


@pytest.mark.parametrize("x", [-54, 54])
def test_outer_check_in_rear_socket_and_old_layout(x):
    roof = importlib.import_module("roof_liner")
    parts = _t1_parts()
    spec = roof.apron(parts)
    assert len(_socket_at(spec, x, 68)) == 1
    assert _socket_at(spec, x, parts[f"column_{1 if x < 0 else 4}_2"]["pos"][1]) == []
    # Old x=18 interiors keep the original pair of sockets at 54.
    legacy = dict(parts)
    for i, sign in ((2, -1), (3, 1)):
        for j, station in enumerate((14, 32, 50, 76.1)):
            name = f"column_{i}_{j}"
            legacy[name] = dict(parts[name], pos=[sign * 18, station, 9])
    old_spec = roof.apron(legacy)
    old = _well(old_spec, x)
    assert len(old["posts"]) == 2 and 68 in old["posts"]
    assert all(len(_socket_at(old_spec, x, p)) == 1 for p in old["posts"])


def test_tilted_blades_clear_rails_and_columns_in_every_well():
    roof = importlib.import_module("roof_liner")
    spec = roof.apron(_t1_parts())
    assert len(spec["wells"]) == 13
    tol, corner, tilt = 1e-6, roof.CORNER, roof.BAFFLE_TILT  # tilt in radians
    w, d = roof.BAFFLE_WIDTH, roof.BAFFLE_DEPTH
    # Full extents of the blade section after turning it about x.
    ry = w * math.cos(tilt) + d * math.sin(tilt)
    rz = w * math.sin(tilt) + d * math.cos(tilt)
    for well in spec["wells"]:
        x0, y0, half, posts = (well[k] for k in ("x", "y", "half", "posts"))
        length = well["end"] - y0

        def inside(label, well=well):
            return [
                b
                for b in spec["boxes"]
                if b[0] == label
                and abs(b[1][0] - well["x"]) <= well["half"]
                and well["y"] <= b[1][1] <= well["end"]
            ]

        blades, rails, rafters = map(
            inside, ("Daylight baffle", "Mullion", "Well rafter")
        )
        assert blades and rails and rafters, x0
        n = round(length / roof.BAFFLE_PITCH)
        rows = {}
        for _, (bx, by, _), dims, _, angle in blades:
            assert (dims[1], dims[2], angle) == pytest.approx((w, d, tilt))
            offset = by - y0
            edge = min(offset, length - offset) - ry / 2
            assert edge > 0
            # Stay inside the rounded end and the square collar around each post.
            r = max(0.0, corner - edge)
            assert (
                abs(bx - x0) + dims[0] / 2
                <= half - corner + (corner**2 - r**2) ** 0.5 + tol
            )
            for post in posts:
                gap = max(abs(bx - x0) - dims[0] / 2, abs(by - post) - ry / 2)
                assert gap >= roof.CLEAR - tol, (x0, post)
            rows.setdefault(round(offset, 6), []).append(
                (bx - dims[0] / 2, bx + dims[0] / 2)
            )
        assert sorted(rows) == pytest.approx(
            [k * length / n for k in range(1, n)], abs=1e-5
        )
        # Check a view along the pitch, relative to the local soffit.
        # The near grille reads through the blades, distant rails disappear.
        pitch = length / n
        assert ry + rz < pitch < ry + 2 * rz
        for _, (x, y, _), size, _, _ in rails:
            for post in posts:
                assert (
                    max(abs(x - x0) - size[0] / 2, abs(y - post) - size[1] / 2)
                    >= roof.CLEAR - tol
                )
        # Rows never overlap, and the sky between them stays plausibly open.
        assert 0.2 < 1 - ry / (length / n) < 0.9
        for spans in rows.values():
            spans.sort()
            assert all(a[1] <= b[0] + tol for a, b in itertools.pairwise(spans))
            assert sum(right - left for left, right in spans) > 0.2 * 2 * half
        top = max(b[1][2] + rz / 2 for b in blades)
        rail_low = min(b[1][2] - b[2][2] / 2 for b in rails)
        rail_top = max(b[1][2] + b[2][2] / 2 for b in rails)
        assert (
            top <= rail_low + tol
            and rail_top <= min(b[1][2] - b[2][2] / 2 for b in rafters) + tol
        )


def test_horizon_and_stone_controls(tmp_path):
    study = importlib.import_module("t1_studio")
    path = tmp_path / "edge.json"
    path.write_text("{}", encoding="utf-8")
    original = profile.resolve(path, 42, "ABCDEF")
    assert original["horizon_fill"] == original["stone_tone"] == 0
    assert original["pane_transmission"] == 0.744
    for sine in (-1, -0.25, 0, 0.5, 1):
        assert study.exterior_gain(sine, 0) == 1
    assert study.exterior_gain(-0.5, 1) == pytest.approx(2.9)
    assert study.exterior_gain(0, 1) == pytest.approx(3.5)
    assert study.exterior_gain(1, 1) == pytest.approx(1.13)
    assert study.exterior_gain(0, 1) > study.exterior_gain(0.5, 1) > 1
    for key, bounds in (
        ("horizon_fill", (0, 1.5)),
        ("pane_transmission", (0.5, 1)),
        ("stone_tone", (0, 1)),
        ("stone_body", (0.35, 1.25)),
        ("stone_ior", (1.345, 1.65)),
        ("shaft_haze", (0, 0.25)),
        ("roof_neutrality", (0, 1)),
        ("stone_contrast", (0, 1)),
        ("stone_relief", (0, 1)),
        ("soffit_paint", (0, 1)),
        ("daylight_return", (0, 1)),
    ):
        for v in bounds:
            path.write_text(json.dumps({key: v}), encoding="utf-8")
            control = profile.resolve(path, 42, "ABCDEF")
            assert control == {**original, key: v}
        for value in (bounds[0] - 0.01, bounds[1] + 0.01, True, None, "1"):
            path.write_text(json.dumps({key: value}), encoding="utf-8")
            with pytest.raises(ValueError, match=key):
                profile.resolve(path, 42, "ABCDEF")


def test_timber_court_has_one_collidable_row_and_both_banks_meet_the_rim():
    court = importlib.import_module("timber_court")
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    assert len(parts) == len(hall.objects)
    axis = parts["boat_spine"]["pos"][1]
    # S09's lift next to the atrium must not also appear against the
    # screen wall. Preserve both the entry lift and all four light wells.
    assert not any(k.startswith(("lift_0_", "lift_1_")) for k in parts)
    assert "lift_90_foot_0" in parts
    assert all(f"court_{i}_shaft" in parts for i in range(4))
    for bank in ("l", "a"):
        centre = parts[f"boat_batten_{bank}_150_0"]
        assert centre["size"][0] == pytest.approx(0.090)
        assert centre["size"][2] == pytest.approx(0.162, abs=0.001)
    xs = court.FORK_AXES
    assert t1.island_positions() == [-90, -54, -27, 27, 54, 90]
    assert xs[2] < -18 and xs[3] > 18
    for i in range(7, 18):
        assert f"column_{i}_1" not in parts
        if i % 2 == 0:
            assert f"column_{i}_0" not in parts
            continue
        name = f"column_{i}_0"
        p = parts[name]
        assert p["pos"][:2] == [xs[(i - 7) // 2], axis]
        assert p["size"][0] == court.RADIUS
        lower = parts["court_lower"]
        foot = lower["pos"][2] + lower["size"][2] if i in (11, 13) else 0
        assert p["pos"][2] - p["size"][1] == pytest.approx(foot)
        assert p["pos"][2] + p["size"][1] == pytest.approx(court.SPRING + 0.57)
        assert p["class"] == "column" and p["shape"] == "cylinder"
        for j in range(4):
            arm = parts[f"{name}_branch_{j}"]
            assert arm["pos"][2] - arm["size"][1] > 1
    # The finish pass must use the recorded bearings, including in saved
    # worlds created before the section was revised.
    for i, x in enumerate(xs):
        head = parts[f"boat_crosshead_{i}"]
        spring, run, reach, level = court.recorded_fork(parts, 7 + 2 * i)
        assert (spring, run) == pytest.approx((court.SPRING, court.ARM_X), abs=0.002)
        assert (reach, level) == pytest.approx(court.fore_aft(x), abs=0.002)
        assert reach + 0.45 < head["size"][1]
        assert abs(level - head["pos"][2]) < head["size"][2]
        if i in (2, 3):
            # Both axial photographs show the far branch below the limb
            # meeting the spine. Check the projected ordering from both sides.
            assert reach > court.ARM_Y
            for depth, eye in [(25.6, 1.2), (23.55, 1.44)]:
                inward = math.atan2(parts["boat_spine"]["pos"][2] - spring, run)
                far = math.atan2(
                    (level - spring) * depth / reach - (spring - eye), abs(x)
                )
                assert 6 < math.degrees(inward - far) < 18
    panels = court.returns(parts)
    assert len(panels) == 2 and court.returns({}) is None
    for rear, bank in enumerate(("l", "a")):
        p = panels[rear]
        edge = {x: (y, z) for x, _, y, z, _ in p["rows"]}
        previous = -math.inf
        for i in range(301):
            bar = parts[f"boat_batten_{bank}_{i}_0"]
            x, y, z = bar["pos"]
            assert x - previous > 0.5
            previous = x
            if min(abs(x - cx) for cx in xs) <= 0.74:
                # At the two central bearings the rail crosses well below
                # the arm. Hangers still have to miss the four-way casting.
                assert abs(abs(x) - court.CENTRE_AXIS) <= 0.74
                assert f"boat_frame_{bank}_{i}" not in parts
                assert f"boat_rail_{bank}_{i}" in parts
                theta = math.radians(bar["euler_deg"][0])
                offset = abs(y - axis) - abs(math.cos(theta)) * bar["size"][1]
                assert offset > 5.0
                # Check both ends against the sloping arm. A centre height
                # compared to the inner tip's depth mixes two stations.
                slope = (court.COURT_GIRDER - court.SPRING) / court.COURT_REACH
                for sign in (-1, 1):
                    length = sign * bar["size"][1]
                    station = abs(y + length * math.cos(theta) - axis)
                    level = z + length * math.sin(theta)
                    gap = court.SPRING + slope * station - level
                    assert gap / math.hypot(1, slope) > 0.61 + bar["size"][2]
                    assert level + bar["size"][2] < court.COURT_GIRDER - 0.12
            angle = math.radians(bar["euler_deg"][0])
            length = bar["size"][1] * (1 if rear else -1)
            outer = y + length * math.cos(angle), z + length * math.sin(angle)
            # Compare recorded and independently evaluated design rim.
            expected = court.rim(x, rear, axis)[1:]
            assert math.dist(expected, outer) < 0.002
            assert math.dist(edge[x], outer) < 0.002
            assert outer[1] < parts["skylight_glazing"]["pos"][2]
            assert court.mount(x, y, axis, t1.BOAT) == pytest.approx(
                z - bar["size"][2], abs=0.007
            )
    assert all(
        bar["pos"][2] > 1 + bar["size"][1]
        for name, bar in parts.items()
        if name.startswith(("boat_frame_", "boat_rail_"))
    )


def test_near_rib_stations_compress_symmetrically_without_losing_ribs():
    court = importlib.import_module("timber_court")
    parts = _recorded_boat_parts()
    count = t1.BOAT.battens_per_side
    assert len([name for name in parts if name.startswith("boat_batten_")]) == 602
    xs = [parts[f"boat_batten_l_{i}_0"]["pos"][0] for i in range(count)]
    assert xs == [parts[f"boat_batten_a_{i}_0"]["pos"][0] for i in range(count)]
    assert all(a < b for a, b in itertools.pairwise(xs))
    for a, b in zip(xs, reversed(xs), strict=True):
        assert a == pytest.approx(-b, abs=1e-9)
    for a, b in itertools.pairwise(xs):
        mid, gap = abs(a + b) / 2, abs(b - a)
        if 29 <= mid <= 34:
            assert gap == pytest.approx(0.619, abs=0.004)
        elif 26.8 <= mid <= 50:
            assert 0.6 <= gap <= 1.22
    # Outside 26.8..50 m the remap is the identity.
    for r in (0, 10, 26.8, 50, 60, 89):
        assert court.near_rib_radius(r) == r


@pytest.mark.parametrize("banks", [False, True])
def test_profile_patrol_bypasses_fitted_bay_supports(tmp_path, banks):
    scenario = importlib.import_module("scenario")
    row = dict(dx_m=-1.003, dy_m=-3.129, pitch_m=1.28, yaw_deg=-84.869)
    profile_file = tmp_path / "banks.json"
    rows = {"AB": row, "EF": row} if banks else {}
    profile_file.write_text(json.dumps({"kiosk_rows": rows}), encoding="utf-8")
    out = tmp_path / "run"
    scenario.generate(out, scene=t1.SCENE, events=(), seed=0, t1_profile=profile_file)
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    route = json.loads((out / "route.json").read_text(encoding="utf-8"))["waypoints"]
    # Five north/south legs are longer by the depth of the new shoulder.
    extra = t1.ISLAND.ring.tail_extension_m
    assert max(p["y"] for p in route) == pytest.approx(84 + extra)
    assert route[-1]["t_s"] == pytest.approx(361.25 + 5 * extra / 1.2)
    parts = {p["name"]: p for p in layout["objects"]}
    f = parts["column_0_1"]["pos"]
    e = parts["column_1_1"]["pos"]
    mid = (f[0] + e[0]) / 2
    assert mid == parts["aisle_support_EF"]["pos"][0]
    assert f[1] == e[1]
    for prefix, radius in (
        ("column", 0.60),
        ("apron_collar", 0.648),
        ("apron_skirt", 0.607),
        ("apron_trim", 0.609),
    ):
        obj = parts[f"{prefix}_20_0"]
        assert obj["pos"][:2] == [mid, f[1]]
        assert obj["size"][0] == pytest.approx(radius)
    assert parts["column_20_0"]["class"] == "column"
    for key in ("aisle_support_AB", "aisle_support_EF", "apron_trim_20_0"):
        p = parts[key]
        x, y, _ = p["pos"]
        # Minimum horizontal clearance to the column over every segment.
        for a, b in itertools.pairwise(route):
            dx = max(min(a["x"], b["x"]) - x, 0, x - max(a["x"], b["x"]))
            dy = max(min(a["y"], b["y"]) - y, 0, y - max(a["y"], b["y"]))
            assert math.hypot(dx, dy) - p["size"][0] >= 0.5


@pytest.mark.parametrize("seed", [True, None, -1, 3.5, "0", 2**32])
def test_garden_needs_unsigned_seed(tmp_path, seed):
    file = tmp_path / "garden.json"
    file.write_text(json.dumps({"bridge_garden_seed": seed}), encoding="utf-8")
    with pytest.raises(ValueError, match="bridge_garden_seed"):
        profile.resolve(file, 0, "ABCDEF")


def test_boat_free_edges_turn_inboard_of_the_forks_on_both_sides():
    # H03, H04 and G03. Check the actual free endpoints after rotation
    # and rounding. Island pitch and fork spacing do not fix the trough.
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    tree_x = parts["column_13_0"]["pos"][0]
    shaft = parts["court_2_shaft"]
    for bank, sign in (("a", -1), ("l", 1)):
        tips = []
        for i in range(150, 198):
            bar = parts[f"boat_batten_{bank}_{i}_0"]
            x, y, z = bar["pos"]
            angle = math.radians(bar["euler_deg"][0])
            length = sign * bar["size"][1]
            tips.append((x, y + length * math.cos(angle), z + length * math.sin(angle)))
        j = min(range(len(tips)), key=lambda k: tips[k][2])
        x, y, z = tips[j]
        assert 28 <= j <= 37
        assert 22.3 < x < 23.0  # first return, both banks (T01/T13)
        # H03 looks towards a different pair of lifts. The low point
        # appears above an upper lift, inboard of the near shaft. H04
        # looks back towards the near shaft from across the void.
        if bank == "a":
            far = importlib.import_module("court_portal").portal(parts)
            caps = [box for box in far["boxes"] if box[0] == "Mezzanine lift cap"]
            _, (cx, cy, _), dims, _ = max(caps, key=lambda q: q[1][0])
            assert abs(x * (cy - 78.4) / (y - 78.4) - cx) < dims[0]
        else:
            sx, sy, _ = shaft["pos"]
            w, depth, _ = shaft["size"]
            near_face = (sx + w) / (127.55 - sy - depth)
            far_face = (sx - w) / (127.55 - sy + depth)
            assert far_face < x / (127.55 - y) < near_face
        assert tree_x - x > 2 * parts["column_13_0"]["size"][0]
        assert abs(tips[0][1] - t1.BOAT_AXIS_Y) + 2 < abs(y - t1.BOAT_AXIS_Y)
        assert z > parts["court_2_cap"]["pos"][2]
        assert (t1.BOAT_AXIS_Y - y) * sign > 0
        assert tips[0][2] - z > 5.5
        assert all(tips[k][2] > tips[k + 1][2] for k in range(j))


def test_bridge_lifts_screen_inner_trunks_only_from_the_welcome_side():
    # Use horizontal sightlines at standing height. H03 and H04 have
    # inferred stations, so check occlusion order, not fitted pixel errors.
    court = importlib.import_module("gallery_court")
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    built = court.recorded(parts)
    for i, column in ((1, 11), (2, 13)):
        shaft = parts[f"court_{i}_shaft"]
        x, y, _ = shaft["pos"]
        w, d, _ = shaft["size"]
        trunk = parts[f"column_{column}_0"]
        tx, ty, _ = trunk["pos"]
        assert y + d < ty < built.rear
        for end, depth in enumerate((built.front, built.rear)):
            edge = parts[f"court_{i}_edge_{end}"]
            assert edge["pos"][1] == pytest.approx(depth)
            assert edge["pos"][2] - edge["size"][2] == pytest.approx(-court.FASCIA_DROP)
            assert edge["pos"][2] + edge["size"][2] == pytest.approx(court.FASCIA_TOP)
            assert 0.40 < edge["size"][2] / w < 0.55
        # G03 and G07 show a continuous rail from the bridge to the
        # lift. Stairs is the upper edge of an outward flight; its whole
        # plan width stays in front of the opening and the through-column.
        stair = built.bays[i].stairs
        assert built.bays[i].outward
        assert x * stair > 0
        assert abs(stair) > abs(x) + w
        assert built.front < ty - trunk["size"][0]
        assert abs(tx) + trunk["size"][0] < max(
            abs(built.bays[i].left), abs(built.bays[i].right)
        )
        rail = parts[f"court_{i}_guard_{3 if x > 0 else 5}_pane"]
        half = parts["floor_apron_link_2"]["size"][0]
        assert half == pytest.approx(court.BRIDGE_HALF)
        assert built.bays[i].half_width == pytest.approx(w)
        assert built.bays[i].head == pytest.approx(shaft["pos"][2] + shaft["size"][2])
        bar = parts[f"court_{i}_guard_{1 if i == 1 else 0}_bar_1"]
        assert abs(bar["pos"][0]) == pytest.approx(half - 0.172)
        assert bar["pos"][2] / (2 * half) < 0.20
        assert rail["size"][0] * 2 == pytest.approx(abs(x) - w - half, abs=0.002)
        # Stay within the observed image-space bands from both ends,
        # without prescribing a unique true width in metres.
        front = 75.6
        screen = parts["security_banner"]["pos"][1]
        ratio = 2 * half / (built.front - front) * (screen - front) / 19.28
        assert 0.50 < ratio < 0.67
        # The closest handrail stands on the landing beyond the void.
        stop = bar["pos"][1] + bar["size"][1]
        assert stop > built.rear
        reverse = half / (126 - stop) * (126 - ty) / abs(tx)
        # H04: the bridge mouth still opens at the same tree-relative
        # width when the void extends further under the approach.
        assert stop == pytest.approx(built.rear + court.LANDING_RUN, abs=0.002)
        assert 0.19 < reverse < 0.26
        # Keep the full landing and the jamb clearance when trimming the cap.
        assert parts[f"court_{i}_jamb_0_0"]["size"][2] * 2 >= 2.60
        assert parts[f"court_{i}_cap"]["pos"][2] > built.bays[i].head
        assert shaft["pos"][2] - shaft["size"][2] == pytest.approx(-court.DROP)
        # Silhouette spans the far inside corner to the near outside corner.
        assert x * tx > 0
        bearing = abs(tx) / (ty - front)
        assert (abs(x) - w) / (y + d - front) < bearing < (abs(x) + w) / (y - d - front)
        assert (abs(x) + w) / (126 - y - d) < (abs(tx) - trunk["size"][0]) / (126 - ty)
        side = 1 if x > 0 else -1
        for j, dy in enumerate((-0.821, 0.821)):
            flight = parts[f"court_{i}_flight_{j}"]
            assert flight["pos"][0] == pytest.approx(
                side * (22.07 + court.RUN / 2), abs=0.002
            )
            assert flight["pos"][1] == pytest.approx(
                built.front - 1.655 + dy, abs=0.002
            )
        outboard = max(abs(built.bays[i].left), abs(built.bays[i].right))
        assert outboard == pytest.approx(44.45, abs=0.002)
        assert 22.07 + court.RUN + 2 < outboard


def test_garden_avoids_landings_and_randomizes_only_within_beds(tmp_path):
    garden = importlib.import_module("bridge_garden")
    file = tmp_path / "scene.json"
    file.write_text("{}", encoding="utf-8")
    assert "bridge_garden_seed" not in profile.resolve(file, 0, "ABCDEF")
    rng = random.Random(17)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    count = len(h.objects)

    def sample(seed):
        del h.objects[count:]
        garden.fit(h, seed)
        plants = h.objects[count:]
        result = {o["name"]: o for o in plants}
        assert len(result) == len(plants)
        return result

    a, b = sample(0), sample(43)
    assert a == sample(0) and a != b
    for tag, bay in zip(("west", "east"), t1.COURT.bays[1:3], strict=True):
        key = f"garden_{tag}_rim"
        assert a[key] == b[key]
        x, y, _ = a[key]["pos"]
        w, d, _ = a[key]["size"]
        assert abs(x) - w > min(abs(bay.left), abs(bay.right)) + 0.6
        # For outward flights stairs is the upper edge, not a lane centre.
        # Keep the previous clear length as an approach to that edge.
        assert bay.outward
        assert abs(x) + w < abs(bay.stairs) - 1.655 - 0.5
        assert abs(x) + w < abs(bay.lift) - bay.half_width - 0.5
        assert y + d < t1.COURT.front - 0.15
        for obj in b.values():
            if obj["name"].startswith(f"garden_{tag}_"):
                assert abs(obj["pos"][0] - x) <= w
                assert abs(obj["pos"][1] - y) <= d


def test_inner_flights_descend_outward_through_guarded_deck_notches():
    """BV1bBsw6HE96 85 s, corroborated by G03 and T05."""
    court = importlib.import_module("gallery_court")
    assert court.Bay(0, 10, 2, 7).outward is False
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    built = court.recorded(parts)
    front, rear = 96.632, 115.4
    assert court.LANDING_RUN == 1.40
    assert rear == pytest.approx(parts["boat_spine"]["pos"][1] + 11.40)
    notch = front - 3.310
    start, edge = 22.07, 44.45
    assert (built.front, built.rear) == pytest.approx((front, rear), abs=0.002)
    assert [b.outward for b in built.bays] == [False, True, True, False]
    assert [b.outward for b in t1.COURT.bays] == [False, True, True, False]

    def bounds(p, axis):
        return p["pos"][axis] - p["size"][axis], p["pos"][axis] + p["size"][axis]

    def upright(p):
        return len(p["size"]) == 3 and not any(p.get("euler_deg") or ())

    slabs = {
        k: p
        for k, p in parts.items()
        if k in ("floor", "floor_apron_rear")
        or k.startswith(("floor_apron_link_", "floor_apron_lip_"))
    }
    assert {k for k in slabs if "_lip_" in k} == {
        f"floor_apron_lip_{k}" for k in range(3)
    }
    assert bounds(slabs["floor"], 1)[1] == pytest.approx(notch, abs=0.002)
    left, right = bounds(slabs["floor"], 0)
    spans = [(left, -edge), (-start, start), (edge, right)]
    for k, span in enumerate(spans):
        lip = slabs[f"floor_apron_lip_{k}"]
        assert bounds(lip, 0) == pytest.approx(span, abs=0.002)
        assert bounds(lip, 1) == pytest.approx((notch, front), abs=0.002)

    holes = [(b.left, b.right, front, rear) for b in t1.COURT.bays]
    holes += [(-edge, -start, notch, front), (start, edge, notch, front)]
    xs = sorted({left, right, *(v for h in holes for v in h[:2])})
    low, high = bounds(slabs["floor"], 1)[0], bounds(slabs["floor_apron_rear"], 1)[1]
    ys = sorted({low, notch, front, rear, high})
    for x0, x1 in itertools.pairwise(xs):
        for y0, y1 in itertools.pairwise(ys):
            if min(x1 - x0, y1 - y0) < 0.01:
                continue
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            count = sum(
                bounds(p, 0)[0] < x < bounds(p, 0)[1]
                and bounds(p, 1)[0] < y < bounds(p, 1)[1]
                for p in slabs.values()
            )
            void = any(a < x < b and c < y < d for a, b, c, d in holes)
            assert count == (0 if void else 1), (x, y, count)

    # Estimated T05 standing station, on the side deck beyond the opening.
    station = 44.807, 110.781
    support = [
        k
        for k, p in slabs.items()
        if all(bounds(p, a)[0] < station[a] < bounds(p, a)[1] for a in (0, 1))
    ]
    assert support == ["floor_apron_link_3"]
    assert bounds(slabs[support[0]], 2)[1] == pytest.approx(0, abs=0.002)

    panes = [
        p
        for k, p in parts.items()
        if p["class"] == "railing" and k.endswith("_pane") and upright(p)
    ]

    def guarded(x, y):
        return any(
            abs(x - p["pos"][0]) <= p["size"][0] + 0.15
            and abs(y - p["pos"][1]) <= p["size"][1] + 0.15
            and bounds(p, 2)[0] < 0.6 < bounds(p, 2)[1]
            for p in panes
        )

    def clear(x0, x1, y0, y1):
        for p in parts.values():
            if not upright(p) or p["class"] not in (
                "railing",
                "bulkhead",
                "elevator",
                "partition",
                "planter",
            ):
                continue
            ranges = [bounds(p, k) for k in range(3)]
            if all(
                lo < b and hi > a
                for (lo, hi), (a, b) in zip(
                    ranges, ((x0, x1), (y0, y1), (0.05, 2.0)), strict=True
                )
            ):
                return False, p["name"]
        return True, None

    angle = math.degrees(math.atan2(court.DROP, court.RUN))
    for i, side in ((1, -1), (2, 1)):
        stem = f"court_{i}_"
        assert built.bays[i].stairs == pytest.approx(side * start, abs=0.002)

        fascia = parts[stem + "edge_0"]
        span = sorted((side * 2.4, side * start))
        assert bounds(fascia, 0) == pytest.approx(span, abs=0.002)
        assert fascia["pos"][1] == pytest.approx(front, abs=0.002)
        face = parts[stem + "notch_face"]
        assert bounds(face, 0) == pytest.approx(
            sorted((side * start, side * edge)), abs=0.002
        )
        assert face["pos"][1] == pytest.approx(notch, abs=0.07)

        # Keep the along-rail probe spacing below 0.36 m on the longer notch.
        for n in range(65):
            u = start + 0.15 + (edge - start - 0.30) * n / 64
            assert guarded(side * u, notch), ("outer y", side, u)
        for n in range(21):
            v = notch + 0.15 + (front - notch - 0.30) * n / 20
            assert guarded(side * edge, v), ("outboard x", side, v)

        # The whole flight and 2 m of landing beyond its foot are open to above.
        reach = sorted((side * start, side * (start + court.RUN + 2)))
        for name, p in slabs.items():
            (a, b), (c, d) = bounds(p, 0), bounds(p, 1)
            assert not (
                a < reach[1] - 0.002
                and b > reach[0] + 0.002
                and c < front - 0.002
                and d > notch + 0.002
            ), ("covered flight or landing", name)
        lower = parts["court_lower"]
        assert bounds(lower, 2)[1] == pytest.approx(-court.DROP, abs=0.002)
        assert bounds(lower, 0)[0] < reach[0] < reach[1] < bounds(lower, 0)[1]
        assert bounds(lower, 1)[0] < notch < front < bounds(lower, 1)[1]

        landing = sorted((side * (start - 1.2), side * (start - 0.02)))
        ok, blocker = clear(*landing, notch + 0.15, front - 0.20)
        assert ok, ("upper landing", blocker)
        lift = built.bays[i].lift
        ok, blocker = clear(lift - 0.75, lift + 0.75, front - 1.2, front - 0.20)
        assert ok, ("lift mouth", blocker)
        bridge = sorted((side * 0.05, side * 2.15))
        ok, blocker = clear(*bridge, notch, front - 0.05)
        assert ok, ("bridge access", blocker)

        rail = parts[stem + f"guard_{5 if side < 0 else 3}_pane"]
        inner_shaft = abs(lift) - built.bays[i].half_width
        assert bounds(rail, 0) == pytest.approx(
            sorted((side * 2.4, side * inner_shaft)), abs=0.002
        )
        for j, x in ((0, side * edge), (1, side * 2.4)):
            index = j if side < 0 else 1 - j
            assert parts[stem + f"guard_{index}_pane"]["pos"][0] == pytest.approx(
                x, abs=0.2
            )
        assert parts[stem + "guard_2_pane"]["pos"][1] == pytest.approx(rear, abs=0.002)

        # Scan the recorded parts once per bay, keeping only those over the notch.
        x0, x1 = sorted((side * start, side * (start + court.RUN)))
        nearby = [
            p
            for p in parts.values()
            if upright(p)
            and not p["name"].startswith(stem + "step_")
            and bounds(p, 0)[0] < x1 + 0.1
            and bounds(p, 0)[1] > x0 - 0.1
            and bounds(p, 1)[0] < front
            and bounds(p, 1)[1] > notch
        ]
        for j, dy in enumerate((-0.821, 0.821)):
            y = front - 1.655 + dy
            flight = parts[stem + f"flight_{j}"]
            assert flight["pos"] == pytest.approx(
                [side * (start + court.RUN / 2), y, -0.279 - court.DROP / 2],
                abs=0.002,
            )
            assert flight["size"] == pytest.approx(
                [math.hypot(court.DROP, court.RUN) / 2, 0.765, 0.26], abs=0.002
            )
            assert flight["euler_deg"] == pytest.approx([0, side * angle, 0], abs=0.002)
            steps = [parts[stem + f"step_{j}_{n}"] for n in range(34)]
            assert f"{stem}step_{j}_34" not in parts
            for n, step in enumerate(steps):
                t = (n + 0.5) / 34
                assert step["pos"] == pytest.approx(
                    [side * (start + court.RUN * t), y, -court.DROP * t - 0.081],
                    abs=0.002,
                )
                assert step["size"] == pytest.approx(
                    [court.RUN / 68 + 0.001, 0.602, 0.095], abs=0.002
                )
                assert upright(step)
                assert notch < bounds(step, 1)[0] < bounds(step, 1)[1] < front
            assert all(
                side * (b["pos"][0] - a["pos"][0]) > 0 and b["pos"][2] < a["pos"][2]
                for a, b in itertools.pairwise(steps)
            )

            for step in steps:
                top = bounds(step, 2)[1]
                over = [
                    p
                    for p in nearby
                    if all(
                        bounds(p, k)[0] < bounds(step, k)[1] - 1e-9
                        and bounds(p, k)[1] > bounds(step, k)[0] + 1e-9
                        for k in (0, 1)
                    )
                ]
                floors = [
                    p["name"]
                    for p in over
                    if p["class"] == "floor" and bounds(p, 2)[1] > top
                ]
                assert not floors, (step["name"], floors)
                headroom = min(
                    (bounds(p, 2)[0] - top for p in over if bounds(p, 2)[0] > top),
                    default=math.inf,
                )
                assert headroom >= 2.3, (step["name"], headroom)


@pytest.mark.parametrize(("inner_edge", "half"), [(58.0, 95), (88.44, 111)])
def test_lower_hall_supports_and_encloses_outer_wells_on_both_sides(inner_edge, half):
    court = importlib.import_module("gallery_court")
    bays = list(t1.COURT.bays)
    for i, shift in ((0, -inner_edge - bays[0].right), (3, inner_edge - bays[3].left)):
        b = bays[i]
        bays[i] = dataclasses.replace(
            b,
            left=round(b.left + shift, 3),
            right=round(b.right + shift, 3),
            lift=round(b.lift + shift, 3),
            stairs=round(b.stairs + shift, 3),
        )
    plan = dataclasses.replace(t1.COURT, bays=tuple(bays))
    axis = t1.BOAT_AXIS_Y
    hall = t1.SCENE.hall(random.Random(6))
    court.fit(hall, plan, axis)
    parts = {p["name"]: p for p in hall.objects}

    def bounds(p, k):
        return p["pos"][k] - p["size"][k], p["pos"][k] + p["size"][k]

    lower = parts["court_lower"]
    assert bounds(lower, 0) == pytest.approx((-half, half), abs=0.002)
    assert bounds(lower, 2)[1] == pytest.approx(-court.DROP, abs=0.002)
    far = max(max(abs(b.left), abs(b.right)) for b in plan.bays)
    for j, sign in enumerate((-1, 1)):
        end = parts[f"court_end_{j}"]
        wall = parts[f"court_wall_{j}"]
        assert end["pos"][0] == pytest.approx(sign * (half - 2), abs=0.002)
        assert abs(end["pos"][0]) - end["size"][0] >= far + 3 - 0.002
        # Each wall stands on the lower floor and spans its full width.
        assert bounds(end, 2)[0] <= bounds(lower, 2)[1] < bounds(end, 2)[1]
        assert bounds(wall, 0) == pytest.approx(bounds(lower, 0), abs=0.002)
        assert bounds(wall, 2)[0] <= bounds(lower, 2)[1]
        assert bounds(lower, 0)[0] < end["pos"][0] < bounds(lower, 0)[1]
        assert (
            bounds(lower, 1)[0]
            < bounds(end, 1)[0]
            < bounds(end, 1)[1]
            < bounds(lower, 1)[1]
        )

    for i, bay in enumerate(plan.bays):
        stem = f"court_{i}_"
        assert bounds(lower, 0)[0] < bay.left < bay.right < bounds(lower, 0)[1]
        wells = [
            p
            for k, p in parts.items()
            if k.startswith(stem)
            and k.split("_", 2)[2].split("_")[0] in ("shaft", "flight", "step")
        ]
        assert parts[stem + "shaft"] in wells and len(wells) > 3
        for p in wells:
            # Lifts, flights and steps all land inside the lower slab.
            assert (
                bounds(lower, 0)[0]
                < bounds(p, 0)[0]
                < bounds(p, 0)[1]
                < bounds(lower, 0)[1]
            ), p["name"]
            assert (
                bounds(lower, 1)[0]
                < bounds(p, 1)[0]
                < bounds(p, 1)[1]
                < bounds(lower, 1)[1]
            ), p["name"]
        shaft = parts[stem + "shaft"]
        assert bounds(shaft, 2)[0] == pytest.approx(bounds(lower, 2)[1], abs=0.002)


def test_recorded_rim_respects_edits_and_the_usd_quaternion():
    court = importlib.import_module("timber_court")
    theta = math.radians(-30)
    parts = {"boat_spine": {"pos": [0, 104, 16]}, "boat_crosshead_0": {}}
    for i, x in enumerate((-1, 1)):
        parts[f"boat_batten_l_{i}_0"] = dict(
            pos=(x, 95, 13 + x),
            size=(0.1, 4, 0.15),
            quat=(math.cos(theta / 2), math.sin(theta / 2), 0, 0),
        )
    read = court.recorded_rim(parts, False)
    for x in (-1, 0, 1):
        assert read(x) == pytest.approx((x, 95 - 4 * math.cos(theta), 15 + x))


def test_recorded_fork_uses_the_archived_shape():
    court = importlib.import_module("timber_court")
    stage = {
        "boat_crosshead_0": {},
        "boat_spine": {"pos": (0, 104, 20.593)},
        "column_11_0": {"pos": (-18, 104, 1.52)},
        "column_11_0_branch_1": {"pos": (-10.265, 104, 14.6365)},
        "column_11_0_branch_3": {"pos": (-18, 108.155, 15.93)},
    }
    assert court.recorded_fork(stage) == pytest.approx((8.68, 15.47, 8.31, 23.18))


def test_low_banks_light_the_next_row_without_extra_flux():
    lighting = importlib.import_module("lighting")
    rng = random.Random(0)
    h = t1.SCENE.hall(rng)
    lamps = lighting.light_hall(h, rng, t1.SCENE, demo)["luminaires"]
    pitch = lighting.LUMINAIRE_SPACING_M
    flux = round(lighting.luminaire_flux_lm(lighting.DEPARTURE_HALL_LUX, pitch))
    widened = []
    for lamp in lamps:
        x, y, z = lamp["pos"]
        angle = lamp["beam_half_angle_deg"]
        assert lamp["flux_lm"] == flux
        if abs(y - t1.BOAT_AXIS_Y) >= t1.BOAT.half(x):
            assert angle == pytest.approx(lighting.beam_half_angle_deg(z), abs=0.01)
        else:
            radius = z * math.tan(math.radians(angle))
            assert radius >= math.hypot(pitch, pitch / 2)
            if angle > lighting.beam_half_angle_deg(z) + 0.01:
                widened.append(y)
    assert min(widened) < t1.BOAT_AXIS_Y < max(widened)


def test_clerestory_tracks_recorded_rim_and_clears_bearings():
    court = importlib.import_module("timber_court")
    rng = random.Random(0)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    heads = [
        (p["pos"][0], p["size"][0])
        for name, p in parts.items()
        if name.startswith(("boat_crosshead_", "boat_band_a_"))
    ]
    deck = parts["skylight_glazing"]["pos"][2]
    axis = parts["boat_spine"]["pos"][1]
    rear_y = court.recorded_rim(parts, True)(0)[1]
    inset = court.glazing_span(0) - (rear_y - axis)
    assert inset == pytest.approx(2.75, abs=0.002)
    panels = court.returns(parts)
    front_z, rear_z = (
        next(r[3] for r in panel["rows"] if r[0] == 0) for panel in panels
    )
    rises = (front_z - rear_z, 0.0)
    for panel, rise in zip(panels, rises, strict=True):
        frames = panel["clerestory"]["frames"]
        panes = panel["clerestory"]["panes"]
        assert frames and panes
        for a, b, w, d in frames:
            assert w > 0 and d > 0 and math.dist(a, b) > 0.02
            assert 12 < min(a[2], b[2]) <= max(a[2], b[2]) < deck
        for pane in panes:
            x0, x1 = pane[0][0], pane[1][0]
            assert x0 < x1 and pane[0][2] < pane[3][2]
            assert all(x1 < x - width or x0 > x + width for x, width in heads)
        for x, _, _, level, top in panel["rows"]:
            assert level < top
            if abs(x) <= 25:
                # The rear sill follows the recorded inset. Its top
                # drops below the chord underside at 0.12 per metre.
                spine = parts["boat_spine"]
                underside = spine["pos"][2] - spine["size"][2]
                assert top == pytest.approx(underside - 0.12 * inset + rise, abs=0.002)
            if 36 <= abs(x) < 36.01:
                assert top == pytest.approx(level + 0.62)
    # A record made before the narrowing, with the central batten ends 3.70 m
    # further out, seats the rear curb at the underside of the girder.
    wide = dict(parts)
    for bank, direction in (("l", -1), ("a", 1)):
        for i in range(t1.BOAT.battens_per_side):
            key = f"boat_batten_{bank}_{i}_0"
            x, y, z = parts[key]["pos"]
            if abs(x) <= 25:
                wide[key] = dict(parts[key], pos=[x, y + direction * 3.70, z])
    spine = parts["boat_spine"]
    underside = spine["pos"][2] - spine["size"][2]
    checked = 0
    for panel, rise in zip(court.returns(wide), rises, strict=True):
        for x, _, _, _, top in panel["rows"]:
            if abs(x) <= 25:
                assert top == pytest.approx(underside + rise)
                checked += 1
    assert checked > 0
    # An older, shallow roof cannot take the extra frame.
    parts["skylight_glazing"] = dict(parts["skylight_glazing"], pos=[0, 104, 21])
    assert all("clerestory" not in p for p in court.returns(parts))


def test_reflected_daylight_does_not_drive_artificial_light(tmp_path):
    studio = importlib.import_module("t1_studio")
    p = tmp_path / "finish.json"
    p.write_text("{}", encoding="utf-8")
    cfg = profile.resolve(p, 0, "ABCDEF")
    assert cfg["daylight_return"] == cfg["roof_neutrality"] == cfg["soffit_paint"] == 0
    assert cfg["stone_contrast"] == cfg["stone_relief"] == 1
    for name in studio.RETURN_WEIGHTS:
        assert studio.daylight_gain(name, 0) == 1
        assert studio.daylight_gain(name, 0.6) > 1
    for name in ("Sun", "Fascia bounce", "Oar diffuser", "Work light", "Downlight"):
        assert studio.daylight_gain(name, 1) == 1


def test_barriers_are_optional_and_move_as_whole_units(tmp_path):
    barriers = importlib.import_module("bridge_barriers")
    file = tmp_path / "scene.json"
    file.write_text("{}", encoding="utf-8")
    assert "bridge_barriers" not in profile.resolve(file, 0, "ABCDEF")
    run = dict(x_m=-8, setback_m=4, yaw_deg=90, count=2)
    file.write_text(json.dumps({"bridge_barriers": [run]}), encoding="utf-8")
    cfg = profile.resolve(file, 0, "ABCDEF")
    rng = random.Random(6)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    start = len(h.objects)
    barriers.fit(h, cfg["bridge_barriers"])
    sections = {o["name"]: o for o in h.objects[start:]}
    for label in ("base", "cap", "rib_0", "mark_0"):
        a, b = (sections[f"portable_0_{i}_{label}"] for i in (0, 1))
        assert a["yaw_deg"] == b["yaw_deg"] == 90
        assert b["pos"][0] == a["pos"][0]
        assert b["pos"][1] - a["pos"][1] == pytest.approx(barriers.PITCH)
    base = sections["portable_0_0_base"]
    assert base["pos"][2] == base["size"][2]
    assert base["pos"][1] == pytest.approx(t1.COURT.front - 4)
    with pytest.raises(ValueError, match="outside departure slab"):
        barriers.fit(h, [dict(run, setback_m=0)])
    # One unit astride the floor/lip seam is supported. The same unit over
    # the east or west notch overlaps the void.
    parts = {p["name"]: p for p in h.objects}
    seam = parts["floor"]["pos"][1] + parts["floor"]["size"][1]
    x, y, dx, dy = -8, seam, 0.5, 0.18
    assert any(
        a <= x - dx and x + dx <= b and c <= y - dy and y + dy <= d
        for a, b, c, d in barriers._slabs(parts)
    )
    astride = dict(x_m=x, setback_m=t1.COURT.front - seam, yaw_deg=0, count=1)
    barriers.fit(h, [astride])
    for void_x in (-35, 35):
        with pytest.raises(ValueError, match="outside departure slab"):
            barriers.fit(h, [dict(astride, x_m=void_x)])
    for change in [dict(count=True), dict(x_m=float("nan")), dict(yaw_deg="90")]:
        with pytest.raises(ValueError, match="bridge_barriers"):
            barriers.validate([dict(run, **change)])


def test_central_section_exposes_the_free_tips_below_the_glazing():
    # H03, H04, T04: clear strip on either side of the spine and a shallow
    # arch between the two tree centres. These are design constraints,
    # not photogrammetric distances or calibrated camera poses.
    court = importlib.import_module("timber_court")
    spec = t1.BOAT
    axis = t1.BOAT_AXIS_Y
    for rear in (False, True):

        def ends(x, airside=rear):
            return court.section(
                x,
                airside,
                axis,
                spec.half(x) * spec.batten_inner,
                spec.gunwale_z(x),
                spec.half_length,
            )[:2]

        rim, crest = ends(0)
        _, dip = ends(spec.dip_x)
        assert dip[2] < crest[2] < rim[2] < court.RIDGE
        assert spec.spine_half < abs(crest[1] - axis) < spec.half(0) / 3
        assert abs(crest[1] - axis) < abs(rim[1] - axis)
        for x in range(1, 125):
            a, b = ends(x)
            assert a[2] > b[2]
            assert abs(a[1] - axis) > abs(b[1] - axis) > 0


def _outer_corners(panel):
    """Both ends of a pod panel's outer edge; yaw_deg turns the box about z."""
    yaw = math.radians(panel["yaw_deg"])
    along = (math.cos(yaw), math.sin(yaw))
    out = (along[1], -along[0])
    x, y = panel["pos"][:2]
    half, thick = panel["size"][:2]
    return [
        (
            x + out[0] * thick + s * half * along[0],
            y + out[1] * thick + s * half * along[1],
        )
        for s in (-1, 1)
    ]


def test_t1_island_clearances_and_shared_capsule_axes():
    rng = random.Random(6)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {p["name"]: p for p in h.objects}
    spec = t1.ISLAND
    width, head, tail = spec.ring_ends()
    assert spec.pod.wall_radius < spec.pod.radius < width
    for i in range(6):
        stem = f"island_{i}_"
        core = parts[stem + "pod_wall"]["pos"]
        grid_x = t1.island_positions()[5 - i]
        column = parts[f"column_{5 - i}_2"]
        assert column["pos"][:2] == [grid_x, t1.POD_Y]
        # Four views constrain F. Keep the other five islands concentric.
        centre = [grid_x, t1.POD_Y - (0.55 if i == 5 else 0)]
        # Only the service desk's arc moves by desk_setback_m; the tips, carpet
        # and ring stay on `centre`.
        island = t1.F_ISLAND if i == 5 else spec
        desk = [centre[0], centre[1] + island.pod.desk_setback_m]
        assert core[:2] == pytest.approx([grid_x, t1.POD_Y - (1.55 if i == 5 else 0)])
        assert (
            math.dist(core[:2], column["pos"][:2]) + column["size"][0]
            < spec.pod.wall_radius
        )
        for name in ("pod_grille", "pod_gap", "louvre_0"):
            assert parts[stem + name]["pos"][:2] == pytest.approx(core[:2])
        assert math.dist(
            parts[stem + "pod_screen_0"]["pos"][:2], core[:2]
        ) == pytest.approx(spec.pod.wall_radius + 0.047, abs=0.002)
        if i == 5:
            assert math.dist(
                parts[stem + "pod_handle"]["pos"][:2], core[:2]
            ) == pytest.approx(spec.pod.wall_radius + 0.026, abs=0.002)
        # F01/F09. Preserve the service headroom and blade clearance
        # when fitting the screen to the photographed envelope.
        z0, z1 = spec.ring.z
        assert abs(z0 - 3.1) <= 0.35 and abs(z1 - 4.0) <= 0.4
        assert 0.48 <= (z1 - z0) / (z1 + spec.ring.fascia_m + 0.195 - 2.95) <= 0.57
        for j in (0, 24, 49, 73):
            fascia = parts[stem + f"ring_fascia_{j}"]
            soffit = parts[stem + f"soffit_{j}"]
            led = parts[stem + f"ring_{j}"]
            assert fascia["pos"][2] - fascia["size"][2] == pytest.approx(z1)
            assert soffit["pos"][2] - soffit["size"][2] == pytest.approx(
                2.95, abs=0.003
            )
            assert soffit["pos"][2] + soffit["size"][2] == pytest.approx(z0, abs=0.003)
            slope = math.radians(spec.ring.tilt_deg)
            assert 2 * led["size"][2] * math.cos(slope) == pytest.approx(
                z1 - z0, abs=0.001
            )
        mount = parts[stem + "letter_mount"]
        letter = parts[stem + "letter"]
        assert mount["pos"][2] + mount["size"][1] == pytest.approx(
            # Centre and half-height are each rounded to the nearest mm.
            letter["pos"][2] - letter["size"][2],
            abs=0.001001,
        )
        # The blade's leading plane, landside of the pod's head centre.
        assert letter["pos"][1] - letter["size"][1] == pytest.approx(
            centre[1] - island.ring.letter_face_from_pod_m, abs=0.002
        )
        # Analytic pose of the carrier, pole and both displays, yaw included.
        ring = island.ring
        depth = ring.letter_half_depth_m
        psi = math.radians(ring.letter_yaw_deg)
        want_yaw, want_z, want_depth = (
            (-0.837, 5.33 + 0.049, 0.062) if i == 5 else (-1.024, 5.33, 0.082)
        )
        assert ring.letter_yaw_deg == pytest.approx(math.degrees(want_yaw))
        assert (ring.letter_z_m, depth) == pytest.approx((want_z, want_depth))
        carrier_y = centre[1] - ring.letter_face_from_pod_m + depth
        assert letter["pos"] == pytest.approx(
            [grid_x, carrier_y, ring.letter_z_m], abs=0.002
        )
        assert letter["size"][1] == pytest.approx(depth)
        assert letter["yaw_deg"] == pytest.approx(math.degrees(want_yaw))
        # Pole and carrier share one centre in plan.
        assert mount["pos"][:2] == pytest.approx(letter["pos"][:2], abs=0.001)
        for side, name in ((-1, "letter_face"), (1, "letter_back")):
            display = parts[stem + name]
            assert display["yaw_deg"] == pytest.approx(
                math.degrees(want_yaw) + (0 if side < 0 else 180)
            )
            reach = display["size"][1] + depth
            assert display["size"][1] == pytest.approx(0.008)
            # Centre along the rotated normal; its inner surface is flush with
            # the carrier's rotated face.
            assert display["pos"] == pytest.approx(
                [
                    grid_x - side * reach * math.sin(psi),
                    carrier_y + side * reach * math.cos(psi),
                    ring.letter_z_m,
                ],
                abs=0.002,
            )
            assert math.dist(display["pos"][:2], letter["pos"][:2]) == pytest.approx(
                depth + display["size"][1], abs=0.001
            )
        if i == 5:
            # The old F carrier centre (4.12 m plane, 0.082 m half depth).
            assert carrier_y == pytest.approx(centre[1] - 4.12 + 0.082, abs=0.002)
        defaults = importlib.import_module("assets.checkin").Ring()
        assert (defaults.letter_yaw_deg, defaults.letter_half_depth_m) == (0.0, 0.082)
        for name, station in (("head", head), ("tail", tail)):
            end = parts[stem + "carpet_" + name]
            assert end["pos"][:2] == pytest.approx(
                [grid_x, centre[1] if name == "head" else t1.ISLAND_Y0 + station],
                abs=0.001,
            )
        # F alone starts its shoulder after the two panels beside the bay.
        for k in (27, 28, 35, 36) if i == 5 else (0, 12, 51, 63):
            p = parts[stem + f"pod_panel_{k}"]
            assert math.dist(desk, p["pos"][:2]) + p["size"][1] == pytest.approx(
                spec.pod.radius, abs=0.002
            )
        if i == 5:
            edge = {
                k: _outer_corners(parts[stem + f"pod_panel_{k}"])
                for k in (*range(28), *range(36, 64))
            }
            for end, side in ((edge[0][0], -1), (edge[63][1], 1)):
                assert end == pytest.approx(
                    (centre[0] + side * 7.009, centre[1] + 0.66), abs=0.005
                )
            # 27 seams per side, the last one joining the unchanged arc panel.
            for k in (*range(27), *range(36, 63)):
                gap = math.dist(edge[k][1], edge[k + 1][0])
                assert gap < 0.005, k
            # The setback desk: access panel on the shifted desk, the letter
            # blade (above), and the clear gap to the unmoved core.
            pod = t1.F_ISLAND.pod
            assert pod.desk_setback_m == 0.37
            assert pod.bay_recess_m == 0.49
            assert (
                t1.ISLAND.pod.desk_setback_m,
                t1.ISLAND.ring.letter_face_from_pod_m,
            ) == (
                0,
                4.6,
            )
            half = pod.bay_half_segments * 1.24 * math.pi / 64
            front = pod.radius * math.cos(half) - pod.bay_recess_m
            access = parts[stem + "pod_access"]["pos"]
            assert access[:2] == pytest.approx(
                [grid_x, desk[1] - front - 0.013], abs=0.002
            )
            assert t1.F_ISLAND.ring.letter_face_from_pod_m == 4.10
            slab = parts[stem + "pod_bay_top"]
            rear = slab["pos"][1] + slab["size"][1]
            clear = core[1] - pod.wall_radius - rear
            assert clear == pytest.approx(1.488, abs=0.002)
            assert clear >= importlib.import_module("assets.checkin").CORE_MIN_CLEAR_M
        assert centre[1] - spec.pod.radius > t1.Y_MAIN


def test_service_desk_setback_respects_slab_and_shoulders():
    pod = t1.F_ISLAND.pod
    for value in (-0.01, math.inf, math.nan):
        with pytest.raises(ValueError, match="desk_setback_m"):
            dataclasses.replace(pod, desk_setback_m=value)
    with pytest.raises(ValueError, match="flared"):
        dataclasses.replace(t1.ISLAND.pod, desk_setback_m=0.3)
    # The tangent panels would still fit, but the flat slab projects further.
    deeper = dataclasses.replace(pod, desk_setback_m=0.68)
    with pytest.raises(ValueError, match="Lowered bay"):
        dataclasses.replace(t1.F_ISLAND, pod=deeper)


def test_f_shoulder_needs_tangent_panel_and_bay_needs_backing():
    spec = t1.F_ISLAND
    for change in (
        {"bay_recess_m": 0},
        {"bay_recess_m": 0.58},
        {"bay_recess_m": math.nan},
        {"shoulder_control": math.inf},
        {"shoulder_control": 1.1},
        {"bay_half_segments": 4},
    ):
        with pytest.raises(ValueError, match=r"shoulder_control|bay_recess_m"):
            dataclasses.replace(spec, pod=dataclasses.replace(spec.pod, **change))


def test_f_shoulders_turn_smoothly_and_support_both_monitor_bases():
    hall = t1.SCENE.hall(random.Random(6))
    t1.SCENE.build(hall, random.Random(6), demo)
    parts = {
        p["name"].removeprefix("island_5_"): p
        for p in hall.objects
        if p["name"].startswith("island_5_")
    }

    def on_top(panel, x, y):
        angle = math.radians(panel["yaw_deg"])
        c, s = math.cos(angle), math.sin(angle)
        dx, dy = x - panel["pos"][0], y - panel["pos"][1]
        return (
            abs(dx * c + dy * s) <= panel["size"][0] + 0.002
            and abs(dy * c - dx * s) <= panel["size"][1] + 0.002
        )

    for side, indices in (("e", range(35, 64)), ("w", range(29))):
        tops = [parts[f"pod_top_{i}"] for i in indices if i not in (28, 35)]
        panels = [parts[f"pod_panel_{i}"] for i in indices]
        for a, b in itertools.pairwise(panels):
            assert 0 < b["yaw_deg"] - a["yaw_deg"] < 6
        base = parts[f"stand_pod_{side}"]
        assert base["pos"][2] - base["size"][2] == pytest.approx(
            t1.F_ISLAND.pod.counter_m
        )
        for sign in (1, -1):
            edge = dict(base, yaw_deg=base["yaw_deg"] + (180 if sign < 0 else 0))
            for x, y in _outer_corners(edge):
                assert any(on_top(panel, x, y) for panel in tops)

    # The face is recessed but both it and the toe still have positive depth.
    assert parts["pod_bay_toe"]["size"][1] > 0.03
    assert parts["pod_bay_face"]["size"][1] > 0.05


def test_recesses_below_mezzanine_lifts_are_set_back_and_bounded():
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    a, b = t1.GALLERY_BAY
    parts = {p["name"]: p for p in hall.objects}
    for side in ("l", "r"):
        bay = {
            k: parts[f"gallery_recess_{side}_{k}"]
            for k in ("lip", "back", "inner", "outer", "jamb", "end", "head", "soffit")
        }
        lip = bay["lip"]
        assert lip["pos"][2] + lip["size"][2] == pytest.approx(t1.MEZZANINE_Z)
        assert lip["size"][0] * 2 == pytest.approx(b - a)
        assert bay["back"]["pos"][1] > bay["jamb"]["pos"][1] > t1.DOCK_Y
        assert bay["head"]["pos"][2] - bay["head"]["size"][2] > 2.4
        assert bay["back"]["pos"][2] == bay["back"]["size"][2]
    for k, obj in parts.items():
        if k.startswith("wall_dock_"):
            x, w = abs(obj["pos"][0]), obj["size"][0]
            assert x + w <= a + 0.001 or x - w >= b - 0.001


def test_upper_lift_terraces_and_central_arch():
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    portal = importlib.import_module("court_portal").portal(parts)
    slabs = [p for n, p in parts.items() if n.startswith("mezzanine_slab")]
    panes = [p for n, p in parts.items() if n.startswith("mezzanine_balustrade_")]
    assert len(slabs) == 8
    # Four inner guard ends must meet the two flight mouths. Every other
    # joint except the two ends at the external walls remains continuous.
    ends = []
    for p in panes:
        x, y, z = p["pos"]
        a, b, h = p["size"]
        assert z - h == pytest.approx(t1.MEZZANINE_Z)
        dx, dy = (a, 0) if a > b else (0, b)
        for sign in (-1, 1):
            ends.append((round(x + sign * dx, 3), round(y + sign * dy, 3)))
    breaks = {
        (sign * t1.GALLERY_BAY[0], round(t1.DOCK_Y + dy, 3))
        for dy in t1.TERRACE_FLIGHT.opening
        for sign in (-1, 1)
    }
    assert sum(ends.count(e) == 1 for e in ends) == 2 + len(breaks)
    assert (
        set(e for e in ends if ends.count(e) == 1 and abs(e[0]) < hall.length / 2)
        == breaks
    )
    assert all(ends.count(e) <= 2 for e in ends)
    for p in panes:
        x, y, _ = p["pos"]
        dx, dy, _ = p["size"]
        if abs(x) == t1.GALLERY_BAY[0]:
            lo, hi = t1.TERRACE_FLIGHT.opening
            assert y + dy <= t1.DOCK_Y + lo + 0.001 or y - dy >= t1.DOCK_Y + hi - 0.001
    for side in ("l", "r"):
        lip = parts[f"gallery_recess_{side}_lip"]
        x, y, _ = lip["pos"]
        _, half, _ = lip["size"]
        assert y - half == pytest.approx(t1.DOCK_Y + t1.GALLERY_INSET)
        under = [p for p in slabs if abs(p["pos"][0] - x) < p["size"][0]]
        assert len(under) == 1
        assert under[0]["pos"][1] - under[0]["size"][1] == pytest.approx(y + half)
        assert any(
            abs(p["pos"][0] - x) < 0.01 and abs(p["pos"][1] - y) < half for p in panes
        )
        back = parts[f"gallery_recess_{side}_back"]
        assert back["pos"][1] + back["size"][1] < hall.depth
    # H03 / G09. In projection, a support appears between the near lift
    # and the lift house on each side. This does not identify the real post.
    for sign in (-1, 1):
        lift = next(
            pos
            for name, pos, _, _ in portal["boxes"]
            if name == "Mezzanine lift cap" and pos[0] * sign > 0
        )
        pier = next(p for p in portal["upper"]["piers"] if p[0] == sign * 54)
        shaft = parts["court_1_shaft" if sign < 0 else "court_2_shaft"]
        a, b, _ = shaft["size"]
        x, y, _ = shaft["pos"]
        assert abs(lift[0]) / (lift[1] - 78.4) < 54 / (pier[1] - 78.4)
        assert 54 / (pier[1] - 78.4) < (abs(x) - a) / (y + b - 78.4)
    arch = [
        (p[0], d[0], p[2] - d[2] / 2)
        for name, p, d, _ in portal["boxes"]
        if name == "Quay arch"
    ]
    assert sum(w for _, w, _ in arch) == pytest.approx(2 * portal["opening_half"])
    assert 2.6 < arch[0][2] < arch[len(arch) // 2][2]
    centre, dims = portal["banner"]
    # H03, G08 and S02 show stone below the sign even in the centre.
    gap = centre[2] - dims[2] / 2 - max(z for _, _, z in arch)
    assert 0.30 < gap < 0.60
    headers = [
        (pos, dims)
        for label, pos, dims, _ in portal["boxes"]
        if label in {"Wayfinding header", "Wayfinding bay header"}
    ]
    assert len(headers) == 3
    for (x, y, z), (w, d, h) in headers:
        assert portal["stop_y"] < y - d / 2 < y + d / 2 < portal["backdrop_y"]
        assert z - h / 2 > 2.3
        assert abs(x) + w / 2 < portal["opening_half"]
    assert abs(centre[2] - t1.MEZZANINE_Z) < dims[2] / 4


def test_gallery_shops_step_back_onto_the_stepped_slab():
    hall = t1.SCENE.hall(random.Random(0))
    t1.gallery_shops(hall)
    parts = {p["name"]: p for p in hall.objects}
    assert len(parts) == len(hall.objects)
    a, b = t1.GALLERY_BAY
    # Every post and return needs support, especially at the lift recess.
    for name, obj in parts.items():
        x, y, z = obj["pos"]
        if "_swallowtail_" in name:  # sloping ridge tips are cylinders
            continue
        w, d, h = obj["size"]
        if not math.isclose(z - h, t1.MEZZANINE_Z, abs_tol=0.001):
            continue
        inside_recess = abs(x) + w > a and abs(x) - w < b
        edge = t1.DOCK_Y + 0.5 + (t1.GALLERY_INSET if inside_recess else 0)
        assert y - d >= edge, name
        assert y + d <= hall.depth, name

    rows = [parts[f"gallery_arch_{i}_slab_0"] for i in range(2)]
    assert rows[0]["pos"][1] > rows[1]["pos"][1]  # G09
    assert rows[0]["pos"][2] > rows[1]["pos"][2]
    assert not any(n.startswith("gallery_arch_") and "_slab_1" in n for n in parts)
    ridges = [parts[f"pavilion_{k}_ridge"] for k in (4, 5, 6)]
    assert all(p["pos"][0] < 0 for p in ridges)
    assert ridges[0]["pos"][1] > ridges[1]["pos"][1] > ridges[2]["pos"][1]
    # Check the right wing's rhythm independently of its left-hand neighbour.
    assert sum(n.startswith("gallery_arch_") and "_back_" in n for n in parts) == 9


def test_boat_paired_edges_and_suspended_crossbands():
    """T04/T13: a common throat in plan with discrete folds below the glass."""
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    objects = {p["name"]: p for p in hall.objects}
    _, axis, _ = objects["boat_spine"]["pos"]
    spec = t1.BOAT
    assert objects["boat_spine"]["size"][1] == pytest.approx(spec.spine_half)
    depth = []
    for i in range(spec.battens_per_side):
        offsets = []
        for bank, direction in (("l", -1), ("a", 1)):
            rib = objects[f"boat_batten_{bank}_{i}_0"]
            tilt = math.radians(rib["euler_deg"][0])
            tip = rib["pos"][1] - direction * rib["size"][1] * math.cos(tilt)
            offsets.append(direction * (tip - axis))
        assert offsets[0] == pytest.approx(offsets[1], abs=0.002)
        depth.append((abs(rib["pos"][0]), offsets[0]))
    # T04: the tips open up well before reaching the first fork. A
    # 14 m straight throat obscures the braces and the next glass bay.
    assert all(spec.spine_half < d < 3.0 for x, d in depth if x <= 3)
    assert all(2.6 < d < 3.4 for x, d in depth if 8 <= x <= 11)
    assert all(4.0 < d < 4.8 for x, d in depth if 13 <= x <= 16)
    half = sorted(set((round(x, 3), round(d, 3)) for x, d in depth if 2 < x < 23))
    assert all(0 < b - a < 0.3 for (_, a), (_, b) in itertools.pairwise(half))
    assert all(d > 5 for x, d in depth if 23 <= x <= 26)
    assert all(5.2 < d < 5.6 for x, d in depth if 22 < x < 24)
    folds = [n for n in objects if n.startswith("boat_band_")]
    assert len(folds) == 38
    for n in folds:
        box = objects[n]
        x, y, z = box["pos"]
        theta = math.radians(box.get("euler_deg", (0, 0, 0))[0])
        sign = 1 if y > axis else -1
        assert sign * theta <= 0
        assert y - sign * box["size"][1] * math.cos(theta) == pytest.approx(
            axis, abs=0.002
        )
        beam = next(
            p
            for k, p in objects.items()
            if k.startswith("boat_purlin_") and abs(p["pos"][0] - x) < 0.001
        )
        posts = [
            p
            for k, p in objects.items()
            if k.startswith(n.replace("band", "hanger") + "_")
        ]
        assert len(posts) >= 2
        for post in posts:
            px, py, pz = post["pos"]
            assert px == x and abs(py - axis) < beam["size"][1]
            assert pz + post["size"][2] == pytest.approx(beam["pos"][2], abs=0.002)
            surface = z + (py - y) * math.tan(theta)
            assert 0 < pz - post["size"][2] - surface < box["size"][2]


# Per photo: camera (eye, target, lens mm, normalized W, H), facing sign along x,
# batten x window, which tips to project ("inner" = free tips beside the spine,
# "outer" = the high ends near the ceiling), tolerance in px, and hand-read
# (row, width) pairs in the normalized image. The readings are manual, taken by
# eye from the photos, so they are rough regression targets, not measurements.
# T04 reads the gap between the paired inner tips. T01 and T13 are oblique, so
# they only read the visible outer edges, not the inner opening.
_PHOTO_VIEWS = {
    "T04": dict(
        eye=(-1.7812311948077686, 104, 1.62),
        target=(-21.78123119480777, 104, 30.85951505095174),
        lens=25.469980047217543,
        size=(820, 1230),
        facing=-1,
        xs=(-14, 1),
        tips="inner",
        tol=20,
        refs=[(200, 285), (300, 265), (400, 253), (500, 247), (600, 254), (700, 274)],
    ),
    "T13": dict(
        eye=(20.682383119475062, 104, 1.62),
        target=(0.6823831194750625, 104, 13.749749184373972),
        lens=41.825036926462005,
        size=(821, 1180),
        facing=-1,
        xs=(-16, 16),
        tips="outer",
        tol=45,
        # Diagnostic only: a rough outer reading at row 560 (about 735 px) is
        # uncertain near the edge and disagrees with the projection (about
        # 808 px), so it is not asserted. Mid-frame row 700 spans x 105..730.
        refs=[(700, 625), (650, 660)],
    ),
    "T01": dict(
        eye=(19.745683032858988, 104, 1.62),
        target=(-0.25431696714101193, 104, 9.293763757864067),
        lens=32.32586985043772,
        size=(1000, 563),
        facing=-1,
        xs=(-31, 12),
        tips="outer",
        tol=60,
        refs=[(96, 760), (225, 615)],
    ),
}


@pytest.mark.parametrize("view", ["T04", "T13", "T01"])
def test_boat_photo_opening_matches_projected_edges(view):
    """T04/T13/T01 oblique photos: projected batten tips against hand readings."""
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    objects = {p["name"]: p for p in hall.objects}
    cfg = _PHOTO_VIEWS[view]
    eye, target, lens = cfg["eye"], cfg["target"], cfg["lens"]
    width, height = cfg["size"]
    x_lo, x_hi = cfg["xs"]
    fwd = tuple(t - e for t, e in zip(target, eye, strict=True))
    norm = math.sqrt(sum(c * c for c in fwd))
    fwd = tuple(c / norm for c in fwd)
    assert fwd[0] * cfg["facing"] > 0
    # z-up camera: right = fwd x z, up = right x fwd.
    right = (fwd[1], -fwd[0], 0.0)
    rnorm = math.hypot(right[0], right[1])
    right = tuple(c / rnorm for c in right)
    up = (
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    )
    # Sensor fit is horizontal: 36 mm across the normalized image width.
    focal = lens * width / 36
    cx, cy = width / 2, height / 2

    def project(p):
        d = tuple(a - b for a, b in zip(p, eye, strict=True))
        depth = sum(a * b for a, b in zip(d, fwd, strict=True))
        assert depth > 0
        u = sum(a * b for a, b in zip(d, right, strict=True))
        v = sum(a * b for a, b in zip(d, up, strict=True))
        return cx + focal * u / depth, cy - focal * v / depth

    # Inner tips lie at -direction * length, outer ones at +direction * length.
    end = 1 if cfg["tips"] == "outer" else -1
    samples = []
    for i in range(t1.BOAT.battens_per_side):
        tips = []
        for bank, direction in (("l", -1), ("a", 1)):
            rib = objects[f"boat_batten_{bank}_{i}_0"]
            tilt = math.radians(rib["euler_deg"][0])
            x, y, z = rib["pos"]
            length = end * direction * rib["size"][1]
            tips.append((x, y + length * math.cos(tilt), z + length * math.sin(tilt)))
        if not x_lo < tips[0][0] < x_hi:
            continue
        (ua, va), (ub, vb) = project(tips[0]), project(tips[1])
        samples.append(((va + vb) / 2, abs(ua - ub)))
    samples.sort()
    assert len(samples) >= 4

    def width_at(row):
        for (y0, g0), (y1, g1) in itertools.pairwise(samples):
            if y0 <= row <= y1 and y1 > y0:
                return g0 + (g1 - g0) * (row - y0) / (y1 - y0)
        raise AssertionError(
            f"row {row} outside projected tips {samples[0][0]}..{samples[-1][0]}"
        )

    for row, expected in cfg["refs"]:
        assert abs(width_at(row) - expected) <= cfg["tol"], (
            view,
            row,
            width_at(row),
            expected,
        )

    if view == "T01":
        # Width alone cannot distinguish opposite views along the spine.
        # T01 shows the gallery pavilion low on the right, past the fork.
        t1.dock_wall(hall)
        ridge = next(o for o in hall.objects if o["name"] == "pavilion_0_ridge")
        u, v = project(ridge["pos"])
        assert cx < u < width and cy < v < height
        # The 6..40 taper must keep the outer shoulder narrowing steadily.
        rows = range(230, 341, 10)
        widths = [width_at(row) for row in rows]
        for (r0, w0), (r1, w1) in itertools.pairwise(zip(rows, widths, strict=True)):
            assert w0 - w1 >= 3, (r0, r1, w0, w1)


def test_skylight_bands_meet_at_ridge_and_mirror_about_court():
    court = importlib.import_module("timber_court")
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    parts = {p["name"]: p for p in hall.objects}
    axis = parts["boat_spine"]["pos"][1]
    bands = {k: p for k, p in parts.items() if k.startswith("boat_band_")}
    for part in bands.values():
        angle = math.radians(part.get("euler_deg", (0,))[0])
        part["quat"] = (math.cos(angle / 2), math.sin(angle / 2), 0, 0)
    joints = court.band_joints(parts)
    assert joints.keys() == bands.keys()
    faces = {}
    for key, (side, low, high) in joints.items():
        part = bands[key]
        x, y, z = part["pos"]
        _, b, c = part["size"]
        w, q, _, _ = part["quat"]
        cs, sn = 1 - 2 * q * q, 2 * w * q
        assert side * (axis - y) > 0
        assert side * low <= b + 0.002 and side * high >= b - 0.002
        for local_y, local_z in ((low, -c), (high, c)):
            assert y + cs * local_y - sn * local_z == pytest.approx(axis, abs=1e-6)
        faces[x, side] = (z + sn * low - cs * c, z + sn * high + cs * c)
    assert (0, 1) in faces
    for (x, side), face in faces.items():
        assert faces[x, -side] == pytest.approx(face, abs=0.002)
        assert faces[-x, side] == pytest.approx(face, abs=0.002)


def test_roof_box_girder_leaves_daylight_above_and_below():
    """H03/H04: a tall face, a shallow underside, then a gap above the tips."""
    court = importlib.import_module("timber_court")
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    objects = {p["name"]: p for p in hall.objects}
    chord = objects["boat_spine"]
    web = objects["boat_web"]
    _, axis, mid = chord["pos"]
    _, width, half = chord["size"]
    top = web["pos"][2] + web["size"][2]
    assert web["pos"][:2] == chord["pos"][:2]
    assert web["size"][1] == width
    assert web["pos"][2] - web["size"][2] == pytest.approx(mid + half)
    assert max(court.FORK_AXES) < web["size"][0] < t1.BOAT.half_length
    assert top < objects["boat_mullion_14"]["pos"][2]
    for key, band in objects.items():
        if not key.startswith("boat_band_"):
            continue
        tilt = math.radians(band.get("euler_deg", (0, 0, 0))[0])
        # At the edge of the upright web the swept lower plane must
        # clear its upper corner, including the depth along its normal.
        underside = (
            band["pos"][2]
            + (abs(band["pos"][1] - axis) - width) * abs(math.tan(tilt))
            - band["size"][2] / math.cos(tilt)
        )
        assert underside > top + 0.1
    for eye_y, eye_z, bank, sign in ((78.4, 1.20, "l", 1), (126.55, 1.72, "a", -1)):
        near = abs(axis - eye_y) - width
        far = near + 2 * width
        tip = objects[f"boat_batten_{bank}_150_0"]
        angle = math.radians(tip["euler_deg"][0])
        length = sign * tip["size"][1]
        y = tip["pos"][1] + length * math.cos(angle)
        z = tip["pos"][2] + length * math.sin(angle)
        # Ratios of projected distances cancel focal length and lens shift.
        face = (top - mid + half) / near
        soffit = (mid - half - eye_z) * (1 / near - 1 / far)
        gap = (mid - half - eye_z) / far - (z - eye_z) / abs(y - eye_y)
        assert 2.4 < face / soffit < 4.0
        assert 0.30 < gap / face < 0.65


def test_t1_roof_daylight_gap_survives_both_bridge_directions():
    """Clear gap in H03 and H04 at widths of 1598 and 1510 pixels."""
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    objects = {p["name"]: p for p in hall.objects}
    # Tip end faces as (y, z) corners: the rotation is about x, so local
    # +Y is (cos, sin) and local +Z is (-sin, cos) in the (y, z) plane.
    tips = {}
    middle = t1.BOAT.battens_per_side // 2
    for bank, sign in (("l", 1), ("a", -1)):
        rib = objects[f"boat_batten_{bank}_{middle}_0"]
        x, y, z = rib["pos"]
        tilt = math.radians(rib["euler_deg"][0])
        cs, sn = math.cos(tilt), math.sin(tilt)
        length, thick = sign * rib["size"][1], rib["size"][2]
        assert abs(x) < 0.001
        cy, cz = y + length * cs, z + length * sn
        tips[bank] = [(cy - s * thick * sn, cz + s * thick * cs) for s in (-1, 1)]
        # The flanks read as a continuous wing when looking along the ridge.
        flank = objects[f"boat_batten_{bank}_{middle + 23}_0"]
        assert 1.45 < flank["size"][2] / rib["size"][2] < 1.95
    axis = objects["boat_spine"]["pos"][1]
    # Level cameras at x = 0: (eye y, eye z, focal px at its image width,
    # near bank, far bank, expected gap in px). Pixel focal is estimated.
    cameras = (
        # H03, 1598 x 1080: re-read the clear opening on the centreline.
        # Near batten underside at row 259, far upper edge at 328. The
        # earlier 39 px estimate is inconsistent with these two edges.
        (78.4, 1.20, 690, "l", "a", 328 - 259),
        (126.55, 1.72, 415.34, "a", "l", 57),  # width 1510
    )
    for eye_y, eye_z, focal, near, far, expected in cameras:
        # The near bank is the one on the camera's side of the spine.
        assert (eye_y < axis) == (near == "l")

        projected = {
            bank: [focal * (z - eye_z) / abs(y - eye_y) for y, z in corners]
            for bank, corners in tips.items()
        }

        # Clear daylight between the near batten's bottom edge and the
        # far batten's top edge.
        gap = min(projected[near]) - max(projected[far])
        assert gap == pytest.approx(expected, abs=8)


def test_rear_rib_root_and_soffit_do_not_crop_the_reverse_view():
    court = importlib.import_module("timber_court")
    hall = t1.SCENE.hall(random.Random(0))
    t1.boat(hall)
    parts = {p["name"]: p for p in hall.objects}
    axis = parts["boat_spine"]["pos"][1]

    # Outer (root) end of the middle rear batten, as the existing rim test reads it.
    bar = parts["boat_batten_a_150_0"]
    x, y, z = bar["pos"]
    assert abs(x) < 0.001
    tilt = math.radians(bar["euler_deg"][0])
    root = (
        y + bar["size"][1] * math.cos(tilt),
        z + bar["size"][1] * math.sin(tilt),
    )

    # The generated root is the one the returns (and so the glazing) use.
    rows = court.returns(parts)[1]["rows"]
    row = min(rows, key=lambda r: abs(r[0] - x))
    assert abs(row[0] - x) < 0.002
    assert math.dist(root, (row[2], row[3])) < 0.005
    assert math.dist(root, court.rim(x, True, axis)[1:]) < 0.005

    assert root[0] - axis <= court.glazing_span(x) + 0.005
    # G08 and H03: compare the same joint on the recorded rear bank.
    # These are regression limits on two level cameras, not survey values.
    for eye_y, eye_z, focal, vp, expected, reference, max_error in [
        (93.6, 1.55, 461, 287, 25, 66, 44),  # G08, still above the photo joint
        (78.4, 1.2, 690, 617, 377, 384, 10),  # H03
    ]:
        row = vp - focal * (root[1] - eye_z) / (root[0] - eye_y)
        assert row == pytest.approx(expected, abs=2.5)
        assert abs(row - reference) < max_error
    # H04 reads the opposite seam at roughly 293/824 of the image.
    front_bar = parts["boat_batten_l_150_0"]
    tilt = math.radians(front_bar["euler_deg"][0])
    far_y = front_bar["pos"][1] - front_bar["size"][1] * math.cos(tilt)
    far_z = front_bar["pos"][2] - front_bar["size"][1] * math.sin(tilt)
    far_row = 610 - 505 * (far_z - 1.72) / (126.55 - far_y)
    assert far_row == pytest.approx(383, abs=6)
    # At the tree bearings the supports remain symmetric about the spine.
    for station in court.FORK_AXES:
        front = court.rim(station, False, axis)
        back = court.rim(station, True, axis)
        assert back[1] - axis == pytest.approx(axis - front[1])
    # In H04 the central blades reach the top border. With the same
    # level camera, reserve at most the top 3% of the frame for the
    # ceiling return. Width checks along the spine miss this occlusion.
    eye_y, eye_z = 126.55, 1.72
    focal, vanishing_row = 505, 610
    assert root[0] < eye_y
    cutoff = vanishing_row - focal * (root[1] - eye_z) / (eye_y - root[0])
    assert cutoff <= 0.03 * 1080


def test_rear_rim_centre_is_near_planar_in_h03_g08_and_h04():
    court = importlib.import_module("timber_court")
    hall = t1.SCENE.hall(random.Random(0))
    t1.boat(hall)
    parts = {p["name"]: p for p in hall.objects}
    axis = parts["boat_spine"]["pos"][1]

    def outer(bank, i):
        bar = parts[f"boat_batten_{bank}_{i}_0"]
        x, y, z = bar["pos"]
        angle = math.radians(bar["euler_deg"][0])
        length = bar["size"][1] * (1 if bank == "a" else -1)
        return x, y + length * math.cos(angle), z + length * math.sin(angle)

    rear = [outer("a", i) for i in range(t1.BOAT.battens_per_side)]
    front = [outer("l", i) for i in range(t1.BOAT.battens_per_side)]

    h03 = [617 - 690 * (z - 1.2) / (y - 78.4) for x, y, z in rear if abs(x) <= 10]
    g08 = [287 - 461 * (z - 1.55) / (y - 93.6) for x, y, z in rear if abs(x) <= 10]
    assert h03 and max(h03) - min(h03) <= 5
    assert min(g08) >= 17
    assert max(g08) - min(g08) <= 8

    near = [610 - 505 * (z - 1.72) / (126.55 - y) for x, y, z in rear if abs(x) <= 18]
    assert near and max(near) <= 32.4

    # Check the full run to both tree supports, including the fades.
    assert len(h03) == len(g08) == 27
    for bank, edges in (("a", rear), ("l", front)):
        for (x, y, z), mirror in zip(edges, reversed(edges), strict=True):
            if abs(x) <= court.CENTRE_AXIS:
                assert mirror == pytest.approx((-x, y, z), abs=0.002)
                assert (y - axis) * (1 if bank == "a" else -1) > 0
    # The rear wing rises above the bearing between the tree and its crest.
    for rear_bank, end in ((True, court.CENTRE_AXIS), (False, 20)):
        for x in (end, court.WING_END if rear_bank else end + 1, 40, -40, -end):
            assert court.rim(x, rear_bank, axis) == court._bearing_profile(
                x, rear_bank, axis
            )


def test_central_rim_in_h14_h04_and_t13():
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    court = importlib.import_module("timber_court")
    parts = {o["name"]: o for o in hall.objects}
    at = court.recorded_rim(parts, False)
    # Inferred H14 camera, normalized to the 960 px reference.
    eye = (-48.02324, 90.70236, 2.2)
    target = (-39.42866, 95.48034, 4.01767)
    lens = 32.04279
    fwd = [t - e for t, e in zip(target, eye, strict=True)]
    norm = math.sqrt(sum(c * c for c in fwd))
    fwd = [c / norm for c in fwd]
    right = [fwd[1], -fwd[0]]  # z-up camera: right = fwd x z (horizontal only)
    rnorm = math.hypot(*right)

    def col(p):
        d = [a - b for a, b in zip(p, eye, strict=True)]
        depth = sum(a * b for a, b in zip(d, fwd, strict=True))
        u = (d[0] * right[0] + d[1] * right[1]) / rnorm
        return 480 + lens * 960 / 36 * u / depth

    cols = [col(at(x)) for x in (-6, -3, 0, 3, 6)]
    # The photo reaches x≈950 here. Guard against regressing to a
    # deeper notch or introducing a second one near the centre.
    assert min(cols) >= 852, cols
    assert all(b - a >= -2 for a, b in itertools.pairwise(cols)), cols
    # The same rim is the far edge in H04, near row 383 (estimate).
    _, y, z = at(0)
    assert 610 - 505 * (z - 1.72) / (126.55 - y) == pytest.approx(383, abs=6)

    # T13 looks down the spine. The two stations project near rows
    # 700 and 650. A wider fan fits H14 alone but overfills both here.
    rear = court.recorded_rim(parts, True)

    def offset(point):
        x, y, z = point
        depth = (20.68238 - x) * 20 + (z - 1.62) * 12.12975
        return (y - 104) * (41.825 * 821 / 36) * math.hypot(20, 12.12975) / depth

    for station, width in ((-9.5, 625), (-6, 660)):
        span = offset(rear(station)) - offset(at(station))
        assert span == pytest.approx(width, abs=45)


def test_clerestory_crossmember_reaches_the_curb_and_panes_stay_fine():
    """H03/H04: the x=0 beam continues to the curb; finer, same-truss panes."""
    court = importlib.import_module("timber_court")
    rng = random.Random(0)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    panels = court.returns(parts)
    for panel, bank in zip(panels, "la", strict=True):
        band = parts[f"boat_band_{bank}_68"]
        frames = panel["clerestory"]["frames"]
        # One truss clear of the bands. Doubling panes must not double its webs.
        diagonals = [a for a, b, w, d in frames if a[0] == b[0] == 15.0 and w == 0.069]
        assert len(diagonals) == 8
        _, cy, cz = band["pos"]
        tilt = math.radians(band["euler_deg"][0])
        [(start, top, width, depth)] = [f for f in frames if f[0][0] == f[1][0] == 0]
        sill = next(r for r in panel["rows"] if r[0] == 0)
        assert start == pytest.approx((0, sill[2], sill[4]))  # actual edge, lip
        assert width == pytest.approx(2 * band["size"][0])
        assert depth == pytest.approx(0.35)
        assert top[0] == 0
        assert top[2] == pytest.approx(cz + math.tan(tilt) * (top[1] - cy), abs=1e-6)
        assert abs(top[1] - cy) <= band["size"][1] * math.cos(tilt)
        # The central seat still leaves no pane across x=0.
        for pane in panel["clerestory"]["panes"]:
            xs = [c[0] for c in pane]
            assert max(xs) <= 0 or min(xs) >= 0

    # Both renderers receive quaternions, the layout uses Euler angles.
    recorded = parts.copy()
    for bank in "la":
        key = f"boat_band_{bank}_68"
        beam = dict(parts[key])
        t = math.radians(beam.pop("euler_deg")[0]) / 2
        beam["quat"] = (math.cos(t), math.sin(t), 0, 0)
        recorded[key] = beam
    assert court.returns(recorded) == panels
    # A missing central band must not borrow another bay's support.
    partial = parts.copy()
    del partial["boat_band_l_68"]
    front = court.returns(partial)[0]["clerestory"]["frames"]
    assert not any(a[0] == b[0] == 0 for a, b, _, _ in front)
    # First five courses just right of x=0 land 9-15 px apart from both
    # camera positions (H03 and H04 at their full image widths).
    for eye_y, eye_z, focal in ((77.39, 1.18, 686), (125.45, 1.54, 500)):
        far = max(
            panels,
            key=lambda p: abs(next(r for r in p["rows"] if r[0] == 0)[2] - eye_y),
        )
        panes = far["clerestory"]["panes"]
        x = min(pane[1][0] for pane in panes if pane[1][0] > 0)
        column = sorted(
            (pane for pane in panes if pane[1][0] == x), key=lambda p: p[1][2]
        )
        assert len(column) == 16
        points = [pane[1] for pane in column[:5]] + [column[4][2]]
        rows = [focal * (z - eye_z) / abs(y - eye_y) for _, y, z in points]
        gaps = [abs(b - a) for a, b in itertools.pairwise(rows)]
        assert 9 <= sum(gaps) / 5 <= 15, gaps


def test_gallery_roof_clears_the_rear_glazing_at_the_crown():
    """Check the roof behind the gap, independently of the batten tips."""
    portal = importlib.import_module("court_portal")
    court = importlib.import_module("timber_court")
    rng = random.Random(0)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    rear = court.returns(parts)[1]
    roof = portal.portal(parts)["upper"]
    start = roof["start"]
    assert rear["outer"] == pytest.approx(start)
    assert start < min(well["first"] for well in roof["wells"])

    # Lower boundary of the clear sky in H03, with the same projection
    # as the bridge check. Both endpoints of the linear reveal must clear it.
    def sightline(y):
        return 1.2 + (617.1 - 310) * (y - 78.4) / 690

    for x, height, y, level, lip in rear["rows"]:
        assert y < start and level < lip
        assert height == pytest.approx(roof["soffit"] + roof["lift"])
        if abs(x) <= 6:
            assert lip < sightline(y)
            assert height + 0.72 < sightline(start)


def test_terrace_flights_connect_the_deck_to_departures():
    hall = t1.SCENE.hall(random.Random(3))
    t1.dock_wall(hall)
    parts = {p["name"]: p for p in hall.objects}
    height = t1.MEZZANINE_Z
    inner, outer = t1.GALLERY_BAY
    for label, sign in (("l", -1), ("r", 1)):
        bay = f"gallery_recess_{label}_"
        cheek = parts[bay + "cap"]
        assert cheek["pos"][2] + cheek["size"][2] < height
        lip = parts[bay + "lip"]
        for j in (0, 1):
            stem = f"terrace_{label}_"
            body = parts[stem + f"case_{j}"]
            x, y, z = body["pos"]
            w, d, _ = body["size"]
            angle = math.radians(body["euler_deg"][1])
            run = 2 * w * math.cos(angle)
            assert sign * math.sin(angle) * 2 * w == pytest.approx(height, abs=0.002)
            assert y - d > cheek["pos"][1] + cheek["size"][1]
            assert y + d < lip["pos"][1] - lip["size"][1]
            head = parts[stem + f"head_{j}"]
            foot = parts[stem + f"toe_{j}"]
            mouth = inner - t1.TERRACE_FLIGHT.setback
            assert abs(head["pos"][0]) - head["size"][0] == pytest.approx(mouth)
            assert head["pos"][2] + head["size"][2] == pytest.approx(height)
            assert abs(head["pos"][0]) + head["size"][0] == pytest.approx(
                abs(x) - run / 2, abs=0.002
            )
            assert abs(foot["pos"][0]) - foot["size"][0] == pytest.approx(
                abs(x) + run / 2, abs=0.002
            )
            assert abs(foot["pos"][0]) + foot["size"][0] < outer
            assert foot["pos"][2] == foot["size"][2]
            steps = [p for k, p in parts.items() if k.startswith(stem + f"tread_{j}_")]
            assert len(steps) > 20
            assert all(
                sign * (b["pos"][0] - a["pos"][0]) > 0 and b["pos"][2] < a["pos"][2]
                for a, b in itertools.pairwise(steps)
            )
            for k in (0, 1):
                rail = parts[stem + f"rail_{j}_{k}"]
                assert rail["euler_deg"] == body["euler_deg"]
                assert rail["pos"][2] == pytest.approx(z + 1.46)


def test_terrace_slot_is_open_and_bounded_by_the_stepped_slab():
    hall = t1.SCENE.hall(random.Random(0))
    t1.dock_wall(hall)
    objects = {p["name"]: p for p in hall.objects}
    slabs = [p for k, p in objects.items() if k.startswith("mezzanine_slab")]
    flight = t1.TERRACE_FLIGHT
    edge = t1.GALLERY_BAY[0]
    mouth = edge - flight.setback
    near, far = (v + t1.DOCK_Y for v in flight.opening)
    assert mouth < edge and near < far

    def covered(x, y):
        return sum(
            abs(x - p["pos"][0]) < p["size"][0] and abs(y - p["pos"][1]) < p["size"][1]
            for p in slabs
        )

    for side, label in ((-1, "l"), (1, "r")):
        x = side * (mouth + edge) / 2
        assert covered(x, near - 0.1) == covered(x, far + 0.1) == 1
        for j in (0, 1):
            landing = objects[f"terrace_{label}_head_{j}"]
            y = landing["pos"][1]
            assert covered(side * (mouth - 0.01), y) == 1
            assert covered(side * (mouth + 0.01), y) == 0
            assert covered(x, y) == 0
        for part in slabs:
            u, v, _ = part["pos"]
            a, b, _ = part["size"]
            assert (
                abs(x - u) >= a + flight.setback / 2 - 0.001
                or v + b <= near + 0.001
                or v - b >= far - 0.001
            )
        wall = objects[f"gallery_recess_{label}_inner"]
        assert abs(wall["pos"][0]) + wall["size"][0] == pytest.approx(mouth)


def test_side_panels_within_rear_guard_and_links_support_trees():
    rng = random.Random(4)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    portal = importlib.import_module("court_portal").portal(parts)
    built = importlib.import_module("gallery_court").recorded(parts)
    axis = parts["boat_spine"]["pos"][1]
    for index, sign in ((0, -1), (3, 1)):
        bay = built.bays[index]
        assert bay.right - bay.left == pytest.approx(17.02, abs=0.002)
        edge = bay.left if sign < 0 else bay.right
        assert bay.lift - edge == pytest.approx(-sign * 5.99, abs=0.002)
        assert bay.stairs - edge == pytest.approx(-sign * 2.05, abs=0.002)
    for i, (pos, dims) in enumerate(portal["flanks"], 1):
        rail = parts[f"court_{i}_guard_2_bar_1"]
        link = parts[f"floor_apron_link_{1 if i == 1 else 3}"]
        assert 2 * link["size"][0] == pytest.approx(13.55, abs=0.002)
        sign = -1 if i == 1 else 1
        assert sorted(
            sign * (link["pos"][0] + end * link["size"][0]) for end in (-1, 1)
        ) == pytest.approx([44.45, 58], abs=0.002)
        trees = [
            p
            for name, p in parts.items()
            if name.startswith("column_")
            and name.endswith("_0")
            and p["class"] == "column"
            and p["pos"][:2] == pytest.approx([54 * sign, axis], abs=0.002)
        ]
        assert len(trees) == 1
        x, y, _ = trees[0]["pos"]
        assert link["size"][0] - abs(x - link["pos"][0]) >= 3
        assert link["size"][1] - abs(y - link["pos"][1]) >= 3
        assert abs(pos[0] - rail["pos"][0]) + dims[0] / 2 < rail["size"][0]
        assert pos[1] + dims[1] / 2 < rail["pos"][1] - rail["size"][1]
        # The lateral trim stops inside the edge of the opening.
        outer = abs(pos[0]) + dims[0] / 2
        assert 28 < outer < abs(link["pos"][0]) - link["size"][0]
        # Lateral order: screen centre lies between shaft and tree column.
        shaft = parts[f"court_{i}_shaft"]
        shaft_inner = abs(shaft["pos"][0]) - shaft["size"][0]
        tree = abs(x)
        assert sign * pos[0] > 0
        assert shaft_inner < abs(pos[0]) < tree
        # Screen inner edge sits at the shaft's axis-side face (H03 / G07).
        assert abs(pos[0]) - dims[0] / 2 == pytest.approx(shaft_inner, abs=0.05)
        # Shaft face 20.56 - 1.34 = 19.22, plus half the 10.48 m panel.
        assert abs(pos[0]) == pytest.approx(24.46, abs=0.1)


def test_h03_left_panel_projects_between_the_lift_and_the_bridge():
    """H03 level camera: f = 686 px, centre x = 799, y = 77.39 m, x = 0.

    Eye height 1.18 m and vanishing row 618 are used by the lift test below.
    The panel's plan span, seen just before the rear edge of the void (115.40 m,
    from fitting H03 + H14; lens estimated, not surveyed), reads x 253..446.
    """
    rng = random.Random(4)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    built = importlib.import_module("gallery_court").recorded(parts)
    portal = importlib.import_module("court_portal").portal(parts)
    assert built.rear == pytest.approx(parts["boat_spine"]["pos"][1] + 11.40)
    pos, dims = portal["flanks"][0]
    assert pos[0] < 0
    focal, centre, eye_y = 686, 799, 77.39
    edges = sorted(
        centre + focal * (pos[0] + sign * dims[0] / 2) / (pos[1] - eye_y)
        for sign in (-1, 1)
    )
    assert edges == pytest.approx([253, 446], abs=12)


@pytest.mark.parametrize(
    "eye_y, eye_z, focal, vanishing, inner, outer, top, near_side",
    [
        # H03, 1598 px wide: looking +y, the lift's near face is at y - d.
        (77.39, 1.18, 686, 618, 600, 796, 445, True),
        # H04, 1836 px wide: looking -y, the near face is at y + d.
        (125.45, 1.54, 500, 602, 332, 425, 520, False),
    ],
    ids=["H03", "H04"],
)
def test_near_lifts_project_to_both_bridge_photos(
    eye_y, eye_z, focal, vanishing, inner, outer, top, near_side
):
    """Far inner corner and near outer corner, as distance from image centre.

    The pixel readings are by eye from H03 and H04 (lens and eye estimated):
    inner/outer are the corners' lateral offsets from the image centre,
    top is the row of the shaft head at the near outer corner.
    """
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    built = importlib.import_module("gallery_court").recorded(parts)
    for i in (1, 2):
        shaft = parts[f"court_{i}_shaft"]
        x, y, _ = shaft["pos"]
        w, d, _ = shaft["size"]
        assert (abs(x), y, w) == pytest.approx((20.56, 98.137, 1.34), abs=0.002)
        assert built.bays[i].head == pytest.approx(5.91, abs=0.002)
        near, far = (y - d, y + d) if near_side else (y + d, y - d)
        far_depth, near_depth = abs(far - eye_y), abs(near - eye_y)
        assert 0 < near_depth < far_depth
        assert focal * (abs(x) - w) / far_depth == pytest.approx(inner, abs=12)
        assert focal * (abs(x) + w) / near_depth == pytest.approx(outer, abs=15)
        row = vanishing - focal * (built.bays[i].head - eye_z) / near_depth
        assert row == pytest.approx(top, abs=8)


def test_bridge_returns_are_on_solid_floor_and_do_not_narrow_passage():
    """H05 shows the last guard posts on the concourse past the opening."""
    court = importlib.import_module("gallery_court")
    rng = random.Random(4)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    built = court.recorded(parts)
    rear = parts["floor_apron_rear"]
    for i, j in [(1, 1), (2, 0)]:
        rim = parts[f"court_{i}_guard_2_pane"]["pos"][1]
        long = parts[f"court_{i}_guard_{j}_bar_1"]
        turn = parts[f"court_{i}_landing_turn_1"]
        fold = parts[f"court_{i}_landing_back_1"]
        assert rim == pytest.approx(built.rear)
        assert rim == pytest.approx(rear["pos"][1] - rear["size"][1])
        end = turn["pos"][1]
        assert rim < end < rear["pos"][1] + rear["size"][1]
        assert end == pytest.approx(long["pos"][1] + long["size"][1])
        assert end == pytest.approx(fold["pos"][1] + fold["size"][1])
        assert rim == pytest.approx(fold["pos"][1] - fold["size"][1])
        assert abs(turn["pos"][0]) + turn["size"][0] == pytest.approx(
            abs(fold["pos"][0])
        )
        assert abs(turn["pos"][0]) - turn["size"][0] == pytest.approx(
            abs(long["pos"][0])
        )
        assert abs(long["pos"][0]) - long["size"][0] > 2.1


def test_gallery_landing_clear_of_adjacent_shopfronts():
    """Keep a clear strip across both lanes at the top of each flight."""
    rng = random.Random(4)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    parts = {p["name"]: p for p in hall.objects}
    for label, sign in (("l", -1), ("r", 1)):
        heads = [parts[f"terrace_{label}_head_{i}"] for i in (0, 1)]
        limit = sign * heads[0]["pos"][0] - heads[0]["size"][0]
        low = min(h["pos"][1] - h["size"][1] for h in heads)
        high = max(h["pos"][1] + h["size"][1] for h in heads)
        for name, p in parts.items():
            if not name.startswith(("gallery_arch_", "pavilion_")):
                continue
            if len(p["size"]) != 3:
                continue
            x, y, z = p["pos"]
            a, b, c = p["size"]
            if y + b < low or y - b > high or z - c > t1.MEZZANINE_Z + 2.05:
                continue
            assert sign * x - a >= limit or sign * x + a < limit - 2.0, name


def test_rear_wing_tapers_and_steepens_toward_the_tree_in_t05():
    court = importlib.import_module("timber_court")
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    parts = {o["name"]: o for o in hall.objects}
    axis = parts["boat_spine"]["pos"][1]
    for sign in (-1, 1):
        for radius in (court.CENTRE_AXIS, court.WING_END, 40):
            x = radius * sign
            assert court.rim(x, True, axis) == court._bearing_profile(x, True, axis)

    # Approximate T05 camera. The line on each blade gives its direction
    # independently of its width. Compare at the row of the inner end.
    def project(x, y, z):
        dx, dy = 44.80749 - x, 110.78098 - y
        forward = 0.96007 * dx + 0.27976 * dy
        right = 0.27976 * dx - 0.96007 * dy
        return 996 * right / forward, 1094.86 - 996 * (z - 1.62) / forward

    samples = []
    for name, bar in parts.items():
        x, y, z = bar["pos"]
        if not name.startswith("boat_batten_a_") or not 27 < x < 35:
            continue
        tilt = math.radians(bar["euler_deg"][0])
        half = bar["size"][1]
        dy, dz = half * math.cos(tilt), half * math.sin(tilt)
        u, v = project(x, y - dy, z - dz)
        a, b = project(x, y + dy, z + dz)
        samples.append((v, math.degrees(math.atan2(v - b, a - u))))
    samples.sort()
    for row, slope in [
        (229, 0.75),
        (340, 0.81),
        (438, 0.90),
        (520, 0.98),
        (621, 1.10),
        (675, 1.19),
    ]:
        for (y0, a0), (y1, a1) in itertools.pairwise(samples):
            if y0 <= row <= y1:
                angle = a0 + (row - y0) * (a1 - a0) / (y1 - y0)
                assert angle == pytest.approx(math.degrees(math.atan(slope)), abs=2)
                break
        else:
            pytest.fail(f"T05 wing does not span row {row}")


def test_boat_batten_depth_growth():
    """T04/T13: wider central blades, original fork bearings and deeper wings."""
    court = importlib.import_module("timber_court")
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    parts = {p["name"]: p for p in hall.objects}
    base = 0.064 * 1.745
    # index, approximate |x|, half width, original height factor, growth
    cases = {
        "l": [
            (150, 0, 0.090, 1.0, 1.45),
            (217, 53.202, 0.090, 1.514, 1.0),
            (234, 68.764, 0.090, 1.514, 1.42),
        ],
        "a": [
            (150, 0, 0.090, 1.0, 1.45),
            (217, 53.202, 0.088074, 1.459002, 1.0),
            (234, 68.764, 0.088074, 1.459002, 1.42),
        ],
    }
    for bank, rows in cases.items():
        for index, radius, width, original, growth in rows:
            for i, sign in ((index, 1), (300 - index, -1)):
                bar = parts[f"boat_batten_{bank}_{i}_0"]
                assert bar["pos"][0] == pytest.approx(sign * radius, abs=0.002)
                assert bar["size"][0] == pytest.approx(width, abs=0.0006)
                assert bar["size"][2] == pytest.approx(
                    base * original * growth, abs=0.0006
                )
                axis = parts["boat_spine"]["pos"][1]
                assert court.mount(
                    bar["pos"][0], bar["pos"][1], axis, t1.BOAT
                ) == pytest.approx(bar["pos"][2] - bar["size"][2], abs=0.007)


def test_boat_first_bay_light_section():
    """T05/H14: reduce blade depth at the first tree, not on the central fan."""
    parts = _recorded_boat_parts()
    for bank in ("l", "a"):
        for sign in (-1, 1):
            blades = sorted(
                (sign * p["pos"][0], 2 * p["size"][2])
                for name, p in parts.items()
                if name.startswith(f"boat_batten_{bank}_")
                and 21 < sign * p["pos"][0] < 52
            )
            assert blades[0][1] > 0.38 and blades[-1][1] > 0.33
            # A smooth run, without a step on either side of the thin section.
            assert max(abs(a[1] - b[1]) for a, b in itertools.pairwise(blades)) < 0.05
            exposed = [depth for x, depth in blades if 30 <= x <= 37]
            assert len(exposed) >= 7
            if bank == "a":
                assert 0.25 < exposed[0] < 0.28
                assert all(a >= b for a, b in itertools.pairwise(exposed))
                assert all(0.16 < d < 0.20 for d in exposed[-3:])
            else:
                assert all(0.16 < d < 0.20 for d in exposed)


def _recorded_boat_parts():
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    return {p["name"]: p for p in hall.objects}


def test_transverse_bands_clear_battens():
    parts = _recorded_boat_parts()
    axis = parts["boat_spine"]["pos"][1]
    bands = [p for k, p in parts.items() if k.startswith("boat_band_")]
    battens = [p for k, p in parts.items() if k.startswith("boat_batten_")]
    assert len(bands) == 38 and len(battens) == 602
    for band in bands:
        x, y, z = band["pos"]
        theta = math.radians(band.get("euler_deg", (0, 0, 0))[0])
        ny, nz = -math.sin(theta), math.cos(theta)
        for rib in battens:
            rx, ry, rz = rib["pos"]
            if (ry - axis) * (y - axis) < 0:
                continue
            if abs(rx - x) >= band["size"][0] + rib["size"][0] + 0.08:
                continue
            tilt = math.radians(rib.get("euler_deg", (0, 0, 0))[0])
            c, s = math.cos(tilt), math.sin(tilt)
            highest = max(
                (ry + u * c - w * s - y) * ny + (rz + u * s + w * c - z) * nz
                for u in (-rib["size"][1], rib["size"][1])
                for w in (-rib["size"][2], rib["size"][2])
            )
            gap = -band["size"][2] - highest
            assert gap >= 0.08, (band["name"], rib["name"], gap)


def test_central_three_band_pairs_are_capped_and_keep_their_top_plane(monkeypatch):
    """Assumed T04/T13 central glass roof: only six bands get shallower."""
    court = importlib.import_module("timber_court")

    def build():
        hall = t1.SCENE.hall(random.Random(1))
        t1.boat(hall)
        return {p["name"]: p for p in hall.objects}

    cap = court.CENTRE_BAND_DEPTH
    assert cap == 1.70
    carrier_cap = court.CARRIER_DEPTH
    capped = build()
    # Lifting the cap recovers the original geometry from the same code.
    monkeypatch.setattr(court, "CENTRE_BAND_DEPTH", 1e9)
    monkeypatch.setattr(court, "CARRIER_DEPTH", 1e9)
    original = build()
    assert court.CENTRE_BAND_DEPTH == 1e9
    assert capped.keys() == original.keys()

    centre_ids = {68, 64, 72}  # x = 0, -7.29, +7.29
    names = {f"boat_band_{bank}_{i}" for bank in ("l", "a") for i in centre_ids}
    assert len(names) == 6 and names <= capped.keys()
    reduced = 0
    for key, new in capped.items():
        old = original[key]
        if key not in names:
            # Adjacent and all other bands, hangers and battens are untouched.
            assert new == old, key
            continue
        assert new["pos"][0] == old["pos"][0]
        assert abs(new["pos"][0]) < court.CENTRE_TROUGH
        assert (
            new["size"][0]
            == old["size"][0]
            == (
                court.CARRIER_HALF_WIDTH
                if new["pos"][0] == 0
                else court.PAIR_HALF_WIDTH
            )
        )
        assert new["size"][1] == pytest.approx(old["size"][1], abs=1e-9)
        assert new["euler_deg"] == old["euler_deg"]
        assert 2 * new["size"][2] <= (carrier_cap if new["pos"][0] == 0 else cap) + 1e-3
        assert new["size"][2] <= old["size"][2] + 1e-9
        reduced += new["size"][2] < old["size"][2] - 1e-6
        # Top face, measured along the band normal, is unchanged.
        theta = math.radians(new["euler_deg"][0])
        ny, nz = -math.sin(theta), math.cos(theta)
        top_new = new["pos"][1] * ny + new["pos"][2] * nz + new["size"][2]
        top_old = old["pos"][1] * ny + old["pos"][2] * nz + old["size"][2]
        assert top_new == pytest.approx(top_old, abs=0.002)
    # The original 2.35 m class of band is really being lowered.
    assert reduced == 6
    assert all(2 * original[n]["size"][2] > cap + 0.05 for n in names)


def _roof_segment_distance(p, q, r, s):
    def dot(a, b):
        return sum(i * j for i, j in zip(a, b, strict=True))

    def clamp(t):
        return min(1.0, max(0.0, t))

    u = [b - a for a, b in zip(p, q, strict=True)]
    v = [b - a for a, b in zip(r, s, strict=True)]
    w = [a - b for a, b in zip(p, r, strict=True)]
    a, b, c, d, e = dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w)
    det = a * c - b * b
    i = clamp((b * e - c * d) / det) if det > 1e-12 else 0.0
    j = (b * i + e) / c
    if not 0 <= j <= 1:
        j = clamp(j)
        i = clamp((b * j - d) / a)
    return (
        sum((wk + i * uk - j * vk) ** 2 for wk, uk, vk in zip(w, u, v, strict=True))
        ** 0.5
    )


def test_ridge_braces_clear_fork_arms():
    court = importlib.import_module("timber_court")
    parts = _recorded_boat_parts()
    axis = parts["boat_spine"]["pos"][1]
    arms = [
        ((x, axis, court.SPRING), (x + side * court.ARM_X, axis, court.RIDGE))
        for x in court.FORK_AXES
        for side in (-1, 1)
    ]
    for bank, sign in (("l", 1), ("a", -1)):
        for name, p in parts.items():
            if not name.startswith(f"boat_frame_{bank}_"):
                continue
            x = p["pos"][0]
            rib = parts[name.replace("frame", "batten") + "_0"]
            assert abs(x - rib["pos"][0]) < 0.002
            start = (x, axis - sign * 0.085, court.RIDGE - 0.34)
            end = tuple(2 * m - n for m, n in zip(p["pos"], start, strict=True))
            for arm in arms:
                gap = _roof_segment_distance(start, end, *arm) - 0.51 - 0.11
                assert gap >= 0, (name, arm, gap)


def test_rails_and_frames_meet_in_batten_local_coordinates():
    clearance = importlib.import_module("timber_court").RAIL_CLEARANCE
    assert clearance == 0.0464
    parts = _recorded_boat_parts()
    counts = {"rail": 0, "frame": 0}
    for name, bar in parts.items():
        if not name.startswith(("boat_rail_", "boat_frame_")):
            continue
        _, kind, bank, index = name.split("_")
        counts[kind] += 1
        _, ey, ez = map(math.radians, bar.get("euler_deg", (0, 0, 0)))
        axis = (math.sin(ey) * math.cos(ez), math.sin(ey) * math.sin(ez), math.cos(ey))
        ends = [(0, 1)] if kind == "frame" else [(-1, -1), (0, 1)]
        for offset, end in ends:
            rib = parts[f"boat_batten_{bank}_{int(index) + offset}_0"]
            x, y, z = (
                p + end * bar["size"][1] * d - q
                for p, d, q in zip(bar["pos"], axis, rib["pos"], strict=True)
            )
            tilt = math.radians(rib.get("euler_deg", (0,))[0])
            cs, sn = math.cos(tilt), math.sin(tilt)
            _, length, depth = rib["size"]
            inset = length - (1 if bank == "l" else -1) * (y * cs + z * sn)
            assert (x, inset, z * cs - y * sn) == pytest.approx(
                (0, min(0.674, 0.24 * length), depth + clearance), abs=0.004
            ), (name, rib["name"], end)
    assert counts == {"rail": 592, "frame": 126}


def test_centre_span_braces_form_mirrored_six_rib_bays():
    import re

    parts = _recorded_boat_parts()
    expected = list(range(120, 181, 6))
    for bank in ("l", "a"):
        frames = {}
        for name, part in parts.items():
            match = re.fullmatch(rf"boat_frame_{bank}_(\d+)", name)
            if match and abs(part["pos"][0]) < 23.35:
                frames[int(match[1])] = part["pos"][0]
        assert sorted(frames) == expected, bank
        for index, x in frames.items():
            rib = parts[f"boat_batten_{bank}_{index}_0"]
            assert x == pytest.approx(rib["pos"][0], abs=0.002), (bank, index)
        xs = [frames[index] for index in expected]
        assert xs == pytest.approx([-x for x in reversed(xs)], abs=0.002), bank
        pitches = [b - a for a, b in itertools.pairwise(xs)]
        assert pitches == pytest.approx([4.39] * 10, abs=0.015), bank


def test_centre_throat_draws_rib_tips_inward():
    parts = _recorded_boat_parts()
    axis = parts["boat_spine"]["pos"][1]
    for bank in ("l", "a"):
        for index, side in ((124, -1), (176, 1)):
            rib = parts[f"boat_batten_{bank}_{index}_0"]
            x, y, _ = rib["pos"]
            assert x == pytest.approx(side * 19.028, abs=0.003)
            tilt = math.radians(rib.get("euler_deg", (0,))[0])
            reach = rib["size"][1] * math.cos(tilt)
            half_width = min(abs(y + end * reach - axis) for end in (-1, 1))
            # T01, T04 and T13 constrain the opening on the descent to the fork.
            assert half_width == pytest.approx(5.18, abs=0.01), (bank, index)


def test_second_trough_hangs_below_adjacent_crest():
    parts = _recorded_boat_parts()
    axis = parts["boat_spine"]["pos"][1]
    for bank in ("l", "a"):
        ribs = [p for k, p in parts.items() if k.startswith(f"boat_batten_{bank}_")]

        def tip(station, ribs=ribs):
            rib = min(ribs, key=lambda item: abs(item["pos"][0] - station))
            _, y, z = rib["pos"]
            tilt = math.radians(rib.get("euler_deg", (0,))[0])
            length = rib["size"][1]
            return min(
                (
                    (
                        abs(y + end * length * math.cos(tilt) - axis),
                        z + end * length * math.sin(tilt),
                    )
                    for end in (-1, 1)
                ),
                key=lambda q: q[0],
            )

        for side in (-1, 1):
            distance, level = tip(side * 54)
            _, crest = tip(side * 38)
            assert 6.7 <= level <= 7.25, (bank, side, level)
            assert 4.7 <= distance <= 5.2, (bank, side, distance)
            assert crest - level >= 4, (bank, side, crest, level)


def test_h03_near_crown_and_h04_reverse_fan_share_a_broad_free_edge():
    # Opposite views of one bank. H03 shows a shallow arc, about 20 px
    # down from the centre at +/-285 px in the 1598 x 1080 photo.
    # Compare relative heights: the absolute eye positions are estimates.
    parts = _recorded_boat_parts()
    front = [parts[f"boat_batten_l_{i}_0"] for i in range(137, 164)]
    rows, exposed = [], []
    for rib in front:
        x, y, z = rib["pos"]
        t = math.radians(rib["euler_deg"][0])
        dy = rib["size"][1] * math.cos(t)
        dz = rib["size"][1] * math.sin(t)
        rows.append(617 - 690 * (z + dz - 1.2) / (y + dy - 78.4))
        # H04 sees the fan from the other side. Count tips that project
        # above their own root. This is a geometric span, before occlusion.
        free = (z + dz - 1.72) / (126.55 - y - dy)
        root = (z - dz - 1.72) / (126.55 - y + dy)
        if free > root:
            exposed.append(x)
    assert rows == pytest.approx(rows[::-1], abs=0.1)
    assert 16 < rows[-1] - rows[13] < 25
    assert all(a < b for a, b in itertools.pairwise(rows[13:]))
    assert min(exposed) < -6 and max(exposed) > 6


def test_t1_batten_pairs_share_the_crown_over_the_bridge():
    # T04 and T13 look down the spine. The central V hangers meet two
    # matching arcs. A fitted offset in an end view must not move the
    # opening off the support line or introduce a one-sided sag.
    parts = _recorded_boat_parts()
    axis = parts["boat_spine"]["pos"][1]
    for i in range(138, 163):
        ends = []
        for bank, direction in (("l", 1), ("a", -1)):
            bar = parts[f"boat_batten_{bank}_{i}_0"]
            _, y, z = bar["pos"]
            angle = math.radians(bar["euler_deg"][0])
            length = direction * bar["size"][1]
            ends.append((y + length * math.cos(angle), z + length * math.sin(angle)))
        (front, low), (rear, high) = ends
        assert (front + rear) / 2 == pytest.approx(axis, abs=0.002)
        assert high == pytest.approx(low, abs=0.10)
        if i == 150:
            assert 5.1 < rear - front < 5.5


def test_oar_returns_are_mirrored_downward_lips_clear_of_the_glazing():
    roof = importlib.import_module("roof_liner")
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    spec = roof.apron(parts)
    fx = parts["island_5_pod_wall"]["pos"][0]
    second_y = parts["column_0_3"]["pos"][1]
    wells, meshes = spec["wells"], spec["returns"]
    assert len(wells) == 13 and len(meshes) == 26
    top = roof.HEIGHT
    seams = [
        (pos, dims)
        for name, pos, dims, _, _ in spec["boxes"]
        if name in {"Apron seam", "Apron bead"}
    ]
    assert seams
    near, far = spec["entrance"]
    for (_, y, _), (_, length, _) in seams:
        assert y + length / 2 <= near + 1e-6 or y - length / 2 >= far - 1e-6
    for w, neg, pos in zip(wells, meshes[::2], meshes[1::2], strict=True):
        x, short = w["x"], w["x"] == fx
        start = second_y if short else w["y"] - 3.823
        tail = min(w["end"] + (0.69 if short else 3.2), roof.DEPTH)
        ys = [row[0][1] for row in neg]
        assert all(a < b for a, b in itertools.pairwise(ys))
        assert ys[0] == pytest.approx(start) and ys[-1] == roof.DEPTH
        assert any(t == pytest.approx(tail) for t in ys)
        for left, right in zip(neg, reversed(pos), strict=True):
            mirrored = [(2 * x - u, v, z) for u, v, z in left]
            assert list(itertools.chain(*right)) == pytest.approx(
                list(itertools.chain(*mirrored))
            )
            assert left[0][0] - left[-1][0] == pytest.approx(0.14)
            assert left[0][2] > top and left[-1][2] > top
            assert min(p[2] for p in left) == pytest.approx(top - 0.20)
        widths = [x - row[0][0] for row in neg]
        assert widths[-1] == pytest.approx(roof.COURT_TRACK_HALF - 0.07)
        assert 0.18 < roof.COURT_TRACK_HALF / w["half"] < 0.30
        assert widths[0] < 0.15
        head = ys.index(w["y"])
        end = ys.index(w["end"])
        assert 1 < head < end < len(ys) - 2
        assert all(a < b for a, b in itertools.pairwise(widths[: head + 1]))
        assert all(a >= b - 1e-8 for a, b in itertools.pairwise(widths[end:]))
        assert widths[head] == pytest.approx(widths[end])
        # The quad (r, c), (r, c+1), (r+1, c+1), (r+1, c) faces down.
        for mesh in (neg, pos):
            for r0, r1 in itertools.pairwise(mesh):
                assert math.dist(r0[0], r1[0]) > 1e-4
                for c in range(len(r0) - 1):
                    a = [q - p for p, q in zip(r0[c], r0[c + 1], strict=True)]
                    b = [q - p for p, q in zip(r0[c], r1[c], strict=True)]
                    n = (
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    )
                    assert math.hypot(*n) > 1e-9 and n[2] <= 1e-12
        # No lip reaches into any light opening, and the glazing keeps its margin.
        for mesh in (neg, pos):
            for row in mesh:
                for u, v, _ in row:
                    for o in wells:
                        if o["y"] < v < o["end"]:
                            assert abs(u - o["x"]) >= o["half"] + (
                                0.03 - 1e-9 if o is w else 0
                            )


def test_oar_returns_reject_invalid_spans():
    roof = importlib.import_module("roof_liner")
    good = dict(x=0, y=20, end=60, half=2)
    assert len(roof.oar_returns([good], 9, 5)) == 2
    for bad in (dict(y=3), dict(end=80), dict(end=10), dict(half=0)):
        with pytest.raises(ValueError):
            roof.oar_returns([dict(good, **bad)], 9, 5)
    with pytest.raises(ValueError):
        roof.oar_returns([dict(good, x=9)], 9, 20)


def _court_track_inputs():
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    roof = importlib.import_module("roof_liner")
    apron = roof.apron(parts)
    panels = importlib.import_module("timber_court").returns(parts)
    return roof, apron, panels


def _track_normal(rows, i, j):
    a, b, c = rows[i][j], rows[i + 1][j], rows[i][j + 1]
    u = [q - p for p, q in zip(a, b, strict=True)]
    v = [q - p for p, q in zip(a, c, strict=True)]
    return [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]


def test_court_tracks_continue_apron_lips():
    roof, apron, panels = _court_track_inputs()
    assert roof.court_tracks(None, panels) == [] == roof.court_tracks(apron, None)
    strips = roof.court_tracks(apron, panels)
    assert len(strips) == len(apron["returns"]) == 26
    for mesh, strip in zip(apron["returns"], strips, strict=True):
        ascending = mesh[-1][0][1] > mesh[0][0][1]
        join = mesh[-1 if ascending else 0]
        edge = strip[0 if ascending else -1]
        assert [p[0] for p in edge] == [p[0] for p in join]
        assert all(p[1] == pytest.approx(roof.DEPTH) for p in edge)
        # One row per world y, moving away from the apron in the mesh's direction.
        joined = mesh + strip[1:] if ascending else strip[:-1] + mesh
        sign = 1 if ascending else -1
        assert all(
            sign * (b[0][1] - a[0][1]) > 0 for a, b in itertools.pairwise(joined)
        )
        for (x, y, z), (_, _, folded) in zip(join, edge, strict=True):
            dz = roof.rise(x, y) + roof.offset(
                x, apron["datum"], y, apron["transition"]
            )
            assert folded == pytest.approx(z + dz)
        for a, b in itertools.pairwise(strip):
            for k in range(len(join) - 1):
                normal = _track_normal([a, b], 0, k)
                assert math.hypot(*normal) > 1e-10 and normal[2] >= -1e-10


def test_court_tracks_rim_follows_changed_station():
    roof, apron, panels = _court_track_inputs()
    base = roof.court_tracks(apron, panels)
    x = apron["returns"][0][-1][0][0]  # side -1 meshes end at apron depth
    rows = [tuple(r) for r in panels[0]["rows"]]
    i = max(k for k, r in enumerate(rows) if r[0] <= x)
    for k in (i, min(i + 1, len(rows) - 1)):
        sx, h, edge, level, *rest = rows[k]
        rows[k] = (sx, h, edge + 1.0, level + 0.5, *rest)
    moved = roof.court_tracks(apron, [dict(panels[0], rows=rows), *panels[1:]])

    # Side -1 strips ascend from the apron row to the rim row.
    assert moved[0][0] == base[0][0]
    assert moved[0][-1][0][1] == pytest.approx(base[0][-1][0][1] + 1.0)
    assert moved[0][-1][0][2] == pytest.approx(base[0][-1][0][2] + 0.5)


def test_inner_skylight_mouths_in_h11_and_return_depth_in_h01():
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    roof = importlib.import_module("roof_liner")
    spec = roof.apron(parts)
    rim = importlib.import_module("timber_court").recorded_rim(parts, False)
    wells = {w["x"]: w for w in spec["wells"]}

    def roof_z(x, y):
        return (
            roof.HEIGHT
            + roof.rise(x, y)
            + roof.offset(x, spec["datum"], y, spec["transition"])
        )

    # H11: level eye (x0, 25.73, 1.55), 1000 px wide, f = 382.5, horizon 345.
    def level(x, y, z):
        d = y - 25.73
        return 500 + 382.5 * x / d, 345 + 382.5 * (1.55 - z) / d

    near = {
        x: level(x, wells[x]["y"], roof_z(x, wells[x]["y"]))
        for x in (-27, -13.5, 0, 13.5, 27)
    }
    assert near[0][1] == pytest.approx(57, abs=14)
    assert all(near[x][1] == pytest.approx(90, abs=15) for x in (-13.5, 13.5))
    assert 2 * wells[0]["half"] * 382.5 / (wells[0]["y"] - 25.73) == pytest.approx(
        148, abs=14
    )
    for side in (-1, 1):
        assert wells[0]["y"] < wells[side * 13.5]["y"] < wells[side * 27]["y"]
        assert not 0 <= near[side * 27][0] <= 1000

    # H01. Pixel scale and principal point cancel in the ratio.
    yaw = math.atan2(-0.3984, 0.838)
    tilt = math.atan2(0.3729, math.hypot(0.3984, 0.838))

    def cam(point):
        x, y, z = point
        x, y, z = x + 9.05, y - 39.73, z - 1.60
        forward = x * math.sin(yaw) + y * math.cos(yaw)
        depth = forward * math.cos(tilt) + z * math.sin(tilt)
        return (
            (x * math.cos(yaw) - y * math.sin(yaw)) / depth,
            (forward * math.sin(tilt) - z * math.cos(tilt)) / depth,
        )

    w = wells[-13.5]
    z = roof_z(w["x"], w["end"])
    left, far, right_pt = (
        cam((w["x"] + s, w["end"], z)) for s in (-w["half"], 0, w["half"])
    )
    ratio = (cam(rim(w["x"]))[1] - far[1]) / (right_pt[0] - left[0])
    # About 0.35 in the photo. Guard against returning to 0.87 while
    # retaining the reverse-view H04 column and glazing constraints.
    assert 0.28 <= ratio <= 0.73, ratio


def test_west_aisle_pier_sits_in_the_soffit_before_the_first_well():
    h = t1.SCENE.hall(random.Random(7))
    t1.SCENE.build(h, random.Random(7), demo)
    parts = {o["name"]: o for o in h.objects}
    roof = t1.roof_liner

    gallery, aisle, pier = (
        parts[k] for k in ("f_gallery_pier", "f_aisle_pier", "column_6_0")
    )
    axis = t1.f_aisle_axis(t1.F_X)
    for p in (gallery, aisle, pier):
        assert p["pos"][0] == pytest.approx(axis, abs=1e-6)
    assert gallery["pos"][1] < aisle["pos"][1] < pier["pos"][1]

    x, y, z = pier["pos"]
    radius, half = pier["size"][:2]
    assert radius == pytest.approx(roof.AISLE_RADIUS)
    assert radius == pytest.approx(aisle["size"][0])
    assert z - half == pytest.approx(0, abs=1e-6)

    (well,) = [w for w in roof.apron(parts)["wells"] if w["x"] == -108]
    assert y + roof.CLEAR < well["y"]

    top = z + half
    soffit = [
        roof.HEIGHT + roof.rise(x + radius * math.cos(a), y + radius * math.sin(a))
        for a in (2 * math.pi * k / 64 for k in range(64))
    ]
    assert max(soffit) < top <= max(soffit) + 0.25
    assert max(soffit) - min(soffit) > 0

    for name, (cx, cy) in {
        "column_6_1": (-108, 119),
        "column_18_0": (108, 89),
        "column_18_1": (108, 119),
    }.items():
        c = parts[name]
        assert c["pos"] == pytest.approx([cx, cy, h.height / 2])
        assert c["size"] == pytest.approx([0.5, h.height / 2])


def test_f_gallery_supports_and_guard_meet_the_setback():
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    base = parts["entrance_mezzanine_slab"]
    extension, soffit, pier = (
        parts[f"f_gallery_{k}"] for k in ("slab", "soffit", "pier")
    )

    def ends(p, axis):
        c, r = p["pos"][axis], p["size"][axis]
        return c - r, c + r

    assert ends(extension, 0)[0] == pytest.approx(ends(base, 0)[1])
    assert ends(extension, 2)[1] == pytest.approx(ends(base, 2)[1])
    assert ends(soffit, 2)[1] == pytest.approx(ends(extension, 2)[0])
    x, y, z = pier["pos"]
    radius, half = pier["size"]
    assert (z - half, z + half) == pytest.approx((0, ends(soffit, 2)[0]))
    for axis, c in enumerate((x, y)):
        lo, hi = ends(soffit, axis)
        assert lo <= c - radius and c + radius <= hi

    rail = parts["entrance_mezzanine_rail"]
    corner = parts["f_gallery_corner_guard"]
    side = parts["f_gallery_return_guard"]
    assert ends(rail, 1) == pytest.approx(ends(extension, 1))
    assert ends(corner, 0) == pytest.approx((side["pos"][0], rail["pos"][0]))
    assert corner["pos"][1] == pytest.approx(ends(rail, 1)[1])
    assert ends(side, 1) == pytest.approx((corner["pos"][1], ends(base, 1)[1]))
    for guard in (rail, corner, side):
        assert ends(guard, 2)[0] == pytest.approx(ends(extension, 2)[1])


def test_aisle_ceiling_track_follows_recorded_column():
    roof = importlib.import_module("roof_liner")
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    pier = parts.pop("f_aisle_pier")
    x, y, z = pier["pos"]
    r, half = pier["size"]
    assert (z - half, z + half) == pytest.approx((0, roof.HEIGHT + roof.rise(x, y)))
    legacy = roof.apron(parts)
    assert legacy == roof.apron(dict(parts, f_aisle_pier=pier))
    moved = dict(pier, pos=[x, y + 1, z], size=[r + 0.1, half])
    shifted = roof.apron(dict(parts, f_aisle_pier=moved))
    assert shifted["wells"] == legacy["wells"]
    for spec, post in ((legacy, pier), (shifted, moved)):
        centre, gap = post["pos"][1], post["size"][0] + 0.04
        intervals = [
            (cy - length / 2, cy + length / 2)
            for label, (cx, cy, _), (_, length, _), *_ in spec["boxes"]
            if label in {"Apron seam", "Apron bead"} and abs(cx - x) < r + 0.04
        ]
        assert sum(math.isclose(b, centre - gap) for a, b in intervals) == 3
        assert sum(math.isclose(a, centre + gap) for a, b in intervals) == 3
        assert all(
            a < b and (b <= centre - gap + 1e-6 or a >= centre + gap - 1e-6)
            for a, b in intervals
        )


def test_f_soffit_pivots_at_the_court():
    roof = importlib.import_module("roof_liner")
    for y, gain in [(50, 0.345), (68, 0.138), (roof.DEPTH, 0)]:
        east = roof.rise(90, y)
        assert east == pytest.approx(0.194 * (y - 50))
        assert roof.rise(-90, y) - east == pytest.approx(gain)


def test_f_tail_pier_geometry():
    roof = importlib.import_module("roof_liner")
    rng = random.Random(7)
    h = t1.SCENE.hall(rng)
    t1.SCENE.build(h, rng, demo)
    parts = {o["name"]: o for o in h.objects}
    p = parts["f_tail_pier"]
    assert (p["class"], p["shape"], p["material"]) == ("column", "cylinder", "plaster")
    assert p["size"][0] == parts["column_0_3"]["size"][0] == 0.60
    x, y, z = p["pos"]
    assert x == pytest.approx(t1.F_X - 1.20, abs=1e-3)

    # The joint between the rear panel and side leaves shifts with the
    # slot width. The circular end cap must cover the entire sleeve.
    cap = parts["island_5_canopy_end_1"]
    cx, tail, _ = cap["pos"]
    r, half = p["size"]
    assert y == pytest.approx(tail - 0.345, abs=1e-3)
    assert math.hypot(x - cx, y - tail) + r + 0.016 < cap["size"][0]
    jamb = parts["island_5_canopy_jamb_rear"]
    assert y - r - 0.016 > jamb["pos"][1] + jamb["size"][1]
    top = roof.HEIGHT + roof.rise(x, y) + 0.216
    assert z - half == pytest.approx(0, abs=2e-3)
    assert z + half == pytest.approx(top, abs=2e-3)

    def wells(layout):
        return {w["x"]: w for w in roof.apron(layout)["wells"]}

    base = wells(parts)
    assert y - r - base[t1.F_X]["end"] == pytest.approx(0.34)
    aisle = base[t1.F_X - 18]
    assert aisle["end"] - aisle["y"] == pytest.approx(3.6)
    # Exercise both tail lengths regardless of the default check-in layout.
    second = parts["column_0_3"]["pos"][1]
    for distance, setback in [(7.75, 3.15), (10.95, 5.95)]:
        shifted = dict(p, pos=[x, second + distance, z])
        opening = wells(dict(parts, f_tail_pier=shifted))[t1.F_X]
        assert opening["y"] == pytest.approx(second + setback)
        assert opening["end"] == pytest.approx(second + distance - r - 0.34)
    moved = dict(p, pos=[x, y + 0.5, z], size=[0.70, half])
    other = wells(dict(parts, f_tail_pier=moved))
    assert other[t1.F_X]["end"] == pytest.approx(y + 0.5 - 0.70 - 0.34)
    assert all(other[k] == w for k, w in base.items() if k != t1.F_X)
    del parts["f_tail_pier"]
    assert roof.tail_pier(parts) == pytest.approx((t1.F_X - 1.52, tail - 0.345, 0.538))
    assert wells(parts) == base


def test_central_ridge_lifts_the_check_in_strip_towards_the_timber_court():
    # H04/H11 constrain the apparent height from opposite sides.
    roof = importlib.import_module("roof_liner")
    bay = roof.BAY_LINE
    old, _, _ = roof.fold_planes(raised=False)

    # Pivot at the bay line: entrance, enquiry seat and |x| >= 54 are unchanged.
    for x in range(-108, 109, 6):
        for y in [i * 2.5 for i in range(33)] + [bay]:
            if y <= bay or abs(x) >= 54:
                assert roof.rise(x, y) == pytest.approx(roof.rise(x, y, ridges=old)), (
                    x,
                    y,
                )
    assert roof.rise(0, 76.1) > roof.rise(0, 76.1, ridges=old) + 1
    # Ceiling rows of the x = 0 and x = +-27 piers at y 76.1.
    section = (30, 51, roof.CENTRAL_DROP)

    def row(x, eye_y, eye_z, focal, horizon):
        z = roof.HEIGHT + roof.rise(x, 76.1) + roof.offset(x, section)
        return horizon - focal * (z - eye_z) / abs(76.1 - eye_y)

    for x in (0, -27, 27):
        # Horizon from the five floor seams at row 619; f = 500 px.
        assert row(x, 125.45, 1.24, 500, 619) == pytest.approx(463, abs=7)
        # Opposing view, 1000 px wide, f = 382.5 px.
        assert row(x, 25.73, 1.55, 382.5, 344.83) == pytest.approx(236, abs=5)

    # Between consecutive cut crossings the surface must be a single plane.
    def check(point, lo, hi, crossings):
        stops = sorted({lo, hi, *(t for t in crossings if lo < t < hi)})
        for a, b in itertools.pairwise(stops):
            if b - a < 1e-9:
                continue
            v0, v1 = roof.rise(*point(a)), roof.rise(*point(b))
            for t in (0.25, 0.5, 0.75):
                got = roof.rise(*point(a + (b - a) * t))
                assert got == pytest.approx(v0 + (v1 - v0) * t, abs=1e-9), point(a)

    for x in (-50, -27, -18, -5, 0, 12, 27, 40, 50, 54, 60):
        check(
            lambda y, x=x: (x, y),
            50,
            80,
            [-(a * x + c) / b for a, b, c in roof.CUTS if abs(b) > 1e-12],
        )
    for y in (52, 60, 70, 80):
        check(
            lambda x, y=y: (x, y),
            -60,
            60,
            [-(b * y + c) / a for a, b, c in roof.CUTS if abs(a) > 1e-12],
        )


@pytest.mark.parametrize(
    ("eye", "fwd", "lens", "width", "xs", "limit"),
    [
        ((-9.05, 39.73, 1.6), (-0.3984, 0.838, 0.3729), 17.03, 1728, range(-85, 1), 13),
        ((0.0, 25.73, 1.55), (0.0, 1.0, 0.0), 13.77, 1500, range(-85, 86), 27),
        (
            (-102.372, 34.324, 1.799),
            (0.26125, 0.96527, 0),
            18.1395,
            1664,
            range(-100, -47),
            18,
        ),
    ],
    ids=["H01", "H11", "F04"],
)
def test_check_in_soffit_does_not_follow_the_wave_of_the_free_tips(
    eye, fwd, lens, width, xs, limit
):
    # H01 and H11 show an almost straight joint. Include the side bays:
    # flattening the centre alone pushed the kink into the F04 view.
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    court = importlib.import_module("timber_court")
    at = court.recorded_rim({o["name"]: o for o in hall.objects}, False)
    n = math.hypot(*fwd)
    f = [c / n for c in fwd]
    r = [f[1], -f[0], 0.0]  # f x z-up
    rn = math.hypot(r[0], r[1])
    r = [c / rn for c in r]
    up = [
        r[1] * f[2] - r[2] * f[1],
        r[2] * f[0] - r[0] * f[2],
        r[0] * f[1] - r[1] * f[0],
    ]

    def dot(a, b):
        return sum(p * q for p, q in zip(a, b, strict=True))

    k = lens * width / 36
    pts = []
    for x in xs:
        d = [p - q for p, q in zip(at(x), eye, strict=True)]
        pts.append((k * dot(d, r) / dot(d, f), -k * dot(d, up) / dot(d, f)))
    slope, intercept = statistics.linear_regression(*zip(*pts, strict=True))
    worst = max(abs(v - (intercept + slope * u)) for u, v in pts)
    assert worst <= limit, worst


def test_f_island_outer_crest_in_departure_views():
    # Approximate rows of the lower silhouette in F02 and F04, scaled to
    # 1200x1600 and 1664x936. Allow for the uncertain poses and occlusion.
    parts = _recorded_boat_parts()
    tips = []
    for name, rib in parts.items():
        if not name.startswith("boat_batten_l_"):
            continue
        x, y, z = rib["pos"]
        if -80 < x < -65:
            angle = math.radians(rib["euler_deg"][0])
            half = rib["size"][1]
            tips.append((x, y + half * math.cos(angle), z + half * math.sin(angle)))
    for eye, forward, focal_px, horizon, row, tolerance in (
        ((-102.696, 32.72, 1.806), (0.488928, 0.872324), 1432.9, 1077.54, 735, 65),
        ((-102.372, 34.324, 1.799), (0.26125, 0.96527), 838.45, 639.74, 437, 35),
    ):
        ex, ey, ez = eye
        dx, dy = forward
        crest = min(
            horizon - focal_px * (z - ez) / (dx * (x - ex) + dy * (y - ey))
            for x, y, z in tips
        )
        assert crest == pytest.approx(row, abs=tolerance)


def test_mezzanine_lifts_flank_the_screen_in_h03():
    # H03, 1598 x 1080. At this bearing the side of each cap
    # contributes almost as much to its silhouette as the front.
    rng = random.Random(6)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    portal = importlib.import_module("court_portal").portal(
        {p["name"]: p for p in hall.objects}
    )
    focal, eye_y = 686, 77.39
    bounds = []
    for name, (x, y, _), (w, d, _), _ in portal["boxes"]:
        if name != "Mezzanine lift cap":
            continue
        xs = [
            799 + focal * (x + i * w / 2) / (y + j * d / 2 - eye_y)
            for i, j in itertools.product((-1, 1), repeat=2)
        ]
        bounds.append((min(xs), max(xs)))
    left, right = sorted(bounds)
    assert left == pytest.approx((273, 325), abs=5)
    assert right == pytest.approx((1270, 1322), abs=5)


def test_outer_battens_keep_a_broad_crest_over_the_check_in_island():
    # F02 and F04 show exposed tips across the island, even well past
    # the high point. A narrow peak alone misses this part of the arc.
    parts = _recorded_boat_parts()
    for bank, direction in (("l", 1), ("a", -1)):
        heights = []
        for name, rib in parts.items():
            if not name.startswith(f"boat_batten_{bank}_"):
                continue
            x, _, z = rib["pos"]
            if -80 < x < -54:
                tilt = math.radians(rib["euler_deg"][0])
                heights.append((-x, z + direction * rib["size"][1] * math.sin(tilt)))
        heights.sort()
        peak = max(range(len(heights)), key=lambda i: heights[i][1])
        assert all(
            (b - a if i < peak else a - b) >= -0.005
            for i, ((_, a), (_, b)) in enumerate(itertools.pairwise(heights))
        )
        high = [x for x, z in heights if z >= heights[peak][1] - 0.6]
        assert max(high) - min(high) >= 10


def test_bronze_handrail_follows_the_bridge_below_the_glass():
    court = importlib.import_module("gallery_court")
    hall = t1.SCENE.hall(random.Random(0))
    court.fit(hall, t1.COURT, t1.BOAT_AXIS_Y)
    parts = {p["name"]: p for p in hall.objects}
    # H03 and H04 see a clear width of roughly 6.8 and 6.4 upper
    # rail heights respectively. The glass rises above the bronze in V13.
    for end in ("front_landing", "landing"):
        a, b = [parts[f"court_{i}_{end}_turn_1"] for i in (1, 2)]
        gap = b["pos"][0] - b["size"][0] - a["pos"][0] - a["size"][0]
        assert 6.2 < gap / a["pos"][2] < 7.0
    for i, side in ((1, "l"), (2, "r")):
        front = f"court_{i}_front_guard"
        rear = f"court_{i}_guard_{2 - i}"
        for stem, end in ((front, "front_landing"), (rear, "landing")):
            for j in (0, 1):
                z = parts[f"{stem}_bar_{j}"]["pos"][2]
                for piece in ("turn", "back"):
                    assert parts[f"court_{i}_{end}_{piece}_{j}"]["pos"][2] == z
        for j in range(court.BRIDGE_BAYS):
            stem = f"bridge_rail_{side}_{j:02d}"
            bar, glass = parts[stem + "_bar_1"], parts[stem + "_pane"]
            angle = math.radians(bar["euler_deg"][0])
            dz = bar["size"][1] * math.sin(angle)
            assert glass["pos"][2] + glass["size"][2] > bar["pos"][2] + 0.55
            for index, height in ((j, -dz), (j + 1, dz)):
                post = parts[f"bridge_rail_{side}_post_{index:02d}"]
                top = post["pos"][2] + post["size"][1]
                assert top == pytest.approx(bar["pos"][2] + height, abs=0.002)
                assert 2 * post["size"][1] == parts[front + "_bar_1"]["pos"][2]


def test_clerestory_reveal_follows_each_batten_bank():
    """H04 and H03 show similar white curbs despite the staggered rim levels."""
    court = importlib.import_module("timber_court")
    rng = random.Random(0)
    hall = t1.SCENE.hall(rng)
    t1.SCENE.build(hall, rng, demo)
    front, rear = court.returns({p["name"]: p for p in hall.objects})
    heights = []
    # Approximate lower edge in the 1080 px photos, next to the centre beam.
    for panel, horizon, focal, eye_y, eye_z in (
        (front, 619, 500, 125.45, 1.24),  # H04
        (rear, 618, 686, 77.39, 1.18),  # H03
    ):
        _, _, _, rim, lip = next(r for r in panel["rows"] if r[0] == 0)
        heights.append(lip - rim)
        _, y, z = min(
            (p for pane in panel["clerestory"]["panes"] for p in pane if p[0] > 0),
            key=lambda p: (p[0], p[2]),
        )
        assert horizon - focal * (z - eye_z) / abs(y - eye_y) == pytest.approx(
            333, abs=10
        )
    assert heights[0] == pytest.approx(heights[1])


def test_first_crossbands_in_axial_views():
    """T13: the first deep pair frames an open bay above the V-shaped ties."""
    hall = t1.SCENE.hall(random.Random(1))
    t1.boat(hall)
    parts = {p["name"]: p for p in hall.objects}
    axis = parts["boat_spine"]["pos"][1]
    carrier = parts["boat_band_a_68"]
    bands = [part for name, part in parts.items() if name.startswith("boat_band_a_")]
    for sign, expected in ((1, 130), (-1, 670)):
        beam = min(
            (p for p in bands if sign * p["pos"][0] > 0), key=lambda p: abs(p["pos"][0])
        )
        x, y, z = beam["pos"]
        angle = math.radians(beam["euler_deg"][0])
        assert beam["size"][0] > 2 * carrier["size"][0]
        # Underside 1.5 m out from the spine. Project onto camera up/forward.
        bottom = (
            z + (axis + 1.5 - y) * math.tan(angle) - beam["size"][2] / math.cos(angle)
        )
        run = 20.68238 - x
        rise = bottom - 1.62
        row = 776 - 1254.75 * (20 * rise - 12.12975 * run) / (
            20 * run + 12.12975 * rise
        )
        assert row == pytest.approx(expected, abs=55)
