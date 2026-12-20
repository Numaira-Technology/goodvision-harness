"""A scene edit must reach all consumers and invalidate previous output."""

import importlib
import sys
from pathlib import Path

import pytest
from mujoco_pipeline_stub import Pipeline

TOOL = Path(__file__).resolve().parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(TOOL))
produce = importlib.import_module("produce")
assets = importlib.import_module("assets")
hall = importlib.import_module("hall")


def test_resume_checks_assets_and_requested_outputs(tmp_path, monkeypatch):
    tools = tmp_path / "tool"
    tools.mkdir()
    monkeypatch.setattr(produce, "TOOL", tools)
    source = tools / "island.py"
    source.write_text("radius = 2", encoding="utf-8")
    output = tmp_path / "out"
    folder = output / "xiangan-t1-0"
    stub = Pipeline()
    monkeypatch.setattr(produce, "_run", stub)

    def build():
        stub.calls.clear()
        return produce.clip(output, "xiangan-t1", 0, "demo", True, True)

    first = build()
    assert first["clip"] is None
    assert (output / first["viewer"]).is_file()
    assert first == build() and not stub.calls
    source.write_text("radius = 3", encoding="utf-8")
    assert build()["build_sha256"] != first["build_sha256"]
    assert stub.steps == [
        "scenario.py",
        "record_world.py",
        "preview_fall.py",
        "render_route.py",
    ]
    (folder / "web/replay.html").unlink()
    build()
    assert "preview_fall.py" in stub.steps
    # A later build without the viewer must not leave the old one in place.
    assert produce.clip(output, "xiangan-t1", 0, "demo", True)["viewer"] is None
    assert not (folder / "web/replay.html").exists()


def test_moving_one_island_moves_visuals_and_contacts(tmp_path):
    pytest.importorskip("pxr")
    mujoco = pytest.importorskip("mujoco")
    bridge = importlib.import_module("layout_bridge")
    recorder = importlib.import_module("record_world")
    world = importlib.import_module("world")
    h = hall.Hall()
    h.box("floor", (0, 0, -0.1), (100, 100, 0.1), "stone_floor", cls="floor")
    spec = assets.CheckinIsland(ring=assets.Ring(lit=True))
    for k, x in enumerate((12, 45)):
        assets.checkin_island(h, k, assets.Pose(x, 4), spec, assets.IslandLooks(), "F")
    writer = world.WorldWriter(
        tmp_path / "two.usdc", 1, {"goodvision:seed": 1, "goodvision:gitCommit": "test"}
    )
    recorder._layout(writer, {"objects": h.objects}, recorder.Looks(writer, None))
    data, _ = bridge.web_layout(writer.stage)
    by_name = {p["name"]: p for p in data["parts"]}
    assert len(by_name) == len(h.objects)
    model_spec = mujoco.MjSpec()
    names = bridge.add_obstacles(model_spec, writer.stage)
    model = model_spec.compile()
    assert set(names.values()) == {p["id"] for p in data["parts"] if p["obstacle"]}
    for name in (
        "desk_e_0",
        "roller_e_0_0",
        "pod_panel_0",
        "pod_screen_0",
        "kiosk_0",
        "welcome_e_0",
        "ring_0",
    ):
        left, right = (by_name[f"island_{k}_{name}"] for k in (0, 1))
        assert right["pos"][0] - left["pos"][0] == pytest.approx(33)
        if right["obstacle"]:
            geom = model.geom("layout_" + right["name"])
            assert geom.user[0] == right["id"]
            assert list(geom.pos) == pytest.approx(right["pos"])
    assert len(spec.row(-1)) == 12
    assert len(spec.row(1)) == 11


def test_court_support_and_foot_sensor_follow_the_recorded_bridges(tmp_path):
    pytest.importorskip("pxr")
    mj = pytest.importorskip("mujoco")
    np = pytest.importorskip("numpy")
    bridge = importlib.import_module("layout_bridge")
    recorder = importlib.import_module("record_world")
    world = importlib.import_module("world")
    t1 = importlib.import_module("layouts.xiangan_t1")
    court = importlib.import_module("gallery_court")
    h = hall.Hall(**t1.HALL)
    t1.departure_floor(h)
    court.fit(h, t1.COURT, t1.BOAT_AXIS_Y)
    writer = world.WorldWriter(
        tmp_path / "court.usdc",
        1,
        {"goodvision:seed": 1, "goodvision:gitCommit": "test"},
    )
    recorder._layout(writer, {"objects": h.objects}, recorder.Looks(writer, None))
    layout, _ = bridge.web_layout(writer.stage)
    parts = {p["name"]: p for p in layout["parts"]}
    result = court.recorded(parts)
    assert len(result.bays) == 4
    for actual, target in zip(result.bays, t1.COURT.bays, strict=True):
        assert vars(actual) == pytest.approx(vars(target), abs=0.001)

    # The curved deck stops at front/rear; each end has a flat return on floor.
    # The rear rail carries only the rear extension, the front rail only the front.
    def returns(prefix):
        return {
            n.removeprefix(prefix): p for n, p in parts.items() if n.startswith(prefix)
        }

    def span(p):  # boxes carry half-sizes; cylinders (radius, half height)
        h = p["size"][1] if p["shape"] == "box" else 0
        return p["pos"][1] - h, p["pos"][1] + h

    front, rear = result.front, result.rear
    mirrored = {}
    for i, side in ((1, -1), (2, 1)):
        near, far = returns(f"court_{i}_front_landing_"), returns(f"court_{i}_landing_")
        assert near and near.keys() == far.keys()
        for key, p in near.items():  # same x, z, width; only the y run differs
            q = far[key]
            assert all(v > 0 for v in (*p["size"], *q["size"])), key
            assert (p["pos"][0], p["pos"][2], p["size"][0]) == pytest.approx(
                (q["pos"][0], q["pos"][2], q["size"][0]), abs=0.001
            ), key
            assert abs(p["pos"][0]) + p["size"][0] < 5.1, key  # clear of x = -5.6 route
        lows, highs = zip(*map(span, near.values()), strict=True)
        assert max(highs) <= front + 0.03
        assert min(lows) == pytest.approx(front - court.FRONT_LANDING_RUN, abs=0.03)
        lows, highs = zip(*map(span, far.values()), strict=True)
        assert min(lows) >= rear - 0.03
        assert max(highs) == pytest.approx(rear + court.LANDING_RUN, abs=0.03)
        rear_bar = parts[f"court_{i}_guard_{1 if i == 1 else 0}_bar_1"]
        front_bar = parts[f"court_{i}_front_guard_bar_1"]
        assert span(rear_bar) == pytest.approx(
            (rear, rear + court.LANDING_RUN), abs=0.002
        )
        assert span(front_bar) == pytest.approx(
            (front - court.FRONT_LANDING_RUN, front), abs=0.002
        )
        for bar in (front_bar, rear_bar):
            assert side * bar["pos"][0] > 0
            assert abs(bar["pos"][0]) == pytest.approx(
                court.BRIDGE_HALF - 0.172, abs=0.001
            )
        mirrored[side] = {k: (*p["pos"], *p["size"]) for k, p in near.items()}
    assert mirrored[-1].keys() == mirrored[1].keys()
    for key, (x, y, z, *size) in mirrored[-1].items():  # mirror across x = 0
        assert mirrored[1][key] == pytest.approx((-x, y, z, *size), abs=0.001), key
    # H03/H04: each bronze return spans 0.43-0.49 of the clear half-width. Measure
    # the built boxes (x extent, as seen from a camera on axis), not the constants.
    clear = (
        parts["bridge_rail_r_00_bar_1"]["pos"][0]
        - parts["bridge_rail_l_00_bar_1"]["pos"][0]
    ) / 2
    assert clear > 0
    for i in (1, 2):
        for prefix in (f"court_{i}_front_landing_", f"court_{i}_landing_"):
            for k in (0, 1):
                turn = parts[f"{prefix}turn_{k}"]
                assert 0.43 <= 2 * turn["size"][0] / clear <= 0.49, (prefix, k)
    spec = mj.MjSpec.from_string("""
    <mujoco>
      <worldbody>
        <geom type="plane" name="floor" size="0 0 .01" friction=".6" />
        <body name="test"><freejoint/>
          <geom type="sphere" name="foot" size=".04" contype="0" conaffinity="1"/>
        </body>
      </worldbody>
      <sensor><contact name="touch" geom1="foot" geom2="floor" data="found"/></sensor>
    </mujoco>""")
    names = bridge.add_obstacles(spec, writer.stage)
    model = spec.compile()
    assert not (model.geom_type == mj.mjtGeom.mjGEOM_PLANE).any()
    for i in range(4):
        for piece in ("shaft", "guard_0_pane", "guard_1_pane", "guard_2_pane"):
            name = f"court_{i}_{piece}"
            assert names["layout_" + name] == parts[name]["id"]
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    # Nothing blocks a walker on the bridge, front return to rear return.
    start = front - court.FRONT_LANDING_RUN - 1.0
    for x in (-1.9, 0.0, 1.9):
        hit = np.array([-1], np.int32)
        length = mj.mj_ray(
            model,
            d,
            np.array([x, start, 0.66]),
            np.array([0.0, 1.0, 0.0]),
            None,
            True,
            -1,
            hit,
        )
        assert length < 0, (x, model.geom(hit[0]).name)

    def touches(x, z, y=110):
        d.qpos[:3] = [x, y, z + 0.039]
        mj.mj_forward(model, d)
        return bool(d.sensor("touch").data[0])

    for x in (-30.25, 30.25):
        assert not touches(x, 0)
        assert touches(x, -court.DROP)

    def deck(y):
        # Parabolic centre deck between front and rear; flat floor elsewhere.
        t = (y - front) / (rear - front)
        return 4 * t * (1 - t) * court.BRIDGE_RISE if 0 < t < 1 else 0.0

    # The centre span is raised at y = 110; the side spans stay on the floor.
    assert deck(110) > 0.01
    assert not touches(0, deck(110) + 0.1)
    for x in (-49, 49):
        assert touches(x, 0)

    # Downward rays along the centre line follow the parabola, including at
    # the slab joints and on the approaches (rails and piers sit off x = 0
    # or above the ray start, so the first hit is the deck or the floor).
    n = court.BRIDGE_BAYS
    ts = [k / n for k in range(n + 1)] + [(k + 0.5) / n for k in range(n)]
    ys = [front + t * (rear - front) for t in ts]
    ys += [110, front - 3, front - 0.5, front + 0.01, rear - 0.01, rear + 0.5, rear + 3]
    # Group 5 excludes the probe sphere from the next downward ray.
    floor_only = np.array([0, 0, 0, 0, 0, 1], np.uint8)
    top = court.BRIDGE_RISE + 1.0
    for y in ys:
        hit = np.array([-1], np.int32)
        length = mj.mj_ray(
            model,
            d,
            np.array([0.0, y, top]),
            np.array([0.0, 0.0, -1.0]),
            floor_only,
            True,
            -1,
            hit,
        )
        assert length > 0, y
        assert top - length == pytest.approx(deck(y), abs=0.005), (
            y,
            model.geom(hit[0]).name,
        )
        assert touches(0, top - length, y), y
        assert not touches(0, top - length + 0.01, y), y
    lip = round(t1.COURT.front - court.NOTCH_DEPTH, 3)
    for side in (-1, 1):
        # Side deck by the outer edge of the inner opening.
        assert touches(side * 44.807, 0, y=110.781)
        # Outboard lip beside the notch, and the seam with the main floor.
        assert touches(side * 44.807, 0, y=95.513)
        assert touches(side * 18, 0, y=lip)
        # Empty notch beyond the steps, and the adjacent slab at the same y.
        assert not touches(side * 38, 0, y=95.513)
        assert touches(side * 38, -court.DROP, y=95.513)
        assert touches(side * 18, 0, y=95.513)
    for b in result.bays:
        x = (b.left + b.right) / 2
        assert not touches(x, 0)
        assert touches(x, -court.DROP)


def test_court_material_controls_preserve_cabinet_contacts(tmp_path):
    pytest.importorskip("pxr")
    mj = pytest.importorskip("mujoco")
    np = pytest.importorskip("numpy")
    bridge = importlib.import_module("layout_bridge")
    recorder = importlib.import_module("record_world")
    world = importlib.import_module("world")
    t1 = importlib.import_module("layouts.xiangan_t1")
    court = importlib.import_module("gallery_court")
    h = hall.Hall(**t1.HALL)
    t1.departure_floor(h)
    court.centre_enclosure(h, 0, 67.54, 18)
    profile = {
        "stone_body": 0.62,
        "stone_ior": 1.515,
        "shaft_haze": 0.018,
        "roof_neutrality": 0.84,
        "stone_contrast": 0.42,
        "stone_relief": 0.42,
        "soffit_paint": 0.87,
        "daylight_return": 0.68,
    }
    for i, controls in enumerate(({}, profile)):
        attrs = {"goodvision:seed": 0, "goodvision:gitCommit": "test"}
        attrs.update({f"goodvision:t1:{k}": v for k, v in controls.items()})
        writer = world.WorldWriter(tmp_path / f"case{i}.usdc", 1, attrs)
        recorder._layout(writer, {"objects": h.objects}, recorder.Looks(writer, None))
        web, _ = bridge.web_layout(writer.stage)
        assert web["exterior"] == pytest.approx(controls)
        by_name = {p["name"]: p for p in web["parts"]}
        spec = mj.MjSpec()
        names = bridge.add_obstacles(spec, writer.stage)
        m = spec.compile()
        d = mj.MjData(m)
        mj.mj_forward(m, d)

        def ray(x, z, m=m, d=d):
            hit = np.array([-1], np.int32)
            length = mj.mj_ray(
                m,
                d,
                np.array([x, 65.0, z]),
                np.array([0.0, 1.0, 0.0]),
                None,
                True,
                -1,
                hit,
            )
            return length, hit[0]

        for x in (0.0, -5.6):
            length, gid = ray(x, 0.66)
            if x == 0:
                assert length == pytest.approx(1.9, abs=0.01)
                key = m.geom(gid).name
                assert names[key] == by_name[key.removeprefix("layout_")]["id"]
            else:
                assert length < 0
        # web cylinder size is (radius, halfheight); the pier foot overlaps
        # the cap and its top stays at 18.
        cap, pier = by_name["centre_cabinet_cap"], by_name["centre_pier"]
        cap_top = cap["pos"][2] + cap["size"][2]
        foot = pier["pos"][2] - pier["size"][1]
        assert cap_top == pytest.approx(court.CENTRE_CABINET_HEIGHT)
        assert cap["size"][0] * 2 == pytest.approx(court.CENTRE_CABINET_WIDTH)
        assert foot == pytest.approx(cap_top - court.CENTRE_PIER_OVERLAP)
        assert pier["pos"][2] + pier["size"][1] == pytest.approx(18)
        # Only count hits inside the cabinet's y span (65 -> rear face), so
        # unrelated geometry further along +y cannot decide the result.
        span = 67.54 + cap["size"][1] - 65.0
        length, gid = ray(1.5, 3.85)  # clears the cabinet, off the pier
        assert length < 0 or length > span
        # x = 3.5 is only inside the widened cabinet (half width 4.0).
        length, gid = ray(3.5, 2.2)
        assert length == pytest.approx(1.9, abs=0.01)
        assert m.geom(gid).name == "layout_centre_cabinet"
        # The pier starts above Go1 reach. USD retains it, while the
        # reduced collision model only needs the cabinet underneath.
        assert not pier["obstacle"]
        assert "layout_centre_pier" not in names


def test_welcome_portal_preserves_the_stop_and_contacts(tmp_path):
    pytest.importorskip("pxr")
    mj = pytest.importorskip("mujoco")
    bridge = importlib.import_module("layout_bridge")
    recorder = importlib.import_module("record_world")
    world = importlib.import_module("world")
    t1 = importlib.import_module("layouts.xiangan_t1")
    h = hall.Hall(**t1.HALL)
    t1.departure_floor(h)
    t1.security(h)
    h.box("court_lower", (0, 103, -6.4), (20, 10, 0.1), "stone_floor", cls="floor")
    h.box("wall_airside", (0, 138.2, 9), (150, 0.2, 9), "wall", cls="wall")
    h.box("wall_dock_0", (-82, 129.72, 2.5), (68, 0.2, 2.5), "wall", cls="wall")
    writer = world.WorldWriter(
        tmp_path / "portal.usdc",
        1,
        {"goodvision:seed": 1, "goodvision:gitCommit": "test"},
    )
    recorder._layout(writer, {"objects": h.objects}, recorder.Looks(writer, None))
    web, _ = bridge.web_layout(writer.stage)
    by_name = {obj["name"]: obj for obj in web["parts"]}
    p = web["court_portal"]
    assert len(p["flanks"]) == 2 and p["banner"][1][0] / p["banner"][1][
        2
    ] == pytest.approx(6.24, abs=0.01)
    assert p["stop_y"] < p["backdrop_y"] < p["upper"]["end"]
    assert p["upper"]["width"] == 2 * by_name["wall_airside"]["size"][0]
    # H03 and G08 show an intervening skylight strip between the
    # screen centre and the first visible side bearing of the upper hall.
    piers = p["upper"]["piers"]
    mid = sorted((x, y) for x, y in piers if abs(x) < 54)
    assert [x for x, _ in mid] == [-36, 0, 36]
    assert len(set(y for _, y in mid)) == 1
    assert all(p["upper"]["edge"] < y < p["upper"]["end"] for _, y in piers)
    assert len(piers) == len(set(map(tuple, piers)))
    upper = p["upper"]
    assert upper["pier_radius"] == pytest.approx(0.61)
    # Keep the far return below the shop roof silhouette in the H03 view.
    # The endpoint itself is not a surveyed architectural dimension.
    wells = sorted(upper["wells"], key=lambda w: w["x"])
    assert [w["x"] for w in wells] == list(range(-108, 109, 18))
    for w, mirror in zip(wells, reversed(wells), strict=True):
        assert w == {**mirror, "x": -mirror["x"]}
        assert upper["start"] < w["first"] < w["last"] < upper["end"]
        assert upper["pier_radius"] < w["half"] < 9
    assert mid[1][1] < wells[6]["first"]
    assert wells[6]["first"] > wells[5]["first"] > wells[4]["first"]

    def ceiling_y(y):
        z = upper["soffit"] + upper["lift"] * (upper["end"] - y) / (
            upper["end"] - upper["start"]
        )
        return 617.1 - 690 * (z - 1.2) / (y - 78.4)

    assert 470 < ceiling_y(wells[6]["first"]) < 495
    assert ceiling_y(wells[6]["last"]) > 545
    assert upper["soffit"] + upper["lift"] == pytest.approx(22.044)
    for label, centre, size, _ in upper["boxes"][1:]:
        top = upper["soffit"] + (upper["lift"] if label == "Upper jamb" else 0)
        assert centre[2] - size[2] / 2 == pytest.approx(5.0)
        assert centre[2] + size[2] / 2 > top
    # The small pair flanks the mezzanine, well outboard of the first
    # three piers. It should never cut through the lower wall again.
    lifts = [
        (name, xyz, size)
        for name, xyz, size, _ in p["boxes"]
        if name.startswith("Mezzanine lift ")
    ]
    caps = [xyz for name, xyz, _ in lifts if name.endswith("cap")]
    assert len(caps) == 2 and caps[0][0] == -caps[1][0]
    for _, (cx, cy, cz), (w, d, h) in lifts:
        assert abs(cx) - w / 2 > 36
        assert upper["edge"] < cy - d / 2 < cy + d / 2 < upper["end"]
        assert cz - h / 2 >= 5 - 1e-6
    assert min(xyz[2] - dims[2] / 2 for _, xyz, dims in lifts) == pytest.approx(5)
    assert p["contacts"] and all(min(dims) > 0 for _, _, dims, _ in p["boxes"])
    spec = mj.MjSpec.from_string("""<mujoco><worldbody>
        <body><freejoint/><geom name="probe" type="sphere" size=".05"
            group="3" contype="0" conaffinity="1"/></body>
        </worldbody></mujoco>""")
    names = bridge.add_obstacles(spec, writer.stage)
    model = spec.compile()
    for i, (pos, dims) in enumerate(p["contacts"]):
        name = f"layout_court_return_{i}"
        assert names[name] == by_name["security_screen"]["id"]
        assert pos[1] + dims[1] / 2 <= p["stop_y"] + 1e-6
        assert model.geom(name).pos == pytest.approx(pos)
        assert model.geom(name).size * 2 == pytest.approx(dims)
    data = mj.MjData(model)

    def contacts(x, y):
        data.qpos[:3] = [x, y, 0.66]
        mj.mj_forward(model, data)
        return {model.geom(i).name for c in data.contact for i in c.geom}

    for side in (-1, 1):
        assert any(
            n.startswith("layout_court_return_") for n in contacts(side * 9, 129.41)
        )
    assert not contacts(0, 129.41)
    assert "layout_security_screen" in contacts(0, p["stop_y"] - 0.02)

    # Exercise actual compiled contacts along the gate lines. The wider
    # negative control must hit the cases despite a clear centre ray.
    review = importlib.import_module("checkpoint_review")
    report = review.sweep(writer.stage, start_y=126.3)
    assert [lane["x"] for lane in report["lanes"]] == pytest.approx(
        t1.SECURITY.gate_centres
    )
    assert all(lane["first"] is None and lane["stop"] for lane in report["lanes"])
    wide = review.sweep(writer.stage, width=0.7)
    assert all(
        lane["first"] and lane["first"]["objects"][0].startswith("layout_gate_")
        for lane in wide["lanes"]
    )


def test_legacy_halls_have_no_synthetic_portal():
    portal = importlib.import_module("court_portal").portal
    assert portal({}) is None
    assert (
        portal({"court_lower": {}, "security_banner": {}, "floor_apron_rear": {}})
        is None
    )


def test_pod_end_heights_interpolate_the_recorded_sections():
    pytest.importorskip("pxr")
    bridge = importlib.import_module("layout_bridge")
    parts = {}
    for i, z in enumerate([0.5, 0.35, 0.3, 0.3, 0.3]):
        parts[f"island_2_pod_plinth_{i}"] = dict(pos=[0, 0, z / 2], size=[1, 1, z / 2])
        parts[f"island_2_pod_panel_{i}"] = {}
    bridge._join_desk_panels(parts)
    assert parts["island_2_pod_plinth_0"]["join_z"] == [1, 0, -0.075]
    assert parts["island_2_pod_panel_1"]["join_z"] == [-1, 0.075, -0.025]
    assert parts["island_2_pod_plinth_1"]["join_z"] == [1, 0.075, -0.025]
    assert "join_z" not in parts["island_2_pod_panel_3"]


def test_f_piers_survive_recording_as_distinct_visible_colliders(tmp_path):
    pytest.importorskip("pxr")
    mujoco = pytest.importorskip("mujoco")
    t1 = importlib.import_module("layouts.xiangan_t1")
    bridge = importlib.import_module("layout_bridge")
    recorder = importlib.import_module("record_world")
    world = importlib.import_module("world")
    h = hall.Hall()
    t1.f_tail_pier(h, t1.F_X + 0.35)
    t1.f_aisle_pier(h, t1.F_X + 0.35)
    _, edge, start, end = t1.ENTRANCE_MEZZANINE
    t1.f_gallery_extension(h, edge, start, end, t1.ENTRANCE_SOFFIT_Z)
    h.box("floor", (0, 0, -0.1), (100, 100, 0.1), "stone_floor", cls="floor")
    writer = world.WorldWriter(
        tmp_path / "F.usdc", 1, {"goodvision:seed": 1, "goodvision:gitCommit": "test"}
    )
    recorder._layout(writer, {"objects": h.objects}, recorder.Looks(writer, None))
    web, _ = bridge.web_layout(writer.stage)
    piers = [p for p in web["parts"] if p["class"] == "column"]
    assert len(piers) == 3
    assert {p["name"] for p in piers} == {
        "f_tail_pier",
        "f_aisle_pier",
        "f_gallery_pier",
    }
    source = {part["name"]: part for part in h.objects}
    spec = mujoco.MjSpec()
    names = bridge.add_obstacles(spec, writer.stage)
    assert names == {"layout_" + p["name"]: p["id"] for p in piers}
    model = spec.compile()
    for pier in piers:
        original = source[pier["name"]]
        assert pier["obstacle"]
        assert pier["pos"] == pytest.approx(original["pos"])
        assert pier["size"] == pytest.approx(original["size"])
        shaft = model.geom("layout_" + pier["name"])
        assert shaft.type == mujoco.mjtGeom.mjGEOM_CYLINDER
        assert shaft.contype[0] == bridge.OBSTACLE_BIT
        assert list(shaft.pos) == pytest.approx(pier["pos"])
        assert list(shaft.size[:2]) == pytest.approx(pier["size"])
