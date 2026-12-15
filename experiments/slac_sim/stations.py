"""Synthetic Slac fixtures. All lengths in mm until converted to MJCF metres."""

import math

from cell import STAGES, config, validate

LIMITS = {
    "tray_x_mm": (245, 1100, 5),
    "span_mm": (180, 520, 10),
    "lift_mm": (35, 180, 1),
    "base_mm": (0, 250, 5),
    "open_mm": (40, 70, 1),
    "force_per_pad_N": (0.5, 10, 0.1),
    "pad_mu": (0.04, 1, 0.01),
    "mass_g": (40, 12000, 5),
    "part_dx_mm": (-12, 12, 0.5),
    "measured_dx_mm": (-12, 12, 0.5),
    "j5_deg": (35, 75, 0.1),
    "kp_scale": (0.5, 1.5, 0.05),
    "kd_scale": (0.5, 1.5, 0.05),
    "count": (1, 3, 1),
    "carrier": (0, 1, 1),
    "rim_mm": (20, 105, 1),
    "clearance_mm": (1, 24, 0.5),
    "xy_tolerance_mm": (0.5, 12, 0.5),
    "job": (1, 3, 1),
    "rate": (0.5, 1.6, 0.05),
}
C = config() | dict(
    job=1,
    count=1,
    carrier=0,
    tray_x_mm=300,
    span_mm=240,
    kp_scale=1,
    kd_scale=1,
    j5_deg=69.9,
    rim_mm=54,
    clearance_mm=9,
    rate=1,
)
NOMINAL = dict(piper=1.5, elite=6, jaka=5, aubo=7, cs612=12)
JOBS = [
    dict(
        name="目检放料",
        a="分格盘",
        b="目检入口",
        defaults={},
        desc="从分格盘逐件上料。连取 1-3 件可检查掉件和落位。",
        presets=[
            ("单件基准", {}),
            ("连续两件", dict(count=2)),
            ("连续三件", dict(count=3)),
            ("夹力 0.7 N", dict(force_per_pad_N=0.7)),
            ("低摩擦", dict(pad_mu=0.08)),
            ("来料偏 8 mm", dict(part_dx_mm=8)),
            ("补偿 8 mm", dict(part_dx_mm=8, measured_dx_mm=8)),
            ("远端取料", dict(tray_x_mm=800)),
        ],
    ),
    dict(
        name="清洗机接料",
        a="母篮出口",
        b="接料拖板",
        defaults=dict(tray_x_mm=330, lift_mm=100, rim_mm=58, clearance_mm=10),
        desc="把母篮中的单壳或子篮移到拖板。调节提升高度检查干涉。",
        presets=[
            ("单壳出篮", {}),
            ("低摩擦出篮", dict(pad_mu=0.08)),
            ("提起不足", dict(lift_mm=40)),
            ("高篮壁", dict(rim_mm=90)),
            ("带柄子篮", dict(carrier=1, mass_g=400, force_per_pad_N=8)),
            ("1.6 kg 子篮", dict(carrier=1, mass_g=1600, force_per_pad_N=10)),
            ("远端出篮", dict(tray_x_mm=850)),
        ],
    ),
    dict(
        name="清洗机放料",
        a="周转车",
        b="清洗母篮",
        defaults=dict(tray_x_mm=320, rim_mm=52, clearance_mm=6, lift_mm=95),
        desc="周转车停靠后向母篮装料。调整停车偏差和篮口间隙观察碰撞与落位。",
        presets=[
            ("对正入篮", {}),
            ("停车偏 8 mm", dict(part_dx_mm=8)),
            ("补偿 8 mm", dict(part_dx_mm=8, measured_dx_mm=8)),
            ("放宽篮口", dict(part_dx_mm=8, clearance_mm=14)),
            ("入篮太低", dict(lift_mm=40)),
            ("带柄子篮", dict(carrier=1, mass_g=400, force_per_pad_N=8)),
            ("远端入篮", dict(tray_x_mm=1000)),
        ],
    ),
]
RETURN = 1.4
PITCH = 132


def base_params(job):
    return {k: C[k] for k in LIMITS} | JOBS[job - 1]["defaults"] | dict(job=job)


def parameters(body):
    if not isinstance(body, dict) or body.keys() - LIMITS.keys():
        raise ValueError("有未知参数")
    for n, v in body.items():
        lo, hi, _ = LIMITS[n]
        if type(v) not in (float, int) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"{n} 超出范围 {lo}-{hi}")
        if n in ("job", "carrier", "count") and type(v) is not int:
            raise ValueError("工位、件数和载具需使用整数")
    job = body.get("job", 1)
    c = C | base_params(job) | body
    if (job != 1 and c["count"] != 1) or (job == 1 and c["carrier"]):
        raise ValueError("当前工位不支持这种载具或件数")
    c["pick_mm"] = [c["tray_x_mm"], -c["span_mm"] / 2]
    c["drop_mm"] = [c["tray_x_mm"], c["span_mm"] / 2]
    validate(c)
    return c


def slots(c):
    n = c["count"]
    return [PITCH * (i - (n - 1) / 2) for i in range(n)]


def part_name(i):
    return "shell" if i == 0 else "shell" + str(i)


def plate(key, i):
    return key if not i else key + str(i)


def load_dims(c):
    return [124, 88, 100] if c["carrier"] else c["shell_mm"]


def components(c):
    # Centres measured from the midpoint of the 100-mm high outer envelope.
    if c["carrier"]:
        return [
            ("tub", [0, 0, -28], [124, 88, 44]),
            ("block", [0, 0, 22], [52, 36, 56]),
        ]
    return [("shell", [0, 0, 0], c["shell_mm"])]


def layout(c):
    # Return the same solid boxes to renderer, planner and physics.
    job = c["job"]
    b = []

    def box(name, xyz, dims):
        b.append((name, [v / 1000 for v in xyz], [v / 1000 for v in dims]))

    X, Y, _ = load_dims(c)
    far = c["tray_x_mm"] + slots(c)[-1] + 136
    width = max(680, c["span_mm"] + 250)
    box("table", [(far - 200) / 2, 0, -31], [far + 200, width, 40])
    h = c["base_mm"]
    box("riser", [0, 0, (h - 11) / 2], [140, 140, h + 11])
    for i, off in enumerate(slots(c)):
        for side in ("tray", "target"):
            source = side == "tray"
            x, y = c["pick_mm" if source else "drop_mm"]
            x += off
            if job == 3 and source:
                x += c["part_dx_mm"]
            key = plate(side, i)
            basket = (job == 2 and source) or (job == 3 and not source)
            if basket:
                gap = c["clearance_mm"]
                depth = c["rim_mm"]
                ygap = 12
                ax = X + 2 * gap
                by = Y + 2 * ygap
                box(key, [x, y, -5.5], [ax + 12, by + 12, 11])
                for sign, tag in [(-1, "a"), (1, "b")]:
                    box(
                        "basket_x" + tag,
                        [x + sign * (ax / 2 + 3), y, depth / 2],
                        [6, by + 12, depth],
                    )
                    box(
                        "basket_y" + tag,
                        [x, y + sign * (by / 2 + 3), depth / 2],
                        [ax, 6, depth],
                    )
            elif job == 2:
                box(key, [x, y, -5.5], [X + 72, Y + 68, 11])
                for s in (-1, 1):
                    box(
                        "pallet" + str(s), [x + s * (X / 2 + 27), y, 6], [7, Y + 68, 12]
                    )
            elif job == 3:
                box(key, [x, y, -5.5], [X + 72, Y + 64, 11])
                box("cart_rail", [x, y - Y / 2 - 25, 11], [X + 72, 8, 22])
                for s in (-1, 1):
                    box(
                        "cart_post" + str(s),
                        [x + s * (X / 2 + 23), y, 8],
                        [7, Y + 40, 16],
                    )
            else:
                box(
                    key,
                    [x, y, -5.5],
                    [min(130, X + 56) if c["count"] > 1 else X + 56, Y + 64, 11],
                )
                for sign, tag in [(-1, "a"), (1, "b")]:
                    box(
                        key + "_x" + tag,
                        [x + sign * (X / 2 + 17), y, 6],
                        [6, Y + 40, 12],
                    )
                    box(
                        key + "_y" + tag,
                        [x, y + sign * (Y / 2 + 23), 6],
                        [X + 32, 6, 12],
                    )
    return b


def timeline(c):
    states = []
    t = 0
    stage_titles = [
        {},
        {1: "探入母篮", 3: "提出母篮", 5: "放到拖板"},
        {1: "下探取料", 4: "移向母篮", 5: "插入母篮", 7: "退出母篮"},
    ][c["job"] - 1]
    for i in range(c["count"]):
        if i:
            t += RETURN
            states.append(["空爪返回", round(t / c["rate"], 5)])
        for j, (name, dt) in enumerate(STAGES):
            t += dt
            states.append([stage_titles.get(j, name), round(t / c["rate"], 5)])
    return states


def describe(c):
    return dict(
        fixtures=layout(c),
        components=components(c),
        states=timeline(c),
        slots=slots(c),
        initial=[
            [c["pick_mm"][0] + dx + c["part_dx_mm"], c["pick_mm"][1], 50]
            for dx in slots(c)
        ],
    )
