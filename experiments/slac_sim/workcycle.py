"""Step one unbroken simulation, including returns between independent workpieces."""

import math
import time
from functools import lru_cache

import mujoco as mj
import numpy as np
from cell import DT, ENDS, HZ, TOTAL, within
from physics import make_model
from rig import PlanningError, arm_for, commands, models
from stations import (
    NOMINAL,
    RETURN,
    describe,
    layout,
    parameters,
    part_name,
    plate,
    slots,
)

BODIES = [
    "base_link",
    *[f"link{x}" for x in range(1, 7)],
    "gripper_base",
    "link7",
    "link8",
]


def name(n):
    if n.startswith("basket"):
        return "母篮" + ("端壁" if "_x" in n else "侧壁")
    if n.startswith("shell"):
        return "工件"
    if n.startswith("cart"):
        return "周转车护栏"
    if n.startswith("pallet"):
        return "拖板挡边"
    if n.startswith("target"):
        return "目标位边框"
    if n.startswith("tray"):
        return "取料位边框"
    if n.startswith(("pad", "back", "gripper")):
        return "夹爪"
    return dict(table="台面", riser="底座").get(n, n)


@lru_cache(maxsize=140)
def plan_cached(key, arm):
    return commands(parameters(dict(key)) | dict(arm=arm))


def plan(c):
    # The arm planner has no moving bodies. Payload, grip friction, and actual
    # incoming offset (except when the whole cart shifts) do not affect IK.
    from stations import LIMITS

    omit = {"mass_g", "pad_mu", "kp_scale", "kd_scale", "xy_tolerance_mm"}
    if c["job"] != 3:
        omit.add("part_dx_mm")
    return plan_cached(tuple((k, c[k]) for k in LIMITS if k not in omit), c["arm"])


def cycle(c, cmd, trace):
    model = make_model(c)
    d = mj.MjData(model)
    d.qpos[:8] = cmd[0]
    d.ctrl[:] = cmd[0]
    mj.mj_forward(model, d)
    offsets = slots(c)
    n = len(offsets)
    objnames = [part_name(i) for i in range(n)]
    ids = [model.body(k).id for k in BODIES + objnames]
    moveids = ids[len(BODIES) :]
    geo = [model.geom(i).name for i in range(model.ngeom)]
    owners = {g: i for i, s in enumerate(objnames) for g in (s, s + "_grip")}
    robot = {g for g in geo if g.startswith(("link", "pad", "back", "gripper", "base"))}
    tool = d.body("gripper_base")
    origin_z = c["shell_mm"][2] / 2
    goals = [np.array([c["drop_mm"][0] + dx, c["drop_mm"][1]]) for dx in offsets]
    vmax = np.array([*[j[-1] for j in arm_for(c)["joints"]], 1, 1])
    force = np.empty(6)
    results = []
    frames = []
    dt = DT
    rate = c["rate"]
    period = TOTAL + RETURN
    duration = ((n - 1) * period + TOTAL) / rate
    mainsteps = round(duration / dt)
    cmd_t = np.minimum(np.arange(mainsteps + 1) * (dt * rate * HZ), len(cmd) - 1)
    lo = cmd_t.astype(int)
    targets = cmd[lo] + (cmd_t - lo)[:, None] * (
        cmd[np.minimum(lo + 1, len(cmd) - 1)] - cmd[lo]
    )
    events = []
    seen = set()

    def event(s, t, i):
        if (s, i) not in seen:
            seen.add((s, i))
            events.append([round(t, 3), i + 1, s])

    gripstages = []
    for _ in range(n):
        gripstages.append(
            dict(
                ref=None,
                missing=0,
                lost=False,
                peak=0,
                held=0,
                low=math.inf,
                contact=0,
                samples=0,
                stable=True,
                released=True,
                margin=math.inf,
                speed=0,
                normal=0,
                hits=set(),
                slip=0,
            )
        )
    limlo = model.jnt_range[:6, 0]
    limhi = model.jnt_range[:6, 1]
    for step, u in enumerate(targets):
        t = step * dt
        clock = round(t * rate, 7)
        i = min(n - 1, int(clock / period))
        local = round(clock - period * i, 6)
        a = gripstages[i]
        d.ctrl[:] = u
        sample = trace and (step % 20 == 0 or step == mainsteps)
        if sample:
            angles = np.rad2deg(d.qpos[:6]).round(3).tolist()
        mj.mj_step(model, d)
        if not np.isfinite(d.qpos).all() or abs(d.time - (t + dt)) > 1e-5:
            raise RuntimeError("接触解算异常。未生成结果")
        grip = set()
        normal = 0
        on = [False] * n
        for j, con in enumerate(d.contact):
            x, y = map(geo.__getitem__, con.geom)
            if x not in owners and y in owners:
                x, y = y, x
            if x in owners:
                w = owners[x]
                if y.startswith("pad") and w == i:
                    grip.add(y)
                    mj.mj_contactForce(model, d, j, force)
                    normal += force[0]
                    continue
                if y == plate("tray", w):
                    continue
                if y == plate("target", w):
                    on[w] = True
                    continue
                # A gripper striking an inactive part invalidates both that
                # part and the active transfer. Part/part impacts affect both.
                affected = {w}
                if y in owners:
                    affected.add(owners[y])
                elif y in robot:
                    affected.add(i)
            elif x in robot or y in robot:
                affected = {i}
            else:
                continue
            what = name(x) + "碰" + name(y)
            for collision_at in affected:
                gripstages[collision_at]["hits"].add(what)
                event(what, t, collision_at)
        pos = d.xpos[moveids[i]] * 1000
        z = pos[2] - origin_z
        if ENDS[3] <= local <= ENDS[4]:
            a["low"] = min(a["low"], z)
            a["contact"] += int(len(grip) == 2)
            a["samples"] += 1
        slip = None
        if ENDS[2] <= local <= ENDS[5]:
            if len(grip) == 2:
                if not a["lost"]:
                    rel = tool.xmat.reshape(3, 3).T @ (d.xpos[moveids[i]] - tool.xpos)
                    if a["ref"] is None:
                        a["ref"] = rel.copy()
                    delta = (rel - a["ref"]) * 1000
                    slip = math.hypot(delta[0], delta[2])
                    a["slip"] = max(a["slip"], slip)
                    if slip > 2:
                        event("滑移超 2 mm", t, i)
                    if local <= ENDS[4]:
                        a["held"] = max(a["held"], z)
                a["missing"] = 0
            elif a["ref"] is not None:
                a["missing"] += 1
                if a["missing"] * dt >= 0.01:
                    a["lost"] = True
                    event("失去双指夹持", t, i)
        a["normal"] = max(a["normal"], normal)
        a["peak"] = max(z, a["peak"])
        a["margin"] = min(
            a["margin"], (limhi - d.qpos[:6]).min(), (d.qpos[:6] - limlo).min()
        )
        a["speed"] = max(a["speed"], (np.abs(d.qvel[:8]) / vmax).max())
        for h in range(i + 1):
            if clock - h * period < (TOTAL - 0.25 * rate) - 0.000001:
                continue
            obj = gripstages[h]
            pp = d.xpos[moveids[h]] * 1000
            err = math.hypot(*(pp[:2] - goals[h]))
            angle = math.degrees(2 * math.acos(min(abs(d.xquat[moveids[h], 0]), 1)))
            v = d.qvel[8 + 6 * h : 14 + 6 * h]
            free = bool(on[h] and (i != h or not grip))
            obj["released"] &= free
            obj["stable"] &= bool(
                free
                and within(c, err, pp[2] - origin_z, angle)
                and np.linalg.norm(v[:3]) < 0.005
                and np.linalg.norm(v[3:]) < 0.1
            )
            obj["err"] = err
            obj["angle"] = angle
        if sample:
            frames.append(
                [
                    round(t, 3),
                    round(float(z), 3),
                    round(float(normal), 3),
                    len(grip),
                    np.c_[d.xpos[ids], d.xquat[ids]].round(7).tolist(),
                    d.site("tcp").xpos.round(6).tolist(),
                    angles,
                    slip,
                    i,
                ]
            )
    for a in gripstages:
        bad = sorted(a["hits"])
        lifted = bool(a["held"] >= c["lift_mm"] * 0.9)
        state = (
            "未夹住"
            if a["ref"] is None
            else ("中途脱落" if lifted else "滑脱")
            if a["lost"]
            else "明显滑移"
            if a["slip"] > 2
            else "未明显滑移"
        )
        if state != "未明显滑移":
            bad.append(state)
        if not lifted:
            bad.append("未充分提起")
        hold = a["contact"] / max(1, a["samples"])
        if a["low"] < c["lift_mm"] * 0.8 or hold < 0.99:
            bad.append("横移失稳")
        if not a["stable"]:
            bad.append("落位超差" if a["released"] else "未稳定落位")
        if a["margin"] < 0:
            bad.append("关节超限")
        if a["speed"] > 1:
            bad.append("速度超限")
        result = dict(
            passed=not bad,
            reason="、".join(bad) or "通过",
            lift_mm=a["peak"],
            lifted=lifted,
            held_peak_mm=a["held"],
            slipped=state in ("滑脱", "中途脱落", "明显滑移"),
            slip_state=state,
            slip_mm=a["slip"] if a["ref"] is not None else None,
            released_on_target=a["released"],
            placed=a["stable"],
            placement_error_mm=a["err"] if a["released"] else None,
            carry_min_mm=a["low"],
            contact_ratio=hold,
            xy_mm=a["err"],
            angle_deg=a["angle"],
            peak_pair_N=a["normal"],
            joint_margin_deg=math.degrees(a["margin"]),
            velocity_pct=a["speed"] * 100,
            collisions=sorted(a["hits"]),
        )
        results.append(
            {
                k: round(float(v), 4) if isinstance(v, (np.floating, float)) else v
                for k, v in result.items()
            }
        )
    return dict(
        metrics=summarize(results),
        frames=frames,
        items=results,
        events=sorted(events),
        completed=sum(int(r["passed"]) for r in results),
        duration=round(duration, 3),
    )


def summarize(results):
    """Preserve the worst measurement even if a different item failed first."""
    # Use conservative extrema across all transfers.
    summary = next((r for r in results if not r["passed"]), results[0]).copy()
    if len(results) > 1:
        summary["slipped"] = any(r["slipped"] for r in results)
        for key in ("angle_deg", "velocity_pct", "peak_pair_N", "xy_mm"):
            summary[key] = max(r[key] for r in results)
        summary["carry_min_mm"] = min(r["carry_min_mm"] for r in results)
        summary["lift_mm"] = min(r["lift_mm"] for r in results)
        if summary["slipped"]:
            summary["slip_state"] = next(
                r["slip_state"] for r in results if r["slipped"]
            )
        failed = [
            f"第{i + 1}件" + r["reason"]
            for i, r in enumerate(results)
            if not r["passed"]
        ]
        summary["reason"] = "。".join(failed) or "全部通过"
        for k in ("contact_ratio", "joint_margin_deg", "held_peak_mm"):
            summary[k] = min(r[k] for r in results)
        for k in ("lifted", "placed", "released_on_target"):
            summary[k] = all(r[k] for r in results)
        summary["slip_mm"] = max(
            (r["slip_mm"] for r in results if r["slip_mm"] is not None), default=None
        )
        summary["placement_error_mm"] = (
            max(r["xy_mm"] for r in results) if summary["released_on_target"] else None
        )
        summary["collisions"] = sorted({v for r in results for v in r["collisions"]})
    return summary


def simulate(body, trace=True):
    start = time.monotonic()
    k = body.get("arm", "piper")
    if not isinstance(k, str) or k not in models:
        raise ValueError("未识别的机械臂")
    c = parameters({n: v for n, v in body.items() if n != "arm"}) | dict(arm=k)
    total = c["mass_g"] / 1000 + 0.5
    out = dict(arm=k, total_kg=total, rated_kg=NOMINAL[k])
    if trace:
        out.update(describe(c))
    # MuJoCo skips static-static collision pairs. Check actual box extents
    # here, including the pedestal when its top is flush with the trays.
    fixtures = layout(c)
    _, center, size = next(box for box in fixtures if box[0] == "riser")
    for label, pos, dims in fixtures:
        if label not in ("table", "riser") and all(
            abs(a - b) < (u + v) / 2 - 1e-9
            for a, b, u, v in zip(center, pos, size, dims, strict=True)
        ):
            return out | dict(
                blocked="料盘与底座垫块重叠。向外移动工位或增大取放间距。",
                code="初始干涉",
            )
    if c["mass_g"] + 500 > NOMINAL[k] * 1000:
        return out | dict(
            blocked=f"载荷初筛未通过。夹具 0.50 kg 加工件共 {total:g} kg。"
            f"超过额定 {NOMINAL[k]} kg",
            code="超额定负载",
        )
    if c["job"] == 2 and abs(c["part_dx_mm"]) >= c["clearance_mm"]:
        return out | dict(
            blocked="工件初始位置已触及或穿过母篮端壁。减小来料偏移或增大篮口间隙。",
            code="初始干涉",
        )
    try:
        cmd = plan(c)
    except PlanningError as e:
        return out | dict(
            blocked=str(e),
            code="规划干涉"
            if "干涉" in str(e)
            else "速度超限"
            if "速度" in str(e)
            else "轨迹无解",
        )
    return out | cycle(c, cmd, trace) | dict(seconds=round(time.monotonic() - start, 2))
