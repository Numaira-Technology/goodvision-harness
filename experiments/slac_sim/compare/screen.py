"""Compare the commanded trajectory at 40 Hz. Kinematics only, no part dynamics."""

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

if __package__:
    from .source import extract, fp, here, models, verify
else:
    from source import extract, fp, here, models, verify

sys.path.insert(0, str(here.parent))
from cell import HZ, STAGES, TCP, config, fixture, validate, vec

DOWN = np.diag([-1.0, 1.0, -1.0])
SEEDS = dict(
    piper=[-0.38, 2, -1, 0, 0.8, -0.38],
    jaka=[0, 1.6, -2.5, 2.47, 1.57, 0],
    aubo=[-2.7, -0.8, -2.4, -1.6, 1.57, 0],
    cs612=[-0.5, -2.0, 2.6, -2.0, -1.57, 0],
    elite=[-0.5, -2.0, 2.6, -2.0, -1.57, 0],
)


def path(c):
    if c.get("count", 1) == 1:
        return single_path(c)
    from stations import RETURN, slots

    out = []
    for off in slots(c):
        case = dict(c)
        for key in ("pick_mm", "drop_mm"):
            case[key] = [c[key][0] + off, c[key][1]]
        pts = single_path(case)
        if out:
            start = out[-1][1]
            for u in np.linspace(0, 1, round(HZ * RETURN) + 1)[1:]:
                out.append(
                    (
                        "空爪返回",
                        start + (pts[0][1] - start) * u**3 * (10 + u * (-15 + 6 * u)),
                    )
                )
            pts = pts[1:]
        out.extend(pts)
    return out


def single_path(c):
    z = (c["shell_mm"][2] - c["grip_below_rim_mm"]) / 1000
    p = np.r_[c["pick_mm"], 0.0] / 1000
    p[0] += c["measured_dx_mm"] / 1000
    q = np.r_[c["drop_mm"], 0.0] / 1000
    p[2] = z
    q[2] = z + c["goal_gap_mm"] / 1000
    u = p.copy()
    u[2] += c["lift_mm"] / 1000
    v = q.copy()
    v[2] = u[2]
    last = u
    points = []
    for n, ((label, dur), tgt) in enumerate(
        zip(STAGES, [u, p, p, u, v, q, q, v, v], strict=True)
    ):
        for a in np.linspace(0, 1, round(HZ * dur) + 1)[int(n > 0) :]:
            s = a**3 * (10 + a * (-15 + 6 * a))
            points.append((label, last + s * (tgt - last)))
        last = tgt
    return points


def build(k, arm, c):
    add = ET.SubElement
    tree = ET.Element("mujoco", model=k)
    add(tree, "compiler", angle="radian", meshdir=str(fp(k)))
    assets = add(tree, "asset")
    w = add(tree, "worldbody")
    for name, xyz, size in fixture(c):
        add(
            w, "geom", name=name, type="box", size=vec(np.array(size) / 2), pos=vec(xyz)
        )
    b = add(w, "body", name="base", pos=vec([0, 0, c["base_mm"] / 1000]))
    for i, mesh in enumerate(arm["files"]):
        if i:
            xyz, rpy, axis, lo, hi, _ = arm["joints"][i - 1]
            b = add(
                b,
                "body",
                name=f"L{i}",
                pos=vec(xyz),
                quat=vec(R.from_euler("xyz", rpy).as_quat(scalar_first=True)),
            )
            add(b, "joint", type="hinge", axis=vec(axis), range=vec([lo, hi]))
        add(assets, "mesh", name="mesh" + str(i), file=mesh)
        add(b, "geom", type="mesh", name="arm" + str(i), mesh="mesh" + str(i))
    add(b, "site", name="tcp", pos=vec([0, 0, TCP]), size="0.001")
    cons = add(tree, "contact")
    # Treat the fixed base and first rotating casting as adjacent on all arms.
    add(cons, "exclude", body1="base", body2="L1")
    if k == "piper":
        for a, b in [("base", "L2"), ("L3", "L5")]:
            add(cons, "exclude", body1=a, body2=b)
    return mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def screen(k, c, alt=False, *, arm=None, precise=False):
    if arm is None:
        arm = extract(k)
    if k == "piper" and alt:
        arm["joints"][4][3:5] = [-np.deg2rad(75), np.deg2rad(75)]
    m = build(k, arm, c)
    d = mj.MjData(m)
    bounds = m.jnt_range.T
    vmax = np.array([v[-1] for v in arm["joints"]])
    points = path(c)
    geo = [m.geom(i).name for i in range(m.ngeom)]
    A = np.zeros((3, 6))
    B = np.zeros((3, 6))

    def fk(q):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        return d.site_xpos[0], d.site_xmat[0].reshape(3, 3)

    def err(q, pos):
        x, rot = fk(q)
        return np.r_[x - pos, 0.15 * R.from_matrix(rot @ DOWN.T).as_rotvec()]

    def jac():
        mj.mj_jacSite(m, d, A, B, 0)
        return np.vstack((A, 0.15 * B))

    def refine(q, pos):
        for _ in range(9):
            f = err(q, pos)
            if np.linalg.norm(f) < 1e-8:
                break
            dq = np.linalg.lstsq(jac(), -f, rcond=1e-7)[0]
            q = np.clip(q + np.clip(dq, -0.18, 0.18), *bounds)
        return q

    def follow(q):
        poses = []
        contact = set()
        qs = []
        errors = []
        for idx, (label, p) in enumerate(points):
            q = refine(q, p)
            f = err(q, p)
            e = np.linalg.norm(f[:3]) * 1000
            if e > 0.25 or np.linalg.norm(f[3:]) > 0.15 * np.deg2rad(0.25):
                return dict(ok=False, reason=label + "未解出", count=idx)
            errors.append(e)
            qs.append(q)
            for con in d.contact:
                if con.dist < -0.00001:
                    contact.add(" / ".join(geo[j] for j in con.geom))
            if not precise:
                poses.append(np.c_[d.xpos[1:], d.xquat[1:]].round(7).tolist())
        qs = np.array(qs)
        speeds = np.abs(np.diff(qs, axis=0)) * HZ * c.get("rate", 1) / vmax
        space = np.rad2deg(np.minimum(qs - bounds[0], bounds[1] - qs))
        margin = float(np.min(space))
        ratio = float(speeds.max())
        return dict(
            ok=not contact and ratio <= 1,
            reason="疑似干涉" if contact else "速度超限" if ratio > 1 else "轨迹可达",
            count=len(qs),
            contact=sorted(contact),
            margin=round(margin, 2),
            nearest=int(space.min(axis=0).argmin() + 1),
            usage=round(ratio * 100, 2),
            fastest=int(speeds.max(axis=0).argmax() + 1),
            residual_mm=round(float(max(errors)), 6),
            poses=poses,
            q=qs if precise else np.rad2deg(qs).round(3).tolist(),
        )

    rng = np.random.default_rng(125)
    candidates = []
    starts = []
    seeds = [
        np.clip(SEEDS[k], *bounds),
        *[
            rng.uniform(np.maximum(bounds[0], -3.14), np.minimum(bounds[1], 3.14))
            for _ in range(14)
        ],
    ]
    for seed in seeds:
        start = least_squares(
            err, seed, args=(points[0][1],), bounds=bounds, gtol=1e-10, max_nfev=65
        )
        if np.linalg.norm(start.fun) > 0.00025:
            continue
        q = start.x.copy()
        # Canonicalize extra full revolutions where the range permits.
        for i in range(6):
            alt = (q[i] + np.pi) % (2 * np.pi) - np.pi
            if bounds[0, i] <= alt <= bounds[1, i]:
                q[i] = alt
        if any(np.max(abs(z - q)) < 0.005 for z in starts):
            continue
        starts.append(q.copy())
        result = follow(q)
        candidates.append(result)
        if result["ok"]:
            return result
    return max(
        candidates,
        key=lambda r: (r["count"], -len(r.get("contact", []))),
        default=dict(ok=False, count=0, reason="起始未解出"),
    )


def generate(c, standard=True):
    verify()
    validate(c)
    parts = [("基准工位", c)]
    if standard:
        parts += [
            ("去掉垫高", c | {"base_mm": 0}),
            ("提起 100 mm", c | {"lift_mm": 100}),
            ("两盘外移 160 mm", c | {"pick_mm": [460, -120], "drop_mm": [460, 120]}),
        ]
    output = []
    for name, case in parts:
        steps = path(case)
        tests = {}
        for k in models:
            r = screen(k, case)
            print(
                name,
                k,
                {x: v for x, v in r.items() if x not in ("poses", "q")},
                flush=True,
            )
            tests[k] = r
        tests["p75"] = screen("piper", case, True)
        output.append(
            dict(
                name=name,
                settings=case,
                labels=[v[0] for v in steps],
                xyz=[p.round(7).tolist() for _, p in steps],
                fixture=list(fixture(case)),
                models=tests,
            )
        )
    return dict(tcp=TCP, hz=HZ, models={k: extract(k) for k in models}, cases=output)


def save(results, dest):
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "runs.json").write_text(
        json.dumps(results, ensure_ascii=False, separators=(",", ":"))
    )
    with (dest / "results.csv").open("w", encoding="utf-8-sig") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "场景",
                "机型",
                "运动学筛查",
                "完成采样点",
                "总采样点",
                "最小余量 °",
                "最近关节",
                "最大速度占比 %",
                "最快关节",
                "疑似干涉",
                "模型来源",
            ]
        )
        for item in results["cases"]:
            for k, r in item["models"].items():
                a = (
                    results["models"][k]
                    if k != "p75"
                    else dict(
                        name="PiPER 仅改 J5 至 ±75°",
                        url="https://global.agilex.ai/products/piper",
                    )
                )
                w.writerow(
                    [
                        item["name"],
                        a["name"],
                        r["reason"],
                        r["count"],
                        len(item["xyz"]),
                        r.get("margin"),
                        r.get("nearest"),
                        r.get("usage"),
                        r.get("fastest"),
                        "、".join(r.get("contact", [])),
                        a["url"],
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", type=Path)
    parser.add_argument("--out", type=Path, default=here / "results")
    args = parser.parse_args()
    c = config(args.station) if args.station else config()
    save(generate(c, args.station is None), args.out)
