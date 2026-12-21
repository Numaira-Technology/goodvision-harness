"""5 x 9 sweep: pad friction x grip force per finger, station 1 (目检放料), PR #150 physics.

    .venv/bin/python sweep_grip.py            -> outputs/grip_sweep_job1.csv
"""

import argparse
import csv
from pathlib import Path

import mujoco as mj
from view_grasp import soft_pads
from workcycle import simulate

MUS = [(0.5, "干"), (0.25, "湿"), (0.2, "带油"), (0.1, "带油"), (0.08, "带油")]
FORCES = [2, 3, 4, 5, 6, 7, 8, 9, 10]
FIELDS = [
    "表面", "pad_mu", "force_per_pad_N", "passed", "reason", "slipped", "slip_mm",
    "lift_mm", "placement_error_mm", "peak_pair_N", "contact_ratio",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", type=int, default=1)
    p.add_argument("--mass", type=float, default=100)
    p.add_argument("--arm", default="piper")
    p.add_argument("--pad-ms", type=float, default=0, help="软指垫接触时间常数 ms（刚性 3）")
    p.add_argument("--pad-depth", type=float, default=0, help="软指垫可压缩深度 mm（刚性 1）")
    p.add_argument("--mus", help="自定义 μ 列表，如 'PU干:0.8,PU湿:0.4'")
    p.add_argument("--forces", help="自定义每指夹力列表，如 '1,1.5,2,3'")
    a = p.parse_args()
    mus = MUS
    if a.mus:
        mus = [(float(v), k) for k, v in (x.split(":") for x in a.mus.split(","))]
    forces = [float(x) for x in a.forces.split(",")] if a.forces else FORCES
    orig = mj.MjModel.from_xml_string
    if a.pad_ms or a.pad_depth:
        patch = soft_pads(a.pad_ms, a.pad_depth)
        mj.MjModel.from_xml_string = lambda x, *r, **k: orig(patch(x), *r, **k)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    tag = f"_soft{a.pad_ms or 3:g}ms{a.pad_depth or 1:g}mm" if (a.pad_ms or a.pad_depth) else ""
    tag += "_custom" if a.mus else ""
    path = out / f"grip_sweep_job{a.job}_{a.arm}_{a.mass:g}g{tag}.csv"
    rows = []
    for mu, label in mus:
        for f in forces:
            r = simulate(
                dict(arm=a.arm, job=a.job, pad_mu=mu, force_per_pad_N=float(f), mass_g=a.mass),
                trace=False,
            )
            m = r.get("metrics") or {}
            row = {
                "表面": label,
                "pad_mu": mu,
                "force_per_pad_N": f,
                "passed": m.get("passed", False),
                "reason": m.get("reason") or r.get("blocked") or r.get("code"),
                **{k: m.get(k) for k in FIELDS[5:]},
            }
            rows.append(row)
            print(
                f"mu={mu:<5} F={f:>2}N  {'通过' if row['passed'] else '未通过'}  "
                f"{row['reason']}  slip={row['slip_mm']}  lift={row['lift_mm']}",
                flush=True,
            )
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("saved", path.resolve())


if __name__ == "__main__":
    main()
