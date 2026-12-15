"""Run discrete workcell experiments. Rebuild after changing solver or presets."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor

from cell import ROOT
from rig import models
from stations import JOBS, base_params
from workcycle import simulate


def check(args):
    i, j, k = args
    title, d = JOBS[i - 1]["presets"][j]
    p = base_params(i) | d
    result = simulate(p | dict(arm=k), False)
    m = result.get("metrics", {})
    print(
        i,
        title,
        k,
        result.get("code") or m.get("reason"),
        m.get("placement_error_mm", "—"),
        flush=True,
    )
    return dict(job=i, case=j, label=title, params=p, **result)


def save(rows, filename="三工位工况对照.csv", js="job_matrix.json"):
    target = ROOT / "outputs" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        fields = [
            "tray_x_mm",
            "span_mm",
            "lift_mm",
            "base_mm",
            "open_mm",
            "force_per_pad_N",
            "pad_mu",
            "mass_g",
            "part_dx_mm",
            "measured_dx_mm",
            "rim_mm",
            "clearance_mm",
            "rate",
            "xy_tolerance_mm",
            "j5_deg",
            "kp_scale",
            "kd_scale",
        ]
        w.writerow(
            [
                "岗位",
                "工况",
                "机型",
                "载具",
                "件数",
                "判定",
                "说明",
                "合格件数",
                "提起 mm",
                "滑移 mm",
                "落位误差 mm",
                "最小关节余量 °",
                "首个异常 s",
                "仿真时长 s",
                "含夹具 kg",
                "额定 kg",
                "工位 X mm",
                "跨距 mm",
                "提升目标 mm",
                "垫高 mm",
                "开口 mm",
                "单指力 N",
                "摩擦系数",
                "工件 g",
                "偏移 mm",
                "补偿 mm",
                "篮壁 mm",
                "单侧端隙 mm",
                "运动倍率",
                "落位容差 mm",
                "PiPER J5 °",
                "Kp 倍率",
                "Kd 倍率",
                "模型假设",
            ]
        )
        for r in rows:
            p = r["params"]
            m = r.get("metrics", {})
            w.writerow(
                [
                    JOBS[r["job"] - 1]["name"],
                    r["label"],
                    models[r["arm"]][0],
                    "子篮" if p["carrier"] else "方壳",
                    p["count"],
                    ("通过" if m.get("passed") else "未通过") if m else "未执行",
                    m.get("reason", r.get("blocked")),
                    r.get("completed"),
                    m.get("held_peak_mm"),
                    m.get("slip_mm"),
                    m.get("placement_error_mm"),
                    m.get("joint_margin_deg"),
                    r["events"][0][0] if r.get("events") else "",
                    r.get("duration"),
                    r["total_kg"],
                    r["rated_kg"],
                    *[
                        ""
                        if (k == "j5_deg" and r["arm"] != "piper")
                        or (r["job"] == 1 and k in ["rim_mm", "clearance_mm"])
                        else p[k]
                        for k in fields
                    ],
                    "合成工位。每格一次。未标定。"
                    "CS612 近似 CS612F。未验证 F 版腕部惯量、"
                    "六维力传感器及实际力控性能。",
                ]
            )
    (ROOT / "outputs" / js).write_text(
        json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    cases = [
        (i, j, k)
        for i, s in enumerate(JOBS, 1)
        for j in range(len(s["presets"]))
        for k in models
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        save(list(pool.map(check, cases)))
