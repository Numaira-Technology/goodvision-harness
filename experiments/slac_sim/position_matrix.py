"""Recompute the fixed-distance samples shown beside the station presets."""

from concurrent.futures import ProcessPoolExecutor

from job_matrix import save
from rig import models
from stations import base_params
from workcycle import simulate

GRID = [250, 300, 350, 400, 450, 500, 650, 800, 850, 875, 900, 925, 950, 1000, 1100]


def evaluate(task):
    job, x, k = task
    p = base_params(job) | dict(tray_x_mm=x)
    r = simulate(p | dict(arm=k), False)
    print(job, x, k, r.get("code") or r["metrics"]["reason"], flush=True)
    return dict(job=job, case=x, label=f"工位 X = {x} mm", params=p, **r)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(
            pool.map(
                evaluate, [(j, x, k) for j in (1, 2, 3) for x in GRID for k in models]
            )
        )
    save(rows, filename="三工位距离测试.csv", js="position_matrix.json")
