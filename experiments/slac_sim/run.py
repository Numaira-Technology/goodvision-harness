"""Batch experiments, simulation-only trajectory exchange and paired trial import."""

import argparse
import csv
import itertools
import json
from pathlib import Path

from cell import ENDS, HZ, NAMES, ROOT, STAGES, config, fixture, plan, validate
from physics import run


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )


def table(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "station.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Reference contrasts and factorial grid for the demo cell",
    )
    parser.add_argument("--trials", type=Path, help="Bench records per trials.csv")
    a = parser.parse_args()
    c = config(a.config)
    validate(c)
    dest = a.out
    dest.mkdir(exist_ok=True, parents=True)
    paths = {}
    results = {}
    clips = []

    def evaluate(changes, tag=None):
        cfg = dict(c, **changes)
        key = json.dumps(cfg, sort_keys=True)
        group = (cfg["base_mm"], cfg["measured_dx_mm"])
        if group not in paths:
            try:
                paths[group] = plan(cfg)
            except ValueError as exc:
                paths[group] = str(exc)
        path = paths[group]
        if tag and isinstance(path, str):
            (dest / (tag + ".json")).unlink(missing_ok=True)
        if isinstance(path, str):
            result = {"passed": False, "reason": path, "planned": False}
        elif key in results and not tag:
            return results[key]
        else:
            result, frames = run(cfg, path, trace=bool(tag))
            result["planned"] = True
            if tag:
                dump(
                    dest / (tag + ".json"),
                    dict(
                        name=tag,
                        station=cfg,
                        joints=NAMES,
                        rate=HZ,
                        commands=path.round(9).tolist(),
                        reference=result,
                    ),
                )
                clips.append(dict(id=tag, settings=cfg, metrics=result, frames=frames))
        results[key] = result
        return result

    runs = []
    cases = {"nominal": {}}
    if a.suite:
        cases.update(
            offset={"part_dx_mm": 8, "measured_dx_mm": 0},
            corrected={"part_dx_mm": 8, "measured_dx_mm": 8},
            slip={"pad_mu": 0.08},
        )
    for k, v in cases.items():
        r = evaluate(v, k)
        runs.append(
            {
                "case": k,
                **{
                    ("target_lift_mm" if f == "lift_mm" else f): j
                    for f, j in dict(c, **v).items()
                },
                **r,
            }
        )
        print(k, r["reason"], r.get("xy_mm"), flush=True)
    table(dest / "cases.csv", runs)
    grid = []
    corrected = []
    base = []
    if a.suite:
        for b in (0, 20, 40, 60, 80, 120):
            r = evaluate({"base_mm": b})
            base.append(dict(base_mm=b, **r))
        for mass, mu, dx in itertools.product(
            [60, 100, 150], [0.08, 0.12, 0.2, 0.55], [-8, 0, 8]
        ):
            chg = dict(mass_g=mass, pad_mu=mu, part_dx_mm=dx, measured_dx_mm=0)
            grid.append(dict(**chg, **evaluate(chg)))
            aligned = dict(chg, measured_dx_mm=dx)
            corrected.append(dict(**aligned, **evaluate(aligned)))
        table(dest / "grid.csv", grid)
        table(dest / "height.csv", base)
        table(dest / "grid_corrected.csv", corrected)
        print(
            "grid corrected", sum(r["passed"] for r in corrected), "/", len(corrected)
        )
        print("grid", sum(r["passed"] for r in grid), "/", len(grid))
    dump(
        dest / "replay.json",
        dict(
            clips=clips,
            grid=grid,
            corrected=corrected,
            bases=base,
            fixtures=list(fixture(c)),
            states=[(s, t) for (s, _), t in zip(STAGES, ENDS.tolist(), strict=True)],
        ),
    )
    if a.trials:
        paired = []
        with a.trials.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if not row["trial_id"]:
                    continue
                fields = [
                    "mass_g",
                    "pad_mu",
                    "part_dx_mm",
                    "measured_dx_mm",
                    "force_per_pad_N",
                    "base_mm",
                ]
                measured = dict(c, **{k: float(row[k]) for k in fields})
                validate(measured)
                if row["real_pass"] not in ("0", "1"):
                    raise ValueError("real_pass must be 0 or 1")
                sim = run(measured, plan(measured))[0]
                paired.append(
                    {
                        **row,
                        "sim_pass": int(sim["passed"]),
                        "sim_xy_mm": sim["xy_mm"],
                        "sim_minus_real_xy_mm": round(
                            sim["xy_mm"] - float(row["real_xy_mm"]), 4
                        )
                        if row["real_xy_mm"]
                        else "",
                        "disagree": int(sim["passed"] != bool(int(row["real_pass"]))),
                    }
                )
        if paired:
            table(dest / "paired.csv", paired)
        else:
            (dest / "paired.csv").unlink(missing_ok=True)
            print("未录入真实样件数据")


if __name__ == "__main__":
    main()
