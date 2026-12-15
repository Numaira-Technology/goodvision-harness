import csv
import json
import unittest
from unittest.mock import patch

import mujoco as mj
from cell import HZ, ROOT, TOTAL
from physics import make_model
from position_matrix import GRID
from rig import models
from stations import JOBS, base_params, parameters
from workbench import pose
from workcycle import cycle, plan, simulate, summarize


class JobTests(unittest.TestCase):
    def test_real_contacts(self):
        for job in range(1, 4):
            c = parameters(
                dict(job=job, carrier=int(job != 1), count=2 if job == 1 else 1)
            )
            m = make_model(c)
            self.assertEqual(m.neq, 0)
            self.assertEqual(m.nq, 8 + 7 * c["count"])
            for i in range(c["count"]):
                self.assertEqual(m.jnt_type[i + 8], mj.mjtJoint.mjJNT_FREE)
            if job != 1:
                self.assertGreater(m.geom("basket_ya").contype[0], 0)
                self.assertEqual(
                    m.geom("shell_grip").bodyid[0], m.geom("shell").bodyid[0]
                )
        with self.assertRaises(ValueError):
            parameters(dict(job=3, count=2))
        with self.assertRaises(ValueError):
            parameters(dict(rate=0))
        with self.assertRaises(ValueError):
            parameters(dict(carrier=2))
        with self.assertRaises(ValueError):
            parameters(dict(job=1, force_per_pad_N=100))

    def test_sequence(self):
        got = simulate(dict(job=1, count=2, arm="elite"))
        self.assertEqual(got["completed"], 2)
        self.assertEqual(got["duration"], 13.6)
        self.assertEqual(len(got["frames"][0][4]), 12)
        self.assertEqual(got["frames"][-1][-1], 1)
        self.assertAlmostEqual(got["frames"][315][4][10][1], 0.120, places=3)
        self.assertAlmostEqual(got["frames"][315][4][11][1], -0.120, places=3)
        self.assertTrue(all(t[1] > 0.118 for t in got["frames"][-1][4][10:]))
        angles = got["frames"][0][6]
        manual = pose(dict(arm="elite", gap=66, p=dict(job=1, count=2), angles=angles))
        self.assertEqual(len(manual["poses"]), 12)

    def test_catch(self):
        load = dict(arm="elite", job=2, carrier=1, force_per_pad_N=8, mass_g=400)
        self.assertTrue(simulate(load, False)["metrics"]["passed"])
        self.assertTrue(simulate(load | dict(pad_mu=0.08), False)["metrics"]["slipped"])
        edge = simulate(dict(job=2, arm="elite", lift_mm=40), False)
        self.assertFalse(edge["metrics"]["passed"])
        self.assertIn("母篮", edge["events"][0][-1])
        self.assertEqual(
            simulate(load | dict(mass_g=6000), False)["code"], "超额定负载"
        )
        self.assertEqual(
            simulate(dict(job=2, part_dx_mm=12), False)["code"], "初始干涉"
        )

    def test_cart(self):
        c = dict(job=3, arm="elite", part_dx_mm=8)
        wrong = simulate(c, False)
        self.assertIn("母篮", wrong["events"][0][-1])
        self.assertFalse(wrong["metrics"]["passed"])
        wide = simulate(c | dict(clearance_mm=14), False)["metrics"]
        self.assertFalse(wide["collisions"])
        self.assertGreater(wide["placement_error_mm"], 7)
        fixed = simulate(c | dict(measured_dx_mm=8, rate=0.8))
        self.assertTrue(fixed["metrics"]["passed"])
        self.assertAlmostEqual(fixed["duration"], 7.625)
        self.assertAlmostEqual(fixed["frames"][-1][0], 7.625)

    def test_payload_gate_and_geometry(self):
        # A 500 g tool leaves exactly 1 kg of nominal capacity for this arm.
        heavy = simulate(dict(job=2, arm="piper", mass_g=1000.01), False)
        self.assertEqual(heavy["code"], "超额定负载")
        self.assertNotIn("metrics", heavy)
        self.assertIn("metrics", simulate(dict(job=2, arm="piper", mass_g=1000), False))
        cramped = simulate(
            dict(job=1, count=3, span_mm=180, tray_x_mm=245, base_mm=0), False
        )
        self.assertEqual(cramped["code"], "初始干涉")

    def test_low_j5_solves_inside_limits(self):
        low = simulate(dict(arm="piper", j5_deg=35), False)
        self.assertIn("J5", low["blocked"])
        self.assertNotIn("metrics", low)

    def test_solver_fault_is_not_a_planning_verdict(self):
        with patch("workcycle.plan", side_effect=ValueError("invalid solver state")):
            with self.assertRaisesRegex(ValueError, "invalid solver state"):
                simulate(dict(arm="elite"), False)

    def test_gripper_strikes_next_piece(self):
        c = parameters(dict(job=1, count=2)) | dict(arm="elite")
        # Execute the second pocket's path while the first item is active.
        second = plan(c)[-(round(HZ * TOTAL) + 1) :]
        result = cycle(c, second, False)
        contacts = [(t, i) for t, i, what in result["events"] if what == "工件碰夹爪"]
        self.assertEqual({i for _, i in contacts}, {1, 2})
        self.assertEqual(len({t for t, _ in contacts}), 1)
        self.assertLess(contacts[0][0], TOTAL)
        for item in result["items"]:
            self.assertIn("工件碰夹爪", item["collisions"])
            self.assertFalse(item["passed"])

    def test_multiple_failures(self):
        a = simulate(dict(job=3, arm="elite", part_dx_mm=8, clearance_mm=14), False)[
            "metrics"
        ]
        b = simulate(dict(job=3, arm="elite", pad_mu=0.08), False)["metrics"]
        for parts in ([a, b], [b, a]):
            s = summarize(parts)
            self.assertFalse(s["passed"])
            self.assertTrue(s["slipped"])
            self.assertEqual(s["slip_mm"], b["slip_mm"])
            self.assertEqual(s["angle_deg"], max(a["angle_deg"], b["angle_deg"]))
            self.assertIsNone(s["placement_error_mm"])
            self.assertIn("第2件", s["reason"])

    def test_matrix(self):
        for jsonname, csvname, n in [
            ("job_matrix", "三工位工况对照", 110),
            ("position_matrix", "三工位距离测试", 225),
        ]:
            records = json.loads(
                (ROOT / "outputs" / f"{jsonname}.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(records), n)
            for job in (1, 2, 3):
                cases = [r for r in records if r["job"] == job]
                expected = range(len(JOBS[job - 1]["presets"])) if n == 110 else GRID
                self.assertEqual(
                    {(r["case"], r["arm"]) for r in cases},
                    {(i, k) for i in expected for k in models},
                )
            self.assertEqual(len({(r["job"], r["case"], r["arm"]) for r in records}), n)
            self.assertEqual(set(r["arm"] for r in records), set(models))
            with (ROOT / "outputs" / f"{csvname}.csv").open(encoding="utf-8-sig") as f:
                table = list(csv.reader(f))
            self.assertEqual(len(table), n + 1)
            self.assertEqual(len(set(map(len, table))), 1)
            for r, row in zip(records, table[1:], strict=True):
                self.assertEqual(row[1], r["label"])
                self.assertEqual(
                    row[5],
                    "未执行"
                    if "blocked" in r
                    else "通过"
                    if r["metrics"]["passed"]
                    else "未通过",
                )
                if n == 110:
                    self.assertEqual(
                        r["params"],
                        base_params(r["job"])
                        | JOBS[r["job"] - 1]["presets"][r["case"]][1],
                    )
                    if r["case"] == 0:
                        self.assertTrue(r["metrics"]["passed"])
                else:
                    self.assertEqual(
                        r["params"], base_params(r["job"]) | dict(tray_x_mm=r["case"])
                    )
                if "blocked" in r:
                    self.assertNotIn("metrics", r)
            for r in [records[1], records[-1]]:
                live = simulate(r["params"] | dict(arm=r["arm"]))
                self.assertEqual(live.get("code"), r.get("code"))
                self.assertEqual(live.get("metrics"), r.get("metrics"))


if __name__ == "__main__":
    unittest.main()
