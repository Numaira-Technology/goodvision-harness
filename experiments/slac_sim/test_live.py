import unittest

from stations import base_params
from stations import parameters as params
from workbench import pose as preview
from workbench import setup as info
from workcycle import simulate

DEFAULTS = base_params(1)


class LiveTest(unittest.TestCase):
    def test_manual_turn(self):
        init = list(info()["start"])
        body = {"p": {}, "angles": init, "gap": 66}
        first = preview(body)
        init[0] = 13.3
        last = preview(body)
        self.assertGreater(last["tcp"][1] - first["tcp"][1], 190)
        self.assertEqual(first["poses"][-1], last["poses"][-1])
        self.assertEqual(first["tcp"][2], last["tcp"][2])

    def test_j5(self):
        self.assertIn("J5", simulate({"j5_deg": 50})["blocked"])
        self.assertLess(simulate({"j5_deg": 55})["metrics"]["joint_margin_deg"], 3)

    def test_reset_and_physics(self):
        before = simulate(DEFAULTS)
        slip = simulate({"pad_mu": 0.08})
        higher = simulate({"lift_mm": 100})
        self.assertEqual(len(before["frames"][0][6]), 6)
        self.assertFalse(slip["metrics"]["passed"])
        self.assertLess(slip["metrics"]["lift_mm"], 1)
        self.assertGreater(higher["metrics"]["lift_mm"], 99)
        self.assertTrue(before["metrics"]["passed"])

    def test_server_boundary(self):
        for p in [
            {"j5_deg": 86},
            {"mass_g": -2},
            {"kp_scale": None},
            {"kp_scale": float("nan")},
            {"unknown": 4},
        ]:
            with self.assertRaises(ValueError):
                params(p)
