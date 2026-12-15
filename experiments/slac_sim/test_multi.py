import unittest

import mujoco as mj
import numpy as np
from cell import TCP
from physics import make_model
from rig import commands, models
from stations import parameters as params
from workbench import pose as preview
from workbench import setup as info
from workcycle import simulate


class MultiTest(unittest.TestCase):
    def test_grasp_rigs(self):
        metadata = info()
        mass = set()
        for k in models:
            with self.subTest(k=k):
                c = params({}) | {"arm": k}
                m = make_model(c)
                self.assertEqual(m.nq, 15)
                self.assertEqual(m.nu, 8)
                self.assertEqual(m.neq, 0)
                self.assertEqual(m.jnt_type[-1], mj.mjtJoint.mjJNT_FREE)
                self.assertEqual(m.body_gravcomp[m.body("shell").id], 0)
                mass.add(float(m.body("link2").mass[0]))
                tip = preview(
                    dict(arm=k, p={}, gap=66, angles=metadata["rigs"][k]["start"])
                )["tcp"]
                np.testing.assert_allclose(tip, [300, -120, 153], atol=1.0)
                d = mj.MjData(m)
                q = commands(c)
                d.qpos[:8] = q[0]
                mj.mj_forward(m, d)
                np.testing.assert_allclose(
                    d.site("tcp").xpos, [0.3, -0.12, 0.153], atol=2e-5
                )
                self.assertAlmostEqual(m.site("tcp").pos[2], TCP)
                self.assertAlmostEqual(m.body("gripper_base").mass[0], 0.45)
                result = simulate({"arm": k})
                self.assertEqual(result["arm"], k)
                self.assertEqual(len(result["frames"]), 306)
                self.assertEqual(len(result["frames"][0][4]), 11)
                good = result["metrics"]
                self.assertTrue(
                    good["passed"] and good["lifted"] and good["placed"], good
                )
                self.assertLess(good["slip_mm"], 2)
                self.assertLess(good["placement_error_mm"], 1)
                bad = simulate({"arm": k, "pad_mu": 0.08})["metrics"]
                self.assertFalse(bad["passed"] or bad["lifted"])
                self.assertTrue(bad["slipped"])
                self.assertIsNone(bad["placement_error_mm"])
                self.assertGreater(bad["slip_mm"], 10)
                off = simulate({"arm": k, "part_dx_mm": 8})["metrics"]
                self.assertFalse(off["placed"])
                self.assertGreater(off["placement_error_mm"], 7)
                fixed = simulate({"arm": k, "part_dx_mm": 8, "measured_dx_mm": 8})[
                    "metrics"
                ]
                self.assertTrue(fixed["passed"])
                self.assertLess(fixed["placement_error_mm"], 1)
        self.assertEqual(set(models), {"piper", "elite", "aubo", "jaka", "cs612"})
        self.assertEqual(len(mass), len(models))

    def test_arm_limits(self):
        with self.assertRaises(ValueError):
            simulate({"arm": "unlisted"})
        self.assertIn("blocked", simulate({"tray_x_mm": 460}))
        self.assertIn(
            "metrics", simulate({"arm": "piper", "tray_x_mm": 460, "j5_deg": 75})
        )
        for k in ("aubo", "jaka", "elite", "cs612"):
            self.assertIn(
                "metrics", simulate({"arm": k, "tray_x_mm": 460, "j5_deg": 50})
            )
