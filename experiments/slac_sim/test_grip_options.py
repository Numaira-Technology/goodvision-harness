"""Smoke tests for the grip-option comparison (pinch, suction, hook finger)."""

import unittest

import numpy as np

from stations import parameters
from suction_compare import hook_drop, hook_parts, record, run


class GripOptionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = parameters(dict(job=1, pad_mu=0.5, force_per_pad_N=4.0, mass_g=100)) | dict(arm="piper")
        cls.rec = record(cls.c)

    def go(self, mode, mu, force):
        return run(self.rec, mode, mu, force, self.c["lift_mm"])

    def test_pinch_replay_matches_arm_threshold(self):
        # The arm sweep needs 7 N per finger at mu 0.08; 2 N drops the shell.
        self.assertTrue(self.go("pinch", 0.08, 7.0)["passed"])
        self.assertFalse(self.go("pinch", 0.08, 2.0)["passed"])

    def test_suction_holds_on_oily_surface(self):
        self.assertTrue(self.go("suction", 0.08, 2.0)["passed"])

    def test_hook_holds_without_friction_force(self):
        r = self.go("hook", 0.08, 0.5)
        self.assertTrue(r["passed"], r)
        self.assertLess(r["slip_mm"], 0.5)

    def test_hook_lip_sits_below_shell_bottom(self):
        drop = hook_drop(self.rec)
        lip = dict((name, (size, off)) for name, size, off in hook_parts(np.array([0.012, 0.01, 0.0035]), drop))["lip"]
        lip_top = lip[1][1] - lip[0][1]
        self.assertAlmostEqual(lip_top - drop, 0.0005, places=6)


if __name__ == "__main__":
    unittest.main()
