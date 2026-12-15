import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
from cell import HZ, TOTAL, config, plan, validate
from isaac_lab import convert
from physics import make_model, run


class TestStation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = config()
        cls.commands = plan(cls.c)

    def test_nominal_unconstrained_body(self):
        m = make_model(self.c)
        self.assertEqual(int(m.jnt_type[-1]), int(mj.mjtJoint.mjJNT_FREE))
        self.assertEqual(m.neq, 0)
        self.assertEqual(self.commands.shape, (round(HZ * TOTAL) + 1, 8))
        result, frames = run(self.c, self.commands, True)
        self.assertTrue(result["passed"], result)
        self.assertGreater(result["carry_min_mm"], 70)
        self.assertLess(result["xy_mm"], 1)
        self.assertEqual(frames[-1][3], 0)

    def test_slip(self):
        r, _ = run(dict(self.c, pad_mu=0.08), self.commands)
        self.assertFalse(r["passed"])
        self.assertLess(r["lift_mm"], 5)

    def test_known_offset(self):
        c = dict(self.c, part_dx_mm=8)
        bad, _ = run(c, self.commands)
        c["measured_dx_mm"] = 8
        good, _ = run(c, plan(c))
        self.assertFalse(bad["passed"])
        self.assertGreater(bad["xy_mm"], 7)
        self.assertTrue(good["passed"])
        self.assertLess(good["xy_mm"], 1)

    def test_no_riser(self):
        with self.assertRaisesRegex(ValueError, "J5"):
            plan(dict(self.c, base_mm=0))

    def test_invalid_parameters(self):
        for values in [
            {"mass_g": -1},
            {"pad_mu": 0},
            {"force_per_pad_N": 12},
            {"open_mm": 80},
        ]:
            with self.assertRaises(ValueError):
                validate(dict(self.c, **values))

    def test_isaac_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            urdf = ET.parse(convert(Path(folder)))
            self.assertTrue(
                all(Path(m.get("filename")).exists() for m in urdf.iter("mesh"))
            )
            for link in ("link7", "link8"):
                self.assertEqual(
                    len(urdf.findall(f"link[@name='{link}']/collision/geometry/box")), 2
                )
            self.assertEqual(
                len([j for j in urdf.iter("joint") if j.get("type") != "fixed"]), 8
            )


if __name__ == "__main__":
    unittest.main()
