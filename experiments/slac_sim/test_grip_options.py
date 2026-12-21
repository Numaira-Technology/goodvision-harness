"""Smoke tests for the grip-option comparison (pinch, suction, hook finger)."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
from PIL import Image

import numpy as np

from stations import parameters
from suction_compare import FORCES, MUS, build, hook_drop, hook_parts, record, run
import view_grasp
from workcycle import simulate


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

    def test_default_pinch_grid_matches_arm(self):
        # Agreement is only on labels at this default grid, not exact dynamics.
        for mu, _ in MUS:
            for force in FORCES["pinch"]:
                with self.subTest(mu=mu, force=force):
                    arm = simulate(dict(job=1, arm="piper", mass_g=100,
                                        pad_mu=mu, force_per_pad_N=float(force)), trace=False)
                    self.assertEqual(self.go("pinch", mu, force)["passed"],
                                     arm["metrics"]["passed"])

    def test_failed_reference_does_not_move_destination(self):
        c = self.c | dict(mass_g=400)
        rec = record(c)
        self.assertGreater(np.linalg.norm(rec["shell"][-1][:2] - rec["goal"][:2]), 0.2)
        result = run(rec, "suction", 0.5, 10, c["lift_mm"])
        self.assertTrue(result["passed"], result)
        self.assertLess(result["place_err_mm"], 3)

    def test_placement_requires_destination_support(self):
        m = build(self.rec, "suction", 0.5, 4)
        for i in range(m.ngeom):
            if m.geom(i).name.startswith("target"):
                m.geom_contype[i] = m.geom_conaffinity[i] = 0
        result = run(self.rec, "suction", 0.5, 4, self.c["lift_mm"], model=m)
        self.assertGreater(result["lift_mm"], self.c["lift_mm"] * 0.9)
        self.assertLess(result["place_err_mm"], 3)
        self.assertFalse(result["placed"] or result["passed"], result)

    def test_headless_shot_is_saved_once_without_viewer(self):
        with patch("sys.argv", ["view_grasp.py", "--headless", "--shot", "test.png",
                                "--shot-at", "0.1"]), \
                patch.object(view_grasp, "save_shot") as save, \
                patch.object(view_grasp.mujoco.viewer, "launch_passive") as viewer, \
                contextlib.redirect_stdout(io.StringIO()):
            view_grasp.main()
        save.assert_called_once()
        self.assertEqual(save.call_args.args[2], "test.png")
        viewer.assert_not_called()

    def test_invalid_shot_time_is_rejected(self):
        for when in ("-1", "nan", "99"):
            with self.subTest(when=when), \
                    patch("sys.argv", ["view_grasp.py", "--headless", "--shot", "test.png",
                                       "--shot-at", when]), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                view_grasp.main()
            self.assertEqual(error.exception.code, 2)

    def test_suction_and_hook_reject_multiple_parts(self):
        for mode in ("suction", "hook"):
            with self.subTest(mode=mode), \
                    patch("sys.argv", ["view_grasp.py", "--mode", mode, "--count", "2",
                                       "--headless"]), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                view_grasp.main()
            self.assertEqual(error.exception.code, 2)

    def test_save_shot_uses_camera_and_closes_renderer(self):
        m = build(self.rec, "pinch", 0.5, 4)
        d = mj.MjData(m)
        camera = mj.MjvCamera()
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(view_grasp.mj, "Renderer") as renderer, \
                contextlib.redirect_stdout(io.StringIO()):
            r = renderer.return_value
            r.render.return_value = np.zeros((10, 16, 3), dtype=np.uint8)
            path = Path(folder) / "shot.png"
            view_grasp.save_shot(m, d, path, camera=camera)
            r.update_scene.assert_called_once_with(d, camera=camera)
            r.close.assert_called_once()
            with Image.open(path) as image:
                self.assertEqual(image.size, (16, 10))
            r.close.reset_mock()
            r.render.side_effect = RuntimeError("render failed")
            with self.assertRaisesRegex(RuntimeError, "render failed"):
                view_grasp.save_shot(m, d, path, camera=camera)
            r.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
