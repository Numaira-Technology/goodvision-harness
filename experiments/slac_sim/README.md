# MuJoCo workcell comparison

Compare five six-axis arms in three synthetic industrial tasks. The Chinese [operator guide](调参说明.md) covers the presets, controls and pass criteria.

| Station | Physics experiment |
| --- | --- |
| Inspection feed | One to three independent shells, indexed pockets and return motions |
| Washer unload | Extract a shell or a handled insert from a basket and place it on a pallet |
| Washer load | Pick from a parked cart, compensate a measured offset and check insertion clearance |

The original single-piece CLI and offline viewer are separate from the interactive app. The experiment is isolated from the production service. It needs no cloud account, GPU rental, customer files or hardware connection.

## First run

Start in `experiments/slac_sim`. Use Python 3.11 or 3.12 and Node 22. Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. On macOS or Linux use the commands below.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-viewer.txt
npm ci
npm run build
python prepare.py
python workbench.py --open
```

The local UI uses http://127.0.0.1:8771/ and WebGL 2. Choose another port with `--port 8772`. Use Ctrl+C to stop the server. The macOS launcher reopens the default port after installation. On the first visit the live solver is available even if the comparison tables have not been generated yet.

The preparation step downloads 52 files from pinned upstream commits, checks SHA-256 before using them and builds local display meshes. See [manifest](compare/checksums.json) for the exact sources, [extractor](compare/source.py) for joint limits and [arm definitions](rig.py) for inertial data. Use `python prepare.py --offline` to verify and rebuild with already provisioned files. A checksum mismatch stops the build. Inspect the changed file before replacing it. The local model files, generated display geometry, npm bundle and experiment results stay out of Git. Check the upstream terms before using or distributing any model.

## Reproduce the comparisons and tests

Run the two batches before the full suite. They calculate the tables in the ignored `outputs/` directory. Refresh the browser after both complete. Regenerate them after changing a model, preset, solver or threshold. The first table contains 110 scenario and arm pairs. The second contains 225 measurements over 15 X coordinates per station and arm. Some baseline and distance settings coincide.

```sh
python job_matrix.py
python position_matrix.py
python -m unittest discover -v
python -m playwright install --only-shell chromium
python check_browser.py
```

The dedicated workflow runs the physics checks on Linux and Windows and the WebGL smoke test on Linux. The smoke test starts its own loopback server on an ephemeral port. Set `CHROMIUM_PATH` to use an existing Chromium executable. The main application's pytest collection only covers `tests/`.

## Grip options (pinch, suction, hook finger)

These scripts compare gripping methods on station 1. The scene and PR models stay unchanged. Results go to the ignored `outputs/` directory.

```sh
python sweep_grip.py                       # friction x grip force on the arm, optional soft pads
python suction_compare.py                  # pinch vs suction vs hook finger on the recorded tool path
python view_grasp.py --mode hook --mu 0.08 --force 0.5 --headless
```

- `sweep_grip.py` runs `workcycle.simulate` over 5 friction values and 9 forces per finger. `--pad-ms` and `--pad-depth` soften the pad contact. `--mus "PU:0.8,..."` sets custom materials.
- `suction_compare.py` records the PiPER tool path once and replays it with three tools. The default 100 g, 45-case pinch grid reproduces the articulated-arm sweep's pass/fail labels, not its exact trajectories or continuous measurements. `python -m unittest test_grip_options.GripOptionTest.test_default_pinch_grid_matches_arm` repeats this comparison. Other configurations are not covered by that agreement. The suction cup is a MuJoCo adhesion actuator on the shell's upward face. The hook finger adds a plate and a 4 mm lip under each long bottom edge. The trays are assumed to have relief slots, so the lips do not collide with them.
- `view_grasp.py` opens the same options in the MuJoCo viewer on macOS: `.venv/bin/python .venv/bin/mjpython view_grasp.py ...`. Use `--shot file.png --shot-at 2.8` to save a frame; this also works with `--headless` using offscreen OpenGL. Install `requirements-viewer.txt` (including Pillow) first. Windowed screenshots use the current camera; headless screenshots use the default close-up. The requested time must lie within the first cycle. A working OpenGL backend is required for screenshots, but not for plain headless physics.
- Replay pass means at least 90% of requested lift, less than 2 mm measured slip, and a released shell resting on the destination tray for the final 250 ms, within 3 mm XY, 1 mm Z and 3° tilt, with near-zero linear/angular speed. The goal is the configured destination even when the reference pinch fails. The viewer is an illustration with its own optional cup compliance/vacuum ramp, not the same replay experiment or a pass/fail certificate.
- The shell is rigid. Cup leakage on wet or oily surfaces, wall deformation and pad marks are not modelled. The friction values are assumptions until samples are measured.

For an optional single-shell reference run, use `python run.py --suite --out outputs`. Run `python build.py` for the offline replay after the suite. The separate Isaac Lab adapter is experimental and requires its own NVIDIA environment. CI checks its URDF conversion only.

## Interpretation

- The command path uses a fixed vertical wrist, numerical inverse kinematics and interpolated position targets. Planning failures mean no feasible trajectory was found under the tested constraints. Distances are base-frame X coordinates with a Y offset, not vendor reach ratings.
- The payload precheck adds a 500 g tool to the mass of a single transferred load. It does not certify a center of gravity, adapter, wrist moment or real controller. A failed precheck has no physical measurements.
- During simulation the load is a free rigid body driven by contacts. Every item in a sequence must pass. The summary retains the worst measurements. Inspect each item and the time of the first abnormal contact for diagnosis.
- The workpieces, baskets, open-loop compensation, controller gains and thresholds are illustrative. No liquid film, deformation, camera recognition, PLC or hardware is modeled. The standard CS612 approximates CS612F geometry only. F-series wrist inertia, force sensor and force control are unverified. No success rates or procurement guarantees follow from these samples.
