# Fukuoka 1F Spot trial (v8.1)

This Isaac Sim 5.0 scene follows a 20-second walk from the currency exchange toward the bus waiting area at Fukuoka Airport International Terminal. The reference video runs from 04:23 to 04:43. The route and the scene dimensions are estimates. [Reference video at 04:23](https://www.youtube.com/watch?v=8YhxUKDrnpw&t=263s) · [Official terminal map](https://www.fukuoka-airport.jp/assets/map/file/fukuoka_airport_int_map.pdf)

Run from this directory on an RTX machine with Isaac Sim 5.0 and access to its Spot assets. Use the Python launcher from your Isaac Sim installation.

```sh
/path/to/isaac-sim/python.sh run_spot.py
```

On Windows, use PowerShell.

```powershell
& 'C:\isaacsim\python.bat' .\run_spot.py
```

Each run creates a directory under `trials/spot-*/`. A completed run contains `spot-04-23.png`, `spot-04-33.png`, `spot-04-43.png`, `camera-trace.csv` and `result.json`. The report records the measured camera pose and render timestamp for each capture. Ctrl+C preserves completed captures and records the interruption. Add `--headless` to run without a window or `--output <directory>` to choose where the results go.

`route.json` defines the reference time range and waypoints. `FUK_Arrivals_1F.usdc` contains the hall and camera landmarks. `map-registration.json` records how the floor plan was aligned with the scene.

## Offline regression checks

In a Python environment with NumPy, Pillow and OpenUSD (`usd-core`), run `python check_trial.py <new-output-directory>`. The checks use the packaged USD scene and simulate robot motion, renderer output and interrupts. They exercise checkpoint timing, frame freshness and exit status. An RTX run additionally exercises Isaac Sim physics and rendering.
