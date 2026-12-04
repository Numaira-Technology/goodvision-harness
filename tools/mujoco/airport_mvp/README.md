# MuJoCo airport walk (MVP)

Renders a robot-dog camera (0.66 m high) walking a patrol route through a
generated airport departure hall in MuJoCo, as a cheaper alternative to the
Isaac Sim trial in [`tools/isaac_sim/fukuoka_1f`](../../isaac_sim/fukuoka_1f).
No robot physics runs: the camera is placed directly on the route, frame by
frame. MuJoCo 4.1 renders on a CPU on macOS and Linux; no GPU is needed.

The halls have walking and queuing people and three staged events (a fall, a
fight and a person holding a knife), so a walk can feed the event detectors.

## Generated halls

`generate_terminal.py` builds a departure hall from MuJoCo boxes and
cylinders: glass facades, an 18 m column grid, check-in islands centred on the
column lines, a security checkpoint, seating, signs and bins. It also writes a
patrol route: the landside aisle, then a serpentine through the aisles between
islands at 1.2 m/s. The seed sets the island count, zone positions and colours;
the same seed always gives the same scene and route.

## People

`people.py` builds each person from capsules with hinged hips, knees,
shoulders and elbows, and poses them kinematically every frame: MuJoCo only
computes where the limbs go, with no physics. Walkers loop beside each robot
corridor (the landside side of the main aisle, the airside side of the far
aisle, the west side of each island aisle), at least 1.5 m from the robot's
centre line; everyone on one loop shares a speed and spacing, so nobody meets.
Others stand at check-in counters. Clothes, skin and height (±8 %) are seeded
separately from the hall, so a seed keeps its hall and route.

## Events

Each event gets its own straight stretch of the patrol (at least 18 m) and
sits on the side of the corridor the walkers leave free: north of the
landside aisle, south of the far aisle, east of an island aisle, 1.6-2.5 m
off the robot's centre line. It starts when the robot is 8 m away and
approaching:

- **fall**: a standing person tips forward about the feet over 1 s, along
  the corridor, and lies there until the end of the walk;
- **fight**: two people face each other, lunge and punch for 8 s;
- **weapon**: a person holds a 24 cm knife forward for the whole walk.

`--events fall,fight` stages a subset; `--events none` stages nothing.
Event people draw from their own seed stream, like the walkers.

Axes: +X along the hall (landside entrance at -X), +Y from the landside facade
(y = 0) toward airside, +Z up, in metres.

## Run

From the repository root:

```sh
sim() { uv run --no-project --python 3.12 --with mujoco --with pillow --with 'imageio[pyav]' python "$@"; }
sim tools/mujoco/airport_mvp/generate_terminal.py --seed 7 --out outputs/mujoco/terminal-7
# Gridded top view in metres; --cut-z hides the ceiling.
sim tools/mujoco/airport_mvp/render_route.py outputs/mujoco/terminal-7/scene.xml \
  --plan --cut-z 6 --out outputs/mujoco/terminal-7/plan
sim tools/mujoco/airport_mvp/render_route.py outputs/mujoco/terminal-7/scene.xml \
  outputs/mujoco/terminal-7/route.json --out outputs/mujoco/terminal-7/run
```

`people.json` holds each person's script and `events.json` each event's type,
people, start and end (`start_s`, `end_s`), position and the time the robot
passes it (`robot_passes_s`). `route.json` lists waypoints as `t_s`, `x`, `y` (metres) and `yaw_deg`
(counter-clockwise from +X), with `camera_height_m` and `camera_pitch_deg`
(positive looks down). A run writes `walk.mp4`, `camera-trace.csv` and
`result.json` with the render time per frame.

Seed 7 (5 islands, 590 geoms, 36 people including 4 in events) gives a 206 s
walk: 5146 frames at 960x540 and 25 fps rendered in 94 s (18 ms per frame),
107 s including H.264 encoding, on an Apple Silicon Mac. Curved surfaces use 16 slices and 8 stacks;
MuJoCo's default 28/16 took 27 ms per frame with the people.

`tests/test_mujoco_terminal.py` runs without MuJoCo. For twelve seeds it
checks that the route keeps 0.5 m from anything a 1.2 m robot could hit, that
people keep their 0.3 m body radius clear of obstacles, stay 1.2 m from the
robot and 0.6 m from each other, that every event is under way and 1.5-3 m
off the patrol line when the robot passes, that a fallen body lies clear of
obstacles and at least 1 m from the robot, and that a seed always gives the
same scene, route, people and events.
