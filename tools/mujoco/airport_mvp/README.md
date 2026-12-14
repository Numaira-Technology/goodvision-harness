# MuJoCo airport patrol: synthetic data

A robot dog (Unitree Go1, camera 0.66 m up) patrols an airport departure hall
with walking and queuing people and three staged events: a fall, a fight and a
person holding a knife. MuJoCo walks the robot and renders its camera on a
laptop; rays label when each event is visible. The output feeds the event
detectors, and Xiang'an T1 clips serve as the customer demo.

What we build and why is in
[sim-synthetic-data-20261206.md](../../../docs/architecture/sim-synthetic-data-20261206.md):
the background only has to be recognisable; the effort goes to the camera
model, the people and the event motion; scenes are modular assets placed by
rules and varied within plausible ranges. The world recording's format is in
[sim-world-format-20261205.md](../../../docs/architecture/sim-world-format-20261205.md).

## Produce a dataset

```sh
python -m pip install '.[sim]'          # Python 3.12 (Filament needs it)
python tools/mujoco/airport_mvp/produce.py --out outputs/mujoco/dataset \
  --layouts xiangan-t1,generated --seeds 0-19 --mode train --jobs 4
```

Each clip lands in `<out>/<layout>-<seed>/run/` (`walk.mp4`, `labels.json`,
`event-visibility.csv`, `camera-trace.csv`, `result.json`), and
`<out>/manifest.jsonl` gets a line per clip with its events and the variation
it was drawn with. `--mode demo` keeps the site as it looks and the camera
ideal. A clip is reused only when its saved request (including mode and
labels-only versus video), pipeline source fingerprint, and required artifacts
match. Older or incomplete caches are regenerated. Labels-only manifest entries
have `clip: null` rather than advertising a video that was not rendered.
The first run downloads the Go1 model and policy, the floor texture and the
screen font, each at a pinned SHA-256, into `outputs/mujoco/assets/`.

## Pipeline

| Step | Module | Writes |
| --- | --- | --- |
| Layout | `layouts/xiangan_t1.py` (fixed) or `layouts/generated.py` (seeded), built from `assets/` | `layout.json`: every part with its semantic class and material; lights |
| Scenario | `scenario.py`, `people.py`, `variation.py`, `lighting.py` | `route.json`, `people.json`, `events.json`, `scene.json` (with the variation) |
| Robot | `walk_robot.py` | `go1/robot-trace.csv`: camera pose every 20 ms |
| World | `record_world.py`, `world.py`, `bake.py`, `usd_schema/` | `world.usdc`: OpenUSD recording of geometry, people, camera and events over time, with each part's baked indirect light |
| Render | `render_route.py` (`mjcf/`, `sensor.py`) | `walk.mp4` through the camera model, `result.json` |
| Labels | `labels.py` | `labels.json`, `event-visibility.csv` |

Run the steps one by one for a single clip:

```sh
T=outputs/mujoco/xiangan-7
python tools/mujoco/airport_mvp/scenario.py --layout xiangan-t1 --seed 7 --out $T   # --vary for training
python tools/mujoco/airport_mvp/walk_robot.py $T/route.json --out $T/go1
python tools/mujoco/airport_mvp/record_world.py $T --trace $T/go1/robot-trace.csv
python tools/mujoco/airport_mvp/render_route.py $T/world.usdc --out $T/run --sensor $T/scene.json
python tools/mujoco/airport_mvp/render_route.py $T/world.usdc --plan --cut-z 6 --out $T/plan
```

`--labels-only` skips the video; `record_world.py --no-textures` skips the
downloads, `--no-bake` the indirect light and `--no-people` the people (the
bare scene, for judging it against photos); leaving out `--trace` glides
the camera along the route without a gait. Axes: +X along the hall, +Y from the landside facade toward airside, +Z
up, metres.

## Assets and layouts

An asset is built once in its own frame and placed with a
`Pose(x, y, z, heading_deg)`. It makes its parts through `assets.Builder`
(`box`, `cylinder`, `strut`, `downlight`), and every part declares its
semantic class (`cls=`). The hall refuses a class that is not in
`hall.SEMANTIC_CLASSES`, so labels never guess a class from a name. An asset's
dimensions and options are a spec dataclass and its colours a looks dataclass,
e.g. `CheckinIsland` (counters, queue maze, optional head `Pod` and LED
`Ring`, kiosks) with `IslandLooks`.

- `layouts/xiangan_t1.py` is the customer's hall: six islands of 23 counters
  under 360-degree LED rings, the dragon-boat skylight on tree columns, the
  security e-gates and the dock wall. Positions and sizes come from public
  posts and satellite imagery; `xiangan-t1-survey-20261205.md` gives each
  value's source. `references/xiangan_t1/landmarks.json` and
  `tests/test_mujoco_landmarks.py` hold the layout to the measured landmarks.
  `compare_photos.py` renders a bare world from where each reference photo
  was taken (`references/xiangan_t1/photo_views.json`, poses set by eye)
  beside the photo; the photos stay outside the repo (`--photos`).
- `assets/` holds every element a hall is built from, each with a spec
  dataclass whose defaults are Xiang'an's: the check-in island
  (`checkin.py`), the dragon boat (`boat.py`), oar skylights
  (`skylight.py`), tree columns (`tree_column.py`), security
  (`security.py`), the dock wall and boulders (`dock_wall.py`), pavilions
  (`pavilion.py`), wayfinding signs (`signage.py`) and lifts (`lift.py`).
  A layout says only which, with what spec, at which `Pose`.
- `layouts/generated.py` places the same island asset in a seeded hall.
  Per seed it draws the island count (4-6), counter pitch (2.0-2.4 m), queue
  depth (4.5-7 m), aisle width, head pod and ring, zones and columns. The
  ranges come from eleven Chinese terminals and planning guidance
  (`terminal-survey-20261204.md`).

Photos and videos are only a reference for measuring: they stay out of the
repo and out of training data.

## Variation and camera model

`variation.py` draws what any layout may vary for a training clip:
- the palette and the luminaires' colour temperature;
- luminaire and daylight levels;
- crowd density;
- camera height (0.60-0.72 m) and pitch (8-20 degrees);
- the sensor.

`variation.DEMO` keeps the site as it looks. `lighting.py` sizes the
luminaires so the hall as designed meets GB 50034-2013: 200 lx on a departure
hall's floor, uniformity of at least 0.40. By the lumen method, counting the
scene's own fittings (an island's ring downlights), so the ceiling grid gives
only what they leave.

Filament renders the luminaires in their colour temperature, white-balanced
to their median as a camera would, and each reaches as far as it still puts
5 lx on a surface. The sun casts shadows, and glass casts none, so daylight
comes in through the skylights, dimmed by the glazing's transmittance (0.5).
`lighting.Daylight` is the one model of the outdoors: the sun, a CIE
overcast sky and the paving. Materials describe glazing as glass only;
since Filament draws nothing outside, `mjcf/looks.py` makes facades and
skylights glow as the outdoors through them (by day about 1000 and 3000
cd/m2), so they follow the daylight's variation and never read black.

Filament draws no light between surfaces. `bake.py` gathers it when the world
is recorded: Warp casts 64 rays from points on each part (and a 2 m grid on
the floor) and follows three bounces of the luminaires' and the sun's light,
plus the same daylight model's sky and ground through the glazing: on an M3
Max, 1.6-2.5 s for a generated hall of 2500-3700 parts, about 12 s for
Xiang'an's 12,000. Each part keeps its indirect illuminance in lux
(`GoodvisionBakedLightAPI`). The floor's becomes a uniform image light, and
each part's light beyond that a glow of its own colour, in steps of 1/8 stop
so parts still batch. The exposure is metered on the floor: Filament's default
camera is set for 80,000 lx of sunlight, so the hall needs log2(80,000 / (200
lx + baked floor lux)) more. Emission is calibrated (1 = 21,500 cd/m2, scaled
by opacity), as is the image light (1 = 3.9 lx). Tone mapping is Khronos PBR
Neutral. These choices live in `mjcf/` (Filament's measured units in
`mjcf/filament.py`, materials and glows in `mjcf/looks.py`, lights in
`mjcf/lights.py`) and `bake.py`; `tests/test_mujoco_world.py`,
`tests/test_mujoco_render.py` and `tests/test_mujoco_bake.py` hold them.

`sensor.py` applies the sensor to each rendered frame before encoding:
- exposure, white balance and vignetting;
- defocus and motion blur;
- shot noise;
- the H.264 rate factor.

None of these moves a pixel, so the ray-cast labels stay exact. Lens
distortion waits until it can be applied to the label projection as well.
All ranges are assumptions until they are calibrated on the robot's real
videos (robot41).

## People and events

The default body uses eleven joints and proxy shapes. For textured travelers,
run this after generating the terminal and Go1 trace above. Blender 4.5 only
runs during preparation. It downloads the selected [MIT Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox/blob/0943055db6ec570bcef9f2c8b41c9e5467c808f9/LICENSE.md)
assets, verifies their digests and keeps them and the license under `$T/avatars`.
Pass `--source /path/to/Microsoft-Rocketbox` for an offline checkout.

```sh
P=tools/mujoco/airport_mvp
blender -b --factory-startup --python-exit-code 1 --python "$P/fetch_travelers.py" -- "$T/cast.json" --people "$T/people.json" --seed 7
python "$P/record_world.py" "$T" --trace "$T/go1/robot-trace.csv" --cast "$T/cast.json"
python "$P/export_traveler.py" "$T/world.usdc" walker_0_0 "$T/walker.usdz" --start 0 --end 5
```

`--people` creates a new cast using `travelers/roster.json`. Omit it to prepare
an edited cast. Each key is an actor from `people.json`. A partial cast works.
For a batch, add `--cast "$T/avatars"` to `produce.py` after preparing the full
roster once. Each scene uses its own seed and saves its textures beside the
world. Use `--cast "$T/cast.json"` to keep specific assignments when the
target scenes share those role names. Omitting the option keeps the old bodies.

A cast can also be a JSON list, assigned by seed. To reuse a fitted T1 traveler,
set `"skin": "Kavi-T1.usdz"` on its role and put the export in `avatars/` next
to the JSON with its `LICENSE.md`. Match the model, build, grey and pack.
Only its surfaces transfer. The new scene controls motion and events. Use a
new filename in the JSON when revising a skin so batch results refresh.

For example, give a free-standing actor this value:

```json
{"model":"Male_Adult_10","height_m":1.78,"build":1.1,"grey":0.1,"pack":"ocean",
 "walk_in_s":1.4,"action":{"type":"laces","start_s":8,"mirror":true}}
```

The new body adds ankles, wrists and a head joint. MuJoCo draws native skins
and labels use separate ray proxies. Walkers keep their paths. A staged fall
keeps its label. Unassigned roles and other events keep the default body.
Optional actions (`wave`, `watch`, `squat`, `kneel`, `laces`, `stumble`, `directions`)
carry no event label. Use `directions` for a five-second open-hand gesture and
`mirror: true` for the opposite side. Recheck clearance after changing size or path.
Add a gesture to `travelers/motion.py` in `ACTIONS`. The USDZ carries one
animated UsdSkel, textures and license, Z up in metres at 50 Hz. Reference
it in a USD stage such as Isaac Sim and play the timeline. Poses are
scripted, with no dynamic character controller.

Walkers loop beside the patrol corridors; others stand at counters or in
queue mazes. Each event gets its own straight stretch of the patrol, sits
1.6-2.5 m off the robot's line, and starts when the robot is 8 m away:
- **fall**: a person tips over in 1 s and stays down;
- **fight**: two people lunge and punch for 8 s;
- **weapon**: a person holds a 24 cm knife.

`--events fall,fight` stages a subset and `--events none` stages none.

## Robot and labels

`walk_robot.py` walks a Go1 (MuJoCo Menagerie, BSD-3-Clause) along the route
with the joystick policy from [MuJoCo Playground](https://playground.mujoco.org/)
(ONNX, Apache-2.0). Both are downloaded by `fetch_go1.py`. Every 50 Hz step
it commands the velocity that keeps the robot on the route's clock, and it
stops if the robot falls or strays more than 0.3 m.

`labels.py` projects key points on the event people's limbs and casts a
MuJoCo ray to each. An event is visible when at least 30 % of its points are
unoccluded and their box is at least 24 px. Labels need no OpenGL.

On an M3 Max, Xiang'an seed 0 in training mode (a 361 s walk, 125 people,
9032 frames at 960x540 and 25 fps) takes 38 ms a frame, of which the camera
model is about 23 ms, and 6.3 min including labels and encoding. The robot
sees the fall for 6.8 s, the fight for 5.4 s and the knife for 23.2 s.

## Tests

| File | Checks |
| --- | --- |
| `test_mujoco_terminal.py` | For generated, Xiang'an and varied seeds: the route keeps 0.5 m from obstacles; people clear obstacles, the robot and each other; events are under way and off the line when the robot passes; counters, queues and aisles are in the measured ranges; the lighting meets GB 50034 as designed; the same seed gives the same output |
| `test_mujoco_assets.py` | Every asset is the same wherever it stands, an island however it turns; every island variant keeps its parts on it; an oar's blade is as wide all along; the boat dips to its gunwale over each tree column; unknown classes are refused |
| `test_mujoco_sensor.py` | The camera model's effects, and that variations and noise reproduce from their seeds |
| `test_mujoco_world.py` | `world.usdc` round trip: classes, places, sizes, events, camera and every joint angle match; validation refuses missing labels |
| `test_mujoco_bake.py` | The bake against known answers: open ground gathers the sky through glass, a roof keeps it off, a surface over a lit floor gathers its reflection |
| `test_mujoco_photo_views.py` | Every reference photo's view stands in the hall at eye height and cites a note in the survey's sources |
| `test_mujoco_screens.py`, `test_mujoco_landmarks.py` | Screen pictures wrap and read correctly; Xiang'an matches its measured landmarks |
| `test_mujoco_labels.py`, `test_mujoco_gait.py`, `test_mujoco_render.py` | Labels on small worlds and staged events; the Go1 holds the route; both renderers draw the floor ahead (needs the `sim` extra, the Go1 files and OpenGL; skip otherwise) |

Text files are UTF-8: every `open`, `read_text`, `write_text` and
`subprocess.run(text=True)` here names `encoding="utf-8"`, since Windows reads
text as cp1252 by default. CI runs the sim tests with an `EncodingWarning` as
an error, which a call without an encoding raises on any OS; run them the same
way locally:

```sh
PYTHONWARNDEFAULTENCODING=1 \
PYTHONWARNINGS=error::EncodingWarning,ignore::EncodingWarning:warp._src.context \
  python -m pytest tests/test_mujoco_*.py
```
