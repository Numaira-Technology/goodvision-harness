# MuJoCo airport walk (MVP)

Renders a robot-dog camera (0.66 m high) walking a patrol route through a
generated airport departure hall in MuJoCo, as a cheaper alternative to the
Isaac Sim trial in [`tools/isaac_sim/fukuoka_1f`](../../isaac_sim/fukuoka_1f).
The camera either glides along the route or rides a simulated Unitree Go1
that walks it with a trained policy, so the picture shakes with the gait.
Frames are drawn by MuJoCo's physically based Filament renderer (or its classic
OpenGL renderer) on an ordinary laptop; no GPU server is needed.

The halls have walking and queuing people and three staged events (a fall, a
fight and a person holding a knife), so a walk can feed the event detectors.

## Pipeline

The architecture is decided in
[docs/architecture/sim-world-format-20261205.md](../../../docs/architecture/sim-world-format-20261205.md):
a scene description of our own, MuJoCo authoritative while simulating, and an
OpenUSD recording of the world W(t), `world.usdc`, that every renderer and
label writer reads. Writers produce W; readers only read it:

| Stage | Module | Writes | Replaceable by |
| --- | --- | --- | --- |
| Scene | `xiangan_t1.py` (Xiang'an T1) or `generate_terminal.GeneratedScene` (seeded halls) | `layout.json`: the hall as named boxes and cylinders, each with a semantic class and a material, plus its navigation annotations (aisles, islands, where patrols turn) | a BIM or CAD import writing the same file |
| Scenario | `generate_terminal.generate`, `people.py` | `route.json`, `people.json`, `events.json`: the patrol, people and events on the route's clock, placed from the scene's annotations | motion capture clips on the same skeleton |
| Robot | `walk_robot.py` | `robot-trace.csv`: camera pose every 20 ms | another robot and policy |
| World | `record_world.py`, `world.py`, `usd_schema/` | `world.usdc`: geometry, materials, lights, people, camera and events over time | another simulator writing the same recording |
| MuJoCo | `world_mjcf.py` | the MuJoCo scene compiled from W, posed frame by frame | (an observer; others read W directly) |
| Render | `render_route.py` | `walk.mp4`, `result.json` | `--renderer filament` or `classic`; Blender Cycles reads W next |
| Labels | `labels.py` | `labels.json`, `event-visibility.csv` | independent of the renderer: rays on the same geometry |

`world.py` is the only module that writes W, and the typed interface to it:
Z up, metres, 50 time codes a second (the Go1 policy's control rate). Our own
attributes (instance ids, events, lens model, photometric light units,
MuJoCo's planar reflectance, asset provenance) are declared as `goodvision:`
schemas in `usd_schema/`, and `world.validate` refuses a recording without
its metadata, semantic labels, unique instance ids, events or camera lens;
`record_world.py` runs it before saving. Every object's semantic class comes
from `generate_terminal.OBJECT_CLASSES`, and every object must name a
material from `materials.MATERIALS`; an unknown name or material stops the
generator. People are UsdSkel skeletons with proxy shapes (`purpose = proxy`):
walkers and standers reference one shared walk or stand clip with their own
time offset and rate; people in events have their own samples.

`world_mjcf.py` compiles W into MJCF: UsdPreviewSurface materials become
MuJoCo PBR materials, UsdLux lights MuJoCo lights, each skeleton a body tree
with a ball joint per skeleton joint. Its `Player` poses the people and the
camera at any time from W. Choices that are not facts about the world
(Filament options, the classic renderer's headlight, clip planes) live there.
The compiled scene is written beside each run as `scene.xml`, for MuJoCo's
viewer.

Lens distortion and sensor effects (noise, motion blur, exposure, compression)
belong to a sensor stage between rendering and labels, applied to the frames
and to the label projection alike: the classic renderer ignores MuJoCo's
camera `distortion`, and Filament does not apply it yet. It waits for
calibration against the real robot's videos.

## Xiang'an T1

The customer's terminal, for the demo we show before we have its drawings.
[xiangan-t1-survey-20261205.md](xiangan-t1-survey-20261205.md) gathers what
public posts and videos show and state, each dimension marked stated,
measured from photos or assumed. `xiangan_t1.py` builds the hall from it:
six islands of 23 counters (138, as stated) under 360-degree LED rings, each
with a white end pod, oak posts between counters, kiosks and a letter cube;
the dragon-boat skylight down the middle, an upturned hull of 602
wood-grain louvres running from a white spine down to the gunwales, with
white frames and 13 strip skylights a side, carried on white tree columns,
palms and a concourse that ends at the domestic security e-gates under a
welcome banner, flanked by the carved dock wall. The geometry is fixed; the
seed places people and events and picks the lights' colour temperature, so
every seed is the same hall.

The screens show pictures. A layout object may carry a `screen`: what it
shows, the island's letter, its size and the slice of the picture it shows.
`screen_content.py` draws each picture once, in Noto Sans SC (SIL OFL 1.1,
downloaded at a pinned SHA-256 into `outputs/mujoco/assets/screens`): the
rings cycle through the welcome line, check-in and departure captions and
scenic gradients, the banner reads "厦门翔安国际机场欢迎您", the letter cubes
show A-F in green. Airline logos are trademarks and are left out. A ring is
one picture wrapped round it: its segments run counter-clockwise, so each
faces out and reads left to right from outside. A screen is a black panel
whose picture feeds `emissiveColor`; MuJoCo, which maps textures on boxes its
own way, shows the picture's mean colour, glowing. `--no-textures` records
the screens in flat colour without the download.

```sh
python tools/mujoco/airport_mvp/xiangan_t1.py --seed 7 --out outputs/mujoco/xiangan-7
```

then walk, record and render as below. MuJoCo renders its 2600 objects in
13.3 ms a frame (seed 7, 328 s route); the robot sees the fall, fight and
weapon for 5.1, 5.7 and 14.6 s. A scene is anything with `hall()` and
`build()` (`generate_terminal.Scene`); the scenario reads only the
annotations `build()` returns, so the drawings, when they come, change
`xiangan_t1.py` and nothing downstream.

### Realism and how it is checked

The hall serves both the demo (people who know Xiang'an should recognise it)
and detector training. It need not match pixel for pixel; the layout, the
signature elements' outline, proportions and placement, the large materials
and the light must be right. Light is four things checked one by one: the
sources (daylight through the skylights, LED brightness), the materials
(floor reflections, the metal ceiling's sheen, glass), the geometry that cuts
the light (louvres, cables, LED lines) and the camera (exposure, clipping,
bloom), the last not from path tracing. Public photos and videos are the only
references; they stay out of the repo and out of training data.

Changes are driven by a verifier, not by eyeballing: a reference set of video
frames and photos with solved cameras, masks and element annotations; layout
checks (landmark sizes, element IoU from camera-matched ID renders); light
checks as ratios between regions after a phone camera model; a blind
real-or-render judge on matched crops; and, for training, whether detectors
rank the same on sim and real robot videos. An error the verifier missed
becomes a check before the model is fixed. The decision and the options
rejected (FID on vlogs, Gaussian splats, MVS) are in
[sim-realism-verification-20261206.md](../../../docs/architecture/sim-realism-verification-20261206.md).

The reference lives in `references/xiangan_t1/`. `landmarks.json` holds
dimensions measured on the hall, each with its source, method and
uncertainty; `landmarks.py` reads the same quantities off a layout and
`tests/test_mujoco_landmarks.py` requires agreement (a known miss is a strict
xfail). `views.json` holds reference frames: where each comes from (video,
ffmpeg recipe, the frame's SHA-256), its camera solved by structure from
motion, and a label image naming the element under every pixel; 0 and
`exclude` (people, watermarks) are left out of comparisons. The frames are
not in the repo; extract and undistort them from a local copy:

```sh
python tools/mujoco/airport_mvp/reference_views.py \
    --video BV16Y8C6eEWG=BV16Y8C6eEWG.mp4 --out outputs/mujoco/reference/xiangan_t1
```

`annotate_reference.py` (extra `reference`: SAM 2) remakes the labels from
`sam_prompts.json`, and stops when a mask runs past its prompt box rather
than cropping the element short.

`compare_views.py` is layer 1 in pictures: it registers the views' frame to
the scene (an island's head centre and axis, from `views.json`; everything
else is held out), has `world_blender.py --camera ... --classes-only` render
each view's class image from its solved camera, and scores every element
class by intersection over union with the label, writing `layer1.json` and a
sheet of photo, label, render and the label's outlines over the render.

## Generated halls

[terminal-survey-20261204.md](terminal-survey-20261204.md) compares these halls with
photos of eleven Chinese airports and lists what is missing.

`generate_terminal.py` builds a departure hall from MuJoCo boxes and
cylinders: glass facades, check-in islands one structural bay apart with
columns on their centre lines, a security checkpoint, seating, signs and bins.
Island dimensions follow the photographed halls (terminal-survey-20261204.md,
"Dimensions measured from photos"): desks with bag scales 2.0-2.4 m apart, a
bulkhead over each counter row with a lit display per counter at 2.2-2.7 m,
and a queue maze 4.5-7 m deep from the counter face to its front stanchion
row, its belts open at alternate ends. It also writes a patrol route: the
landside aisle, then a serpentine through the 8-9.5 m aisles between islands
at 1.2 m/s. The seed sets the island count (4-6), counter pitch, queue depth,
aisle width, zone positions and colours, and the hall is as long as its
islands need (`--length` fixes it instead); the same seed always gives the
same scene and route.

Materials follow the photographed halls: a polished light granite floor in
1.2 m tiles (a CC0 texture from ambientCG, which `fetch_textures.py` downloads
at a pinned SHA-256 and tiles; `record_world.py --no-textures` uses plain grey),
skylight strips in every column bay, brushed steel stanchions, bins and
seating.

Lights are part of the layout (`layout.json` `lights`), as physical
quantities: daylight (sun and sky in lux) and ceiling luminaires (position,
lumens, beam half angle, colour temperature). They follow GB 50034-2013: a
departure hall needs a maintained 200 lx on the floor with uniformity U0 of at
least 0.40 (table 5.3.10), and LED light where people stay at most 4000 K
(section 4.4.4). The lumen method (E = N x flux x UF x MF / A, maintenance
factor 0.8, utilisation factor 0.75) gives 12,000 lm luminaires on a 6 m grid
with 30-degree half-angle beams, 3500-4000 K by seed. Seed 7's 220 luminaires
put 336 lx of direct light on the floor when new, with U0 0.78.
`record_world.py` writes them as UsdLux lights in candela (the flux spread
evenly over the beam) with UsdLux colour temperature; MuJoCo ignores the
colour.

## People

`people.py` describes each person as an eleven-joint skeleton (pelvis, chest,
thighs, shins, upper arms, forearms) with capsule, sphere and box proxies,
and their motion as pure functions of time; `record_world.py` records that
motion into W and MuJoCo poses it kinematically, with no physics. Walkers loop beside each robot
corridor (the landside side of the main aisle, the airside side of the far
aisle, the west side of each island aisle), at least 1.5 m from the robot's
centre line; everyone on one loop shares a speed and spacing, so nobody meets.
Others stand at the counters or wait in the queue mazes. Clothes, skin and height (±8 %) are seeded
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

## Gait

`walk_robot.py` walks a Unitree Go1 (MuJoCo Menagerie model, BSD-3-Clause)
along the route in MuJoCo physics, driven by the joystick policy Google
DeepMind trained and deployed on a real Go1 for
[MuJoCo Playground](https://playground.mujoco.org/) (ONNX, Apache-2.0).
`fetch_go1.py` downloads both at pinned commits and checks every file's
SHA-256; they stay in `outputs/mujoco/assets/go1`, out of the repository.

Each 50 Hz control step commands the body velocity that takes the robot to
where the route is at that moment: the route's own velocity plus a
proportional correction for position and heading. Events run on the route's
clock, so the robot has to keep to it, not just to the path. The floor is flat
and the route keeps 0.5 m from obstacles, so the physics scene holds only the
floor and the robot; the walk stops with an error if the robot falls or
strays more than 0.3 m from the route.

The camera sits on a mast 0.1 m ahead of the trunk centre, at the route's
camera height and pitch (0.66 m, 15 degrees down, as a payload camera would
be; the Go1's own head cameras are about 0.3 m up). `robot-trace.csv` holds the
camera pose for every control step, with trunk height, roll, pitch, yaw and
distance from the route; `record_world.py --trace` records the camera along
it. The robot body itself is not drawn in the hall.

## Run

Install the `sim` extra (MuJoCo, PyAV, ONNX Runtime and usd-core, pinned in
`pyproject.toml`) into a Python 3.12 environment, then run from the repository root. Filament's Python
helpers need Python 3.12; on 3.11 render with `--renderer classic`.

```sh
python -m pip install '.[sim]'
python tools/mujoco/airport_mvp/generate_terminal.py --seed 7 --out outputs/mujoco/terminal-7
# Walk the Go1 (downloads its model and policy on first use).
python tools/mujoco/airport_mvp/walk_robot.py outputs/mujoco/terminal-7/route.json \
  --out outputs/mujoco/terminal-7/go1
# Record the world (downloads the floor texture on first use), then render it.
python tools/mujoco/airport_mvp/record_world.py outputs/mujoco/terminal-7 \
  --trace outputs/mujoco/terminal-7/go1/robot-trace.csv
python tools/mujoco/airport_mvp/render_route.py outputs/mujoco/terminal-7/world.usdc \
  --out outputs/mujoco/terminal-7/run
# Gridded top view in metres; --cut-z hides the ceiling.
python tools/mujoco/airport_mvp/render_route.py outputs/mujoco/terminal-7/world.usdc \
  --plan --cut-z 6 --out outputs/mujoco/terminal-7/plan
```

Leave out `--trace` for a camera that glides along the route without a gait,
and use `--no-textures` to record a plain floor and flat-colour screens
without the downloads.
`usdview` or any OpenUSD tool opens `world.usdc` directly.

`people.json` holds each person's script and `events.json` each event's type,
people, start and end (`start_s`, `end_s`), position and the time the robot
passes it (`robot_passes_s`). `route.json` lists waypoints as `t_s`, `x`, `y`
(metres) and `yaw_deg` (counter-clockwise from +X), with `camera_height_m` and
`camera_pitch_deg` (positive looks down). A run writes `walk.mp4`,
`camera-trace.csv`, `labels.json`, `event-visibility.csv` and `result.json`
with the render time per frame, the renderer, the Python version and the git
commit. `--labels-only` writes everything but the video in a few seconds.

## Cycles

`world_blender.py` renders path-traced stills of the same world with Blender
Cycles, the photorealistic route. `fetch_blender.py` downloads the official
Blender 5.1.1 build (GPL) at the SHA-256 blender.org publishes into
`outputs/mujoco/assets/blender`; nothing is installed system-wide (the Nix
package does not build on macOS: a dependency's tests crash).

```sh
BLENDER=$(python tools/mujoco/airport_mvp/fetch_blender.py)
"$BLENDER" -b --factory-startup -P tools/mujoco/airport_mvp/world_blender.py -- \
  outputs/mujoco/terminal-7/world.usdc --out outputs/mujoco/terminal-7/cycles \
  --times 30 112.32
```

Blender's own USD importer (Blender 5.1.1 bundles OpenUSD 25.08 and reads
our 26.11 files) brings in the geometry, UsdPreviewSurface materials with the
floor texture, lights, the camera, animated transforms and the skeleton
animation. The adapter adds what it leaves out: material bindings on
primitive shapes, the people's proxies parented to their bones, light power
from the photometric units (683 lm/W: lux for the sun and sky, candela for
the downlights), the camera's vertical field of view and 50 frames a second.
Render settings are the adapter's: Cycles on the GPU (Metal on a Mac), 128
samples by default, OpenImageDenoise, AgX, exposure metered per frame as a
camera's AE does (a 160x90 linear render, clipped at white and
gamma-encoded, brought to a mean of 0.5; clipping keeps a blown-out skylight
from dimming the frame, as a log-average let it; `--exposure` fixes it
instead), indirect light clamped against
fireflies. `cycles.json` records them with the render time per frame.

On an M3 Max a 960x540 frame of seed 7 takes 9 s at 64 samples, after a
one-off minute compiling Metal kernels. The renderer is no longer what keeps
the picture from looking real; the content is. Next to a photo of Xiamen
Gaoqi T3 the hall lacks a low ceiling with grilles and rows of downlights,
warm (3000-4000 K) light, dense crowds with luggage and trolleys, signs and
light-box adverts, and people more detailed than capsules.

## Labels

`labels.py` decides, frame by frame, whether the camera sees each event. Key
points on every limb of the event's people are projected into the image; a
point counts when a MuJoCo ray from the camera hits that person before
anything else. An event is visible when at least 30 % of its key points are
and the longer side of their box is at least 24 px (a person lying on the
floor is wide, not tall). Rays need no OpenGL, so labelling runs, and is
tested, on headless machines; the box is the hull of the visible key points,
an approximation of the person's pixel box.

`labels.json` lists each event with its visible intervals (`visible_intervals_s`),
total visible time and, for the weapon, how long the knife itself is
visible. `event-visibility.csv` has one row per frame and active event: the
visible fraction, the box in pixels and whether it counts as visible.

## Numbers

On the layout before the measured dimensions (seed 7 then had 5 islands, 590
objects and 36 people), the Go1 walked seed 7's 206 s route in 1.1 s of simulation. The camera rides
at 0.653 m (standard deviation 5 mm) with 0.9 degrees of roll and 0.6 degrees
of pitch (standard deviations); the robot stays within 0.17 m of the route
(mean 0.02 m). Along that trace the robot sees the fall for 5.5 s, the fight
for 5.5 s and the person with the knife for 15.3 s, against 5.6, 5.8 and 15.1 s
for the gliding camera below.

On that layout seed 7 gave a 206 s walk: 5146 frames at 960x540 and 25 fps rendered in 99 s (19 ms per frame),
112 s including labels and H.264 encoding, on an Apple Silicon Mac; labels
alone take 3 s. The robot sees the fall for 5.6 s, the fight for 5.8 s of its
8 s and the person with the knife for 15 s. Curved surfaces use 16 slices and
8 stacks; MuJoCo's default 28/16 took 27 ms per frame with the people.

With Filament, the same Go1 walk rendered in 32 s (6.2 ms per frame) and
55 s including labels and encoding; the labels are unchanged, since they come
from rays.

With the measured dimensions seed 7 has 4 islands in a 132 m hall, 1300
objects and 68 people (4 in events). Its 181 s Go1 walk renders with Filament
in 39 s (8.5 ms per frame), 59 s including labels and encoding; the robot sees
the fall for 5.2 s, the fight for 5.7 s and the knife for 14.8 s.

Read through the world recording, the same walk records in 1.3 s (`world.usdc`
3 MB, 50 time codes a second) and renders with Filament in 9.1 ms per frame,
61 s including labels and encoding; posing 68 people from the recording takes
1 ms per frame. The labels are identical to the direct pipeline's.

## Tests

`tests/test_mujoco_terminal.py` runs without MuJoCo or usd-core. For twelve
generated halls and four Xiang'an T1 seeds it
checks that the route keeps 0.5 m from anything a 1.2 m robot could hit, that
people keep their 0.3 m body radius clear of obstacles, stay 1.2 m from the
robot and 0.6 m from each other, that every event is under way and 1.5-3 m
off the patrol line when the robot passes, that a fallen body lies clear of
obstacles and at least 1 m from the robot, that counters stand 1.8-2.5 m apart
with queues 4.5-7.6 m deep and at least 3.7 m between facing queues (the
photographed range and ACRP 25), that the luminaires light the floor as
GB 50034 asks (computed directly from the layout), and that a seed always
gives the same layout,
route, people and events.

`tests/test_mujoco_world.py` is the round trip: it records a generated hall,
compiles it to MuJoCo and checks that the recording validates, that every
object keeps its class, place and size, that events match `events.json`, that
the camera follows the route, and that every person's position, heading and
joint angles in MuJoCo match `people.py`'s motion model at video frame times,
before, during and after the events. It also checks that `world.validate`
refuses a recording without semantic labels. `tests/test_mujoco_screens.py`
checks that every ring segment faces out and that together they wrap one
picture, that a screen reads left to right from outside, that a recording
with pictures passes OpenUSD's validators, and that MuJoCo shows a picture's
mean colour.

`tests/test_mujoco_labels.py` needs the `sim` extra and runs in the
`mujoco-sim` CI job. It checks the labels against small recorded worlds (a
person ahead with a pinhole-sized box, behind a wall, behind the camera,
lying across the view, holding a knife), that the robot sees every staged
event for at least a second in six generated halls, and that the camera's
clip planes reach from its feet to the far wall.

`tests/test_mujoco_gait.py` also needs the Go1 files: it skips without them,
except in CI, which fetches them first and sets `MUJOCO_GO1_REQUIRED=1`. It
walks 45 s of two routes and checks that the robot stays on the route and
within 0.4 m of where the route is at each moment, that the camera rides at
the route's height and moves with the gait, and that the trace, one row per
time code, becomes the recorded camera.

`tests/test_blender_world.py` renders one tiny Cycles frame of a recorded
hall and checks that every object got its material and every proxy follows
its bone. It needs Blender from `fetch_blender.py` and skips without it, as on
the CI runner.

`tests/test_mujoco_render.py` checks that the floor texture atlas is
reproducible polished tiles with darker joints, and that both renderers draw
the floor just ahead of the robot, which fails if the clip planes revert to
MuJoCo's extent-relative defaults. Rendering needs OpenGL: the renderer tests
run on macOS and where `MUJOCO_GL` is set, and skip on the CPU-only CI runner.
