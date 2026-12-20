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

## One Xiang'an model

Edit the site in [layouts/xiangan_t1.py](layouts/xiangan_t1.py), the reusable
parts in [assets/](assets/) and sign artwork in [screen_content.py](screen_content.py).
Keep historical designs in Git. Rebuild the same output directory after each edit
with Python 3.12 and the project's sim dependencies installed.

```sh
python tools/mujoco/airport_mvp/produce.py --out outputs/mujoco/current \
  --layouts xiangan-t1 --seeds 0 --mode demo --web --stills --labels-only
```

For `--stills`, put Blender on PATH or install it at
`outputs/mujoco/assets/blender/Blender.app/Contents/MacOS/Blender` (tested with
Blender 5.1.1). Omit `--stills` for a faster WebGL-only preview without Blender.
Open `outputs/mujoco/current/xiangan-t1-0/web/replay.html` for the hall and a
12-second single-person Go1 replay. See the [viewer guide](xiangan_web/README.md).
Omit `--labels-only` to render the full camera video. The interactive preview
requires a single-person fall in the scenario.

The generator expands the specs into `layout.json`. The recorder builds
`/World/Layout` once, runs the Go1 with contacts from that stage, then adds
the camera and actors to the same stage and saves `world.usdc`. Filament,
labels and the browser export all consume this recording. For a geometry check
in Blender import `/World/Layout` from that USD. Treat the recording, both
layout JSON files, the HTML and any Blender imports as disposable outputs.
Keep changes to site dimensions and object placement in the authoring files.

### Rendering a still

The viewer's **光追静帧** button (P) opens seven offline Cycles views.
Use the left and right arrows or the numbered controls, and H for a clean view.
The default export keeps 2304 × 1296 PNGs under `stills/` and embeds JPEG
previews in the portable HTML. Rebuild the whole viewer after changing a
preset. Rendering one custom-size still for inspection is also possible.

```sh
python tools/mujoco/airport_mvp/render_stills.py \
  outputs/mujoco/current/xiangan-t1-0/world.usdc \
  --views island --width 3840 --samples 160 --out outputs/mujoco/inspection
```

The [review cameras](review_views.py) follow named USD parts. The browser and
[Cycles adapter](cycles_scene.py) share [layout_bridge.py](layout_bridge.py)
for world transforms, material bindings, screen UVs, intensity and cone aim.
The adapter uses Blender's mesh and shader APIs to tessellate the recorded
primitives, convert the photometric units to relative exposure, and trace
architectural views. It chooses an available Cycles GPU, with CPU fallback
or explicit `--cpu`. No hand-maintained Blender file is needed. Each PNG has
a matching USD digest. A stale set is rejected during HTML packaging.

The stills show architecture only. Exposure is chosen per camera. The
browser uses recorded indirect light, two irradiance planes, a local
reflection probe and a mirrored floor. Neither is a calibrated measurement.
The patrol uses the recorded Go1 pose and a simplified actor. Labels come
from the simulation camera, never from the seven architecture views.

### T1 inner ceiling

For a full T1 recording, `roof_liner.apron` derives a visual layer from the
recorded oar and column locations. The exterior roof stays in USD. Cycles
studio and WebGL use the same openings, fin spans and fold planes. WebGL
simplifies the curved trim and junction with the timber court. The interior
height, slope and centre glazing fraction are photo-based estimates. This
layer adds no collision geometry. Apply the operating state to the studio
build to include the two-zone glass treatment. Old packed scenes need a
fresh manifest from `t1_media.py` to pick up that treatment.

### T1 operating states

Use the regular Xiang'an island generator for fixed geometry. Optional
operating states vary daylight, electric light, queue placement and the
contents of each island's ring and desk monitors. The default build is
unchanged. These are synthetic scenarios, not an airline schedule.

```sh
M=tools/mujoco/airport_mvp
D=outputs/mujoco/reports/f-daylight
Q=$D/states/trial
python "$M/scenario.py" --layout xiangan-t1 --seed 73 --events none \
  --t1-profile sample --out "$Q"
python "$M/t1_media.py" "$Q" outputs/mujoco/assets/screens
python "$M/record_world.py" "$Q" --no-people --no-bake
blender -b "$D/F.blend" --disable-autoexec --python-exit-code 1 \
  -P "$M/t1_studio.py" -- "$Q/media.json" 1280 24 F03 F01 F05 save
```

Replace `sample` with the path to a JSON file for an exact state.

```json
{
  "daylight": 0.0,
  "electric": 1.2,
  "polish": 0.82,
  "stone_seed": 47,
  "islands": {
    "F": {"program": "shandong", "queue_m": 0.32},
    "E": {"program": "off"}
  }
}
```

`polish` (0.65–1.4, default 1) controls reflection sharpness on the stone.
`stone_seed` (unsigned 32-bit integer, default 47) varies its local finish.
Use the same seed to compare lighting conditions. These values are visual
estimates from F03/F04/L02. The carpet and collision properties stay fixed.
With floor textures installed, USD, WebGL and the Blender adapter share a
linear roughness PNG on world XY, repeated every 4.8 model metres. Preserve
the PNG alongside the USD. The 4 × 4 slab pattern may repeat in long shots.
The renderers implement different lighting and reflection methods.

`daylight` scales sun and sky and `electric` scales luminaires. The studio estimates indoor
illumination as daylight decreases. Queue offsets move each bank as a unit
along the island by up to 0.35 model metres, a training assumption.
Programs are `xiamen`, `shandong`, `service`, and `off`. Optionally add
`artwork` with a local RGB PNG path relative to the JSON for a full ring
atlas matching the generated dimensions. Preserve the existing UV seam.
A custom atlas replaces ring imagery only. Individual monitors continue to
use the chosen program. The studio adapter expects the unvaried architectural
F.blend built below. Do not reapply the offset to a varied Blender build.
The WebGL and obstacle exports use the varied USD. The studio adapter restores
queue positions and belt spans from the shared layout via media.json.
The studio retains visual refinements such as the lowered ceiling.

The optional `direct` factor (0–3) scales direct solar light after
`daylight`. Set it to zero to isolate the roof's shadow contribution.
The direction **toward** the sun uses `sun_elevation_deg` (0–90) and
`sun_azimuth_deg` (0–360 measured from +X toward +Y). The default is
79.76° elevation at 48.37° azimuth. The layout records incoming rays,
which the studio and USD both consume. The model axes have no verified
compass calibration. Try the `court` camera for a clear view of the shade.

### Kiosks beside an aisle support

For a profiled T1 build, `kiosk_rows.py` locates all station parts, including
their tilted screens, before writing the layout. The defaults reproduce
the earlier F study. A row entry replaces the arrangement in the specified
bay. AB reflects the same local coordinate system across the hall.

```json
{
  "kiosk_rows": {
    "EF": {"pitch_m": 1.28, "yaw_deg": -84.869, "dx_m": -1.003, "dy_m": -3.129},
    "AB": {"pitch_m": 1.28, "yaw_deg": -84.869, "dx_m": -1.003, "dy_m": -3.129}
  }
}
```

The offsets specify the row midpoint relative to the bay support. Yaw
rotates the row from +X and the operating face from −Y. EF uses the
relative pattern of five machines estimated from two clips. Its metric
scale uses the assumed island pitch. The remaining stations and their
assignment to islands are provisional. AB is a transfer test. Test
accessibility and collisions again after any change. Column collision
proxies cover the larger diameter of the shoe.

### Cross-airport check-in experiments

Generate the local event plans for all recorded desks with
`python "$M/checkin_flow.py" "$Q/layout.json" > "$Q/stations.json"`.
The T1 adapter pairs each display with the corresponding baggage scale.
The general planner takes supplied anchors and produces either integrated
tagging and acceptance or printing followed by drop-off. The two-stage
example chooses a same-island kiosk by planar distance. A station denotes
equipment, so generate and check a free standing pose separately before
using it for robot navigation. Screen power is independent of service state.
These examples make no assumptions about throughput or actual equipment
capabilities at Xiang'an.

### F-island camera studies

Use an unoccupied Xiang'an layout for the architectural review. The study
builds editable meshes and materials from the same recording in Blender.
`studio_f.py` contains provisional visual corrections to check against the
survey. Review their dimensions before changing the simulation layout.
There is no separate hand-edited Blender layout to maintain.

```sh
M=tools/mujoco/airport_mvp
D=outputs/mujoco/reports
python "$M/render_stills.py" "$D/island-review/world.usdc" --studio \
  --width 1120 --samples 16 --out "$D/studio-run"
blender -b --factory-startup --disable-autoexec "$D/studio-run/F.blend" \
  --python-exit-code 1 -P "$M/studio_track.py" -- "$D/studio-run/pan" \
  --inspection "$D/studio-run/pan-camera.json" --dark-ribbons \
  --width 1024 --samples 14 --device AUTO
```

The pan has 49 views at 12 fps, including both endpoints of the
[8.50 to 12.50 second F-island shot](https://www.youtube.com/watch?v=DU3n3RYGOm4&t=8s).
For the later press camera study add `--press-camera --lens-focus 1.12 25`
to the pan command. This applies a fixed exposure and tone curve through
the whole sequence, separate from the architectural stills.
For the [F06 kiosk-side photo](https://news.pchome.com.tw/living/newstaiwandigi/20260518/index-77911167596330279009.html),
pass `--inspection kiosk_pass-camera.json --covered-kiosks --frames 18` to
`studio_track.py`. This 4:3 pose uses a vertical lens shift estimated from
the directional sign and the F marker. It switches off the ribbon and
task lights, parks the trolley and queue, and wraps the nearest four
kiosks. The exact film and lighting are estimates. Omit `--frames 18`
for a synthetic 1.8 m lateral pass with the photo at the midpoint.
Only the midpoint has a corresponding photo. The canopy opening above
the baggage run is a trial based on oblique views C04 and C06. Its
dimensions and the kiosk positions need field verification.

Use `--press-setup` to park the trolley, hide stored queue posts and
turn off the F schedule in the early take. F03 and S07 show the trolley in another setup.
The ordinary studio build retains it.
`ledge-camera.json` follows the [elevated take at 124–128 seconds](https://www.youtube.com/watch?v=DU3n3RYGOm4&t=124s).
Use `--dark-ribbons --court-strip` for the temporary fit-out visible in this shot.
The strip's function and surveyed location are unknown.
`island_turn-camera.json` follows the [turn at 12.5 to 16 seconds](https://www.youtube.com/watch?v=RDeuYR7sJZc&t=12s)
from the tree column towards the sloped counter. Use `--dark-ribbons
--spring-equipment --oblique-sun`. The 43 poses include a roll angle in radians
for each frame. The trial camera is near C. The footage does not establish
which island was filmed. The sunlight direction is a visual estimate.
`ridge-camera.json` has seven individual inspection poses.
`shell-camera.json` crosses the back of the F counters at 12 fps for six seconds, including both endpoints.
Use `eave-camera.json` with `--landscape-ribbon` for the [upward view from
12.75 to 15.75 seconds](https://www.youtube.com/watch?v=DU3n3RYGOm4&t=13s).
This uses the recorded mountain frieze and hides the F schedule display.
The [downward tilt at 16–19.25 seconds](https://www.youtube.com/watch?v=RDeuYR7sJZc&t=16s)
uses `well_tilt-camera.json` with `--dark-ribbons --spring-equipment --shaded-wells`.
This estimates shading above the entrance baffles. The D/E aisle provides
an unobstructed view of three roof lights. The sign, counter and lift positions
differ from the footage, so compare only the roof in this study.
The [TVBS tilt at 33–38 seconds](https://www.youtube.com/watch?v=RDeuYR7sJZc&t=33s)
uses `tilt_up-camera.json`. Compare the default lighting with `--clear-day`
and `--sun-from-entrance` in separate folders. The latter changes the sun
direction and tint under the same clear sky. The angles are visual estimates.
The [equipment view at 23.75–25.75 seconds](https://www.youtube.com/watch?v=YZp4P-v0DO4&t=24s)
uses `loading-camera.json`. The camera moves toward the head of the island.
Use `--wake-monitors --dark-ribbons --press-camera` to turn on the passenger
screens and leave the overhead ribbon off. The clip has no legible island
ID. The west bank is an estimate, with carpet retained for the fitted hall.
For a [low sun study at 35.5–40.33 seconds](https://www.youtube.com/watch?v=T1UNRnoUtJw&t=35s)
use `entrance-camera.json` with `--low-sun --dark-ribbons --spring-equipment`.
The last flag parks queue lines and kiosks, and shows low fit-out cabinets and unlit signs
from the fit-out period. Its dimensions and purpose are unverified.
Use the adjacent
aisle as a proxy. The central axis through the enquiry counter has
different occlusions. The video does not confirm the actual island IDs.
The service sign uses the standard Noto face and
approximate icons. The sky model supplies the solar disc. The native file
retains the overcast setting. Use only one of the three weather flags per shot.
Use `bridge-camera.json` with these settings for the [next separate shot
at 40.50–45 seconds](https://www.youtube.com/watch?v=T1UNRnoUtJw&t=40s).
For a separate construction-stage paving test add `--bare-stone` to
hide the six carpet meshes and their edge trims. The date and extent
of carpet installation are uncertain. This setting leaves the default
furnished scene unchanged.
The estimated trajectory still leaves discrepancies in the bridge edge,
island tail and reflection of the sun. It is not a measured flight path.
Use `enquiry-camera.json` with the same low sun options for the independent
[26–30 second take](https://www.youtube.com/watch?v=T1UNRnoUtJw&t=26s).
In both shots the compositor applies thresholded Fog Glow to HDR highlights.
The strength, atmospheric density and colour are visual estimates. The film
is not a photometric measurement.
Use `self_service-camera.json` for a five-second inspection of the curved
kiosk cases on the E–F aisle. This move has no paired live shot. Compare
the shell and card readers with [the D island photo](https://news.xmnn.cn/xmxw/202606/t20260615_434402.html).
The powered units use the shared screen asset with an object-level material
override. The kiosk proportions, stand locations and finishes are hypotheses.
The west walk uses `west-camera.json` with a cut at 19 seconds. The counter pass
uses `counter-camera.json` at 8 fps and cuts from west to east at 3 seconds.
The court study uses `court-camera.json` at 8 fps, with four 4-second
shots. Use frames 0 through 95 to reproduce the two elevated views and
the bridge crossing. The central floor openings, stairs, lift and lower
level are architectural estimates and have no associated collision assets.
All paths are generated relative to F. Their poses are estimates. To embed
the 720-frame main walk, pass `--studio-track` and its pose JSON when
building the scene. Omit `--inspection` when rendering the embedded walk.
Use `--device OPTIX` on the NVIDIA render hosts. Only the packed scene,
controller and selected camera file are needed there.

Use a fresh output directory when changing a scene, lens or render
settings. The frame manifest supports resuming the same job. Check
occlusion, reflections and shadows through the move, then check the
corners of the same objects from the fixed viewpoints. A matching
calibration shot alone cannot establish realism.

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
ideal. A clip is reused only when its saved request (including mode,
labels-only versus video and `--web`), pipeline source fingerprint, and required
artifacts match. Older or incomplete caches are regenerated. Labels-only manifest
entries have `clip: null` rather than advertising a video that was not rendered.
The first run downloads the Go1 model and policy, the floor texture and the
screen font, each at a pinned SHA-256, into `outputs/mujoco/assets/`.

## Pipeline

| Step | Module | Writes |
| --- | --- | --- |
| Layout | `layouts/xiangan_t1.py` (fixed) or `layouts/generated.py` (seeded), built from `assets/` | `layout.json`: every part with its semantic class and material; lights |
| Scenario | `scenario.py`, `people.py`, `variation.py`, `lighting.py` | `route.json`, `people.json`, `events.json`, `scene.json` (with the variation) |
| Robot | `record_world.py --go1` calls `walk_robot.py` with the current stage via `layout_bridge.py` | `go1/robot-trace.csv`: camera pose every 20 ms |
| World | `record_world.py`, `world.py`, `bake.py`, `usd_schema/` | `world.usdc`: OpenUSD recording of geometry, people, camera and events over time, with each part's baked indirect light |
| Render | `render_route.py` (`mjcf/`, `sensor.py`) | `walk.mp4` through the camera model, `result.json` |
| Labels | `labels.py` | `labels.json`, `event-visibility.csv` |

Run the steps one by one for a single clip:

```sh
T=outputs/mujoco/xiangan-7
python tools/mujoco/airport_mvp/scenario.py --layout xiangan-t1 --seed 7 --out $T   # --vary for training
python tools/mujoco/airport_mvp/record_world.py $T --go1
python tools/mujoco/airport_mvp/render_route.py $T/world.usdc --out $T/run --sensor $T/scene.json
python tools/mujoco/airport_mvp/render_route.py $T/world.usdc --plan --cut-z 6 --out $T/plan
```

`--labels-only` skips the video; `record_world.py --no-textures` skips the
downloads, `--no-bake` the indirect light and `--no-people` the people (the
bare scene, for judging it against photos); `--trace` reuses a saved walk. Omitting both `--go1` and `--trace` glides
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
Optional actions (`wave`, `watch`, `squat`, `kneel`, `laces`, `kneeling_laces`, `stumble`, `directions`)
carry no event label. Use `directions` for a five-second open-hand gesture and
`mirror: true` for the opposite side. Recheck clearance after changing size or path.
Add a gesture to `travelers/motion.py` in `ACTIONS`. The USDZ carries one
animated UsdSkel, textures and license, Z up in metres at 50 Hz. Reference
it in a USD stage such as Isaac Sim and play the timeline.

For a scripted side fall, use `"fall_style": "side"` on a staged fall.
Pair it with `"action": {"type": "kneeling_laces", "start_s": 8}` on a
standing actor without an event. With `"walk_in_s": 1.6` both walk four
steps before the action. Allow 6.6 s after onset to see the recovery.
The two actions follow video references and use no BVH file.

For a captured backward slip, put `"fall_capture": "90_18"` on a textured
actor with a staged fall in the cast JSON. Before recording, fetch the
[CMU](https://mocap.cs.cmu.edu/) BVH next to the prepared skins.

```sh
curl -fL https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/09a07f54f3bbb58797325f009282d0b2048a2871/data/090/90_18.bvh -o "$T/avatars/90_18.bvh"
```

The recorder maps the 120 Hz take from sample 48 onto the 50 Hz rig at
original speed, blends in for 0.10 s and holds the final pose. The cast
keeps the scenario's fall onset. Other actions, including tying shoes,
remain scripted. For models already in the studio cache, `fetch_travelers.py`
also accepts `--source outputs/mujoco/assets/rocketbox` for an offline bake.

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
| `test_mujoco_package.py` | `package_world.py` packs a recording and its textures into one `.usdz` that still opens after the originals are gone; a recording with a missing texture is refused |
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
