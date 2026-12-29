"""Record a generated terminal and the robot's walk as the world W(t).

    python tools/mujoco/airport_mvp/record_world.py outputs/mujoco/terminal-7 \
        --trace outputs/mujoco/terminal-7/go1/robot-trace.csv

Reads layout.json, people.json, events.json and route.json from
scenario.py. --go1 walks the current stage, --trace reuses a recorded walk.
With neither option the camera glides along the route. Writes world.usdc,
the OpenUSD recording that render_route.py and every other observer reads
(docs/architecture/sim-world-format-20261205.md).

People are recorded as UsdSkel skeletons with proxy shapes. Walkers and
standers share one walk clip and one stand clip, referenced with a time offset
and rate per person; people in events have their own samples, at every time
code while the event is under way and at 10 Hz otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import camera_track
import layout_bridge
import lighting
import materials
import people
import screen_content
import t1_profile
import world  # registers our USD schemas before any other pxr use
from pxr import Usd

LAYOUT_VERSIONS = (3, 4, 5)  # before 5 every luminaire shone straight down
CAMERA_FOVY_DEG = 90.0
CAMERA_ASPECT = 16 / 9
CAMERA_NEAR_M = 0.05  # the Go1 sees the floor from 0.4 m
# The camera axes in the mount's frame (rows x, y, z): looking along the
# mount's +X with its +Z up, as MuJoCo's xyaxes="0 -1 0 0 0 1".
CAMERA_AXES = ((0, -1, 0), (0, 0, 1), (-1, 0, 0))
EVENT_RATE_HZ = 10  # event people's samples outside the event itself
STAND_YAW_RATE_HZ = 2  # standers turn slowly (3 degrees at 0.3 rad/s)
FALL_SETTLE_S = 0.1


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
            encoding="utf-8",
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Looks:
    """One UsdPreviewSurface per material and colour override."""

    def __init__(
        self,
        writer: world.WorldWriter,
        floor_textures: Path | None,
        screens: Path | None = None,
        stone_map: Path | None = None,
    ) -> None:
        self.writer = writer
        self.floor_textures = floor_textures
        self.screens = screens
        self.stone_map = stone_map

    def textured(self, name: str) -> bool:
        return (
            name in {"stone_floor", "island_carpet"} and self.floor_textures is not None
        )

    def shows(self, obj: dict) -> bool:
        """Whether obj is a screen whose picture we draw."""
        return "screen" in obj and self.screens is not None

    def __call__(self, name: str, rgba=None, screen: dict | None = None):
        spec = materials.MATERIALS[name]
        colour = [float(v) for v in (rgba if rgba is not None else spec.rgba.split())]
        rgb, opacity = colour[:3], colour[3] if len(colour) > 3 else 1.0
        textures = None
        metres = materials.FLOOR_TILE_M * materials.FLOOR_ATLAS_TILES
        if screen is not None and self.screens is not None:
            picture = screen_content.image(self.screens, screen)
            # An LED screen is black but for its picture's light.
            rgb, metres = list(screen_content.PANEL_BLACK), 1.0
            textures = {"emissiveColor": picture}
        if name == "stone_floor" and self.floor_textures is None:
            rgb = list(materials.FLOOR_UNTEXTURED_RGB)
        if name == "stone_floor" and self.floor_textures is not None:
            textures = {
                "diffuseColor": self.floor_textures / "floor_rgb.png",
                "roughness": self.stone_map
                or self.floor_textures / "floor_roughness.png",
                "normal": self.floor_textures / "floor_normal.png",
            }
        if name == "island_carpet" and self.floor_textures is not None:
            import carpet

            textures = {
                "diffuseColor": carpet.image(
                    self.floor_textures.parent / "floor-carpet"
                )
            }
            metres = carpet.REPEAT_M
        return self.writer.material(
            name,
            rgb,
            spec.roughness,
            spec.metallic,
            opacity,
            spec.glow_nits,
            spec.reflectance,
            textures,
            metres,
            spec.relief_m,
        )


def _euler(obj: dict) -> tuple[float, float, float]:
    """An object's rotation about X, then Y, then Z (layout v3)."""
    return tuple(obj.get("euler_deg", (0.0, 0.0, obj.get("yaw_deg", 0.0))))


def _layout(writer: world.WorldWriter, layout: dict, looks: Looks) -> None:
    for obj in layout["objects"]:
        name, centre, rotation = obj["name"], obj["pos"], _euler(obj)
        screen = obj.get("screen")
        if obj["shape"] == "box" and looks.shows(obj):
            gprim = writer.screen_box(
                "/World/Layout",
                name,
                centre,
                obj["size"],
                rotation,
                (screen.get("u0", 0.0), screen.get("u1", 1.0)),
            )
        elif obj["shape"] == "box" and looks.textured(obj["material"]):
            gprim = writer.textured_box(
                "/World/Layout", name, centre, obj["size"], rotation
            )
        elif obj["shape"] == "box":
            gprim = writer.box("/World/Layout", name, centre, obj["size"], rotation)
        elif obj["shape"] == "cylinder":
            radius, half = obj["size"]
            gprim = writer.cylinder(
                "/World/Layout", name, centre, radius, half, rotation
            )
        elif obj["shape"] == "ellipsoid":
            gprim = writer.ellipsoid(
                "/World/Layout", name, centre, obj["size"], rotation
            )
        else:
            raise ValueError(
                f"{name}: unknown shape {obj['shape']!r}; "
                "use box, cylinder or ellipsoid"
            )
        look = looks(
            obj["material"], obj.get("rgba"), screen if looks.shows(obj) else None
        )
        writer.bind(gprim.GetPrim(), look)
        writer.label(gprim.GetPrim(), obj["class"])
        writer.solid(gprim.GetPrim())
    # Contacts a hall derives from the parts just written. Recorded here, so
    # MuJoCo and any other physics engine collide with the same shapes.
    recorded = {
        part["name"]: (prim, part) for prim, part in layout_bridge.parts(writer.stage)
    }
    by_name = {name: part for name, (_, part) in recorded.items()}
    for terminal in layout_bridge.DERIVED:
        for name, parent, centre, dims in terminal.contacts(by_name):
            writer.contact(name, recorded[parent][0], centre, [d / 2 for d in dims])


def _lights(writer: world.WorldWriter, lights: dict) -> None:
    daylight = lights["daylight"]
    writer.light(
        "distant",
        "sun",
        daylight["sun_lux"],
        "lux",
        direction=daylight["sun_direction"],
    )
    writer.light("dome", "sky", daylight["sky_lux"], "lux")
    for lum in lights["luminaires"]:
        writer.light(
            "spot",
            lum["name"],
            lighting.spot_candela(lum["flux_lm"], lum["beam_half_angle_deg"]),
            "candela",
            position=lum["pos"],
            direction=lum.get("aim"),
            cone_deg=lum["beam_half_angle_deg"],
            colour_temperature_k=lum["cct_k"],
        )


def _joints(motion):
    # Original motion providers use the stock rig and shared clip names.
    rig = getattr(motion, "skeleton", people.SKELETON)
    return [j for j, _ in rig], [t for _, t in rig], getattr(motion, "clip_prefix", "")


def add_clips(
    writer: world.WorldWriter,
    actors: list[dict],
    duration_s: float,
    motion: people.Motion = people.SCRIPTED,
) -> None:
    """The shared walk and stand clips, long enough for every person."""
    joints, rest, prefix = _joints(motion)
    codes_per_cycle = world.TIME_CODES_PER_SECOND  # one stride per clip second
    cycles = 1.0
    for actor in actors:
        if actor["kind"] == "loop":
            stride = people.WALK_STRIDE_M * actor["scale"]
            cycles = max(
                cycles,
                1 + (actor["offset_m"] % stride + actor["speed"] * duration_s) / stride,
            )
    writer.motion_clip(
        prefix + "walk",
        joints,
        rest,
        (
            (c, *motion.walk_cycle(c / codes_per_cycle))
            for c in range(math.ceil(cycles * codes_per_cycle) + 1)
        ),
    )
    # Standing sway: 10 samples a second of standing_joints(t, seed = 0).
    step = world.TIME_CODES_PER_SECOND // 10
    end = world.code(duration_s + 2 * math.pi / 0.7 + 1)
    writer.motion_clip(
        prefix + "stand",
        joints,
        rest,
        (
            (c, motion.stand(world.seconds(c), 0.0), None)
            for c in range(0, math.ceil(end) + step, step)
        ),
    )


def _loop_corners(actor: dict, duration_s: float) -> list[float]:
    """Times at which a walker reaches a corner of its loop."""
    path = actor["path"]
    edges = [math.dist(a, b) for a, b in zip(path, path[1:] + path[:1], strict=True)]
    perimeter = sum(edges)
    times = []
    lap = 0
    while True:
        distance = lap * perimeter
        for length in edges:
            distance += length
            t = (distance - actor["offset_m"]) / actor["speed"]
            if t > duration_s:
                return times
            if t > 0:
                times.append(t)
        lap += 1


def _continuous(q, previous):
    """q or -q, whichever is nearer previous, so interpolation takes the short way."""
    if (
        previous is not None
        and sum(a * b for a, b in zip(q, previous, strict=True)) < 0
    ):
        return tuple(-v for v in q)
    return q


def add_person(
    writer: world.WorldWriter,
    actor: dict,
    looks: Looks,
    duration_s: float,
    body: people.Body = people.CAPSULES,
    motion: people.Motion = people.SCRIPTED,
) -> None:
    name, scale = actor["name"], actor["scale"]
    joints, rest, prefix = _joints(motion)
    root, skel = writer.person(name, joints, rest, scale)
    bind = {j.rsplit("/", 1)[-1]: [0.0, 0.0, 0.0] for j in joints}
    for joint, translation in zip(joints, rest, strict=True):
        name_j = joint.rsplit("/", 1)[-1]
        if "/" in joint:
            base = bind[joint.rsplit("/", 2)[-2]]
            bind[name_j] = [b + t for b, t in zip(base, translation, strict=True)]
    body.dress(writer, root, actor, bind, looks)

    event = actor.get("event") or actor.get("activity")
    if event is None and actor["kind"] == "loop":
        stride = people.WALK_STRIDE_M * scale
        rate = actor["speed"] / stride  # strides per second = clip seconds per second
        writer.person_motion_from_clip(
            skel,
            prefix + "walk",
            world.code((actor["offset_m"] % stride) / stride),
            rate,
        )
        corners = _loop_corners(actor, duration_s)
        previous = None
        times = [0.0, *corners, duration_s]
        turn = getattr(motion, "turn_s", 0.0)
        for i, t in enumerate(times):
            before = motion.state(actor, max(t - 1e-6, 0.0))
            after = motion.state(actor, t + 1e-6)
            position = (after["x"], after["y"], 0.0)
            if 0 < i < len(times) - 1 and turn and t < duration_s:
                # Change heading over a step, retaining the exact path and clock.
                span = min(turn, t - times[i - 1], times[i + 1] - t) / 2
                yaw = before["yaw_deg"]
                delta = (after["yaw_deg"] - yaw + 180) % 360 - 180
                for j in range(-3, 4):
                    at = t + span * j / 3
                    point = motion.state(actor, at)
                    f = (j + 3) / 6
                    angle = yaw + delta * f * f * (3 - 2 * f)
                    previous = _continuous(people.heading_quat(angle, 0.0), previous)
                    writer.person_pose(
                        root, world.code(at), (point["x"], point["y"], 0.0), previous
                    )
                continue
            if t in corners:
                previous = _continuous(
                    people.heading_quat(before["yaw_deg"], 0.0), previous
                )
                writer.person_pose(root, world.code(t) - 1e-3, position, previous)
            previous = _continuous(people.heading_quat(after["yaw_deg"], 0.0), previous)
            writer.person_pose(root, world.code(t), position, previous)
        return
    if event is None and actor["kind"] == "stand":
        seed = actor.get("sway_seed", 0.0)
        writer.person_motion_from_clip(
            skel, prefix + "stand", world.code(seed / 0.7), 1.0
        )
        step = 1 / STAND_YAW_RATE_HZ
        for k in range(math.ceil(duration_s / step) + 1):
            t = k * step
            state = motion.state(actor, t)
            writer.person_pose(
                root,
                world.code(t),
                (state["x"], state["y"], 0.0),
                people.heading_quat(state["yaw_deg"], 0.0),
            )
        return
    if actor["kind"] != "stand":
        raise ValueError(f"{name}: events are staged on standing people only")
    codes = set(
        range(
            0,
            math.ceil(world.code(duration_s)) + 1,
            world.TIME_CODES_PER_SECOND // EVENT_RATE_HZ,
        )
    )
    start = event.get("start_s", 0.0)
    end = {
        "fall": start + event.get("duration_s", 0.0) + FALL_SETTLE_S,
        "fight": event.get("end_s", start),
    }.get(event["type"], start + event.get("duration_s", 0.0))
    start -= actor.get("walk_in_s", 0.0)
    if actor.get("appearance"):
        end = min(end, duration_s)
        start = min(start, duration_s)
    codes.update(range(math.floor(world.code(start)), math.ceil(world.code(end)) + 1))
    codes.add(math.ceil(world.code(duration_s)))
    samples = []
    for c in sorted(codes):
        state = motion.state(actor, world.seconds(c))
        writer.person_pose(
            root,
            c,
            (state["x"], state["y"], state["z"]),
            people.heading_quat(state["yaw_deg"], state["pitch_deg"]),
        )
        samples.append((c, state["rotations"], None))
    writer.person_motion_baked(skel, joints, rest, samples)


def record(
    terminal: Path,
    out: Path | None = None,
    trace: Path | None = None,
    floor_textures: Path | None = None,
    screens: Path | None = None,
    body: people.Body = people.CAPSULES,
    motion: people.Motion = people.SCRIPTED,
    with_people: bool = True,
    bake_light: bool = True,
    cast: Path | None = None,
    go1: Path | None = None,
) -> Path:
    """Write terminal/world.usdc (or out) and return its path.

    screens is where screen pictures and their font are kept; without it
    screens show their flat colour. body and motion are how people look
    and move (people.Body, people.Motion). Without people the world is the
    scene alone, for judging it against photos: no people, no events.
    bake_light bakes the layout's indirect light into it (bake.py).
    cast maps selected roles to prepared travelers, leaving the rest alone.
    """
    if go1 is not None and trace is not None:
        raise ValueError("Choose either a new Go1 walk or a recorded trace")
    layout_bytes = (terminal / "layout.json").read_bytes()
    layout = json.loads(layout_bytes)
    if layout.get("version") not in LAYOUT_VERSIONS:
        raise ValueError(
            f"{terminal}/layout.json is v{layout.get('version')}; this recorder reads "
            f"{LAYOUT_VERSIONS}. Generate the terminal again with scenario.py"
        )
    actors = json.loads((terminal / "people.json").read_text(encoding="utf-8"))[
        "actors"
    ]
    staged = json.loads((terminal / "events.json").read_text(encoding="utf-8"))[
        "events"
    ]
    if not with_people:
        actors, staged = [], []
    route = json.loads((terminal / "route.json").read_text(encoding="utf-8"))
    # The measured walk can end a fraction of a control step before the
    # final waypoint. Set the recording's actual end once the walk is known.
    duration_s = route["waypoints"][-1]["t_s"]
    if cast and actors:
        from travelers.body import TravelerBody, assign, fit_contacts
        from travelers.motion import TravelerMotion

        actors = assign(actors, cast, layout["seed"])
    hall = layout["hall"]
    writer = world.WorldWriter(
        out or terminal / "world.usdc",
        duration_s,
        {
            "goodvision:seed": layout["seed"],
            "goodvision:gitCommit": _git_commit(),
            "goodvision:name": layout["name"],
            "goodvision:layout": f"{layout['schema']} v{layout['version']}",
            "goodvision:camera": "robot-trace" if trace or go1 else "route-glide",
            "goodvision:layoutSHA256": hashlib.sha256(layout_bytes).hexdigest(),
            "goodvision:usdCore": ".".join(map(str, Usd.GetVersion())),
            "goodvision:floorTextures": str(floor_textures) if floor_textures else "",
            **{
                f"goodvision:t1:{key}": float(layout["t1_profile"][key])
                for key in t1_profile.SURFACE_KEYS
                if key in layout.get("t1_profile", {})
            },
        },
    )
    stone_map = None
    profile = layout.get("t1_profile", {})
    if floor_textures is not None and "stone_seed" in profile:
        import stone_finish

        stone_map = stone_finish.texture(terminal, profile)
    looks = Looks(writer, floor_textures, screens, stone_map)
    _layout(writer, layout, looks)
    _lights(writer, layout["lights"])
    if go1 is not None:
        import fetch_go1
        import walk_robot

        # No intermediate USD and no dependency on a previous recording.
        walk_robot.walk(
            route, fetch_go1.fetch(go1), terminal / "go1", obstacles=writer.stage
        )
        trace = terminal / "go1/robot-trace.csv"
    poses = (
        camera_track.trace_poses(trace)
        if trace
        else camera_track.route_poses(route, world.TIME_CODES_PER_SECOND)
    )
    duration_s = poses[-1][0]
    writer.stage.SetEndTimeCode(world.code(duration_s))
    if bake_light:
        import bake

        bake.bake(writer.stage, seed=layout["seed"])
    if not cast or any("appearance" not in a for a in actors):
        add_clips(writer, actors, duration_s, motion)
    if cast and actors:
        writer.stage.SetFramesPerSecond(world.TIME_CODES_PER_SECOND)
        featured = [a for a in actors if "appearance" in a]
        dressed = TravelerBody(cast if cast.is_dir() else cast.parent / "avatars")
        animated = TravelerMotion()
        add_clips(writer, featured, duration_s, animated)
    for actor in actors:
        if cast and "appearance" in actor:
            add_person(writer, actor, looks, duration_s, dressed, animated)
            fit_contacts(
                writer.stage.GetPrimAtPath("/World/People/" + actor["name"]),
                actor.get("event") or actor.get("activity"),
            )
        else:
            add_person(writer, actor, looks, duration_s, body, motion)
    far = 2 * math.hypot(hall["length"], hall["depth"], hall["height"]) / 2 + 10
    writer.camera(CAMERA_FOVY_DEG, CAMERA_ASPECT, CAMERA_NEAR_M, far, CAMERA_AXES)
    for t, position, quat in poses:
        writer.camera_pose(world.code(t), position, quat)
    for index, event in enumerate(staged):
        writer.event(
            f"event_{index}",
            event["type"],
            event["start_s"],
            event["end_s"],
            event["actors"],
            robot_passes_s=event["robot_passes_s"],
            position=(event["x"], event["y"]),
        )
    problems = world.validate(writer.stage)
    if problems:
        raise ValueError("world recording is invalid:\n" + "\n".join(problems))
    return writer.save()


def _fetch_textures(out: Path) -> Path:
    import fetch_textures

    return fetch_textures.fetch(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("terminal", type=Path, help="folder written by scenario.py")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument(
        "--go1",
        type=Path,
        nargs="?",
        const=Path("outputs/mujoco/assets/go1"),
        help="Simulate Go1 on the current layout (optional assets path)",
    )
    camera.add_argument("--trace", type=Path, help="robot-trace.csv from walk_robot.py")
    parser.add_argument("--out", type=Path, help="default: <terminal>/world.usdc")
    parser.add_argument(
        "--textures",
        type=Path,
        default=Path("outputs/mujoco/assets/textures"),
        help="CC0 floor textures; fetch_textures.py downloads them if missing",
    )
    parser.add_argument(
        "--screens",
        type=Path,
        default=Path("outputs/mujoco/assets/screens"),
        help="screen pictures, drawn on first use with a downloaded CJK font",
    )
    parser.add_argument(
        "--no-textures",
        action="store_true",
        help="plain floor and flat-colour screens; no download",
    )
    parser.add_argument(
        "--no-bake",
        action="store_true",
        help="leave out the baked indirect light (bake.py)",
    )
    parser.add_argument(
        "--no-people",
        action="store_true",
        help="the scene alone, without people or events",
    )
    parser.add_argument(
        "--cast",
        type=Path,
        help="assignments JSON or a prepared avatars directory for seeded roles",
    )
    args = parser.parse_args()
    textures = None if args.no_textures else _fetch_textures(args.textures)
    screens = None if args.no_textures else args.screens
    print(
        record(
            args.terminal,
            args.out,
            args.trace,
            textures,
            screens,
            with_people=not args.no_people,
            bake_light=not args.no_bake,
            cast=args.cast,
            go1=args.go1,
        )
    )


if __name__ == "__main__":
    main()
