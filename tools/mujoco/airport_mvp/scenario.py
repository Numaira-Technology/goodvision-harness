"""Play a scenario in a scene: the patrol route, people and staged events.

    python tools/mujoco/airport_mvp/scenario.py --layout xiangan-t1 --seed 7 \
        --out outputs/mujoco/xiangan-7

Writes layout.json (the hall as named primitives, each with a semantic class
and a material), people.json (scripts for the walking, queuing and event
people), events.json (the staged events), route.json and scene.json (bounds
and counts). record_world.py turns these, with the robot's walk, into the
world recording every renderer reads. Needs only the standard library.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from dataclasses import replace
from pathlib import Path

from hall import SIDE, Hall, Scene, frange, maze_rows
from layouts.generated import GeneratedScene
from lighting import light_hall
from variation import DEMO, Variation
from variation import sample as sample_variation

LAYOUT_SCHEMA = "goodvision.sim.layout"
LAYOUT_VERSION = 5  # 2: every object has a semantic class; 3: lights; 4: screens;
# 5: luminaires aim


def corridors(hall: Hall, layout: dict) -> dict:
    """Centre lines the robot patrols; people keep to one side of each.

    The landside aisle runs along y_main, the far aisle along y_far, and the
    island aisles near each midpoint, allowing for local obstacles. The scene
    gives y_main and x_east (where the hall ends for patrols) in its layout,
    and may give y_far; by default it runs just past the islands' far ends.
    """
    return {
        "y_main": layout["y_main"],
        "y_far": layout.get("y_far", layout["island_y0"] + hall.island_length + 2.5),
        "aisle_xs": [
            (a + b) / 2 + layout.get("aisle_offsets", {}).get(i, 0.0)
            for i, (a, b) in enumerate(itertools.pairwise(layout["island_xs"]))
        ],
        "x_west": -hall.length / 2 + 6,
        "x_east": layout["x_east"],
    }


def patrol_route(hall: Hall, layout: dict, speed: float, turn_s: float) -> list[dict]:
    """Main landside aisle west to east, then serpentine through island aisles."""
    lanes = corridors(hall, layout)
    y_main, y_far, aisles = lanes["y_main"], lanes["y_far"], lanes["aisle_xs"]
    points = [(layout.get("route_start_x", -hall.length / 2 + 4), y_main)]
    for n, x in enumerate(aisles):
        near, far = (y_main, y_far) if n % 2 == 0 else (y_far, y_main)
        points += [(x, near), (x, far)]
    points.append((layout["route_end_x"], points[-1][1]))
    return _timed(points, speed, turn_s)


def _timed(
    points: list[tuple[float, float]], speed: float, turn_s: float
) -> list[dict]:
    waypoints: list[dict] = []
    t = 0.0
    yaw = math.degrees(
        math.atan2(points[1][1] - points[0][1], points[1][0] - points[0][0])
    )
    waypoints.append(
        {"t_s": 0.0, "x": points[0][0], "y": points[0][1], "yaw_deg": round(yaw, 2)}
    )
    for (ax, ay), (bx, by) in itertools.pairwise(points):
        heading = math.degrees(math.atan2(by - ay, bx - ax))
        turn = (heading - yaw + 180) % 360 - 180
        if abs(turn) > 1:
            t += turn_s * abs(turn) / 90
            yaw += turn
            waypoints.append(
                {"t_s": round(t, 3), "x": ax, "y": ay, "yaw_deg": round(yaw, 2)}
            )
        t += math.hypot(bx - ax, by - ay) / speed
        waypoints.append(
            {
                "t_s": round(t, 3),
                "x": round(bx, 3),
                "y": round(by, 3),
                "yaw_deg": round(yaw, 2),
            }
        )
    return waypoints


def truncate_route(waypoints: list[dict], max_seconds: float) -> list[dict]:
    """The route up to max_seconds, ending where the robot is then: the last
    leg is cut, not dropped, since a leg can take longer than max_seconds."""
    if max_seconds <= 0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds}")
    kept = [w for w in waypoints if w["t_s"] <= max_seconds]
    if len(kept) == len(waypoints) or kept[-1]["t_s"] == max_seconds:
        return kept
    a, b = kept[-1], waypoints[len(kept)]
    f = (max_seconds - a["t_s"]) / (b["t_s"] - a["t_s"])
    end = {"t_s": round(max_seconds, 3)}
    for key in ("x", "y", "yaw_deg"):
        end[key] = round(a[key] + f * (b[key] - a[key]), 3)
    return [*kept, end]


SHIRTS = [
    "0.80 0.20 0.20 1",
    "0.20 0.35 0.75 1",
    "0.95 0.95 0.92 1",
    "0.15 0.15 0.17 1",
    "0.90 0.70 0.15 1",
    "0.25 0.60 0.35 1",
    "0.55 0.30 0.60 1",
    "0.60 0.62 0.65 1",
]
TROUSERS = ["0.12 0.14 0.22 1", "0.20 0.20 0.20 1", "0.45 0.38 0.30 1"]
SKIN = ["0.95 0.80 0.68 1", "0.85 0.65 0.50 1", "0.62 0.44 0.32 1", "0.42 0.30 0.22 1"]


def dresser(rng: random.Random):
    def dress(name: str) -> dict:
        return {
            "name": name,
            "scale": round(rng.uniform(0.92, 1.08), 3),
            "shirt": rng.choice(SHIRTS),
            "trousers": rng.choice(TROUSERS),
            "skin": rng.choice(SKIN),
        }

    return dress


def _crowd(n: int, scale: float, most: int | None = None) -> int:
    """n people scaled by the crowd's density, at most most."""
    n = round(n * scale)
    return n if most is None else min(n, most)


def place_people(
    hall: Hall, layout: dict, rng: random.Random, crowd: float = 1.0
) -> list[dict]:
    """Walkers loop beside each robot corridor; others queue at counters.

    Walkers keep to the landside side of the main aisle, the airside side of
    the far aisle and a separate strip along each island aisle, at least 1.5 m from
    the robot's centre line. Everyone on one loop walks at the same speed with
    equal spacing, so nobody meets.
    """
    lanes = corridors(hall, layout)
    xw, xe = lanes["x_west"], lanes["x_east"]
    # Landside of the main aisle and airside of the far aisle.
    y_a, y_b = lanes["y_main"] - 3.4, lanes["y_main"] - 1.8
    y_c, y_d = lanes["y_far"] + 1.8, lanes["y_far"] + 2.7
    x_far = layout["island_xs"][0] - 4
    loops = [
        (
            [[xw, y_a], [xe, y_a], [xe, y_b], [xw, y_b]],
            _crowd(rng.randint(4, 8), crowd),
        ),
        (
            [[x_far, y_c], [xe, y_c], [xe, y_d], [x_far, y_d]],
            _crowd(rng.randint(2, 5), crowd),
        ),
    ]
    y0, y1 = layout["island_y0"] + 1.0, layout["island_y0"] + hall.island_length - 1
    for i, x in enumerate(lanes["aisle_xs"]):
        left, right = layout.get("walking_lanes", {}).get(i, (x - 3.2, x - 1.8))
        loops.append(
            (
                [[left, y0], [right, y0], [right, y1], [left, y1]],
                _crowd(rng.randint(1, 3), crowd),
            )
        )

    dress = dresser(rng)
    actors: list[dict] = []
    for loop_index, (path, count) in enumerate(loops):
        perimeter = sum(
            math.dist(a, b) for a, b in zip(path, path[1:] + path[:1], strict=True)
        )
        speed = round(rng.uniform(1.0, 1.4), 2)
        start = rng.uniform(0, perimeter)
        for n in range(count):
            actor = dress(f"walker_{loop_index}_{n}")
            actor.update(
                kind="loop",
                path=path,
                speed=speed,
                offset_m=round(start + n * perimeter / count, 3),
            )
            actors.append(actor)

    y0 = layout["island_y0"]
    rows = maze_rows(hall)
    spots = list(frange(y0 + 2.0, y0 + hall.island_length - 2.0, 0.9))
    for k, cx in enumerate(layout["island_xs"]):
        for side in (-1, 1):
            face = cx + side * hall.island.counter_face_m
            facing = 180.0 if side > 0 else 0.0
            desks = [y0 + dy for dy in hall.island.row(side)]
            # The served passenger stands 0.7 m from the desk.
            places = [
                (face + side * 0.7, y, facing)
                for y in rng.sample(desks, _crowd(rng.randint(1, 4), crowd, len(desks)))
            ]
            # Others wait in the maze lanes, facing along the lane.
            for front, back in itertools.pairwise(rows):
                lane_x = face + side * (front + back) / 2
                n = _crowd(rng.randint(0, 4), crowd, len(spots))
                for y in rng.sample(spots, n):
                    places.append((lane_x, y, rng.choice([90.0, -90.0])))
            for n, (x, y, yaw) in enumerate(places):
                actor = dress(f"queue_{k}_{SIDE[side]}_{n}")
                actor.update(
                    kind="stand",
                    x=round(x, 3),
                    y=round(y, 3),
                    yaw_deg=yaw,
                    sway_seed=round(rng.uniform(0, 6.28), 3),
                )
                actors.append(actor)
    return actors


EVENT_TYPES = ("fall", "fight", "weapon")
FIGHT_S = 8.0
SEE_AHEAD_M = 8.0


def place_events(
    hall: Hall,
    layout: dict,
    waypoints: list[dict],
    kinds: list[str],
    rng: random.Random,
    dress,
) -> tuple[list[dict], list[dict]]:
    """Stage each event on its own straight stretch of the patrol.

    An event sits on the side of the corridor that walkers leave free: north
    of the landside aisle, south of the far aisle, east of an island aisle. It
    starts when the robot is about SEE_AHEAD_M away and approaching, so the
    camera can see it unfold. Fallers and fighters face along the corridor,
    so a fallen body lies along the aisle rather than into the counters.
    """
    lanes = corridors(hall, layout)
    stretches = []
    for a, b in itertools.pairwise(waypoints):
        length = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        if length >= 18:
            stretches.append((a, b, length))
    if len(stretches) < len(kinds):
        raise ValueError(
            f"{len(kinds)} events need as many straight stretches of 18 m; this "
            f"route has {len(stretches)}. Use more islands or fewer events."
        )
    chosen = rng.sample(stretches, len(kinds))
    chosen.sort(key=lambda stretch: stretch[0]["t_s"])
    events, actors = [], []
    for index, (kind, (a, b, length)) in enumerate(zip(kinds, chosen, strict=True)):
        along = rng.uniform(0.55, 0.85) * length
        ux, uy = (b["x"] - a["x"]) / length, (b["y"] - a["y"]) / length
        pass_s = a["t_s"] + (b["t_s"] - a["t_s"]) * along / length
        start_s = round(
            max(a["t_s"], pass_s - SEE_AHEAD_M / (length / (b["t_s"] - a["t_s"]))), 2
        )
        x, y = a["x"] + ux * along, a["y"] + uy * along
        if abs(uy) < 0.5 and abs(y - lanes["y_main"]) < 1:
            y += 2.3
        elif abs(uy) < 0.5:
            y -= 1.6
        else:
            x += 2.5
        facing = math.degrees(math.atan2(uy, ux)) + rng.choice([0.0, 180.0])
        names = []
        if kind == "fight":
            fx, fy = (
                0.45 * math.cos(math.radians(facing)),
                0.45 * math.sin(math.radians(facing)),
            )
            for n, (sign, phase) in enumerate([(-1, 0.0), (1, math.pi)]):
                actor = dress(f"event_{index}_fight_{n}")
                actor.update(
                    kind="stand",
                    x=round(x + sign * fx, 3),
                    y=round(y + sign * fy, 3),
                    yaw_deg=facing if sign < 0 else facing + 180.0,
                    sway_seed=0.0,
                    event={
                        "type": "fight",
                        "start_s": start_s,
                        "end_s": start_s + FIGHT_S,
                        "phase": phase,
                    },
                )
                actors.append(actor)
                names.append(actor["name"])
            end_s = start_s + FIGHT_S
        else:
            actor = dress(f"event_{index}_{kind}")
            actor.update(
                kind="stand",
                x=round(x, 3),
                y=round(y, 3),
                yaw_deg=facing,
                sway_seed=0.0,
            )
            if kind == "fall":
                actor["event"] = {"type": "fall", "start_s": start_s, "duration_s": 1.0}
                end_s = waypoints[-1]["t_s"]
            else:
                actor["event"] = {"type": "weapon"}
                actor["knife"] = True
                start_s, end_s = 0.0, waypoints[-1]["t_s"]
            actors.append(actor)
            names.append(actor["name"])
        events.append(
            {
                "type": kind,
                "actors": names,
                "start_s": start_s,
                "end_s": round(end_s, 2),
                "x": round(x, 3),
                "y": round(y, 3),
                "robot_passes_s": round(pass_s, 2),
            }
        )
    return events, actors


def generate(
    out: Path,
    seed: int = 0,
    scene: Scene | None = None,
    speed: float = 1.2,
    max_seconds: float | None = None,
    events: tuple[str, ...] = EVENT_TYPES,
    variation: Variation = DEMO,
    t1_profile: Path | str | None = None,
) -> dict:
    """Write layout.json, route, people and events; return the report.

    The scene builds the hall (default: a seeded GeneratedScene); the seed
    then places people and events in it. The variation sets the colours,
    light, crowd and camera (variation.DEMO: as the site looks).
    """
    scene = scene or GeneratedScene()
    rng = random.Random(seed)
    hall = scene.hall(rng)
    layout = scene.build(hall, rng, variation)
    controls = None
    if t1_profile is not None:
        if scene.name != "xiangan-t1":
            raise ValueError("T1 controls require --layout xiangan-t1")
        from kiosk_rows import arrange
        from layouts.xiangan_t1 import ISLAND_LETTERS
        from t1_profile import aim_sun, apply, resolve

        controls = resolve(
            None if t1_profile == "sample" else Path(t1_profile), seed, ISLAND_LETTERS
        )
        apply(hall.objects, controls, ISLAND_LETTERS)
        arrange(hall, ISLAND_LETTERS, controls.get("kiosk_rows", {}))
        if "bridge_garden_seed" in controls:
            import bridge_garden

            bridge_garden.fit(hall, controls["bridge_garden_seed"])
        if controls.get("bridge_barriers"):
            import bridge_barriers

            bridge_barriers.fit(hall, controls["bridge_barriers"])
        # Both fitted bays add a column on the former centreline. Pass on
        # the inward side, away from the kiosk banks. Mirrored offsets
        # keep total travel and number of turns unchanged.
        layout["aisle_offsets"].update({0: 2.5, len(layout["island_xs"]) - 2: -2.5})
        variation = replace(
            variation,
            daylight_scale=controls["daylight"],
            luminaire_scale=controls["electric"],
        )
    waypoints = patrol_route(hall, layout, speed, turn_s=1.5)
    if max_seconds is not None:
        waypoints = truncate_route(waypoints, max_seconds)
    # People draw from their own stream, so adding them leaves the hall and
    # route of an existing seed unchanged.
    actors = place_people(
        hall, layout, random.Random(f"{seed}-people"), variation.crowd_scale
    )
    events_rng = random.Random(f"{seed}-events")
    staged, event_actors = place_events(
        hall, layout, waypoints, list(events), events_rng, dresser(events_rng)
    )
    actors += event_actors
    out.mkdir(parents=True, exist_ok=True)
    layout_doc = {
        "schema": LAYOUT_SCHEMA,
        "version": LAYOUT_VERSION,
        "name": f"{scene.name}-{seed}",
        "seed": seed,
        "hall": {"length": hall.length, "depth": hall.depth, "height": hall.height},
        "objects": hall.objects,
        # Its own stream, so lighting leaves the hall, people and route alone.
        "lights": light_hall(hall, random.Random(f"{seed}-lights"), scene, variation),
    }
    if controls is not None:
        aim_sun(layout_doc["lights"]["daylight"], controls)
        layout_doc["t1_profile"] = controls
    (out / "layout.json").write_text(
        json.dumps(layout_doc, indent=1) + "\n", encoding="utf-8"
    )
    (out / "people.json").write_text(
        json.dumps({"actors": actors}, indent=2) + "\n", encoding="utf-8"
    )
    (out / "events.json").write_text(
        json.dumps({"events": staged}, indent=2) + "\n", encoding="utf-8"
    )
    route = {
        "camera_height_m": variation.camera_height_m,
        "camera_pitch_deg": variation.camera_pitch_deg,
        "speed_m_s": speed,
        "waypoints": waypoints,
    }
    (out / "route.json").write_text(
        json.dumps(route, indent=2) + "\n", encoding="utf-8"
    )
    # The landing visible through the departure slab sits below the walk.
    bottom = min(
        (
            obj["pos"][2] - obj["size"][2]
            for obj in hall.objects
            if obj["class"] == "floor" and obj["shape"] == "box"
        ),
        default=-0.1,
    )
    # T1's central roof sits above the nominal hall ceiling.
    top = max(
        (
            obj["pos"][2] + obj["size"][2]
            for obj in hall.objects
            if obj["name"] == "skylight_glazing" and obj["shape"] == "box"
        ),
        default=hall.height,
    )
    report = {
        "seed": seed,
        "islands": hall.islands,
        "hall_length_m": hall.length,
        "counter_pitch_m": hall.counter_pitch,
        "queue_depth_m": hall.queue_depth,
        "aisle_width_m": hall.aisle_width,
        "objects": len(hall.objects),
        "people": len(actors),
        "events": [e["type"] for e in staged],
        "variation": variation.to_json(),
        "route_s": waypoints[-1]["t_s"],
        "bounds_min_m": [-hall.length / 2 - 0.4, -0.2, min(-0.1, bottom)],
        "bounds_max_m": [
            hall.length / 2 + 0.4,
            hall.depth + 0.2,
            max(hall.height, top) + 0.2,
        ],
    }
    (out / "scene.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def layouts() -> dict:
    """The scenes a scenario can play in, by name."""
    from layouts.xiangan_t1 import SCENE as XIANGAN

    return {"generated": None, XIANGAN.name: XIANGAN}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--layout",
        default="generated",
        choices=sorted(layouts()),
        help="xiangan-t1, or a hall generated from the seed (the default)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--length",
        type=float,
        help="generated: hall length along X (m; default: fits the islands)",
    )
    parser.add_argument(
        "--depth", type=float, default=60.0, help="generated: hall depth along Y (m)"
    )
    parser.add_argument(
        "--islands", type=int, help="generated: check-in islands (default: seeded, 4-6)"
    )
    parser.add_argument("--speed", type=float, default=1.2, help="patrol speed (m/s)")
    parser.add_argument(
        "--vary",
        action="store_true",
        help="draw colours, light, crowd and camera from the seed (training); "
        "default: the site as it looks (demo)",
    )
    parser.add_argument(
        "--max-seconds", type=float, help="truncate the route to this duration"
    )
    parser.add_argument(
        "--events",
        default=",".join(EVENT_TYPES),
        help="comma-separated events to stage (fall, fight, weapon), or none",
    )
    parser.add_argument(
        "--t1-profile",
        help="T1 operating state JSON or sample for seeded queues and screens",
    )
    args = parser.parse_args()
    events = () if args.events == "none" else tuple(args.events.split(","))
    unknown = set(events) - set(EVENT_TYPES)
    if unknown:
        parser.error(f"unknown events {sorted(unknown)}; choose from {EVENT_TYPES}")
    scene = layouts()[args.layout] or GeneratedScene(
        args.length, args.depth, args.islands
    )
    variation = sample_variation(args.seed) if args.vary else DEMO
    report = generate(
        args.out,
        args.seed,
        scene,
        args.speed,
        args.max_seconds,
        events,
        variation,
        args.t1_profile,
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
