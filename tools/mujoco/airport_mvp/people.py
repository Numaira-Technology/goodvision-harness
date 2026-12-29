"""Articulated people, posed kinematically (no physics) each frame.

A person is a skeleton (SKELETON) carrying proxy shapes (PROXIES): capsules,
spheres, ellipsoids and boxes rigid on its joints. `actor_state` computes where
a person is and how every joint is bent at a time; record_world.py writes that
into the world recording as UsdSkel animation, and every renderer reads it from
there.
Nothing collides.

Scripts are plain dicts so the generator can write them to people.json:

- ``{"kind": "loop", "path": [[x, y], ...], "speed": m/s, "offset_m": m}``
  walks a closed polygon; people on one loop share a speed and never meet.
- ``{"kind": "stand", "x", "y", "yaw_deg"}`` stands with a slight sway.

A standing script may carry an ``"event"``:

- ``{"type": "fall", "start_s", "duration_s"}`` tips forward about the feet
  and stays on the floor.
- ``{"type": "fight", "start_s", "end_s", "phase"}`` punches and lunges toward
  the partner it faces; partners use phases half a cycle apart.
- ``{"type": "weapon"}`` holds a knife forward in the right hand throughout;
  the script also sets ``"knife": true`` so the model has the blade.

Body frame: +X forward, +Y left, +Z up. A hinge about +Y with a positive
angle swings a hanging limb backward, so forward flexion is negative.
"""

from __future__ import annotations

import math
from typing import Protocol

STANDARD_HEIGHT_M = 1.70
BODY_RADIUS_M = 0.3
FALL_PITCH_DEG = 88.0
FIGHT_HZ = 1.6
FIGHT_LUNGE_M = 0.12
JOINTS = (
    "hip_l",
    "knee_l",
    "hip_r",
    "knee_r",
    "shoulder_l",
    "abduct_l",
    "elbow_l",
    "shoulder_r",
    "abduct_r",
    "elbow_r",
)


# A person of standard build (scale 1): each skeleton joint and its origin in
# its parent's frame. The root sits on the floor under the pelvis; a person's
# scale scales the whole body. Hips, knees and elbows bend about +Y; a
# shoulder swings about +Y, then abducts about +X.
SKELETON = (
    ("root", (0.0, 0.0, 0.0)),
    ("root/pelvis", (0.0, 0.0, 0.92)),
    ("root/pelvis/thigh_l", (0.0, 0.09, 0.0)),
    ("root/pelvis/thigh_l/shin_l", (0.0, 0.0, -0.44)),
    ("root/pelvis/thigh_r", (0.0, -0.09, 0.0)),
    ("root/pelvis/thigh_r/shin_r", (0.0, 0.0, -0.44)),
    ("root/pelvis/chest", (0.0, 0.0, 0.0)),
    ("root/pelvis/chest/upperarm_l", (0.0, 0.2, 0.47)),
    ("root/pelvis/chest/upperarm_l/forearm_l", (0.0, 0.0, -0.29)),
    ("root/pelvis/chest/upperarm_r", (0.0, -0.2, 0.47)),
    ("root/pelvis/chest/upperarm_r/forearm_r", (0.0, 0.0, -0.29)),
)
JOINT_NAMES = tuple(path.rsplit("/", 1)[-1] for path, _ in SKELETON)

# Proxy shapes, rigid on one joint, in that joint's frame (scale 1):
# (joint, name, shape, centre, size, material, colour), where colour names the
# actor's shirt, trousers or skin, or is an RGB triple. Capsules lie along Z
# with size (radius, half length); spheres (radius,); ellipsoids semi-axes
# (x forward, y left, z up); boxes half extents. A body is wider than deep:
# chest about 0.34 m across and 0.22 deep, the head 0.16 by 0.20 and 0.23
# high (adult anthropometry, rounded).
PROXIES = (
    (
        "pelvis",
        "torso",
        "ellipsoid",
        (0, 0, 0.30),
        (0.11, 0.17, 0.26),
        "cloth",
        "shirt",
    ),
    (
        "pelvis",
        "shoulders",
        "ellipsoid",
        (0, 0, 0.46),
        (0.10, 0.22, 0.07),
        "cloth",
        "shirt",
    ),
    (
        "pelvis",
        "hips",
        "ellipsoid",
        (0, 0, 0.02),
        (0.11, 0.16, 0.12),
        "cloth",
        "trousers",
    ),
    ("pelvis", "neck", "capsule", (0, 0, 0.57), (0.05, 0.04), "skin", "skin"),
    (
        "pelvis",
        "head",
        "ellipsoid",
        (0.01, 0, 0.69),
        (0.10, 0.08, 0.115),
        "skin",
        "skin",
    ),
    (
        "pelvis",
        "hair",
        "ellipsoid",
        (-0.015, 0, 0.725),
        (0.10, 0.085, 0.09),
        "cloth",
        (0.10, 0.08, 0.06),
    ),
    ("thigh_l", "thigh_l", "capsule", (0, 0, -0.22), (0.07, 0.22), "cloth", "trousers"),
    ("shin_l", "shin_l", "capsule", (0, 0, -0.21), (0.055, 0.21), "cloth", "trousers"),
    (
        "shin_l",
        "shoe_l",
        "box",
        (0.05, 0, -0.45),
        (0.11, 0.045, 0.03),
        "rubber",
        (0.12, 0.12, 0.12),
    ),
    ("thigh_r", "thigh_r", "capsule", (0, 0, -0.22), (0.07, 0.22), "cloth", "trousers"),
    ("shin_r", "shin_r", "capsule", (0, 0, -0.21), (0.055, 0.21), "cloth", "trousers"),
    (
        "shin_r",
        "shoe_r",
        "box",
        (0.05, 0, -0.45),
        (0.11, 0.045, 0.03),
        "rubber",
        (0.12, 0.12, 0.12),
    ),
    (
        "upperarm_l",
        "upperarm_l",
        "capsule",
        (0, 0, -0.145),
        (0.045, 0.145),
        "cloth",
        "shirt",
    ),
    (
        "forearm_l",
        "forearm_l",
        "capsule",
        (0, 0, -0.125),
        (0.04, 0.125),
        "skin",
        "skin",
    ),
    (
        "forearm_l",
        "hand_l",
        "ellipsoid",
        (0, 0, -0.3),
        (0.045, 0.02, 0.08),
        "skin",
        "skin",
    ),
    (
        "upperarm_r",
        "upperarm_r",
        "capsule",
        (0, 0, -0.145),
        (0.045, 0.145),
        "cloth",
        "shirt",
    ),
    (
        "forearm_r",
        "forearm_r",
        "capsule",
        (0, 0, -0.125),
        (0.04, 0.125),
        "skin",
        "skin",
    ),
    (
        "forearm_r",
        "hand_r",
        "ellipsoid",
        (0, 0, -0.3),
        (0.045, 0.02, 0.08),
        "skin",
        "skin",
    ),
)
# A knife in the right hand, blade forward when the forearm hangs down.
KNIFE_PROXIES = (
    (
        "forearm_r",
        "knife_handle",
        "box",
        (0.02, 0, -0.29),
        (0.05, 0.014, 0.018),
        "rubber",
        (0.08, 0.08, 0.08),
    ),
    (
        "forearm_r",
        "knife_blade",
        "box",
        (0.19, 0, -0.29),
        (0.12, 0.006, 0.022),
        "blade",
        (0.80, 0.82, 0.85),
    ),
)
WALK_STRIDE_M = 1.3  # per gait cycle, at scale 1


def proxies(actor: dict) -> list[tuple]:
    """The actor's proxy shapes with colours resolved to RGB."""
    shapes = PROXIES + (KNIFE_PROXIES if actor.get("knife") else ())
    out = []
    for joint, name, shape, centre, size, material, colour in shapes:
        if isinstance(colour, str):
            colour = tuple(float(v) for v in actor[colour].split()[:3])
        out.append((joint, name, shape, centre, size, material, colour))
    return out


def _axis_quat(axis: str, angle: float) -> tuple[float, float, float, float]:
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    return (c, s, 0.0, 0.0) if axis == "x" else (c, 0.0, s, 0.0)


def _mul(a, b) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def joint_rotations(
    joints: dict[str, float],
) -> list[tuple[float, float, float, float]]:
    """Each skeleton joint's rotation (w, x, y, z) from the hinge angles."""
    out = []
    for name in JOINT_NAMES:
        part, _, side = name.partition("_")
        if part == "thigh":
            out.append(_axis_quat("y", joints[f"hip_{side}"]))
        elif part == "shin":
            out.append(_axis_quat("y", joints[f"knee_{side}"]))
        elif part == "upperarm":
            out.append(
                _mul(
                    _axis_quat("y", joints[f"shoulder_{side}"]),
                    _axis_quat("x", joints[f"abduct_{side}"]),
                )
            )
        elif part == "forearm":
            out.append(_axis_quat("y", joints[f"elbow_{side}"]))
        else:
            out.append((1.0, 0.0, 0.0, 0.0))
    return out


def walk_cycle(cycles: float) -> tuple[list, tuple[float, float, float]]:
    """Joint rotations and root lift of the walk, cycles strides in."""
    phase = 2 * math.pi * cycles
    return joint_rotations(walking_joints(phase)), (
        0.0,
        0.0,
        0.02 * abs(math.cos(phase)),
    )


def _loop_point(path: list[list[float]], distance: float) -> tuple[float, float, float]:
    """Position and heading (degrees) at a distance along a closed polygon."""
    edges = list(zip(path, path[1:] + path[:1], strict=True))
    perimeter = sum(math.dist(a, b) for a, b in edges)
    remaining = distance % perimeter
    for (ax, ay), (bx, by) in edges:
        length = math.hypot(bx - ax, by - ay)
        if remaining <= length:
            f = remaining / length
            return (
                ax + (bx - ax) * f,
                ay + (by - ay) * f,
                math.degrees(math.atan2(by - ay, bx - ax)),
            )
        remaining -= length
    raise AssertionError("unreachable: distance is reduced modulo the perimeter")


def walking_joints(phase: float) -> dict[str, float]:
    swing = math.sin(phase)
    return {
        "hip_l": -0.42 * swing,
        "hip_r": 0.42 * swing,
        "knee_l": 0.55 * max(0.0, math.sin(phase + 1.2)),
        "knee_r": 0.55 * max(0.0, math.sin(phase + 1.2 + math.pi)),
        "shoulder_l": 0.35 * swing,
        "shoulder_r": -0.35 * swing,
        "abduct_l": 0.08,
        "abduct_r": -0.08,
        "elbow_l": -0.25,
        "elbow_r": -0.25,
    }


def standing_joints(t: float, seed: float) -> dict[str, float]:
    sway = 0.04 * math.sin(0.7 * t + seed)
    return {
        "hip_l": sway,
        "hip_r": -sway,
        "knee_l": 0.05,
        "knee_r": 0.05,
        "shoulder_l": 0.05 + sway,
        "shoulder_r": 0.05 - sway,
        "abduct_l": 0.1,
        "abduct_r": -0.1,
        "elbow_l": -0.3,
        "elbow_r": -0.3,
    }


def _fall(state: dict, event: dict, t: float) -> None:
    progress = min(max((t - event["start_s"]) / event["duration_s"], 0.0), 1.0)
    ease = progress * progress  # accelerates like a topple
    state["pitch_deg"] = FALL_PITCH_DEG * ease
    state["z"] = 0.13 * ease  # keeps the torso capsule above the floor
    joints = state["joints"]
    joints.update(
        shoulder_l=-2.4 * ease,
        shoulder_r=-2.2 * ease,
        elbow_l=-0.4 * ease,
        elbow_r=-0.6 * ease,
        knee_l=0.35 * ease,
        knee_r=0.15 * ease,
    )


def _fight(state: dict, event: dict, t: float) -> None:
    if not event["start_s"] <= t <= event["end_s"]:
        return
    cycle = 2 * math.pi * FIGHT_HZ * (t - event["start_s"]) + event["phase"]
    lunge = FIGHT_LUNGE_M * math.sin(cycle)
    yaw = math.radians(state["yaw_deg"])
    state["x"] += lunge * math.cos(yaw)
    state["y"] += lunge * math.sin(yaw)
    state["pitch_deg"] = 8.0 * math.sin(cycle)
    state["yaw_deg"] += 10.0 * math.sin(0.5 * cycle)
    right = max(0.0, math.sin(2 * cycle))
    left = max(0.0, -math.sin(2 * cycle))
    state["joints"].update(
        shoulder_r=-1.0 - 0.6 * right,
        elbow_r=-1.6 + 1.5 * right,
        shoulder_l=-1.0 - 0.6 * left,
        elbow_l=-1.6 + 1.5 * left,
        abduct_l=0.25,
        abduct_r=-0.25,
        hip_l=-0.25,
        hip_r=0.2,
        knee_l=0.3,
        knee_r=0.25,
    )


def _weapon(state: dict) -> None:
    state["joints"].update(shoulder_r=-0.45, elbow_r=-0.75, abduct_r=-0.15)


def actor_state(script: dict, t: float) -> dict:
    """Pose at time t, including any event the script carries."""
    state = _base_state(script, t)
    event = script.get("event")
    if event is None:
        return state
    if event["type"] == "fall":
        _fall(state, event, t)
    elif event["type"] == "fight":
        _fight(state, event, t)
    elif event["type"] == "weapon":
        _weapon(state)
    else:
        raise ValueError(
            f"unknown event {event['type']!r}; expected fall, fight or weapon"
        )
    return state


def _base_state(script: dict, t: float) -> dict:
    """Pose at time t: x, y, z offset, yaw/pitch (degrees) and joint angles."""
    scale = script.get("scale", 1.0)
    if script["kind"] == "loop":
        distance = script["offset_m"] + script["speed"] * t
        x, y, yaw = _loop_point(script["path"], distance)
        stride = WALK_STRIDE_M * scale
        phase = 2 * math.pi * distance / stride
        return {
            "x": x,
            "y": y,
            "z": 0.02 * scale * abs(math.cos(phase)),
            "yaw_deg": yaw,
            "pitch_deg": 0.0,
            "joints": walking_joints(phase),
        }
    if script["kind"] == "stand":
        seed = script.get("sway_seed", 0.0)
        return {
            "x": script["x"],
            "y": script["y"],
            "z": 0.0,
            "yaw_deg": script["yaw_deg"] + 3 * math.sin(0.3 * t + seed),
            "pitch_deg": 0.0,
            "joints": standing_joints(t, seed),
        }
    raise ValueError(f"unknown actor kind {script['kind']!r}; expected loop or stand")


def heading_quat(yaw_deg: float, pitch_deg: float) -> tuple[float, float, float, float]:
    """Yaw about +Z, then pitch about the body's +Y (positive tips forward)."""
    cy, sy = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    cp, sp = (
        math.cos(math.radians(pitch_deg) / 2),
        math.sin(math.radians(pitch_deg) / 2),
    )
    return (cy * cp, -sy * sp, cy * sp, sy * cp)


# The seam for better people. SKELETON is the contract: a body dresses it,
# a motion source moves it, and record_world.py writes both into the world
# recording (UsdSkel), which every renderer reads. Capsules and scripted
# motion are the first of each; a skinned body or motion capture retargeted
# onto SKELETON slots in without touching the scenario or the renderers.


class Body(Protocol):
    """How a person looks on SKELETON."""

    def dress(
        self, writer, root, actor: dict, bind: dict[str, list[float]], looks
    ) -> None:
        """Write the person's geometry under root, bound to its joints.

        bind is each joint's position in the rest pose, by joint name;
        looks(material, rgba) gives a material.
        """
        ...


class Motion(Protocol):
    """How SKELETON moves."""

    def walk_cycle(self, cycles: float) -> tuple[list, tuple[float, float, float]]:
        """Joint rotations and root translation at a point of the stride."""
        ...

    def stand(self, t: float, seed: float) -> list:
        """Joint rotations of an idle stand at t."""
        ...

    def state(self, script: dict, t: float) -> dict:
        """Where the person is and how it is posed at t: x, y, z, yaw_deg,
        pitch_deg and rotations (one per joint), events included."""
        ...


class CapsuleBody:
    """Rigid proxy shapes on the joints (PROXIES)."""

    shapes = staticmethod(proxies)

    def dress(
        self, writer, root, actor: dict, bind: dict[str, list[float]], looks
    ) -> None:
        parent = str(root.GetPath())
        indices = {name: i for i, name in enumerate(bind)}
        for joint, proxy, shape, centre, size, material, rgb in self.shapes(actor):
            at = [b + c for b, c in zip(bind[joint], centre, strict=True)]
            if shape == "capsule":
                gprim = writer.capsule(parent, proxy, at, size[0], size[1])
            elif shape == "sphere":
                gprim = writer.sphere(parent, proxy, at, size[0])
            elif shape == "ellipsoid":
                gprim = writer.ellipsoid(parent, proxy, at, size)
            elif shape == "box":
                gprim = writer.box(parent, proxy, at, size)
            else:
                raise ValueError(f"{proxy}: no proxy shape {shape!r}; see PROXIES")
            writer.proxy(root, indices[joint], gprim, looks(material, [*rgb, 1.0]))


class ScriptedMotion:
    """Gaits and events written as joint-angle curves in this module."""

    def walk_cycle(self, cycles: float) -> tuple[list, tuple[float, float, float]]:
        return walk_cycle(cycles)

    def stand(self, t: float, seed: float) -> list:
        return joint_rotations(standing_joints(t, seed))

    def state(self, script: dict, t: float) -> dict:
        state = actor_state(script, t)
        return {**state, "rotations": joint_rotations(state["joints"])}


CAPSULES = CapsuleBody()
SCRIPTED = ScriptedMotion()
