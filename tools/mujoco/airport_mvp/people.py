"""Articulated people, posed kinematically (no physics) each frame.

A person is a free-floating MuJoCo body built from capsules with hinge joints
at the hips, knees, shoulders and elbows. Each frame, `actor_state` computes
where the person is and how every joint is bent; `Crowd.pose` writes that into
`MjData.qpos`, and `mj_forward` places the limbs. Nothing collides.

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


def humanoid_xml(
    name: str, scale: float, shirt: str, trousers: str, skin: str, knife: bool = False
) -> str:
    """MJCF for one person, pelvis-rooted, standing on z = 0 when unposed."""
    s = scale
    pelvis_z = 0.92 * s
    # Blade along the hand's +X: forward when the forearm hangs down.
    blade = (
        f"""
            <geom name="{name}_knife_handle" type="box" pos="0.02 0 {-0.29 * s:.3f}" size="0.05 0.014 0.018" material="rubber" rgba="0.08 0.08 0.08 1"/>
            <geom name="{name}_knife_blade" type="box" pos="0.19 0 {-0.29 * s:.3f}" size="0.12 0.006 0.022" material="blade" rgba="0.80 0.82 0.85 1"/>"""
        if knife
        else ""
    )

    def leg(side: str, y: float) -> str:
        return f"""
      <body name="{name}_thigh_{side}" pos="0 {y:.3f} 0">
        <joint name="{name}_hip_{side}" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-0.44 * s:.3f}" size="{0.07 * s:.3f}" material="cloth" rgba="{trousers}"/>
        <body name="{name}_shin_{side}" pos="0 0 {-0.44 * s:.3f}">
          <joint name="{name}_knee_{side}" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.42 * s:.3f}" size="{0.055 * s:.3f}" material="cloth" rgba="{trousers}"/>
          <geom type="box" pos="{0.05 * s:.3f} 0 {-0.45 * s:.3f}" size="{0.11 * s:.3f} {0.045 * s:.3f} {0.03 * s:.3f}" material="rubber" rgba="0.12 0.12 0.12 1"/>
        </body>
      </body>"""

    def arm(side: str, y: float) -> str:
        return f"""
        <body name="{name}_upperarm_{side}" pos="0 {y:.3f} {0.47 * s:.3f}">
          <joint name="{name}_shoulder_{side}" type="hinge" axis="0 1 0"/>
          <joint name="{name}_abduct_{side}" type="hinge" axis="1 0 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.29 * s:.3f}" size="{0.045 * s:.3f}" material="cloth" rgba="{shirt}"/>
          <body name="{name}_forearm_{side}" pos="0 0 {-0.29 * s:.3f}">
            <joint name="{name}_elbow_{side}" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-0.25 * s:.3f}" size="{0.04 * s:.3f}" material="skin" rgba="{skin}"/>
            <geom type="sphere" pos="0 0 {-0.29 * s:.3f}" size="{0.05 * s:.3f}" material="skin" rgba="{skin}"/>{blade if side == "r" else ""}
          </body>
        </body>"""

    return f"""
    <body name="{name}" pos="0 0 {pelvis_z:.3f}">
      <freejoint name="{name}_root"/>
      <geom type="capsule" fromto="0 0 0.02 0 0 {0.48 * s:.3f}" size="{0.15 * s:.3f}" material="cloth" rgba="{shirt}"/>
      <geom type="sphere" pos="0 0 {0.67 * s:.3f}" size="{0.11 * s:.3f}" material="skin" rgba="{skin}"/>
      <geom type="sphere" pos="{-0.02 * s:.3f} 0 {0.71 * s:.3f}" size="{0.10 * s:.3f}" material="cloth" rgba="0.10 0.08 0.06 1"/>
      {leg("l", 0.09 * s)}{leg("r", -0.09 * s)}
      <body name="{name}_chest" pos="0 0 0">{arm("l", 0.2 * s)}{arm("r", -0.2 * s)}
      </body>
    </body>"""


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
        stride = 1.3 * scale
        phase = 2 * math.pi * distance / stride
        return {
            "x": x,
            "y": y,
            "z": 0.02 * abs(math.cos(phase)),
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


def _quat(yaw_deg: float, pitch_deg: float) -> tuple[float, float, float, float]:
    """Yaw about +Z, then pitch about the body's +Y (positive tips forward)."""
    cy, sy = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    cp, sp = (
        math.cos(math.radians(pitch_deg) / 2),
        math.sin(math.radians(pitch_deg) / 2),
    )
    return (cy * cp, -sy * sp, cy * sp, sy * cp)


class Crowd:
    """The actors of one compiled model, posed into its data frame by frame.

    Each joint's qpos index is looked up once, here, and belongs to this
    model: a cache keyed by id(model) handed a new model the indices of a
    freed one at the same address, posing people with the wrong joints.
    """

    def __init__(self, model, actors: list[dict]) -> None:
        import mujoco

        self.actors = actors
        self.addresses = {
            actor["name"]: {
                joint: int(
                    model.jnt_qposadr[
                        mujoco.mj_name2id(
                            model, mujoco.mjtObj.mjOBJ_JOINT, f"{actor['name']}_{joint}"
                        )
                    ]
                )
                for joint in ("root", *JOINTS)
            }
            for actor in actors
        }

    def pose(self, data, t: float) -> None:
        """Write every actor's pose at time t into data.qpos."""
        for actor in self.actors:
            state = actor_state(actor, t)
            scale = actor.get("scale", 1.0)
            addresses = self.addresses[actor["name"]]
            root = addresses["root"]
            pitch = math.radians(state["pitch_deg"])
            pelvis = 0.92 * scale
            # Pitch pivots about the feet, so a tipped body keeps its feet planted.
            forward = pelvis * math.sin(pitch)
            yaw = math.radians(state["yaw_deg"])
            data.qpos[root : root + 3] = (
                state["x"] + forward * math.cos(yaw),
                state["y"] + forward * math.sin(yaw),
                pelvis * math.cos(pitch) + state["z"],
            )
            data.qpos[root + 3 : root + 7] = _quat(state["yaw_deg"], state["pitch_deg"])
            for joint, angle in state["joints"].items():
                data.qpos[addresses[joint]] = angle
