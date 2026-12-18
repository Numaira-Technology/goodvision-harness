"""Repeatable synthetic operating states for T1."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path

# Visual controls carried together in the studio manifest and USD metadata.
SURFACE_KEYS = (
    "horizon_fill",
    "pane_transmission",
    "stone_tone",
    "stone_body",
    "stone_ior",
    "shaft_haze",
    "roof_neutrality",
    "stone_contrast",
    "stone_relief",
    "soffit_paint",
    "daylight_return",
)
PROGRAMS = ("xiamen", "shandong", "service", "off")
# Longitudinal offsets within the unused margins of a 29 m queue bay.
# Neither island anchors nor the width of the through aisle changes.
QUEUE_LIMIT = 0.35


def sample(seed: int, letters: str) -> dict:
    def island(letter):
        rng = random.Random(f"{seed}-t1-{letter}")
        return dict(
            program=rng.choice(PROGRAMS),
            queue_m=round(rng.uniform(-QUEUE_LIMIT, QUEUE_LIMIT), 3),
        )

    return dict(
        daylight=1.0,
        electric=1.0,
        polish=1.0,
        islands={letter: island(letter) for letter in letters},
    )


def resolve(path: Path | None, seed: int, letters: str) -> dict:
    if path is None:
        values = sample(seed, letters)
    else:
        values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or set(values) - {
        "daylight",
        "direct",
        "skylight_diffuse",
        *SURFACE_KEYS,
        "sun_elevation_deg",
        "sun_azimuth_deg",
        "electric",
        "polish",
        "stone_seed",
        "islands",
        "kiosk_rows",
        "bridge_garden_seed",
        "bridge_barriers",
        "enquiry_program",
    }:
        raise ValueError("Unknown T1 controls")
    import enquiry_design

    led = values.get("enquiry_program", "blue")
    if led not in enquiry_design.PROGRAMS:
        raise ValueError("enquiry_program")
    stone_seed = values.get("stone_seed", 47)
    if type(stone_seed) is not int or not 0 <= stone_seed < 2**32:
        raise ValueError("stone_seed")
    result = {"enquiry_program": led, "stone_seed": stone_seed}
    for field, lo, hi, default in (
        ("daylight", 0, 1.6, 1.0),
        ("direct", 0, 3, 1.0),
        # Blender's approximation of diffuse daylight at the long roof slots.
        # Separate this from direct sun, visible strips and the facade.
        ("skylight_diffuse", 0, 4, 1.0),
        # Art direction only. The USD photometric dome remains in physical units.
        ("horizon_fill", 0, 1.5, 0.0),
        ("pane_transmission", 0.5, 1, 0.744),
        ("stone_tone", 0, 1, 0.0),
        # Relative stone diffuse return, effective IOR and per-face diffuse
        # fraction of shaft glass. These are synthetic material estimates.
        ("stone_body", 0.35, 1.25, 1.0),
        ("stone_ior", 1.345, 1.65, 1.345),
        ("shaft_haze", 0, 0.25, 0.154),
        # Independent of solar direction and installed lamp flux.
        ("roof_neutrality", 0, 1, 0.0),
        ("stone_contrast", 0, 1, 1.0),
        ("stone_relief", 0, 1, 1.0),
        ("soffit_paint", 0, 1, 0.0),
        ("daylight_return", 0, 1, 0.0),
        ("sun_elevation_deg", 0, 90, 79.76),
        ("sun_azimuth_deg", 0, 360, 48.37),
        ("electric", 0, 2, 1.0),
        ("polish", 0.65, 1.4, 1.0),
    ):
        value = values.get(field, default)
        if type(value) not in (float, int) or not lo <= value <= hi:
            raise ValueError(field)
        result[field] = value
    if "bridge_barriers" in values:
        import bridge_barriers

        result["bridge_barriers"] = bridge_barriers.validate(values["bridge_barriers"])
    if "bridge_garden_seed" in values:
        garden = values["bridge_garden_seed"]
        if type(garden) is not int or not 0 <= garden < 2**32:
            raise ValueError("bridge_garden_seed")
        result["bridge_garden_seed"] = garden
    if "kiosk_rows" in values:
        from kiosk_rows import validate

        result["kiosk_rows"] = validate(values["kiosk_rows"], letters)
    supplied = values.get("islands", {})
    if not isinstance(supplied, dict) or set(supplied) - set(letters):
        raise ValueError("unknown island")
    result["islands"] = {}
    for key in letters:
        cfg = supplied.get(key, {})
        if not isinstance(cfg, dict) or set(cfg) - {"program", "queue_m", "artwork"}:
            raise ValueError(key)
        program = cfg.get("program", "xiamen" if key in "FC" else "service")
        shift = cfg.get("queue_m", 0.0)
        if (
            program not in PROGRAMS
            or type(shift) not in (float, int)
            or not -QUEUE_LIMIT <= shift <= QUEUE_LIMIT
        ):
            raise ValueError(f"invalid bay {key}")
        result["islands"][key] = dict(program=program, queue_m=shift)
        # The picture covers the complete UV loop. Supply a matching counter program.
        if "artwork" in cfg:
            if path is None or program == "off" or not isinstance(cfg["artwork"], str):
                raise ValueError(f"invalid artwork for {key}")
            source = (path.parent / cfg["artwork"]).resolve()
            if source.suffix.lower() != ".png" or not source.is_file():
                raise ValueError("Expected a local PNG")
            result["islands"][key].update(
                artwork=str(source),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            )
    return result


def aim_sun(daylight, profile):
    """Angles toward the sun in model coordinates. Record incoming rays."""
    az = math.radians(profile["sun_azimuth_deg"])
    el = math.radians(profile["sun_elevation_deg"])
    daylight["sun_direction"] = [
        -math.cos(el) * math.cos(az),
        -math.cos(el) * math.sin(az),
        -math.sin(el),
    ]
    daylight["sun_lux"] *= profile["direct"]


def apply(objects, profile, letters):
    """Apply once, before recording the layout for any renderer."""
    for obj in objects:
        if obj.get("screen", {}).get("content") == "enquiry":
            obj["screen"]["label"] = profile["enquiry_program"]
        match = re.match(r"^island_(\d+)_", obj["name"])
        if not match:
            continue
        letter = letters[int(match[1])]
        cfg = profile["islands"][letter]
        if obj["class"] in ("queue_belt", "stanchion"):
            obj["pos"][1] += cfg["queue_m"]
        screen = obj.get("screen", {})
        if screen.get("content") in ("ring", "counter"):
            screen["program"] = cfg["program"]
            if screen["content"] == "ring" and "artwork" in cfg:
                screen["artwork"] = cfg["artwork"]
                screen["sha256"] = cfg["sha256"]
