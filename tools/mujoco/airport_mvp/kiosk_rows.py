"""Rigid self check-in groups shared by T1 recording, simulation and studio.

All dimensions are scene estimates in metres. No survey data. The island
letter owns a station ID even when the equipment moves into a common aisle.
"""

from __future__ import annotations

import math
import re


def validate(rows, letters):
    if not isinstance(rows, dict) or set(rows) - {"EF", "AB"}:
        raise ValueError("Unknown kiosk bay")
    for bay, controls in rows.items():
        if (
            not set(bay) <= set(letters)
            or not isinstance(controls, dict)
            or set(controls) != {"pitch_m", "yaw_deg", "dx_m", "dy_m"}
        ):
            raise ValueError("Expected an adjacent pair and a complete kiosk row")
        for name, lo, hi in [
            ("pitch_m", 1.0, 1.5),
            ("yaw_deg", -104, -68),
            ("dx_m", -2.0, -0.96),
            ("dy_m", -5, -3.1),
        ]:
            v = controls[name]
            if type(v) not in (float, int) or not lo <= v <= hi:
                raise ValueError(f"Invalid kiosk row {name}")
        # Conservative footprint for the current machine (the furthest
        # component bound is 0.61 m). Protect the support shoe as a group.
        angle = math.radians(controls["yaw_deg"])
        for j in range(-2, 3):
            d = j * controls["pitch_m"]
            x = controls["dx_m"] + d * math.cos(angle)
            y = controls["dy_m"] + d * math.sin(angle)
            if math.hypot(x, y) < 0.62 + 0.572:
                raise ValueError(f"Kiosk row overlaps support envelope in {bay}")
    return rows


def place_group(parts, origin, target, yaw):
    """Rotate every part about the same ground anchor, preserving screen tilt."""
    sn, cs = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    x, y = origin[:2]
    for o in parts:
        u, v = o["pos"][0] - x, o["pos"][1] - y
        o["pos"][:2] = [target[0] + cs * u - sn * v, target[1] + sn * u + cs * v]
        if "euler_deg" in o:
            o["euler_deg"][2] += yaw
        else:
            o["yaw_deg"] = o.get("yaw_deg", 0) + yaw


def arrange(hall, letters, rows):
    """Use the two existing aisle columns as origins. AB mirrors the EF trial."""
    objects = {o["name"]: o for o in hall.objects}
    groups = {}
    for key, o in objects.items():
        m = re.fullmatch(r"island_(\d+)_kiosk_.*?(\d+)", key)
        if m:
            groups.setdefault((letters[int(m[1])], int(m[2])), []).append(o)

    def anchor(k):
        stem = f"island_{letters.index(k)}_"
        column = f"column_{len(letters) - 1 - letters.index(k)}_2"
        return objects.get(column, objects[stem + "pod_wall"])["pos"]

    def row(members, cx, cy, pitch, yaw):
        angle = math.radians(yaw)
        for j, (k, n) in enumerate(members):
            delta = (j - (len(members) - 1) / 2) * pitch
            p = objects[f"island_{letters.index(k)}_kiosk_base_{n}"]["pos"]
            place_group(
                groups[k, n],
                p,
                (cx + math.cos(angle) * delta, cy + math.sin(angle) * delta),
                yaw,
            )

    # F06. Promote the original studio's western four and their sign.
    x, y, _ = anchor("F")
    row(
        [("F", n) for n in (3, 2, 1, 0)], x - 15.799, y + 1.449 - 1.5 * 1.461, 1.461, 90
    )
    key = f"island_{letters.index('F')}_totem"
    for o in (objects[key], objects[key + "_face"]):
        o["pos"][0] -= 4.83
        o["pos"][1] += 3.15

    for bay in ("EF", "AB"):
        a, b = bay
        cx = (anchor(a)[0] + anchor(b)[0]) * 0.5
        cy = anchor(a)[1] + 0.42
        # Bay support and shoe bound together at the larger foot radius.
        hall.cylinder(
            "aisle_support_" + bay,
            cx,
            cy,
            0.572,
            15.89,
            "plaster",
            "0.93 0.93 0.92 1",
            cls="column",
        )
        if bay in rows:
            cfg = rows[bay]
            mirror = 1 if bay == "EF" else -1
            yaw = cfg["yaw_deg"] if mirror == 1 else -cfg["yaw_deg"]
            members = (
                [(b, i) for i in range(4, 8)] + [(a, 3)]
                if mirror == 1
                else [(b, 7)] + [(a, i) for i in range(3, -1, -1)]
            )
            row(
                members,
                cx + mirror * cfg["dx_m"],
                cy + cfg["dy_m"],
                cfg["pitch_m"],
                yaw,
            )
        elif bay == "EF":
            # Keep the earlier oblique studio arrangement for comparisons.
            row(
                [("F", i) for i in range(4, 8)] + [("E", i) for i in range(3, -1, -1)],
                x + 15.42,
                46.73,
                1.334,
                math.degrees(-1.072),
            )
