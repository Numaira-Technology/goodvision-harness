"""Check-in service events. Equipment capability here is a training hypothesis.

A station is a service anchor. It is not a person pose or a navigation waypoint.
Each transition requires an explicit action, with no invented service times.
"""

from __future__ import annotations

import json
import re
from math import dist
from pathlib import Path


def service_steps(mode, drop, printers):
    """Build transitions for one tagged bag using an airport's station inventory."""
    if mode == "integrated":
        return [{"action": "tag_and_accept", "station": drop["id"]}]
    if mode != "two_stage":
        raise ValueError(mode)
    if not printers:
        raise ValueError("No tag printer available")
    # Model-space proximity only. The closest station can be unavailable or
    # unreachable in a navigation task. Test that separately against obstacles.
    printer = min(printers, key=lambda p: (dist(p["xy"], drop["xy"]), p["id"]))
    return [
        {"action": "print_tag", "station": printer["id"]},
        {"action": "accept_tagged_bag", "station": drop["id"]},
    ]


def xiangan_stations(objects):
    """Adapt the T1 recording. No assumption about the number of islands."""
    by_name = {o["name"]: o for o in objects}
    if len(by_name) != len(objects):
        raise ValueError("Non-unique geometry names")
    banks = {}
    for o in objects:
        m = re.fullmatch(
            r"(island_\d+)_(display_([we]_\d+)|kiosk_screen_\d+)", o["name"]
        )
        if not m:
            continue
        key = m[1]
        bank = banks.setdefault(key, dict(printers=[], drops=[]))
        if not m[3]:
            if o.get("screen", {}).get("content") != "kiosk":
                raise ValueError(o["name"])
            bank["printers"].append(dict(id=o["name"], xy=o["pos"][:2]))
        else:
            label = o["screen"]["label"]
            scale = by_name[f"{key}_scale_{m[3]}"]
            if scale["class"] != "baggage_scale":
                raise ValueError(scale["name"])
            bank["drops"].append(
                dict(id=scale["name"], xy=scale["pos"][:2], label=label)
            )
    result = {}
    for bank in banks.values():
        letters = {re.fullmatch(r"([A-Z]+)\d+", p["label"])[1] for p in bank["drops"]}
        if len(letters) != 1 or next(iter(letters)) in result:
            raise ValueError("Ambiguous bank")
        letter = letters.pop()
        result[letter] = bank
        bank["drops"].sort(key=lambda p: int(p["label"][len(letter) :]))
        for drop in bank["drops"]:
            drop["plans"] = {
                mode: service_steps(mode, drop, bank["printers"])
                for mode in ("integrated", "two_stage")
            }
    return result


if __name__ == "__main__":
    import sys

    layout = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(xiangan_stations(layout["objects"]), indent=2))
