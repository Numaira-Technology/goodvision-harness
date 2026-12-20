"""Build an operating-state texture manifest from the same layout consumed by USD."""

import argparse
import json
from pathlib import Path

import roof_liner
import screen_content


def prepare(layout, output, cache):
    doc = json.loads(layout.read_text(encoding="utf-8"))
    programs = doc["t1_profile"]
    finish = {}
    if "stone_seed" in programs:
        import stone_finish

        finish = {
            "roughness": stone_finish.texture(output.parent, programs).name,
            "period_m": stone_finish.PERIOD,
        }
    roof = roof_liner.apron({o["name"]: o for o in doc["objects"]})
    if roof:
        roof.pop("boxes")
        roof.pop("sockets")
        roof.pop("returns")
    by_screen = {}
    queue = {
        obj["name"]: [obj["pos"], obj["size"]]
        for obj in doc["objects"]
        if obj["name"].startswith("island_")
        and obj["class"] in {"stanchion", "queue_belt"}
    }
    from os.path import relpath

    for item in doc["objects"]:
        sc = item.get("screen", {})
        if "program" not in sc and not (sc and item["name"].startswith("enquiry_")):
            continue
        key = sc["content"] + "-" + sc["label"]
        if key in by_screen:
            continue
        picture = screen_content.image(cache, sc)
        by_screen[key] = Path(relpath(picture, output.parent)).as_posix()
    output.write_text(
        json.dumps(
            {
                "controls": programs,
                "apron_liner": roof,
                "stone_finish": finish,
                "enquiry": {
                    obj["name"]: obj["pos"]
                    for obj in doc["objects"]
                    if obj["name"].startswith("enquiry_")
                },
                "sun_direction": doc["lights"]["daylight"]["sun_direction"],
                "textures": by_screen,
                "queue": queue,
                "kiosks": {
                    obj["name"]: [obj["pos"][:2], obj.get("yaw_deg", 0)]
                    for obj in doc["objects"]
                    if "_kiosk_base_" in obj["name"]
                },
                "supports": {
                    obj["name"]: obj["pos"]
                    for obj in doc["objects"]
                    if obj["name"].startswith("aisle_support_")
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return len(by_screen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    print(prepare(args.folder / "layout.json", args.folder / "media.json", args.cache))
