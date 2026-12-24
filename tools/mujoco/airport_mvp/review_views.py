"""Shared inspection cameras relative to the recorded architecture, in metres."""

import math

PRESETS = ("atrium", "column", "hall", "island", "gallery", "service", "counter")


def cameras(layout):
    parts = {p["name"]: p for p in layout["parts"]}
    floor = parts["floor"]
    x, _, _ = floor["pos"]
    boat_y = parts.get("boat_spine", floor)["pos"][1]
    head = next(
        (p for name, p in reversed(parts.items()) if name.endswith("_pod_wall")), floor
    )
    fx, fy, _ = head["pos"]
    dx, dy, _ = parts.get(head["name"].replace("pod_wall", "desk_e_0"), floor)["pos"]

    # 36 mm sensor, measured from the eye to a target at the anchor.
    def view(key, title, ex, ey, tx, ty, tz, lens):
        height = 1.63
        pitch = math.atan2(tz - height, math.hypot(tx - ex, ty - ey))
        return dict(
            key=key,
            title=title,
            eye=[ex, ey, height],
            target=[tx, ty, tz],
            yaw=math.atan2(tx - ex, ty - ey),
            pitch=pitch,
            lens=lens,
        )

    result = [
        view("atrium", "龙舟天窗", x - 52, boat_y - 9, x - 24, boat_y + 2, 7.35, 23),
        view("column", "树形柱", x - 29, boat_y - 7, x - 12, boat_y - 18, 6.6, 22),
        view("hall", "值机大厅", x + 5, fy - 24, x + 9, fy + 9, 5.9, 21),
        view("island", "F 值机岛", fx + 10, fy - 15, fx - 0.35, fy + 1, 3.13, 27),
        view("gallery", "中央景观", x - 47, boat_y + 8, x - 30, boat_y + 26, 4.65, 25),
        view("service", "服务台", fx, fy - 15.8, fx, fy, 3.52, 26),
        view("counter", "柜台细节", dx + 4.72, dy - 2.75, dx, dy + 2, 1.49, 30),
    ]
    if "boat_crosshead_0" in parts:
        # The published inspection stations look along and across the new
        # fork row from continuous paving west of the gallery openings.
        cx, cy, _ = parts["column_7_0"]["pos"]
        result[0] = view("atrium", "龙舟天窗", cx + 22, cy, cx + 6, cy, 12.7, 15)
        result[1] = view("column", "树形柱", cx + 17, cy - 19.8, cx, cy, 7.8, 17)
    if "floor_apron_link_2" in parts:
        link = parts["floor_apron_link_2"]
        cx, cy, _ = link["pos"]
        length, rise = link["size"][1], 0.0
        if "floor_apron_bridge_00" in parts and "floor_apron_link_0" in parts:
            # The arched deck splits the span into 15 segments, so link_2 is
            # only the crest piece. Its flat side neighbour still has the full
            # y extent; the eye stays at the springing, the target rides the crest.
            side = parts["floor_apron_link_0"]
            cy, length = side["pos"][1], side["size"][1]
            rise = link["pos"][2] + link["size"][2] - side["pos"][2] - side["size"][2]
        result[4] = view(
            "gallery",
            "中庭连桥",
            cx,
            cy + length - 1.4,
            cx - 12,
            cy - 6,
            1.75 + rise,
            17,
        )
    return result
