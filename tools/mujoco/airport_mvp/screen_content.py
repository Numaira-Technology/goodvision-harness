"""Pictures for the hall's LED screens, drawn from what the layout asks.

A layout object may carry a screen: what it shows ("ring", "banner",
"letter", "sign", "kiosk", "totem", "lift",
"counter" or "fids"), a label (the island's letter) and the
screen's size in metres.
image() draws that picture at PX_PER_M, once, and returns its file; every
segment of one ring shares the picture and shows its own slice of it.

The content imitates what Xiang'an's screens showed in 2026
(xiangan-t1-survey-20261205.md): the welcome line, departure and check-in
captions, airline-blue and scenic gradients. Airline logos are trademarks
and are left out; plain colour fields stand in for them.

Text is set in Noto Sans SC (SIL Open Font License 1.1), downloaded pinned
and checked like the other assets and kept out of the repository.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VERSION = 17  # bump when the drawing changes; files are named with it
PX_PER_M = 128
MIN_PX = 256  # a small screen's short side, so its text stays legible
MAX_PX = 8192  # but no picture is raised past this on its long side
FONT_URL = (
    "https://github.com/notofonts/noto-cjk/raw/Sans2.004/"
    "Sans/SubsetOTF/SC/NotoSansSC-Bold.otf"
)
FONT_SHA256 = "c6cb5a93abaa9edc8ee7463b7ebb7f42d618d40e6ed2f7a5371c97b0b64767c0"
FONT_FILE = "NotoSansSC-Bold.otf"

PANEL_BLACK = (0.02, 0.02, 0.02)  # an LED panel's own colour, linear RGB
WHITE = (255, 255, 255)
XIAMEN_BLUE = (0, 76, 160)
PANEL_M = 8.0  # a ring shows a sequence of captions, each about this wide
INTERNATIONAL = {"F"}  # photo 284: "国际/港/澳/台 F13-23"


def font(out: Path) -> Path:
    """The pinned font under out, downloaded if missing."""
    path = out / FONT_FILE
    if path.exists():
        return path
    out.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(FONT_URL, headers={"User-Agent": "sim-tool-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read()
    actual = hashlib.sha256(body).hexdigest()
    if actual != FONT_SHA256:
        raise SystemExit(
            f"{FONT_URL} has SHA-256 {actual}, expected {FONT_SHA256}; check the "
            "release before changing FONT_SHA256"
        )
    path.write_bytes(body)
    return path


def pixel_size(screen: dict) -> tuple[int, int]:
    """A screen's picture in pixels: PX_PER_M, raised to MIN_PX on the short
    side for small screens as long as the long side stays within MAX_PX."""
    short = min(screen["width_m"], screen["height_m"])
    long = max(screen["width_m"], screen["height_m"])
    minimum = (
        768 if screen["content"] in ("fids", "entrance_fids", "pod_fids") else MIN_PX
    )
    scale = min(max(PX_PER_M, minimum / short), max(PX_PER_M, MAX_PX / long))
    return (
        max(1, round(screen["width_m"] * scale)),
        max(1, round(screen["height_m"] * scale)),
    )


def image(out: Path, screen: dict) -> Path:
    """The picture for a screen spec, drawn into out on first use."""
    w, h = pixel_size(screen)
    label = screen.get("label", "")
    centres = screen.get("counter_u")
    if centres:
        # A different desk layout can have the same perimeter and pixel size.
        layout_id = hashlib.sha256(json.dumps(centres).encode()).hexdigest()[:10]
        label_key = f"{label}-{layout_id}"
    else:
        label_key = label or "none"
    program = screen.get("program")
    if program is not None:
        from t1_profile import PROGRAMS

        if program not in PROGRAMS or screen["content"] not in ("ring", "counter"):
            raise ValueError("Invalid screen program")
        label_key += f"-p1-{program}"
    if "artwork" in screen:
        if screen["content"] != "ring" or program in (None, "off"):
            raise ValueError("An external loop requires an active ring")
        digest = screen["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid texture digest")
        label_key += f"-{digest[:20]}"
    if screen["content"] == "enquiry":
        label_key += "-v2"
    path = out / f"v{VERSION}-{screen['content']}-{label_key}-{w}x{h}.png"
    if path.exists():
        return path
    if "artwork" in screen:
        src = Path(screen["artwork"])
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != screen["sha256"]:
            raise ValueError("Source texture changed since the layout was created")
        with Image.open(src) as strip:
            if strip.format != "PNG" or strip.size != (w, h) or strip.mode != "RGB":
                raise ValueError(f"Provide a {w} x {h} RGB PNG for the LED strip")
            strip.verify()
        path.write_bytes(data)
        return path
    draw = {
        "enquiry": _enquiry,
        "inquiry_mark": _inquiry_mark,
        "ring": _ring,
        "banner": _banner,
        "letter": _letter,
        "sign": _sign,
        "overhead": _overhead,
        "kiosk": _kiosk,
        "totem": _totem,
        "counter": _counter,
        "bagcard": _bagcard,
        "fids": _fids,
        "pod_id": _pod_id,
        "pod_fids": _pod_fids,
        "gallery": _gallery,
        "entrance_fids": _entrance_fids,
        "entrance_service": _entrance_service,
        "welcome": _welcome,
        "access": _access,
        "lift": _lift,
        "lift_level": _lift_level,
        "lift_directory": _lift_directory,
    }.get(screen["content"])
    if draw is None:
        raise ValueError(
            f"unknown screen content {screen['content']!r}; draw it in screen_content"
        )
    if program == "off":
        picture = Image.new("RGB", (w, h), (0, 0, 0))
    elif program and screen["content"] == "counter":
        picture = _counter(font(out), w, h, label, program)
    elif centres and screen["content"] == "ring":
        picture = _checkin_ribbon(font(out), w, h, label, centres, program)
    elif program:
        raise ValueError("A programmable ring needs counter_u")
    else:
        picture = draw(font(out), w, h, label)
    picture.save(path)
    return path


def _gradient(w: int, h: int, left, right) -> Image.Image:
    t = np.linspace(0.0, 1.0, w)[None, :, None]
    row = (1 - t) * np.array(left, float) + t * np.array(right, float)
    return Image.fromarray(np.repeat(row, h, axis=0).astype(np.uint8))


def _caption(
    picture: Image.Image, font_path: Path, lines, colour, box, scale: float = 0.42
) -> None:
    """Centre one or two lines of text in box = (x0, y0, x1, y1)."""
    draw = ImageDraw.Draw(picture)
    x0, y0, x1, y1 = box
    height = y1 - y0
    sizes = [scale, scale * 0.55][: len(lines)]
    fonts = [ImageFont.truetype(str(font_path), max(8, int(height * s))) for s in sizes]
    total = sum(f.size for f in fonts) * 1.15
    y = y0 + (height - total) / 2
    for text, face in zip(lines, fonts, strict=True):
        width = draw.textlength(text, font=face)
        if width > (x1 - x0) * 0.94:  # shrink to fit the panel
            face = ImageFont.truetype(
                str(font_path), max(8, int(face.size * (x1 - x0) * 0.94 / width))
            )
            width = draw.textlength(text, font=face)
        draw.text(((x0 + x1 - width) / 2, y), text, font=face, fill=colour)
        y += face.size * 1.15


def _scenic_strip(width: int, height: int) -> Image.Image:
    """Original ink landscape for the uninterrupted head in the door-4 walk.

    Use the strip height for the scale of the mountains. The panorama wraps
    the curved frontage, several times wider than a single desk panel.
    """
    rng = np.random.default_rng(3407)
    x = np.arange(width)
    y = np.arange(height)[:, None] / height
    sky = np.array([240.0, 143.0, 128.0]) + y * np.array([28.0, 77.0, 56.0])
    ink = np.broadcast_to(sky[:, None, :], (height, width, 3)).copy()

    def wash(period):
        n = max(3, round(width / height / period))
        return np.interp(x, np.linspace(0, width, n), rng.standard_normal(n))

    for layer, colour in enumerate(
        ((187, 100, 85), (157, 83, 79), (76, 120, 122), (26, 91, 117), (18, 51, 82))
    ):
        relief = (
            0.115 * wash(1.55)
            + 0.065 * wash(0.35)
            + 0.028 * wash(0.085)
            + 0.012 * wash(0.023)
        )
        ridge = np.clip(0.39 + 0.135 * layer + relief, 0.09, 1.05)
        depth = y - ridge
        slope = np.gradient(ridge) * height if width > 1 else 0
        shade = np.clip(
            0.86 + 0.07 * wash(0.07) + 0.11 * np.tanh(slope) + 0.03 * wash(0.018),
            0.58,
            1.09,
        )
        fog = np.clip(depth * 3.0, 0, 0.83) + 0.05 * rng.normal(size=(height, 1))
        tint = np.array(colour) * shade[:, None]
        painted = tint + (np.array([254, 199, 157]) - tint) * fog[:, :, None]
        ink = np.where((depth >= 0)[:, :, None], painted, ink)
        ink[(depth >= 0) & (depth < 0.013)] = (246, 188, 124)
    ink += rng.normal(0, 4, (height, width, 1))
    picture = Image.fromarray(np.clip(ink, 0, 255).astype("uint8"))
    pen = ImageDraw.Draw(picture)
    for _ in range(round(width / height)):
        cx, cy = rng.uniform(0, width), rng.uniform(0.1, 0.32) * height
        for _k in range(3):
            size = rng.uniform(0.021, 0.044) * height
            pen.line(
                [
                    (cx - size, cy - size * 0.46),
                    (cx, cy),
                    (cx + size, cy - size * 0.61),
                ],
                fill=(93, 55, 54),
                width=max(1, height // 95),
            )
            cx += rng.uniform(0.07, 0.16) * height
            cy += rng.uniform(-0.04, 0.04) * height
    return picture


# Illustrative only. Keep the fascia and the individual monitor consistent.
_PRIORITY_DESKS = {1, 2, 4, 13, 14, 17}


_PROGRAM_TEXT = {
    "xiamen": ("厦门航空", "XIAMENAIR"),
    "shandong": ("山东航空", "SHANDONG AIRLINES"),
    "service": ("值机服务", "CHECK-IN"),
}


def _checkin_ribbon(font_path, w, h, label, centres, program=None):
    """F01/F04/F05. One continuous loop, with illustrative desk assignments.

    Work with the UV seam at the rear, so the landscape stays continuous.
    Use the same counter positions and numbers as the island builder.
    """
    ink = (12, 54, 119)
    front = (246, 207, 242) if label == "F" else (228, 240, 253)
    if program == "shandong":
        ink = (20, 62, 123)
    band = _gradient(w, h, (155, 196, 235), front)
    draw = ImageDraw.Draw(band)
    entries = sorted((round((u - 0.5) * w), n) for n, u in centres if u > 0.5)
    right = sorted((round((u + 0.5) * w), n) for n, u in centres if u < 0.5)
    bottom = round(h * 0.89)
    if not entries or not right:
        return _ring(font_path, w, h, label)
    pitch = round((right[-1][0] - right[0][0]) / max(len(right) - 1, 1)) or 2 * h
    margin = min(pitch // 2, entries[0][0], w - right[-1][0])

    def panel(x0, x1, n):
        if x1 - x0 < 3:
            return
        span = x1 - x0
        tag = x0 + round(0.205 * span)
        draw.rectangle((x0, 0, x1 - 1, bottom), fill=(242, 245, 250))
        _caption(band, font_path, (label,), ink, (x0, 0, tag, h * 0.44), 0.68)
        _caption(band, font_path, (f"{n:02d}",), ink, (x0, h * 0.39, tag, bottom), 0.61)
        draw.line((tag, 0, tag, bottom), fill=(66, 109, 158), width=2)
        _caption(
            band,
            font_path,
            (
                "   ".join(_PROGRAM_TEXT[program])
                if program
                else (
                    "厦门航空   XIAMENAIR"
                    if label in ("C", "F")
                    else "值机服务   CHECK-IN"
                ),
            ),
            ink,
            (tag, 0, x1, round(0.28 * h)),
            0.54,
        )
        priority = n in _PRIORITY_DESKS
        bg = (196, 42, 88) if priority else (14, 108, 195)
        draw.rectangle((tag + 1, round(0.28 * h), x1 - 3, bottom), fill=bg)
        _caption(
            band,
            font_path,
            ("优先值机", "PRIORITY") if priority else ("经济舱", "ECONOMY"),
            WHITE,
            (tag, 0.26 * h, x1, bottom),
            0.36,
        )

    for row in (entries, right):
        edges = [
            row[0][0] - margin,
            *[(a[0] + b[0]) // 2 for a, b in itertools.pairwise(row)],
            row[-1][0] + margin,
        ]
        for i, (_, number) in enumerate(row):
            panel(edges[i], edges[i + 1], number)
    # The short stretches between the first desks and the head carry artwork.
    left, end = entries[-1][0] + margin, right[0][0] - margin
    if end > left:
        band.paste(_scenic_strip(end - left, bottom), (left, 0))
    if program:
        # A single UV seam at the rear. The front arc is artwork, not geometry.
        half = min(round(w * 0.108), w // 2 - left, end - w // 2)
        if half > 0:
            start = w // 2 - half
            stop = start + 2 * half
            bg, fg = {
                "xiamen": ((226, 237, 252), (13, 66, 147)),
                "shandong": ((11, 55, 131), (250, 248, 240)),
                "service": ((13, 101, 126), (240, 252, 255)),
            }[program]
            draw.rectangle((start, 0, stop - 1, bottom - 1), fill=bg)
            for j in range(5):
                a = start + round(2 * half * j / 5)
                b = start + round(2 * half * (j + 1) / 5)
                cn, en = _PROGRAM_TEXT[program]
                _caption(
                    band,
                    font_path,
                    (cn if j % 2 == 0 else en,),
                    fg,
                    (a + 10, 0, b - 10, bottom),
                    0.46,
                )
                if j:
                    draw.rectangle(
                        (a - 3, bottom * 0.26, a + 3, bottom * 0.74),
                        fill=(238, 172, 61)
                        if program == "shandong"
                        else (53, 178, 213),
                    )
    rear = entries[0][0] - margin
    for start, stop in ((0, rear), (right[-1][0] + margin, w)):
        if stop > start:
            band.paste(_scenic_strip(stop - start, bottom), (start, 0))
    draw.rectangle((0, bottom, w, h), fill=(17, 25, 47))
    text = "请提前准备好有效证件    Please have your travel documents ready"
    for x in range(0, w, round(4.8 * h)):
        _caption(band, font_path, (text,), WHITE, (x, bottom, x + 4.8 * h, h), 0.65)
    return Image.fromarray(np.roll(np.asarray(band), -(w // 2), axis=1))


def _ring(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    departures = (
        ("国际/港澳台出发", "International & HK/Macao/Taiwan Departures")
        if label in INTERNATIONAL
        else ("国内出发", "Domestic Departures")
    )
    panels = [
        (  # photo 36: red through magenta to a saturated blue
            (225, 60, 90),
            (30, 110, 250),
            ("厦门翔安国际机场欢迎您", "Welcome to Xiamen"),
            WHITE,
        ),
        (
            (245, 248, 252),
            (220, 232, 246),
            ("Welcome to Xiamen", "Xiang'an International Airport"),
            XIAMEN_BLUE,
        ),
        (
            (0, 90, 230),
            (40, 170, 250),
            (f"值机岛 {label}", f"Check-in {label}"),
            WHITE,
        ),
        ((200, 30, 50), (230, 90, 60), departures, WHITE),  # airline red field
        (
            (70, 40, 200),
            (150, 80, 240),
            (
                "航班离站前45分钟停止办理乘机手续",
                "Check-in closes 45 minutes before departure",
            ),
            WHITE,
        ),
        (
            (0, 140, 200),
            (40, 200, 190),
            ("鹭岛 · 海上花园", "Xiamen, a garden on the sea"),
            WHITE,
        ),
    ]
    if label in {"C", "F"}:
        panels = [
            ((195, 220, 249), (246, 251, 255), ("厦门航空   XIAMENAIR",), XIAMEN_BLUE),
            (
                (11, 59, 146),
                (3, 124, 194),
                (
                    f"{label}    经济舱   Economy Class",
                    "值机与行李托运    CHECK-IN & BAG DROP",
                ),
                WHITE,
            ),
        ]
    if label == "F":
        # Pink-white airline loop in the same-island views 207 and 330.
        # The transitions are illustrative. Text stays continuous across UV seams.
        sky, dawn, ink = (190, 214, 255), (255, 213, 234), (12, 50, 115)
        panels = [
            (sky, dawn, ("厦门航空   XIAMENAIR",), ink),
            (dawn, sky, ("厦门航空   XIAMENAIR",), ink),
            ((14, 77, 162), (25, 115, 208), ("经济舱    Economy Class",), WHITE),
            ((20, 101, 196), (13, 65, 151), ("值机与行李托运    CHECK-IN",), WHITE),
        ]
    picture = Image.new("RGB", (w, h))
    count = max(1, round(w / (PANEL_M * PX_PER_M)))  # whole panels round the ring
    if label == "F":
        count = 16
        panels[:] = [
            panels[i] for i in (0, 1, 2, 3, 2, 3, 2, 3, 0, 1, 2, 3, 2, 3, 0, 1)
        ]
    edges = [round(w * n / count) for n in range(count + 1)]
    for n, (x, x_end) in enumerate(itertools.pairwise(edges)):
        left, right, lines, colour = panels[n % len(panels)]
        width = x_end - x
        picture.paste(_gradient(width, h, left, right), (x, 0))
        _caption(picture, font_path, lines, colour, (x, 0, x + width, h))
        if label == "F":
            draw = ImageDraw.Draw(picture)
            draw.line((x, h - 3, x_end, h - 3), fill=(21, 51, 91), width=4)
            draw.line((x, 0, x_end, 0), fill=(38, 60, 95), width=2)
    # The picture's start is the ring's front: centre the first panel there.
    return Image.fromarray(np.roll(np.asarray(picture), -(edges[1] // 2), axis=1))


def _banner(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    picture = _gradient(w, h, (250, 252, 255), (214, 230, 248))
    lines = (
        "厦门翔安国际机场欢迎您",
        "Welcome to Xiamen Xiang'an International Airport",
    )
    _caption(picture, font_path, lines, XIAMEN_BLUE, (0, 0, w, h), scale=0.40)
    return picture


SIGN_BLACK_RGB = (14, 16, 18)
SIGN_GREEN_RGB = (0, 150, 70)  # departures and check-in pictograms (84, 124)
SIGN_RED_RGB = (200, 30, 40)  # services and toilets


def _sign(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    """A wayfinding sign as Xiang'an's (photos 84, 284): black, a row per
    destination, an arrow, a coloured pictogram, Chinese over English."""
    rows = (
        ("up", SIGN_GREEN_RGB, "plane", f"值机岛 {label}", f"Check-in Island {label}"),
        ("up", SIGN_GREEN_RGB, "gate", "国内安全检查", "Domestic Security Check"),
        ("right", SIGN_RED_RGB, "WC", "卫生间", "Toilets"),
    )
    picture = Image.new("RGB", (w, h), SIGN_BLACK_RGB)
    draw = ImageDraw.Draw(picture)
    row_h = h / len(rows)
    pad = row_h * 0.14
    big = ImageFont.truetype(str(font_path), int(row_h * 0.36))
    small = ImageFont.truetype(str(font_path), int(row_h * 0.2))
    for i, (arrow, colour, icon, chinese, english) in enumerate(rows):
        y0 = i * row_h
        s = row_h - 2 * pad
        _arrow(draw, pad, y0 + pad, s, arrow)
        x = pad * 2 + s
        draw.rounded_rectangle(
            (x, y0 + pad, x + s, y0 + pad + s), radius=s * 0.12, fill=colour
        )
        _pictogram(draw, font_path, x, y0 + pad, s, icon)
        tx = x + s + pad * 1.5
        draw.text((tx, y0 + pad * 0.6), chinese, font=big, fill=WHITE)
        draw.text(
            (tx, y0 + pad * 0.6 + big.size * 1.2), english, font=small, fill=WHITE
        )
        if i:
            draw.line((pad, y0, w - pad, y0), fill=(70, 72, 76), width=max(1, h // 200))
    return picture


def _arrow(draw: ImageDraw.ImageDraw, x: float, y: float, s: float, way: str) -> None:
    """A white wayfinding arrow in the square (x, y, s), pointing up or right."""
    head = [
        (0.5, 0.08),
        (0.92, 0.5),
        (0.64, 0.5),
        (0.64, 0.92),
        (0.36, 0.92),
        (0.36, 0.5),
        (0.08, 0.5),
    ]
    if way == "right":
        head = [(1 - v, u) for u, v in head]
    draw.polygon([(x + u * s, y + v * s) for u, v in head], fill=WHITE)


def _pictogram(draw, font_path: Path, x: float, y: float, s: float, icon: str) -> None:
    """A simple white glyph inside a pictogram square."""
    if icon == "plane":
        shape = [
            (0.5, 0.1),
            (0.57, 0.38),
            (0.9, 0.58),
            (0.9, 0.66),
            (0.57, 0.56),
            (0.55, 0.8),
            (0.66, 0.88),
            (0.66, 0.93),
            (0.5, 0.88),
            (0.34, 0.93),
            (0.34, 0.88),
            (0.45, 0.8),
            (0.43, 0.56),
            (0.1, 0.66),
            (0.1, 0.58),
            (0.43, 0.38),
        ]
        draw.polygon([(x + u * s, y + v * s) for u, v in shape], fill=WHITE)
    elif icon == "gate":
        for u0 in (0.2, 0.62):
            draw.rectangle(
                (x + u0 * s, y + 0.25 * s, x + (u0 + 0.18) * s, y + 0.85 * s),
                fill=WHITE,
            )
        draw.ellipse((x + 0.4 * s, y + 0.12 * s, x + 0.6 * s, y + 0.32 * s), fill=WHITE)
    else:
        face = ImageFont.truetype(str(font_path), int(s * 0.5))
        width = draw.textlength(icon, font=face)
        draw.text((x + (s - width) / 2, y + s * 0.2), icon, font=face, fill=WHITE)


def _kiosk(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    """A self check-in kiosk's start screen: a blue page, a white header and
    two large buttons, as on the kiosks in photos 39 and 41."""
    picture = _gradient(w, h, (0, 70, 160), (20, 120, 210))
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, w, h * 0.16), fill=(245, 248, 252))
    head = ImageFont.truetype(str(font_path), max(8, int(h * 0.09)))
    draw.text(
        (w * 0.05, h * 0.035), "自助值机 Self Check-in", font=head, fill=XIAMEN_BLUE
    )
    label_font = ImageFont.truetype(str(font_path), max(8, int(h * 0.08)))
    for i, text in enumerate(("身份证", "护照")):
        x0 = w * (0.08 + 0.46 * i)
        draw.rounded_rectangle(
            (x0, h * 0.35, x0 + w * 0.38, h * 0.75), radius=h * 0.04, fill=WHITE
        )
        width = draw.textlength(text, font=label_font)
        draw.text(
            (x0 + (w * 0.38 - width) / 2, h * 0.49),
            text,
            font=label_font,
            fill=XIAMEN_BLUE,
        )
    return picture


def _totem(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    """The self check-in totem (photo 442): black, a green pictogram at the
    top, 自助值机 down it and Self Check-in beside."""
    picture = Image.new("RGB", (w, h), SIGN_BLACK_RGB)
    draw = ImageDraw.Draw(picture)
    s = w * 0.7
    x, y = (w - s) / 2, w * 0.15
    draw.rounded_rectangle((x, y, x + s, y + s), radius=s * 0.12, fill=SIGN_GREEN_RGB)
    _pictogram(draw, font_path, x, y, s, "i")
    face = ImageFont.truetype(str(font_path), int(w * 0.5))
    top = y + s + w * 0.2
    for i, char in enumerate("自助值机"):
        width = draw.textlength(char, font=face)
        draw.text(
            ((w - width) / 2, top + i * face.size * 1.15), char, font=face, fill=WHITE
        )
    small = ImageFont.truetype(str(font_path), int(w * 0.13))
    draw.text(
        (w * 0.1, top + 4 * face.size * 1.15 + w * 0.1),
        "Self Check-in",
        font=small,
        fill=WHITE,
    )
    return picture


def _welcome(font_path, w, h, label):
    picture = _gradient(w, h, (14, 38, 73), (17, 112, 136))
    _caption(
        picture,
        font_path,
        ("欢迎来到厦门", "WELCOME TO XIAMEN"),
        WHITE,
        (0, 0, w, h),
        0.22,
    )
    return picture


def _access(font_path, w, h, label):
    picture = Image.new("RGB", (w, h), (177, 42, 35))
    draw = ImageDraw.Draw(picture)
    line = round(w * 0.054)
    draw.ellipse((0.39 * w, 0.10 * h, 0.53 * w, 0.24 * h), fill=WHITE)
    draw.line(
        [
            (0.46 * w, 0.30 * h),
            (0.49 * w, 0.56 * h),
            (0.68 * w, 0.56 * h),
            (0.79 * w, 0.77 * h),
            (0.86 * w, 0.74 * h),
        ],
        fill=WHITE,
        width=line,
    )
    draw.line((0.46 * w, 0.41 * h, 0.64 * w, 0.41 * h), fill=WHITE, width=line)
    draw.arc((0.2 * w, 0.39 * h, 0.68 * w, 0.87 * h), 17, 245, fill=WHITE, width=line)
    return picture


def _bagcard(font_path, w, h, label):
    """Small illustrated baggage notice, adapted to the holder seen in C04."""
    pic = _gradient(w, h, (171, 195, 212), (193, 202, 208))
    d = ImageDraw.Draw(pic)
    ink = (10, 49, 84)
    d.rectangle((0, 0, w, 0.225 * h), fill=(17, 80, 124))
    _caption(
        pic, font_path, ("行李托运", "BAG DROP"), WHITE, (0, 0, w, 0.225 * h), 0.38
    )
    for i, (x, y) in enumerate(((0.30, 0.4), (0.70, 0.4), (0.30, 0.70), (0.70, 0.70))):
        cx, cy = x * w, y * h
        a = (0.103, 0.133, 0.128, 0.084)[i] * w
        b = (0.077, 0.055, 0.067, 0.09)[i] * h
        d.rounded_rectangle(
            (cx - a * 0.42, cy - 1.36 * b, cx + a * 0.42, cy),
            radius=3,
            outline=ink,
            width=4,
        )
        d.rounded_rectangle(
            (cx - a, cy - b, cx + a, cy + b),
            radius=8,
            fill=(ink, (147, 71, 41), (58, 110, 121), (57, 81, 149))[i],
        )
        for t in (-1, 1):
            d.line(
                (cx + t * a * 0.48, cy - b * 0.75, cx + t * a * 0.48, cy + b * 0.75),
                fill=(168, 185, 199),
                width=3,
            )
    _caption(
        pic,
        font_path,
        ("请核对行李牌", "CHECK YOUR BAG TAG"),
        ink,
        (0, 0.83 * h, w, h),
        0.34,
    )
    return pic


def _counter(font_path, w, h, label, program=None):
    priority = label[1:].isdigit() and int(label[1:]) in _PRIORITY_DESKS
    colours = (
        ((102, 19, 60), (182, 35, 84)) if priority else ((13, 47, 95), (5, 110, 170))
    )
    picture = _gradient(w, h, *colours)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, w, h * 0.26), fill=(16, 30, 50))
    _caption(
        picture,
        font_path,
        (
            "  ".join(_PROGRAM_TEXT[program])
            if program
            else (
                "厦门航空  XIAMENAIR"
                if label.startswith(("C", "F"))
                else "值机   CHECK-IN"
            ),
        ),
        WHITE,
        (0, 0, w * 0.64, h * 0.26),
        0.35,
    )
    _caption(
        picture, font_path, (label,), (223, 247, 148), (w * 0.68, 0, w, h * 0.26), 0.55
    )
    _caption(
        picture,
        font_path,
        ("优先值机", "PRIORITY") if priority else ("经济舱", "ECONOMY CLASS"),
        WHITE,
        (0, 0.27 * h, w, 0.82 * h),
        0.34,
    )
    draw.rectangle((0, 0.82 * h, w, h), fill=(3, 39, 80))
    _caption(
        picture,
        font_path,
        ("值机与行李托运   CHECK-IN & BAG DROP",),
        WHITE,
        (0, 0.82 * h, w, h),
        0.35,
    )
    return picture


# A departures board's rows (illustrative, not a real timetable).
FIDS_ROWS = (
    ("07:35", "MF8101", "北京首都", "正在值机"),
    ("07:50", "MF8501", "上海虹桥", "正在值机"),
    ("08:05", "MF8401", "成都天府", "正在值机"),
    ("08:20", "MF8301", "广州", "正在值机"),
    ("08:40", "MF8601", "杭州", "计划"),
    ("09:00", "MF8201", "重庆江北", "计划"),
    ("09:15", "MF8701", "西安", "计划"),
    ("09:30", "MF8801", "昆明", "计划"),
    ("09:55", "MF8001", "武汉", "计划"),
    ("10:10", "MF8901", "深圳", "计划"),
)


def _entrance_fids(font_path, w, h, label):
    """The floor-standing board has several columns and a charcoal header."""
    image = Image.new("RGB", (w, h), (26, 31, 37))
    pen = ImageDraw.Draw(image)
    pen.rectangle((w * 0.026, h * 0.044, w * 0.095, h * 0.131), fill=(87, 184, 53))
    pen.polygon(
        (
            (0.032 * w, 0.086 * h),
            (0.052 * w, 0.077 * h),
            (0.053 * w, 0.053 * h),
            (0.06 * w, 0.052 * h),
            (0.069 * w, 0.073 * h),
            (0.089 * w, 0.07 * h),
            (0.088 * w, 0.087 * h),
            (0.035 * w, 0.095 * h),
        ),
        fill=WHITE,
    )
    _caption(
        image,
        font_path,
        ("出发航班信息", "DEPARTURES"),
        WHITE,
        (w * 0.10, 0, w * 0.35, h * 0.157),
        0.34,
    )
    face = ImageFont.truetype(str(font_path), max(7, int(h * 0.017)))
    step = 0.818 * h / 21
    for col in range(4):
        x = w * (0.013 + 0.246 * col)
        for row in range(21):
            y = 0.158 * h + row * step
            bg = (53, 62, 72) if row % 2 else (65, 74, 84)
            pen.rectangle((x, y, x + 0.239 * w, y + step - 1), fill=bg)
            when, number, dest, _ = FIDS_ROWS[(row + col * 3) % len(FIDS_ROWS)]
            entries = ("时间", "航班", "目的地") if row == 0 else (when, number, dest)
            for j, (s, u) in enumerate(
                zip(entries, (0.008, 0.067, 0.144), strict=True)
            ):
                colour = (
                    (137, 238, 175)
                    if j == 2 and (row + col * 7) % 23 == 6
                    else (210, 220, 229)
                )
                pen.text(
                    (x + w * u, y + step * 0.48), s, font=face, anchor="lm", fill=colour
                )
    return image


def _entrance_service(font_path, w, h, label):
    """Only the graphic blocks are resolved in the white band of the board."""
    image = Image.new("RGB", (w, h), (228, 230, 227))
    pen = ImageDraw.Draw(image)
    for j in range(6):
        x = (0.025 + 0.162 * j) * w
        for i in range(6):
            y = (0.11 + 0.13 * i) * h
            pen.rectangle(
                (x, y, x + w * (0.074 + 0.016 * ((i + j) % 4)), y + h * 0.034),
                fill=(155, 175, 184),
            )
            pen.ellipse(
                (x + w * 0.122, y - h * 0.019, x + w * 0.137, y + h * 0.042),
                fill=(130, 160, 134) if (i + j) % 2 else (163, 187, 213),
            )
    return image


def _gallery(font_path, w, h, label):
    picture = Image.new("RGB", (w, h), (151, 146, 137))
    _caption(picture, font_path, ("厦门翔安机场展示厅",), WHITE, (0, 0, w, h), 0.57)
    return picture


def _pod_id(font_path, w, h, label):
    """Letter arrangement on F01 and F02, independently typeset."""
    picture = _gradient(w, h, (107, 121, 135), (147, 150, 152))
    pen = ImageDraw.Draw(picture)
    heights = h / 5
    face = ImageFont.truetype(str(font_path), int(min(0.62 * w, 0.87 * heights)))
    for i, char in enumerate("国际港澳台"):
        pos = (w * 0.628, heights * (i + 0.48))
        pen.text(
            pos,
            char,
            font=face,
            fill=WHITE,
            stroke_width=max(1, w // 110),
            stroke_fill=(80, 97, 114),
            anchor="mm",
        )
    text = Image.new("RGB", (h, round(w * 0.242)), (94, 106, 116))
    _caption(
        text,
        font_path,
        ("International / HK / Macao / Taiwan",),
        WHITE,
        (0, 0, text.width, text.height),
        0.77,
    )
    picture.paste(text.transpose(Image.Transpose.ROTATE_270), (0, 0))
    return picture


def _pod_fids(font_path, w, h, label):
    """Dark departure list on the service core in F02. Sample flights only."""
    picture = _gradient(w, h, (26, 31, 43), (48, 45, 58))
    pen = ImageDraw.Draw(picture)
    face = ImageFont.truetype(str(font_path), round(0.045 * h))
    pen.text(
        (w * 0.047, h * 0.067),
        "出发航班   DEPARTURES",
        font=face,
        fill=WHITE,
        anchor="lm",
    )
    pen.line(
        (w * 0.04, 0.125 * h, w * 0.96, 0.125 * h),
        fill=(158, 159, 170),
        width=max(1, h // 320),
    )
    for i, dest in enumerate(
        (
            "香港",
            "新加坡",
            "东京",
            "曼谷",
            "吉隆坡",
            "澳门",
            "马尼拉",
            "悉尼",
            "大阪",
            "首尔",
            "雅加达",
            "胡志明市",
        )
    ):
        y = (0.16 + 0.07 * i) * h
        for u, value in (
            (0.05, "MF" + str(810 + i)),
            (0.245, dest),
            (0.5, f"{7 + i // 3:02d}:{i % 3 * 15 + 5:02d}"),
            (0.718, "F"),
            (0.78, "值机中" if i < 4 else "计划"),
        ):
            pen.text(
                (u * w, y),
                value,
                font=face,
                fill=(169, 235, 210) if u > 0.75 and i < 4 else (237, 235, 239),
                anchor="lm",
            )
    return picture


def _fids(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    """Landscape departures board with illustrative flights and bilingual headings."""
    picture = _gradient(w, h, (5, 22, 49), (11, 39, 74))
    draw = ImageDraw.Draw(picture)
    head = h * 0.146
    draw.rectangle((0, 0, w, head), fill=(12, 91, 161))
    title = ImageFont.truetype(str(font_path), int(0.082 * h))
    draw.text(
        (0.047 * w, 0.066 * h),
        "出发航班   DEPARTURES",
        fill=WHITE,
        font=title,
        anchor="lm",
    )
    draw.text((0.955 * w, 0.066 * h), "07:12", fill=WHITE, font=title, anchor="rm")
    columns = (0.046, 0.202, 0.375, 0.62, 0.782)
    row = (h - head) / 11.25
    headings = (
        "时间  TIME",
        "航班  FLIGHT",
        "目的地  DESTINATION",
        "值机岛  ZONE",
        "状态  STATUS",
    )
    small = ImageFont.truetype(str(font_path), int(row * 0.32))
    for x, text in zip(columns, headings, strict=True):
        draw.text(
            (x * w, head + row * 0.48),
            text,
            fill=(157, 201, 232),
            font=small,
            anchor="lm",
        )
    face = ImageFont.truetype(str(font_path), int(row * 0.59))
    for i, (time, flight, dest, status) in enumerate(FIDS_ROWS):
        y = head + row * (i + 1)
        if i % 2 == 0:
            draw.rectangle((0, y, w, y + row), fill=(21, 52, 92))
        values = (time, flight, dest, "C  /  F", status)
        for x, text in zip(columns, values, strict=True):
            color = {"正在值机": (99, 239, 173), "计划": (249, 198, 85)}.get(
                text, WHITE
            )
            draw.text((x * w, y + row * 0.44), text, font=face, fill=color, anchor="lm")
    return picture


def _lift_level(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    """The printed green fade and cellular pattern by the glass doors."""
    picture = Image.new("RGB", (w, h), (218, 222, 215))
    pen = ImageDraw.Draw(picture)
    green = (91, 148, 46)
    pen.rectangle((0, h * 0.63, w, h), fill=green)
    pen.text(
        (w * 0.5, h * 0.092),
        "3F",
        font=ImageFont.truetype(str(font_path), int(0.65 * w)),
        fill=(62, 112, 46),
        anchor="mm",
    )
    for j, y in enumerate(np.arange(0.19 * h, 0.67 * h, w * 0.177)):
        for i in range(6):
            radius = w * 0.145 * min(1.0, (y / h - 0.16) * 2.08)
            pen.regular_polygon(
                ((i - 0.5 * (j % 2)) * w * 0.21, y, radius), 6, fill=green
            )
    return picture


def _lift_directory(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    # Illustrative lettering; only the 3F heading and row layout are resolved.
    picture = Image.new("RGB", (w, h), SIGN_BLACK_RGB)
    pen = ImageDraw.Draw(picture)
    _caption(picture, font_path, ("3F",), WHITE, (0, 0, w, h * 0.195), 0.70)
    for i, words in enumerate(
        (
            ("出发", "Departures"),
            ("值机", "Check-in"),
            ("航班信息", "Flights"),
            ("服务台", "Information"),
            ("电梯", "Elevator"),
        )
    ):
        y = (0.205 + 0.155 * i) * h
        pen.line(
            (0.08 * w, y, 0.92 * w, y), fill=(115, 129, 129), width=max(1, w // 105)
        )
        _caption(
            picture,
            font_path,
            words,
            (218, 225, 221),
            (0.05 * w, y, 0.95 * w, y + 0.129 * h),
            0.39,
        )
    return picture


def _lift(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    """A lift's header sign as by door 4 (0059): black, two red squares with
    the lift pictogram, then 电梯 over Elevator, in white."""
    picture = Image.new("RGB", (w, h), SIGN_BLACK_RGB)
    draw = ImageDraw.Draw(picture)
    pad = h * 0.2
    s = h - 2 * pad
    x = w * 0.12
    for _ in range(2):
        draw.rounded_rectangle(
            (x, pad, x + s, pad + s), radius=s * 0.1, fill=SIGN_RED_RGB
        )
        # Two silhouettes and the opposing arrows resolve at short range.
        for k in (0.31, 0.67):
            u = x + s * k
            draw.ellipse(
                (u - 0.085 * s, pad + 0.25 * s, u + 0.085 * s, pad + 0.42 * s),
                fill=WHITE,
            )
            draw.rounded_rectangle(
                (u - 0.111 * s, pad + 0.455 * s, u + 0.111 * s, pad + 0.77 * s),
                radius=0.04 * s,
                fill=WHITE,
            )
            for pos in (-0.066, 0.066):
                draw.line(
                    (u + pos * s, pad + 0.73 * s, u + pos * s, pad + 0.92 * s),
                    fill=WHITE,
                    width=max(1, round(0.07 * s)),
                )
        for u, way in ((x + 0.31 * s, -1), (x + 0.67 * s, 1)):
            tip = pad + 0.14 * s + 0.082 * way * s
            draw.polygon(
                [
                    (u, tip),
                    (u - 0.098 * s, tip - way * 0.145 * s),
                    (u + 0.098 * s, tip - way * 0.145 * s),
                ],
                fill=WHITE,
            )
        x += s * 1.15
    tx = x + s * 0.3
    big = ImageFont.truetype(str(font_path), int(h * 0.36))
    small = ImageFont.truetype(str(font_path), int(h * 0.2))
    draw.text((tx, pad * 0.5), "电梯", font=big, fill=WHITE)
    draw.text((tx, pad * 0.5 + big.size * 1.15), "Elevator", font=small, fill=WHITE)
    return picture


def _letter(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    picture = Image.new("RGB", (w, h), (12, 14, 16))
    ImageDraw.Draw(picture).text(
        (w / 2, h * 0.47),
        label,
        fill=(125, 255, 67),
        font=ImageFont.truetype(str(font_path), int(h * 1.05)),
        anchor="mm",
    )
    return picture


def _overhead(font_path, w, h, label):
    """Two independently mounted rows on the F03/F04 approach."""
    picture = Image.new("RGB", (w, h), (16, 24, 33))
    draw = ImageDraw.Draw(picture)
    lounges = label == "lounges"
    left, right = (
        (
            ("机场国内贵宾区", "Airport Domestic Premium Lounge"),
            ("厦航国内贵宾区", "XIAMENAIR Domestic Premium Lounge"),
        )
        if lounges
        else (
            ("国际/港澳台出发", "Int\u2019l/HK/Macao/Taiwan"),
            ("国内值机", "Domestic Check-in"),
        )
    )
    draw.line((w / 2, 0, w / 2, h), fill=(103, 119, 128), width=max(1, h // 34))
    _arrow(draw, 0.08 * h, 0.18 * h, 0.64 * h, "up")
    _arrow(draw, w - 0.72 * h, 0.18 * h, 0.64 * h, "right")
    if lounges:
        _caption(
            picture, font_path, left, WHITE, (0.78 * h, 0, w / 2 - 0.1 * h, h), 0.39
        )
        _caption(
            picture,
            font_path,
            right,
            WHITE,
            (w / 2 + 0.1 * h, 0, w - 0.78 * h, h),
            0.39,
        )
    else:
        for x in (0.8 * h, w - 1.44 * h):
            draw.rounded_rectangle(
                (x, 0.18 * h, x + 0.64 * h, 0.82 * h), radius=4, fill=(49, 149, 53)
            )
            _pictogram(draw, font_path, x, 0.18 * h, 0.64 * h, "plane")
        _caption(
            picture, font_path, left, WHITE, (1.52 * h, 0, w / 2 - 1.33 * h, h), 0.35
        )
        _caption(
            picture,
            font_path,
            ("F13\u201323",),
            (167, 222, 83),
            (w / 2 - 1.35 * h, 0, w / 2 - 0.06 * h, h),
            0.34,
        )
        _caption(
            picture,
            font_path,
            right,
            WHITE,
            (w / 2 + 0.52 * h, 0, w - 1.58 * h, h),
            0.40,
        )
    return picture


def _inquiry_mark(font_path, w, h, label):
    pic = Image.new("RGB", (w, h), (239, 92, 20))
    draw = ImageDraw.Draw(pic)
    draw.text(
        (w * 0.5, h * 0.47),
        "?",
        font=ImageFont.truetype(str(font_path), round(h * 0.91)),
        anchor="mm",
        fill=WHITE,
    )
    return pic


def _enquiry(font_path, w, h, label):
    if label == "off":
        return Image.new("RGB", (w, h))
    blue = (0, 86, 179)
    pic = _gradient(w, h, (197, 48, 30) if label == "gradient" else (0, 77, 169), blue)
    if label == "gradient":
        pic.paste(_gradient(w // 2, h, (209, 55, 27), (21, 60, 121)), (0, 0))
        pic.paste(_gradient(w - w // 2, h, (21, 60, 121), blue), (w // 2, 0))
    draw = ImageDraw.Draw(pic)
    text = "厦门翔安国际机场欢迎您"
    font = ImageFont.truetype(str(font_path), round(h * 0.59))
    for i, ch in enumerate(text):
        draw.text(
            (w * (0.5 + (i - (len(text) - 1) / 2) * 0.041), h * 0.455),
            ch,
            font=font,
            fill=WHITE,
            anchor="mm",
        )
    return pic
