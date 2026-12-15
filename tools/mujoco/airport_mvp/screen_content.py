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
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VERSION = 12  # bump when the drawing changes; files are named with it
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
    minimum = 768 if screen["content"] == "fids" else MIN_PX
    scale = min(max(PX_PER_M, minimum / short), max(PX_PER_M, MAX_PX / long))
    return (
        max(1, round(screen["width_m"] * scale)),
        max(1, round(screen["height_m"] * scale)),
    )


def image(out: Path, screen: dict) -> Path:
    """The picture for a screen spec, drawn into out on first use."""
    w, h = pixel_size(screen)
    label = screen.get("label", "")
    path = out / f"v{VERSION}-{screen['content']}-{label or 'none'}-{w}x{h}.png"
    if path.exists():
        return path
    draw = {
        "ring": _ring,
        "banner": _banner,
        "letter": _letter,
        "sign": _sign,
        "kiosk": _kiosk,
        "totem": _totem,
        "counter": _counter,
        "fids": _fids,
        "welcome": _welcome,
        "access": _access,
        "lift": _lift,
    }.get(screen["content"])
    if draw is None:
        raise ValueError(
            f"unknown screen content {screen['content']!r}; draw it in screen_content"
        )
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
    picture = Image.new("RGB", (w, h))
    count = max(1, round(w / (PANEL_M * PX_PER_M)))  # whole panels round the ring
    edges = [round(w * n / count) for n in range(count + 1)]
    for n, (x, x_end) in enumerate(itertools.pairwise(edges)):
        left, right, lines, colour = panels[n % len(panels)]
        width = x_end - x
        picture.paste(_gradient(width, h, left, right), (x, 0))
        _caption(picture, font_path, lines, colour, (x, 0, x + width, h))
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


def _counter(font_path, w, h, label):
    picture = _gradient(w, h, (13, 47, 95), (5, 110, 170))
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, w, h * 0.26), fill=(16, 30, 50))
    _caption(
        picture,
        font_path,
        ("厦门航空  XIAMENAIR" if label.startswith(("C", "F")) else "值机   CHECK-IN",),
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
        ("经济舱", "ECONOMY CLASS"),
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
    small = ImageFont.truetype(str(font_path), int(row * 0.42))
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
        # A car with up and down arrows, in white.
        cx, cy = x + s / 2, pad + s / 2
        draw.rectangle((cx - s * 0.18, cy - s * 0.3, cx + s * 0.18, cy + s * 0.3),
                       outline=WHITE, width=max(1, int(s * 0.07)))  # fmt: skip
        for way in (-1, 1):
            tip = cy + way * s * 0.42
            draw.polygon(
                [(cx, tip), (cx - s * 0.1, tip - way * s * 0.1),
                 (cx + s * 0.1, tip - way * s * 0.1)], fill=WHITE)  # fmt: skip
        x += s * 1.15
    tx = x + s * 0.3
    big = ImageFont.truetype(str(font_path), int(h * 0.36))
    small = ImageFont.truetype(str(font_path), int(h * 0.2))
    draw.text((tx, pad * 0.5), "电梯", font=big, fill=WHITE)
    draw.text((tx, pad * 0.5 + big.size * 1.15), "Elevator", font=small, fill=WHITE)
    return picture


def _letter(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    picture = Image.new("RGB", (w, h), (12, 14, 16))
    _caption(picture, font_path, (label,), (30, 190, 80), (0, 0, w, h), scale=0.85)
    return picture
