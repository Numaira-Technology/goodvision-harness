"""Pictures for the hall's LED screens, drawn from what the layout asks.

A layout object may carry a screen: what it shows ("ring", "banner" or
"letter"), a label (the island's letter) and the screen's size in metres.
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

VERSION = 5  # bump when the drawing changes; files are named with it
PX_PER_M = 128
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


def image(out: Path, screen: dict) -> Path:
    """The picture for a screen spec, drawn into out on first use."""
    w = max(1, round(screen["width_m"] * PX_PER_M))
    h = max(1, round(screen["height_m"] * PX_PER_M))
    label = screen.get("label", "")
    path = out / f"v{VERSION}-{screen['content']}-{label or 'none'}-{w}x{h}.png"
    if path.exists():
        return path
    draw = {"ring": _ring, "banner": _banner, "letter": _letter}.get(screen["content"])
    if draw is None:
        raise ValueError(
            f"unknown screen content {screen['content']!r}; draw it in screen_content"
        )
    picture = draw(font(out), w, h, label)
    picture.save(path)
    return path


def mean_linear(path: Path) -> list[float]:
    """A picture's mean colour, linear RGB: how MuJoCo shows the screen."""
    srgb = np.asarray(Image.open(path).convert("RGB"), float) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return [round(float(v), 4) for v in linear.reshape(-1, 3).mean(axis=0)]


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


def _letter(font_path: Path, w: int, h: int, label: str) -> Image.Image:
    picture = Image.new("RGB", (w, h), (12, 14, 16))
    _caption(picture, font_path, (label,), (30, 190, 80), (0, 0, w, h), scale=0.85)
    return picture
