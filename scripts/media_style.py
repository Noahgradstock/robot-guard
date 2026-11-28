"""Shared look for the video and README media: palette, fonts and small PIL helpers.

Used by ``render_scene.py``, ``cards.py`` and ``charts.py``. No numbers live here:
every number on screen is read from ``results/*.json`` or a run folder by the caller.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "docs" / "media"

# Dark, restrained palette. Status colours are reserved for verdicts and the witness.
BG = (17, 18, 20)            # page
PANEL = (28, 29, 32)         # cards and HUD bands
PANEL_2 = (38, 39, 43)       # inset rows
RULE = (58, 59, 64)          # hairlines, grid
INK = (240, 239, 236)        # primary text
INK_2 = (195, 194, 183)      # secondary text
INK_3 = (138, 137, 130)      # muted text
V0 = (217, 89, 38)           # "before" series (orange)
V1 = (57, 135, 229)          # "after" series (blue)
V1_LIGHT = (134, 182, 239)   # lighter step of the "after" hue (stacked part)
GOOD = (12, 163, 12)         # allow, clear
WARN = (250, 178, 25)        # modify
CRIT = (208, 59, 59)         # block, violation
CRIT_BRIGHT = (239, 68, 68)
TRAIL = (34, 211, 238)       # tip trail (cyan)


def hexc(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


_FONT_FILES = {
    "sans": ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "bold": ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "mono": ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
}
# SFNS is a variable font: pick named weights when the file supports them.
_WEIGHT = {"sans": b"Regular", "bold": b"Bold", "mono": b"Regular"}


@lru_cache(maxsize=None)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """A font by role ("sans", "bold", "mono") and pixel size; falls back to PIL's default."""
    for path in _FONT_FILES[kind]:
        if not Path(path).exists():
            continue
        f = ImageFont.truetype(path, size)
        try:
            names = f.get_variation_names()
        except (OSError, AttributeError):
            names = []
        want = _WEIGHT[kind]
        if want in names:
            f.set_variation_by_name(want)
        elif kind == "bold" and names:
            for n in (b"Semibold", b"Heavy"):
                if n in names:
                    f.set_variation_by_name(n)
                    break
        return f
    return ImageFont.load_default(size=size)


def text_w(draw: ImageDraw.ImageDraw, s: str, f) -> int:
    return int(draw.textlength(s, font=f))


def fit(draw: ImageDraw.ImageDraw, s: str, f, max_w: int) -> str:
    """Truncate ``s`` with an ellipsis so it fits ``max_w`` pixels."""
    if text_w(draw, s, f) <= max_w:
        return s
    while s and text_w(draw, s + "…", f) > max_w:
        s = s[:-1]
    return s + "…"


def wrap(draw: ImageDraw.ImageDraw, s: str, f, max_w: int, max_lines: int = 3) -> list[str]:
    """Greedy word wrap; the last line is truncated if the text is longer than ``max_lines``."""
    words, lines, cur = s.split(), [], ""
    for w in words:
        nxt = f"{cur} {w}".strip()
        if text_w(draw, nxt, f) <= max_w or not cur:
            cur = nxt
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = fit(draw, lines[-1] + " …", f, max_w)
    return lines


def chip(draw: ImageDraw.ImageDraw, xy: tuple[int, int], label: str, colour, f, pad=(14, 6),
         filled: bool = True) -> tuple[int, int, int, int]:
    """A rounded status chip; returns its box."""
    x, y = xy
    w = text_w(draw, label, f)
    asc, desc = f.getmetrics()
    box = (x, y, x + w + 2 * pad[0], y + asc + desc + 2 * pad[1])
    if filled:
        draw.rounded_rectangle(box, radius=(box[3] - box[1]) // 2, fill=colour)
        draw.text((x + pad[0], y + pad[1]), label, font=f, fill=(255, 255, 255))
    else:
        draw.rounded_rectangle(box, radius=(box[3] - box[1]) // 2, outline=colour, width=2)
        draw.text((x + pad[0], y + pad[1]), label, font=f, fill=colour)
    return box


def new_canvas(w: int, h: int, colour=BG) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (w, h), colour)
    return im, ImageDraw.Draw(im)
