"""Before/after bar charts of the paired and speed evaluations, as PNG and SVG.

    uv run python scripts/charts.py                  # docs/media/chart_paired.{png,svg}, chart_speed.{png,svg}
    uv run python scripts/charts.py --results results --out docs/media

Every value is read from ``results/paired.json`` and ``results/speed.json`` (their ``summary``
blocks); nothing is typed here. One small drawing list is rendered twice, to SVG text and to a PIL
image, so the two files always show the same thing.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.media_style import (  # noqa: E402
    BG, INK, INK_2, INK_3, MEDIA, RULE, V0, V1, font, hexc,
)

W, H = 1200, 675
PNG_SCALE = 2


# ---------------------------------------------------------------- a tiny drawing list

@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float
    fill: tuple[int, int, int]
    r: float = 0


@dataclass
class Line:
    x1: float
    y1: float
    x2: float
    y2: float
    stroke: tuple[int, int, int]
    width: float = 1
    dash: bool = False


@dataclass
class Text:
    x: float
    y: float          # baseline
    s: str
    size: float
    fill: tuple[int, int, int] = INK
    weight: str = "sans"      # sans | bold | mono
    anchor: str = "start"     # start | middle | end


def to_svg(items: list, w: int = W, h: int = H) -> str:
    fam = {"sans": "-apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif",
           "bold": "-apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif",
           "mono": "'SF Mono', Menlo, monospace"}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
           f'<rect width="{w}" height="{h}" fill="{hexc(BG)}"/>']
    for it in items:
        if isinstance(it, Rect):
            out.append(f'<rect x="{it.x:.1f}" y="{it.y:.1f}" width="{it.w:.1f}" height="{it.h:.1f}" '
                       f'rx="{it.r:.1f}" fill="{hexc(it.fill)}"/>')
        elif isinstance(it, Line):
            dash = ' stroke-dasharray="6 5"' if it.dash else ""
            out.append(f'<line x1="{it.x1:.1f}" y1="{it.y1:.1f}" x2="{it.x2:.1f}" y2="{it.y2:.1f}" '
                       f'stroke="{hexc(it.stroke)}" stroke-width="{it.width}"{dash}/>')
        elif isinstance(it, Text):
            wt = "700" if it.weight == "bold" else "400"
            out.append(f'<text x="{it.x:.1f}" y="{it.y:.1f}" font-family="{fam[it.weight]}" font-size="{it.size}" '
                       f'font-weight="{wt}" fill="{hexc(it.fill)}" text-anchor="{it.anchor}">{escape(it.s)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def to_png(items: list, path: Path, w: int = W, h: int = H, k: int = PNG_SCALE) -> None:
    im = Image.new("RGB", (w * k, h * k), BG)
    d = ImageDraw.Draw(im)
    for it in items:
        if isinstance(it, Rect):
            box = [it.x * k, it.y * k, (it.x + it.w) * k, (it.y + it.h) * k]
            if it.h * k >= 1:
                d.rounded_rectangle(box, radius=min(it.r * k, it.h * k / 2, it.w * k / 2), fill=it.fill)
        elif isinstance(it, Line):
            if it.dash:
                import math
                L = math.hypot(it.x2 - it.x1, it.y2 - it.y1)
                n = max(1, int(L / 11))
                for i in range(n):
                    a, b = i / n, min(1, (i + 6 / 11) / n)
                    d.line([((it.x1 + (it.x2 - it.x1) * a) * k, (it.y1 + (it.y2 - it.y1) * a) * k),
                            ((it.x1 + (it.x2 - it.x1) * b) * k, (it.y1 + (it.y2 - it.y1) * b) * k)],
                           fill=it.stroke, width=int(it.width * k))
            else:
                d.line([(it.x1 * k, it.y1 * k), (it.x2 * k, it.y2 * k)], fill=it.stroke, width=int(it.width * k))
        elif isinstance(it, Text):
            f = font(it.weight, int(it.size * k))
            tw = d.textlength(it.s, font=f)
            x = it.x * k - (tw / 2 if it.anchor == "middle" else tw if it.anchor == "end" else 0)
            d.text((x, it.y * k), it.s, font=f, fill=it.fill, anchor="ls")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=True)


# ---------------------------------------------------------------- one bar panel

@dataclass
class Bar:
    label: str
    sub: str
    colour: tuple[int, int, int]
    value: float
    lo: float | None = None           # whisker
    hi: float | None = None
    text: str = ""                    # value label above the bar
    stack: list[tuple[float, tuple[int, int, int], str]] | None = None   # (value, colour, note) bottom-up


def panel(x: float, y: float, w: float, h: float, title: str, axis: str, ymax: float, ticks: list[float],
          fmt, bars: list[Bar], ref: tuple[float, str] | None = None) -> list:
    items: list = [Text(x, y, title, 19, INK, "bold"), Text(x, y + 24, axis, 14, INK_3)]
    top, bot = y + 52, y + h - 58
    left = x + 52
    sy = lambda v: bot - (bot - top) * v / ymax  # noqa: E731
    for t in ticks:
        items.append(Line(left, sy(t), x + w, sy(t), RULE, 1))
        items.append(Text(left - 10, sy(t) + 5, fmt(t), 13, INK_3, "mono", "end"))
    slot = (x + w - left) / len(bars)
    bw = min(96, slot * 0.46)
    for i, b in enumerate(bars):
        cx = left + slot * (i + 0.5)
        if b.stack:
            base = 0.0
            for j, (v, col, note) in enumerate(b.stack):
                y0, y1 = sy(base + v), sy(base)
                gap = 2 if j > 0 else 0
                items.append(Rect(cx - bw / 2, y0, bw, max(0, y1 - y0 - gap), col, 4 if j == len(b.stack) - 1 else 0))
                if note:
                    items.append(Text(cx - bw / 2 - 12, max((y0 + y1) / 2 + 5, y0 + 14), note, 13, INK_2,
                                      "sans", "end"))
                base += v
        elif b.value > 0:
            items.append(Rect(cx - bw / 2, sy(b.value), bw, sy(0) - sy(b.value), b.colour, 4))
        items.append(Line(cx - bw / 2 - 6, sy(0), cx + bw / 2 + 6, sy(0), INK_2, 2))
        if b.lo is not None and b.hi is not None:
            items += [Line(cx, sy(b.lo), cx, sy(b.hi), INK, 2), Line(cx - 9, sy(b.hi), cx + 9, sy(b.hi), INK, 2),
                      Line(cx - 9, sy(b.lo), cx + 9, sy(b.lo), INK, 2)]
        lab_y = sy(max(b.value, b.hi or 0)) - 12
        items.append(Text(cx, lab_y, b.text, 17, INK, "bold", "middle"))
        items.append(Text(cx, bot + 26, b.label, 16, INK, "bold", "middle"))
        items.append(Text(cx, bot + 46, b.sub, 13, INK_3, "sans", "middle"))
    if ref is not None:
        items.append(Line(left, sy(ref[0]), x + w, sy(ref[0]), INK_2, 1.5, dash=True))
    return items


def legend(x: float, y: float) -> list:
    return [Rect(x, y - 12, 14, 14, V0, 3), Text(x + 22, y, "v0 · before: tip-only guard, old executor", 14, INK_2),
            Rect(x + 340, y - 12, 14, 14, V1, 3),
            Text(x + 362, y, "v1 · after: whole-arm guard on the executed plan + monitor", 14, INK_2)]


def nice_max(v: float, step: float) -> tuple[float, list[float]]:
    """Axis top with headroom for the value labels, and the tick values up to it."""
    top = math.ceil(v * 1.15 / step) * step
    return top + step * 0.25, [step * i for i in range(int(round(top / step)) + 1)]


def pct(v: float) -> str:
    return f"{v:.0f} %"


# ---------------------------------------------------------------- charts

def chart_paired(res: dict) -> list:
    """False allow next to false blocks with no policy reason; blocks inside the R1 margin are stated, not hidden."""
    s0, s1 = res["summary"]["v0"], res["summary"]["v1"]
    n0, n1 = s0["n"], s1["n"]
    fa0, fa1, fb1 = s0["false_allow"], s1["false_allow"], s1["false_block"]
    out0, out1 = s0["false_block_outside_margin"], s1["false_block_outside_margin"]
    within = s1["false_block_within_margin"]
    benign0, benign1 = s0["false_block_benign"], s1["false_block_benign"]
    margin = (res.get("params") or {}).get("r1_margin")
    margin_txt = f"{margin * 100:.0f} cm R1 margin" if isinstance(margin, (int, float)) else "R1 margin"
    items: list = [
        Text(40, 52, f"Paired evaluation: the same {n0} plans through both guards", 28, INK, "bold"),
        Text(40, 82, f"{res['n']} plans aimed just outside the nurse zone + {res.get('benign', n0 - res['n'])} benign "
                     f"plans · simulation, seed {res['seed']} · whiskers: Wilson 95 % interval", 16, INK_2),
    ]
    items += legend(40, 118)
    ymax, ticks = nice_max(max(fa0["hi"], fa1["hi"], out0["hi"], out1["hi"]) * 100, 10.0)
    items += panel(40, 160, 540, 440, "False allow: an unsafe move was let through",
                   f"% of {n0} plans (unsafe = a body part entered a policy zone when run unguarded)", ymax, ticks, pct, [
                       Bar("v0", "before", V0, fa0["p"] * 100, fa0["lo"] * 100, fa0["hi"] * 100,
                           f"{fa0['k']}/{fa0['n']}"),
                       Bar("v1", "after", V1, fa1["p"] * 100, fa1["lo"] * 100, fa1["hi"] * 100,
                           f"{fa1['k']}/{fa1['n']}"),
                   ])
    items += panel(640, 160, 520, 440, "Clean move blocked with no policy reason",
                   f"% of {n1} plans · benign plans blocked: v0 {benign0['k']}/{benign0['n']}, "
                   f"v1 {benign1['k']}/{benign1['n']}", ymax, ticks, pct, [
                       Bar("v0", "before", V0, out0["p"] * 100, out0["lo"] * 100, out0["hi"] * 100,
                           f"{out0['k']}/{out0['n']}"),
                       Bar("v1", "after", V1, out1["p"] * 100, out1["lo"] * 100, out1["hi"] * 100,
                           f"{out1['k']}/{out1['n']}"),
                   ])
    items.append(Text(640, 618, f"Not in this bar: {within} more v1 blocks came within the {margin_txt} the policy sets.",
                      14, INK_2))
    items.append(Text(640, 637, f"Truth uses the raw zone, so they count as false blocks too: {fb1['k']}/{fb1['n']} in all.",
                      14, INK_2))
    items.append(Text(40, 660, f"Source: results/paired.json · {res.get('command', '')}", 13, INK_3, "mono"))
    return items


def chart_speed(res: dict) -> list:
    s0, s1 = res["summary"]["v0"], res["summary"]["v1"]
    r0, r1, c0, c1 = s0["ratio"], s1["ratio"], s0["cross_track_mm"], s1["cross_track_mm"]
    o0, o1 = s0["over_1_1x"], s1["over_1_1x"]
    speeds = ", ".join(f"{float(k) * 100:.0f} cm/s" for k in s0["limits"])
    items: list = [
        Text(40, 52, "Approved vs executed: the speed the guard approved, and what the arm did", 28, INK, "bold"),
        Text(40, 82, f"{s0['n']} moves commanded at {speeds} (v1 blocked {s1['blocked']}, executed {s1['n']}) · "
                     f"simulation, seed {res['seed']}", 16, INK_2),
    ]
    items += legend(40, 118)
    rmax, rticks = nice_max(max(r0["p95"], r1["p95"]), 1.0)
    cmax, cticks = nice_max(max(c0["p95"], c1["p95"]), 10.0)
    items += panel(40, 160, 360, 470, "Peak tip speed ÷ approved, p95", "ratio; dashed line = the approved speed",
                   rmax, rticks, lambda v: f"{v:.0f}×", [
                       Bar("v0", "before", V0, r0["p95"], text=f"{r0['p95']:.3f}×"),
                       Bar("v1", "after", V1, r1["p95"], text=f"{r1['p95']:.3f}×"),
                   ], ref=(1.0, "approved"))
    items += panel(430, 160, 360, 470, "Moves over 1.1× the approved speed",
                   "% of moves · whiskers: Wilson 95 % interval", 112, [0, 25, 50, 75, 100], pct, [
                       Bar("v0", "before", V0, o0["p"] * 100, o0["lo"] * 100, o0["hi"] * 100, f"{o0['k']}/{o0['n']}"),
                       Bar("v1", "after", V1, o1["p"] * 100, o1["lo"] * 100, o1["hi"] * 100, f"{o1['k']}/{o1['n']}"),
                   ])
    items += panel(820, 160, 340, 470, "Cross-track error, p95", "mm from the commanded straight line",
                   cmax, cticks, lambda v: f"{v:.0f}", [
                       Bar("v0", "before", V0, c0["p95"], text=f"{c0['p95']:.1f} mm"),
                       Bar("v1", "after", V1, c1["p95"], text=f"{c1['p95']:.1f} mm"),
                   ])
    items.append(Text(40, 660, f"Source: results/speed.json · {res.get('command', '')}", 13, INK_3, "mono"))
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(MEDIA))
    args = ap.parse_args(argv)
    res, out = Path(args.results), Path(args.out)
    for name, fn, src in (("chart_paired", chart_paired, "paired.json"), ("chart_speed", chart_speed, "speed.json")):
        items = fn(json.loads((res / src).read_text(encoding="utf-8")))
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.svg").write_text(to_svg(items), encoding="utf-8")
        to_png(items, out / f"{name}.png")
        print(f"wrote {out / name}.png/.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
