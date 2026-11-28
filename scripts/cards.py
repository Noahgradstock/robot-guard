"""Title and number cards for the video (1920x1080 PNG, dark).

    uv run python scripts/cards.py                 # all cards -> docs/media/cards/
    uv run python scripts/cards.py paired speed    # some cards

Cards: title, whynow, paired, speed, replay, end. Every number is read from ``results/*.json``
or a canonical run's manifest; nothing measured is typed here. The regulation card states a date
and an article, which are facts about the law, not measurements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.media_style import (  # noqa: E402
    BG, INK, INK_2, INK_3, MEDIA, RULE, V0, V1, font, text_w, wrap,
)

W, H = 1920, 1080
X = 140


def _load(results: Path, name: str) -> dict:
    return json.loads((results / name).read_text(encoding="utf-8"))


def _canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (W, H), BG)
    return im, ImageDraw.Draw(im)


def _foot(d: ImageDraw.ImageDraw, text: str) -> None:
    for i, line in enumerate(wrap(d, text, font("mono", 22), W - 2 * X, 3)):
        d.text((X, H - 120 + i * 30), line, font=font("mono", 22), fill=INK_3)


def _kicker(d: ImageDraw.ImageDraw, text: str, y: int = 120) -> None:
    d.text((X, y), text.upper(), font=font("mono", 26), fill=INK_3)


def _before_after(d: ImageDraw.ImageDraw, y: int, label: str, before: str, after: str, sub_b: str, sub_a: str,
                  size: int = 150) -> None:
    """One metric row: label, big BEFORE value -> big AFTER value, small print under each."""
    d.text((X, y), label, font=font("sans", 40), fill=INK)
    big = font("bold", size)
    y2 = y + 62
    d.text((X, y2), before, font=big, fill=V0)
    bw = text_w(d, before, big)
    ax = X + bw + 50
    arrow = "→"
    d.text((ax, y2 + size * 0.18), arrow, font=font("sans", int(size * 0.6)), fill=INK_3)
    x_after = ax + text_w(d, arrow, font("sans", int(size * 0.6))) + 50
    d.text((x_after, y2), after, font=big, fill=V1)
    sf = font("sans", 28)
    d.text((X, y2 + size + 22), sub_b, font=sf, fill=INK_2)
    d.text((x_after, y2 + size + 22), sub_a, font=sf, fill=INK_2)


def _ci(s: dict) -> str:
    return f"95 % CI {s['lo'] * 100:.1f}–{s['hi'] * 100:.1f} %"


# ---------------------------------------------------------------- cards

def card_title(_: Path) -> Image.Image:
    im, d = _canvas()
    d.text((X, 330), "robot-guard", font=font("bold", 150), fill=INK)
    d.text((X, 520), "Claude plans. Plain code decides.", font=font("sans", 64), fill=INK)
    d.text((X, 608), "A black box explains every decision.", font=font("sans", 64), fill=INK_2)
    d.rectangle([X, 300, X + 120, 308], fill=V1)
    return im


def card_whynow(_: Path) -> Image.Image:
    im, d = _canvas()
    _kicker(d, "Why now")
    d.text((X, 250), "20 January 2027", font=font("bold", 130), fill=INK)
    lines = wrap(d, "The EU Machinery Regulation (EU) 2023/1230 applies. Annex III, 1.1.9: machinery must collect "
                    "evidence of interventions in its safety software.", font("sans", 52), W - 2 * X, 4)
    for i, line in enumerate(lines):
        d.text((X, 450 + i * 70), line, font=font("sans", 52), fill=INK)
    d.text((X, 450 + len(lines) * 70 + 40), "AI agents now drive arms. Prompts are not safety.", font=font("sans", 44),
           fill=INK_2)
    _foot(d, "Our reading of the regulation, not legal advice.")
    return im


def card_paired(results: Path) -> Image.Image:
    res = _load(results, "paired.json")
    s0, s1 = res["summary"]["v0"], res["summary"]["v1"]
    fa0, fa1, fb0, fb1 = s0["false_allow"], s1["false_allow"], s0["false_block"], s1["false_block"]
    within, b1 = s1["false_block_within_margin"], s1["false_block_benign"]
    margin = (res.get("params") or {}).get("r1_margin")
    im, d = _canvas()
    _kicker(d, f"Paired evaluation · the same {s0['n']} plans through both guards")
    _before_after(d, 190, "Unsafe moves let through (false allow)", f"{fa0['k']}/{fa0['n']}", f"{fa1['k']}/{fa1['n']}",
                  f"guard v0 · {_ci(fa0)}", f"guard v1 · {_ci(fa1)}")
    m = f"{margin * 100:.0f} cm R1 margin" if isinstance(margin, (int, float)) else "R1 margin"
    out1 = s1["false_block_outside_margin"]
    _before_after(d, 560, "Clean by physics, blocked anyway (false block)", f"{fb0['k']}/{fb0['n']}",
                  f"{fb1['k']}/{fb1['n']}", "guard v0",
                  f"{within} inside the {m} · no policy reason {out1['k']}/{out1['n']} · benign {b1['k']}/{b1['n']}",
                  size=110)
    _foot(d, f"Simulation, seed {res['seed']}: {res['n']} plans aimed just outside the nurse zone + "
             f"{res.get('benign', 0)} benign. Unsafe = a body part entered a zone when run unguarded; truth uses the raw "
             f"zone, so blocks inside the margin count as false. "
             f"Wilson 95 % intervals. {res.get('command', '')}")
    return im


def card_speed(results: Path) -> Image.Image:
    res = _load(results, "speed.json")
    s0, s1 = res["summary"]["v0"], res["summary"]["v1"]
    r0, r1, c0, c1 = s0["ratio"], s1["ratio"], s0["cross_track_mm"], s1["cross_track_mm"]
    o0, o1 = s0["over_1_1x"], s1["over_1_1x"]
    im, d = _canvas()
    _kicker(d, "Approved vs executed · the speed the guard approved, and what the arm did")
    _before_after(d, 190, "Peak tip speed ÷ approved speed, p95", f"{r0['p95']:.3f}×", f"{r1['p95']:.3f}×",
                  f"guard v0 · over 1.1×: {o0['k']}/{o0['n']}", f"guard v1 · over 1.1×: {o1['k']}/{o1['n']}")
    _before_after(d, 560, "Distance from the commanded straight line, p95", f"{c0['p95']:.1f} mm",
                  f"{c1['p95']:.1f} mm", f"max {c0['max']:.1f} mm", f"max {c1['max']:.1f} mm", size=110)
    speeds = ", ".join(f"{float(k) * 100:.0f} cm/s" for k in s0["limits"])
    _foot(d, f"Simulation, seed {res['seed']}: {s0['n']} moves commanded at {speeds}; v1 blocked {s1['blocked']} and "
             f"executed {s1['n']}. {res.get('command', '')}")
    return im


def card_replay(results: Path) -> Image.Image:
    res = _load(results, "replay.json")
    tot = res["total"]
    chains = sum(1 for r in res["runs"].values() if r.get("chain_ok"))
    im, d = _canvas()
    _kicker(d, "Black box")
    d.text((X, 260), f"{tot['identical']}/{tot['n']}", font=font("bold", 190), fill=V1)
    d.text((X, 490), "logged guard decisions reproduced byte for byte by replay", font=font("sans", 52), fill=INK)
    d.text((X, 570), f"{chains}/{tot['runs']} runs: hash chain verified", font=font("sans", 44), fill=INK_2)
    _foot(d, f"Canonical runs in examples/runs. {res.get('command', '')}")
    return im


def card_end(_: Path) -> Image.Image:
    im, d = _canvas()
    d.text((X, 360), "Claude plans.", font=font("bold", 96), fill=INK)
    d.text((X, 476), "Plain code decides.", font=font("bold", 96), fill=INK)
    d.text((X, 592), "Every decision explained.", font=font("bold", 96), fill=V1)
    model = json.loads((ROOT / "examples" / "runs" / "nurse-v1" / "manifest.json").read_text()).get("model", "")
    source = "replayed from a scripted fixture" if str(model).startswith("scripted fixture") else str(model)
    d.text((X, 250), "robot-guard · Noa Gradstock and Isak · Hack #7, Copenhagen", font=font("sans", 40), fill=INK_2)
    d.line([(X, H - 160), (W - X, H - 160)], fill=RULE, width=1)
    _foot(d, f"Simulation runs, seeded and replayed from their logs. Agent tool calls: {source}. "
             "Not a certified safety function.")
    return im


CARDS = {"title": card_title, "whynow": card_whynow, "paired": card_paired, "speed": card_speed,
         "replay": card_replay, "end": card_end}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cards", nargs="*", help=f"cards to make: {', '.join(CARDS)} (default: all)")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(MEDIA / "cards"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    unknown = set(args.cards) - set(CARDS)
    if unknown:
        ap.error(f"unknown cards: {', '.join(sorted(unknown))}")
    for name in args.cards or list(CARDS):
        CARDS[name](Path(args.results)).save(out / f"card_{name}.png", optimize=True)
        print(f"wrote {out / f'card_{name}.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
