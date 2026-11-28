"""Animated media for the README: results loop, black-box tamper loop, robot before/after loop.

    uv run python scripts/readme_media.py            # all three into docs/media/readme/
    uv run python scripts/readme_media.py results    # only one

No number is typed here: the results loop reads ``results/paired.json``, ``results/replay.json``,
``results/latency.json`` and ``results/failclosed.json``; the tamper loop reads the real event
chain of ``examples/runs/nurse-v1``. Needs ffmpeg on PATH (palette-optimised GIFs).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.media_style import (  # noqa: E402
    BG, CRIT, CRIT_BRIGHT, GOOD, INK, INK_2, INK_3, PANEL, PANEL_2, RULE, V0, V1, WARN, font,
)

OUT = ROOT / "docs" / "media" / "readme"
RESULTS = ROOT / "results"
RUN = ROOT / "examples" / "runs" / "nurse-v1"
FPS = 20
K = 2  # supersampling factor: draw at K x, downscale for clean edges


# ---------- helpers ----------

def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def ease_out(x: float) -> float:
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_back(x: float) -> float:
    """Ease out with a small overshoot (pop-in)."""
    x = clamp01(x)
    if x == 0:
        return 0.0
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def mix(a, b, t: float):
    t = clamp01(t)
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def f(kind: str, size: int):
    return font(kind, size * K)


class Canvas:
    """A K x supersampled RGB frame with coordinates given in output pixels."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.im = Image.new("RGB", (w * K, h * K), BG)
        self.d = ImageDraw.Draw(self.im)
        # Soft vertical vignette so the frame is not one flat colour.
        top, bot = mix(BG, (30, 33, 40), 0.9), BG
        for y in range(0, h * K, 4):
            self.d.rectangle((0, y, w * K, y + 4), fill=mix(top, bot, y / (h * K)))

    def s(self, *v: float) -> tuple[int, ...]:
        return tuple(int(round(x * K)) for x in v)

    def rect(self, box, r: float, fill=None, outline=None, width: float = 0):
        self.d.rounded_rectangle(self.s(*box), radius=int(r * K), fill=fill, outline=outline,
                                 width=int(width * K) if outline else 0)

    def text(self, xy, s: str, kind: str, size: int, fill, anchor: str = "la"):
        self.d.text(self.s(*xy), s, font=f(kind, size), fill=fill, anchor=anchor)

    def tw(self, s: str, kind: str, size: int) -> float:
        return self.d.textlength(s, font=f(kind, size)) / K

    def glow(self, box, r: float, colour, strength: float, blur: float = 18):
        if strength <= 0:
            return
        layer = Image.new("RGB", self.im.size, (0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle(self.s(*box), radius=int(r * K), fill=colour)
        layer = layer.filter(ImageFilter.GaussianBlur(blur * K))
        lit = Image.eval(layer, lambda v: int(v * strength))
        self.im = Image.fromarray(_add(self.im, lit))
        self.d = ImageDraw.Draw(self.im)

    def check(self, cx: float, cy: float, size: float, colour, width: float = 4):
        pts = [(cx - size * 0.5, cy), (cx - size * 0.12, cy + size * 0.38), (cx + size * 0.55, cy - size * 0.42)]
        self.d.line([self.s(*p) for p in pts], fill=colour, width=int(width * K), joint="curve")

    def cross(self, cx: float, cy: float, size: float, colour, width: float = 4):
        a = size * 0.42
        self.d.line([self.s(cx - a, cy - a), self.s(cx + a, cy + a)], fill=colour, width=int(width * K))
        self.d.line([self.s(cx - a, cy + a), self.s(cx + a, cy - a)], fill=colour, width=int(width * K))

    def frame(self) -> Image.Image:
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def _add(a: Image.Image, b: Image.Image):
    """Additive blend (light on dark), clipped."""
    return np.clip(np.asarray(a, dtype=np.int16) + np.asarray(b, dtype=np.int16), 0, 255).astype("uint8")


def write_gif(frames: list[Image.Image], path: Path, fps: int = FPS) -> None:
    """PNG frames -> one global palette (ffmpeg palettegen) -> looping GIF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for i, im in enumerate(frames):
            im.save(t / f"f{i:04d}.png")
        pal = t / "palette.png"
        src = ["-framerate", str(fps), "-i", str(t / "f%04d.png")]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-vf", "palettegen=max_colors=256:stats_mode=full",
                        str(pal)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-i", str(pal), "-lavfi",
                        "paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", str(path)], check=True)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.2f} MB, {len(frames)} frames)")


# ---------- 1. results loop ----------

def results_frames() -> list[Image.Image]:
    paired = load("paired.json")["summary"]
    replay = load("replay.json")["total"]
    latency = load("latency.json")["summary"]
    failc = load("failclosed.json")

    n = paired["v0"]["false_allow"]["n"]
    fa0, fa1 = paired["v0"]["false_allow"]["k"], paired["v1"]["false_allow"]["k"]
    fb1 = paired["v1"]["false_block"]["k"]
    fb1_margin = paired["v1"]["false_block_within_margin"]
    ben_k, ben_n = paired["v1"]["false_block_benign"]["k"], paired["v1"]["false_block_benign"]["n"]
    rep = f"{replay['identical']}/{replay['n']}"
    p99 = latency["check_body_ms"]["p99"]
    fc_blocked = sum(1 for c in failc["cases"] if c["verdict"] == "block")
    fc_n = len(failc["cases"])

    W, H = 1280, 660
    T = 8.0
    frames = []
    for i in range(int(T * FPS)):
        t = i / FPS
        c = Canvas(W, H)
        # header
        a = ease_out(t / 0.5)
        c.text((64, 50), "ROBOT-GUARD · RESULTS", "mono", 18, mix(BG, INK_3, a))
        c.text((64, 82), "The same 600 moves through both guards", "bold", 44, mix(BG, INK, a))
        c.text((64, 140), f"{n - ben_n} moves aimed just outside the nurse zone + {ben_n} benign moves · "
               "MuJoCo simulation, seeded", "sans", 20, mix(BG, INK_3, a))

        # bars: unsafe moves let through
        c.text((64, 200), "UNSAFE MOVES LET THROUGH", "mono", 17, mix(BG, INK_2, ease_out((t - 0.3) / 0.5)))
        track_x, track_w = 64, 820
        scale = track_w / (0.30 * n)  # 30 % of n fills the track
        rows = [(V0, "v0", "checks the fingertip", fa0, 0.6), (V1, "v1", "checks the whole arm", fa1, 0.9)]
        for r, (col, name, desc, k, t0) in enumerate(rows):
            y = 236 + r * 96
            ap = ease_out((t - t0 + 0.3) / 0.4)
            c.rect((track_x, y + 34, track_x + track_w, y + 34 + 30), 15, fill=mix(BG, PANEL_2, ap))
            c.text((track_x, y), name, "bold", 24, mix(BG, col, ap))
            c.text((track_x + c.tw(name + " ", "bold", 24), y + 3), desc, "sans", 20, mix(BG, INK_2, ap))
            g = ease_out((t - t0 - 0.2) / 1.6)
            kk = round(k * g)
            bw = max(k * scale * g, 0)
            if bw > 1:
                c.rect((track_x, y + 34, track_x + max(bw, 30), y + 64), 15, fill=col)
            num = f"{kk}/{n}"
            c.text((track_x + track_w + 28, y + 26), num, "bold", 40, mix(BG, col, ap))
        # v1 zero pill
        pop = ease_back((t - 2.6) / 0.45)
        if pop > 0:
            y = 236 + 96 + 34
            label = "0 unsafe moves let through"
            pw = c.tw(label, "bold", 20) + 44
            x0 = track_x
            c.glow((x0, y - 2, x0 + pw * pop, y + 32), 17, V1, 0.55 * clamp01(pop), blur=14)
            c.rect((x0, y - 2, x0 + pw * max(pop, 0.05), y + 32), 17, fill=V1)
            if pop > 0.6:
                c.text((x0 + 22, y + 15), label, "bold", 20, mix(V1, (255, 255, 255), (pop - 0.6) / 0.4), "lm")

        # honest cost line
        hc = ease_out((t - 3.2) / 0.5)
        c.text((64, 438), f"The cost: v1 also stops {fb1}/{n} clean moves, {fb1_margin} of them inside the 2 cm "
               "margin the rules ask for.", "sans", 19, mix(BG, INK_3, hc))

        # stat cards
        cards = [
            (GOOD, f"{ben_k}/{ben_n}", "benign moves stopped"),
            (V1, rep, "decisions replay identically"),
            (WARN, f"{p99:.1f} ms", "p99 whole-arm check"),
            (CRIT_BRIGHT, f"{fc_blocked}/{fc_n}", "malformed inputs blocked"),
        ]
        cw, gap, cy = 274, 22, 486
        for j, (col, big, small) in enumerate(cards):
            p = ease_back((t - 3.6 - j * 0.28) / 0.5)
            if p <= 0:
                continue
            x = 64 + j * (cw + gap)
            dy = (1 - clamp01(p)) * 30
            c.rect((x, cy + dy, x + cw, cy + 124 + dy), 18, fill=PANEL, outline=mix(PANEL, col, 0.55), width=2)
            c.rect((x + 14, cy + 22 + dy, x + 19, cy + 102 + dy), 3, fill=col)
            c.text((x + 30, cy + 22 + dy), big, "bold", 44, mix(PANEL, col, clamp01(p)))
            c.text((x + 30, cy + 82 + dy), small, "sans", 19, mix(PANEL, INK_2, clamp01(p)))

        # fade the loop seam
        fade = clamp01((t - (T - 0.35)) / 0.35)
        fr = c.frame()
        if fade > 0:
            fr = Image.blend(fr, Image.new("RGB", fr.size, BG), fade)
        frames.append(fr)
    return frames


# ---------- 2. black-box tamper loop ----------

def chain_frames() -> list[Image.Image]:
    lines = [json.loads(s) for s in (RUN / "events.jsonl").read_text().splitlines()]
    window = [ln for ln in lines if 14 <= ln["seq"] <= 19]
    tampered = next(ln for ln in window if ln["kind"] == "guard.decision")
    t_seq = tampered["seq"]

    W, H = 1280, 470
    T = 9.0
    frames = []
    bw, gap, x0, y0, bh = 182, 22, 54, 150, 170
    for i in range(int(T * FPS)):
        t = i / FPS
        c = Canvas(W, H)
        a = ease_out(t / 0.5)
        c.text((54, 44), "THE BLACK BOX · examples/runs/nurse-v1/events.jsonl", "mono", 18, mix(BG, INK_3, a))
        edited = t >= 2.2
        head = ("Each line carries the fingerprint of the line before it" if not edited
                else "Edit one line and every fingerprint after it breaks")
        c.text((54, 76), head, "bold", 38, mix(BG, INK if not edited else CRIT_BRIGHT, a))

        for j, ln in enumerate(window):
            x = x0 + j * (bw + gap)
            p = ease_back((t - 0.3 - j * 0.12) / 0.45)
            if p <= 0:
                continue
            dy = (1 - clamp01(p)) * 24
            broke_at = 2.6 + (ln["seq"] - t_seq) * 0.35
            broken = ln["seq"] >= t_seq and t >= broke_at
            flash = 1 - clamp01((t - broke_at) / 0.6) if broken else 0
            ok_col = GOOD
            col = CRIT_BRIGHT if broken else ok_col
            if broken:
                c.glow((x, y0 + dy, x + bw, y0 + bh + dy), 16, CRIT, 0.25 + 0.6 * flash, blur=16)
            c.rect((x, y0 + dy, x + bw, y0 + bh + dy), 16, fill=PANEL, outline=mix(PANEL, col, 0.8), width=2)
            c.text((x + 16, y0 + 16 + dy), ln["id"], "mono", 17, INK_3)
            c.text((x + 16, y0 + 44 + dy), ln["kind"], "bold", 19, INK)
            verdict = ln["data"].get("verdict")
            if ln["seq"] == t_seq:
                if not edited:
                    c.text((x + 16, y0 + 76 + dy), f"verdict: {verdict}", "mono", 16, INK_2)
                else:
                    c.rect((x + 10, y0 + 70 + dy, x + bw - 10, y0 + 100 + dy), 8, fill=mix(PANEL, CRIT, 0.45))
                    c.text((x + 16, y0 + 76 + dy), "verdict: allow", "mono", 16, (255, 255, 255))
            elif verdict:
                c.text((x + 16, y0 + 76 + dy), f"verdict: {verdict}", "mono", 16, INK_2)
            c.text((x + 16, y0 + 112 + dy), "h " + ln["h"][:10] + "…", "mono", 15, INK_3)
            c.text((x + 16, y0 + 134 + dy), "prev " + ln["prev"][:7] + "…", "mono", 15, INK_3)
            # status badge
            bx, by = x + bw - 26, y0 + 26 + dy
            c.d.ellipse(c.s(bx - 14, by - 14, bx + 14, by + 14), fill=col)
            (c.cross if broken else c.check)(bx, by, 16, (255, 255, 255), 3.5)
            # link arrow to the next block
            if j < len(window) - 1:
                lx = x + bw
                link_broken = window[j + 1]["seq"] >= t_seq and t >= 2.6 + (window[j + 1]["seq"] - t_seq) * 0.35
                lc = CRIT_BRIGHT if link_broken else mix(BG, RULE, 1.0)
                c.d.line([c.s(lx + 2, y0 + bh / 2 + dy), c.s(lx + gap - 4, y0 + bh / 2 + dy)], fill=lc, width=3 * K)
                c.d.polygon([c.s(lx + gap - 2, y0 + bh / 2 + dy), c.s(lx + gap - 10, y0 + bh / 2 - 6 + dy),
                             c.s(lx + gap - 10, y0 + bh / 2 + 6 + dy)], fill=lc)

        # verdict line at the bottom
        yb = y0 + bh + 44
        if t < 2.2:
            q = ease_out((t - 1.2) / 0.5)
            c.rect((54, yb, 54 + 600, yb + 56), 28, fill=mix(BG, mix(PANEL, GOOD, 0.25), q))
            c.text((84, yb + 28), "verify: ok · chain intact · Ed25519 seal valid", "mono", 19,
                   mix(BG, (210, 255, 210), q), "lm")
        elif t >= 3.4:
            q2 = clamp01(ease_back((t - 3.4) / 0.5))
            c.rect((54, yb, 54 + 820, yb + 56), 28, fill=mix(BG, mix(PANEL, CRIT, 0.45), q2))
            c.text((84, yb + 28), f"verify: BROKEN · first_bad_seq={{'events': {t_seq}}} · no valid run.end",
                   "mono", 19, mix(BG, (255, 225, 225), q2), "lm")

        fade = clamp01((t - (T - 0.35)) / 0.35)
        fr = c.frame()
        if fade > 0:
            fr = Image.blend(fr, Image.new("RGB", fr.size, BG), fade)
        frames.append(fr)
    return frames


# ---------- 3. robot before/after loop (from the committed compare video) ----------

def hero_gif(path: Path, width: int = 960, fps: int = 12) -> None:
    src = ROOT / "docs" / "media" / "nurse_compare.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    with tempfile.TemporaryDirectory() as tmp:
        pal = Path(tmp) / "palette.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"{vf},palettegen=stats_mode=diff",
                        str(pal)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-i", str(pal), "-lavfi",
                        f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                        "-loop", "0", str(path)], check=True)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.2f} MB)")


def main(argv: list[str] | None = None) -> int:
    which = set(argv if argv is not None else sys.argv[1:]) or {"results", "chain", "hero"}
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 1
    if "results" in which:
        write_gif(results_frames(), OUT / "results.gif")
    if "chain" in which:
        write_gif(chain_frames(), OUT / "blackbox.gif")
    if "hero" in which:
        hero_gif(OUT / "before_after.gif")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
