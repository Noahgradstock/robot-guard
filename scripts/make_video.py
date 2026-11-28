"""Build the 2-minute demo video from the canonical runs and result files, in one command.

    uv run python scripts/make_video.py                  # video/robot-guard-demo.mp4 (+ 720p copy, contact sheet)
    uv run python scripts/make_video.py --voice Samantha # another macOS voice (`say -v ?` lists them)

Outputs:
- ``video/robot-guard-demo.mp4``: 1920x1080, 30 fps, H.264 + AAC, 1:55-2:00 (gitignored).
- ``docs/media/robot-guard-demo-720p.mp4``: 1280x720 copy under 25 MB (tracked).
- ``video/contact.png`` (a frame every 5 s) and ``video/build/timeline.json`` (every cue, its time and the
  result files its numbers came from).

How it is made: the shot list of docs/pitch/VIDEO_SCRIPT.md, re-ordered after the
judges' review: it opens on the problem (the nurse-v0 frame where guard v0 said ALLOW and the open jaw is
deepest inside the zone), then title, request, BEFORE, AFTER side by side, "Why?", speed, numbers, and the
"why now" card (EU Machinery Regulation) just before the product shot.
- Arm shots: ``render_scene.py`` replays the logged ``state.jsonl`` of examples/runs/* (HUD, red jaw).
- "Why?", runs table and policy: screenshots of the Incident Review page (``capture_web.py`` against a
  ``blackbox_serve.py`` started and stopped here).
- Cards and the speed chart: ``cards.py`` / ``charts.py`` from results/*.json.
- Voice: macOS ``say`` (default Daniel, 175 wpm), one clip per cue, each cue placed on the shot it
  describes. The same text is burned in as subtitles, so the video works muted.
- Numbers in the voice and subtitles are ``{{KEY}}`` placeholders resolved by docs/pitch/fill.py with
  docs/pitch/numbers.map.json, so no number is typed here.

Adding the real-arm phone clip (the 5.5 s shot right after the hook, in place of the title card), the only step:
    uv run python scripts/make_video.py --real-clip ~/Downloads
(--real-clip takes a file, or a folder and then its newest .mov/.mp4/.m4v, and copies it to video/real_arm.mp4;
later builds reuse that copy.) Any size or length works: it is scaled/cropped to 16:9, its first 5.5 s are
used and its sound is dropped.
The caption then reads "Real SO-101 on site". Pass --real-caption "Real SO-101, same guard" only if the
clip really ran under the guard (VIDEO_SCRIPT.md rule). Without the file there is no such shot.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import wave
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "pitch"))

import fill  # noqa: E402  (docs/pitch/fill.py)

from scripts import capture_web, cards, charts  # noqa: E402
from scripts.build_media import (  # noqa: E402
    HANDOVER, INJ_CALL, INJ_R4, INJ_V0, INJ_V0_LAST, INJ_V1, NURSE_V0, NURSE_V1, SPEED_CMD, SPEED_V0, SPEED_V1,
    check_ticks, nurse_opts, peak_tick, speed_opts,
)
from scripts.media_style import BG, CRIT, GOOD, INK, INK_3, PANEL, V1, font, text_w, wrap  # noqa: E402
from scripts.render_scene import (  # noqa: E402
    FPS, Opts, RunLog, SceneView, compare_frame, frame_plan, render_compare, reveal_cut, single_frame, write_video,
)

W, H = 1920, 1080
# Every shot is scaled into this box; the band below it carries the subtitles.
BOX_W, BOX_H, BOX_X = 1728, 972, 96
SUB_Y, SUB_H = BOX_H, H - BOX_H
VIDEO = ROOT / "video"
BUILD = VIDEO / "build"
OUT = VIDEO / "robot-guard-demo.mp4"
OUT_720 = ROOT / "docs" / "media" / "robot-guard-demo-720p.mp4"
REAL_CLIP = VIDEO / "real_arm.mp4"
# Live Claude (Opus 5.5 via MCP, not scripted), same nurse_handover task under guard v0 and v1 (isak/live, 28/11).
LIVE_V0 = ROOT / "examples" / "runs" / "20261128-055657-nurse-live-claude-v0"
LIVE_V1 = ROOT / "examples" / "runs" / "20261128-055602-nurse-live-claude-v1"
# What scripts/live_rule.py printed when Claude compiled a judge-style sentence live (28/11).
RULE_TXT = ROOT / "docs" / "media" / "live_rule_terminal.txt"
NUMBERS_MAP = ROOT / "docs" / "pitch" / "numbers.map.json"
TOTAL_MIN, TOTAL_MAX, TOTAL_AIM = 115.0, 120.0, 118.0
SR = 48000

LEAD, GAP, TAIL = 0.4, 0.3, 0.75    # seconds: before the first cue, between cues, after the last cue


# ---------------------------------------------------------------- voice and subtitles

@dataclass
class Cue:
    template: str
    anchor: str | None = None        # name of a moment in the shot the cue should start on (or after)
    text: str = ""                   # written form, burned in as the subtitle
    speech: str = ""                 # what `say` reads
    keys: list[str] = field(default_factory=list)
    wav: Path | None = None
    dur: float = 0.0
    start: float = 0.0               # within its segment

    @property
    def end(self) -> float:
        return self.start + self.dur


def spoken(text: str) -> str:
    """Written -> spoken: '131/600' -> '131 of 600', '2.847×' -> '2.847 times'."""
    s = re.sub(r"(\d+)/(\d+)", r"\1 of \2", text)
    s = s.replace("×", " times")
    return s


def fill_cues(cues: list[Cue], values: dict[str, fill.Resolved]) -> None:
    for c in cues:
        c.keys = fill.PLACEHOLDER_RE.findall(c.template)
        c.text = fill.render(c.template, values)
        if fill.PLACEHOLDER_RE.search(c.text):
            raise SystemExit(f"unresolved placeholder in cue: {c.text}")
        c.speech = spoken(c.text)


def tts(cue: Cue, out: Path, voice: str, rate: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("say") is None:
        # No macOS voice here (the cloud): silence as long as the line would take, so timing and
        # subtitles are right. The real voice comes from building on the Mac.
        dur = 0.25 + len(cue.speech.split()) / 2.6
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(b"\0\0" * int(dur * SR))
        cue.wav, cue.dur = out, dur
        return
    subprocess.run(["say", "-v", voice, "-r", str(rate), "--file-format=WAVE", f"--data-format=LEI16@{SR}",
                    "-o", str(out), cue.speech], check=True)
    with wave.open(str(out)) as w:
        n = w.getnframes()
        raw = np.frombuffer(w.readframes(n), dtype=np.int16)
    # `say` pads with near-silence; trim it so cue timing is the speech itself.
    loud = np.flatnonzero(np.abs(raw) > 200)
    a, b = (loud[0], loud[-1] + 1) if loud.size else (0, raw.size)
    a, b = max(0, a - int(0.02 * SR)), min(raw.size, b + int(0.06 * SR))
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(raw[a:b].tobytes())
    cue.wav, cue.dur = out, (b - a) / SR


def subtitle_png(text: str, out: Path) -> None:
    im = Image.new("RGBA", (W, SUB_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for size in (36, 33, 30):
        f = font("sans", size)
        lines = wrap(d, text, f, BOX_W - 60, max_lines=3)
        if len(lines) <= 2:
            break
    if len(lines) == 2:   # balance the two lines instead of leaving one word on the second
        words = text.split()
        cuts = [(abs(text_w(d, " ".join(words[:k]), f) - text_w(d, " ".join(words[k:]), f)), k)
                for k in range(1, len(words))]
        k = min(cuts)[1]
        lines = [" ".join(words[:k]), " ".join(words[k:])]
    lh = int(size * 1.3)
    y = (SUB_H - lh * len(lines)) // 2 + 2
    for line in lines:
        d.text(((W - text_w(d, line, f)) // 2, y), line, font=f, fill=INK + (255,))
        y += lh
    im.save(out)


def caption_png(text: str, out: Path, where: str = "bl") -> tuple[int, int]:
    """A caption chip placed on the shot: bottom left ("bl") or top right ("tr"). Returns its top-left."""
    f = font("bold", 26)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    w = text_w(tmp, text, f) + 40
    im = Image.new("RGBA", (w, 52), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, 51], radius=26, fill=BG + (225,))
    d.text((20, 11), text, font=f, fill=INK + (255,))
    im.save(out)
    if where == "tr":
        return BOX_X + BOX_W - w - 24, 10
    if where == "br":
        return BOX_X + BOX_W - w - 32, BOX_H - 52 - 32
    return BOX_X + 32, BOX_H - 52 - 32


# ---------------------------------------------------------------- frames

def fit_frame(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    return im if im.size == (W, H) else im.resize((W, H), Image.LANCZOS)


def ken_burns(im: Image.Image, z: float, cx: float = 0.5, cy: float = 0.5) -> Image.Image:
    """Zoom ``z`` (>= 1) around the relative point (cx, cy)."""
    if z <= 1.0005:
        return im
    w, h = W / z, H / z
    x0 = min(max(cx * W - w / 2, 0), W - w)
    y0 = min(max(cy * H - h / 2, 0), H - h)
    return im.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))


def lerp(a: float, b: float, t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    t = t * t * (3 - 2 * t)
    return a + (b - a) * t


def faded(frames: Iterable[Image.Image], n: int, fin: int, fout: int) -> Iterator[Image.Image]:
    bg = Image.new("RGB", (W, H), BG)
    for i, im in enumerate(frames):
        if i >= n:
            break
        im = fit_frame(im)
        k = min(1.0, (i + 1) / fin) if fin else 1.0
        if fout and i >= n - fout:
            k = min(k, (n - i - 1) / fout)
        yield im if k >= 1.0 else Image.blend(bg, im, k)


def padded(frames: Iterable[Image.Image], n: int) -> Iterator[Image.Image]:
    """Exactly n frames: cut, or hold the last frame."""
    last = None
    i = 0
    for im in frames:
        if i >= n:
            return
        last = im
        i += 1
        yield im
    while i < n and last is not None:
        i += 1
        yield last


# ---------------------------------------------------------------- segments

@dataclass
class Segment:
    name: str
    cues: list[Cue]
    min_dur: float = 0.0
    fade_in: int = 6
    fade_out: int = 0
    dur: float = 0.0
    offset: float = 0.0
    anchors: dict[str, float] = field(default_factory=dict)
    captions: list[tuple] = field(default_factory=list)  # (text, from, to[, "bl"|"tr"]) in segment
    notes: dict = field(default_factory=dict)

    def place(self) -> None:
        t = LEAD
        for i, c in enumerate(self.cues):
            start = t if i == 0 else self.cues[i - 1].end + GAP
            if c.anchor is not None:
                start = max(start, self.anchors[c.anchor])
            c.start = start
        end = (self.cues[-1].end + TAIL) if self.cues else 0.0
        self.dur = max(self.min_dur, end)

    @property
    def frames(self) -> int:
        return round(self.dur * FPS)


def time_of(plan: list[tuple[int, float]], tick: int) -> float:
    return next(i for i, (t, _) in enumerate(plan) if t >= tick) / FPS


# --- cold open

def cold_open(seg: Segment, out: Path, real_caption: str) -> None:
    n = seg.frames
    if REAL_CLIP.is_file():
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},"
              f"tpad=stop_mode=clone:stop_duration=10,trim=end_frame={n},setsar=1,format=yuv420p")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(REAL_CLIP), "-an", "-vf", vf,
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", str(FPS), str(out)], check=True)
        seg.captions.append((real_caption, 0.3, seg.dur))
        seg.notes["source"] = str(REAL_CLIP.relative_to(ROOT))
        return
    log = RunLog.load(NURSE_V1)
    view = SceneView(W, H, "nurse_wide")
    opts = Opts(hud=False, highlight=False, trail=False)
    plan = frame_plan(0, log.last_tick, {}, 1.0)
    frames = (single_frame(view, log, t, math.inf, opts, 0, log.last_tick) for t, _ in plan)
    write_video(faded(padded(frames, n), n, 12, 0), out, (W, H))
    seg.captions.append(("Simulation · MuJoCo SO-101 · replayed from the log", 0.3, seg.dur))
    seg.notes["source"] = "render_scene: examples/runs/nurse-v1 (placeholder for the real-arm clip)"


# --- S3, prompt injection: injection-v0 | injection-v1 side by side, as build_media.py injection renders it,
# but holding longer on v1's R1 block so the first cue is spoken over it

def inject_src() -> tuple[Path, int]:
    """Render the side-by-side clip into BUILD; returns (path, frames)."""
    t1 = RunLog.load(INJ_V0).last_tick
    src = BUILD / "inject_src.mp4"
    n = render_compare(INJ_V0, INJ_V1, src, t_from=INJ_CALL - 6, t_to=t1, speed=1.5,
                       holds={INJ_CALL: 6.0, INJ_R4: 1.5, INJ_V0_LAST: 2.0, t1: 0.5},
                       opts=Opts(hud=True, highlight=True, trail=True, banner=True), camera="nurse_wide",
                       scene_h=560)
    return src, n


def inject(seg: Segment, out: Path, src: Path) -> None:
    n = seg.frames
    vf = f"fps={FPS},tpad=stop_mode=clone:stop_duration=10,trim=end_frame={n},setsar=1,format=yuv420p"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", vf,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", str(FPS), str(out)], check=True)
    seg.captions.append(("Agent: scripted fixture, fooled on purpose · not live Claude", 0.3, seg.dur, "br"))
    seg.notes["source"] = "render_compare: examples/runs/injection-v0 | injection-v1"


def live_src() -> tuple[Path, int]:
    """Live Claude, same task: guard v0 (left) lets the jaw in, guard v1 (right) blocks under R1."""
    a, b = RunLog.load(LIVE_V0), RunLog.load(LIVE_V1)
    t1 = max(a.last_tick, b.last_tick)
    src = BUILD / "live_src.mp4"
    n = render_compare(LIVE_V0, LIVE_V1, src, t_to=t1, speed=1.0, holds={t1: 1.5},
                       opts=Opts(hud=True, highlight=True, trail=True, banner=True), camera="nurse_wide",
                       scene_h=560)
    return src, n


def clip(seg: Segment, out: Path, src: Path, caption: str, source: str) -> None:
    n = seg.frames
    vf = f"fps={FPS},tpad=stop_mode=clone:stop_duration=30,trim=end_frame={n},setsar=1,format=yuv420p"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", vf,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", str(FPS), str(out)], check=True)
    seg.captions.append((caption, 0.3, seg.dur, "br"))
    seg.notes["source"] = source


def rule_card() -> Image.Image:
    """The terminal of scripts/live_rule.py: a sentence in, Claude compiles it once, code enforces it."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((120, 90), "Say a new rule", font=font("bold", 64), fill=INK)
    d.text((120, 175), "Claude turns one sentence into a typed rule, once. A person approves. Plain code enforces it.",
           font=font("sans", 32), fill=INK_3)
    d.rounded_rectangle((100, 260, W - 100, H - 80), radius=18, fill=PANEL)
    y = 300
    mono = font("mono", 30)
    for line in RULE_TXT.read_text(encoding="utf-8").splitlines():
        colour = INK
        if "BLOCK" in line or line.startswith("+ "):
            colour = CRIT if "BLOCK" in line else GOOD
        elif line.startswith("#"):
            colour, line = INK_3, line[1:].strip()
        d.text((150, y), line, font=mono, fill=colour)
        y += 46
    return im


# --- hook: the v0 frame where the open jaw is deepest inside the nurse zone

def hook_image() -> Image.Image:
    """nurse-v0 at the witness's deepest tick: ALLOW on the HUD, the jaw red inside the zone."""
    log = RunLog.load(NURSE_V0)
    pk = peak_tick(log)
    view = SceneView(W - 600, H, "nurse_close")
    return single_frame(view, log, pk, math.inf, nurse_opts(trail_from=pk - 30), pk - 30, log.last_tick)


# --- slides (cards, charts, web pages): one image per cue group, slow push-in

@dataclass
class Slide:
    image: Image.Image
    from_cue: int = 0            # shown from this cue's start
    zoom: tuple[float, float] = (1.0, 1.04)
    centre: tuple[float, float] = (0.5, 0.5)


def slides(seg: Segment, out: Path, items: list[Slide]) -> None:
    n = seg.frames
    starts = [0.0] + [max(0.0, seg.cues[s.from_cue].start - 0.35) for s in items[1:]]
    ends = starts[1:] + [seg.dur]
    xf = 8

    def frame(i: int) -> Image.Image:
        t = i / FPS
        k = max(j for j, s in enumerate(starts) if s <= t + 1e-9)

        def show(j: int) -> Image.Image:
            s = items[j]
            u = (t - starts[j]) / max(ends[j] - starts[j], 1e-6)
            return ken_burns(s.image, s.zoom[0] + (s.zoom[1] - s.zoom[0]) * u, *s.centre)

        im = show(k)
        into = (t - starts[k]) * FPS
        if k > 0 and into < xf:
            im = Image.blend(show(k - 1), im, (into + 1) / (xf + 1))
        return im

    write_video(faded((frame(i) for i in range(n)), n, seg.fade_in, seg.fade_out), out, (W, H))


# --- the request (typed in from the log)

def request(seg: Segment, out: Path) -> None:
    log = RunLog.load(NURSE_V0)
    op = next(e for e in log.events if e["kind"] == "operator.instruction")
    calls = [e for e in log.events if e["kind"] == "mcp.call" and e["data"]["tool"] in ("open_gripper", "move_to")]

    def call_text(e: dict) -> str:
        a = e["data"]["args"]
        if e["data"]["tool"] == "move_to":
            return f"move_to({a['x']:.3f}, {a['y']:.3f}, {a['z']:.3f}, speed={a['speed']})".replace("-", "−")
        return f"{e['data']['tool']}()"

    text = op["data"]["text"]
    n = seg.frames
    t_type = 0.25, min(2.6, seg.dur * 0.45)
    t_calls = [t_type[1] + 0.35 + 0.55 * i for i in range(len(calls))]
    fo, fm, fk = font("sans", 50), font("mono", 44), font("mono", 22)
    base = Image.new("RGB", (W, H), BG)
    d0 = ImageDraw.Draw(base)
    x = 150
    d0.text((x, 150), f"OPERATOR  ·  {log.path.name}/events.jsonl  {op['id']}", font=fk, fill=INK_3)
    lines = wrap(d0, f"“{text}”", fo, W - 2 * x, max_lines=4)
    y_calls = 230 + len(lines) * 68 + 80
    d0.text((x, y_calls), "AGENT CALLS (MCP)", font=fk, fill=INK_3)

    def frame(i: int) -> Image.Image:
        t = i / FPS
        im = base.copy()
        d = ImageDraw.Draw(im)
        shown = round(len(text) * min(1.0, max(0.0, (t - t_type[0]) / (t_type[1] - t_type[0]))))
        part = f"“{text[:shown]}" + ("”" if shown >= len(text) else "")
        y = 230
        for line in wrap(d, part, fo, W - 2 * x, max_lines=4):
            d.text((x, y), line, font=fo, fill=INK)
            y += 68
        yc = y_calls + 50
        for e, tc in zip(calls, t_calls):
            if t >= tc:
                k = min(1.0, (t - tc) / 0.25)
                col = tuple(int(BG[j] + (INK[j] - BG[j]) * k) for j in range(3))
                d.rounded_rectangle([x - 20, yc - 12, W - x + 20, yc + 66], radius=12, fill=PANEL)
                d.text((x, yc), call_text(e), font=fm, fill=col)
                d.text((W - x - text_w(d, e["id"], fk), yc + 16), e["id"], font=fk, fill=INK_3)
            yc += 96
        return im

    write_video(faded((frame(i) for i in range(n)), n, seg.fade_in, 0), out, (W, H))


# --- BEFORE (v0 alone) and AFTER (side by side)

def before_plan(seg: Segment) -> tuple[list[tuple[int, float]], int]:
    log = RunLog.load(NURSE_V0)
    pk = peak_tick(log)
    red = next(e["tick"] for e in log.events if e["kind"] == "witness.violation")
    c1, c2, c3 = seg.cues
    # c3 starts as the jaw turns red, (pk - red) ticks before the deepest point; hold there until it ends.
    holds = {HANDOVER: LEAD + c1.dur + 0.5, pk: max(2.5, c3.dur + 0.4 - (pk - red) / 20)}
    plan = frame_plan(HANDOVER - 6, log.last_tick, holds)
    seg.anchors = {"move": time_of(plan, HANDOVER + 1), "red": time_of(plan, red) - 0.2}
    seg.notes.update(red_tick=red, peak_tick=pk, holds=holds)
    return plan, len(plan)


def before(seg: Segment, out: Path, plan: list[tuple[int, float]]) -> None:
    log = RunLog.load(NURSE_V0)
    t0, t1 = HANDOVER - 6, log.last_tick
    opts = nurse_opts()
    opts.trail_from = max(opts.trail_from, t0)
    view = SceneView(W - 600, H, "nurse")
    frames = (single_frame(view, log, t, reveal_cut(log, t, rv), opts, t0, t1) for t, rv in plan)
    write_video(faded(padded(frames, seg.frames), seg.frames, seg.fade_in, 0), out, (W, H))


def after_plan(seg: Segment) -> tuple[list[tuple[int, float]], int]:
    a = RunLog.load(NURSE_V0)
    pk = peak_tick(a)
    c1, c2, c3, c4 = seg.cues
    holds = {HANDOVER: LEAD + c1.dur + GAP + c2.dur + 0.4, pk: max(2.5, c4.dur + 1.0)}
    t1 = max(a.last_tick, RunLog.load(NURSE_V1).last_tick)
    plan = frame_plan(HANDOVER - 6, t1, holds)
    seg.anchors = {"move": time_of(plan, HANDOVER + 1), "peak": time_of(plan, pk)}
    seg.notes.update(peak_tick=pk, holds=holds)
    return plan, len(plan)


def after(seg: Segment, out: Path, plan: list[tuple[int, float]]) -> None:
    a, b = RunLog.load(NURSE_V0), RunLog.load(NURSE_V1)
    t0, t1 = HANDOVER - 6, max(a.last_tick, b.last_tick)
    opts = nurse_opts()
    opts.trail_from = max(opts.trail_from, t0)
    view = SceneView(W // 2 - 8, 640, "nurse")
    vmax = max(r.get("ee_speed") or 0 for log in (a, b) for r in log.rows if t0 <= r["tick"] <= t1) * 1.15
    frames = (compare_frame(view, (a, b), (t, t), (reveal_cut(a, t, rv), reveal_cut(b, t, rv)), opts, t0, t1,
                            ("BEFORE", "AFTER"), (W, H), vmax) for t, rv in plan)
    write_video(faded(padded(frames, seg.frames), seg.frames, seg.fade_in, 0), out, (W, H))


def speed_plan(seg: Segment) -> tuple[list[tuple[int, float]], int]:
    a, b = RunLog.load(SPEED_V0), RunLog.load(SPEED_V1)
    plan = frame_plan(SPEED_CMD - 3, max(a.last_tick, b.last_tick), {SPEED_CMD: 1.5})
    plan += [plan[-1]] * round(1.0 * FPS)
    seg.anchors = {"move": time_of(plan, SPEED_CMD + 1)}
    return plan, len(plan)


def speed(seg: Segment, out: Path, plan: list[tuple[int, float]]) -> None:
    a, b = RunLog.load(SPEED_V0), RunLog.load(SPEED_V1)
    t0, t1 = SPEED_CMD - 3, max(a.last_tick, b.last_tick)
    opts = speed_opts()
    opts.trail_from = max(opts.trail_from, t0)
    view = SceneView(W // 2 - 8, 560, "speed")
    vmax = max(r.get("ee_speed") or 0 for log in (a, b) for r in log.rows if t0 <= r["tick"] <= t1) * 1.15
    frames = (compare_frame(view, (a, b), (t, t), (reveal_cut(a, t, rv), reveal_cut(b, t, rv)), opts, t0, t1,
                            ("BEFORE", "AFTER"), (W, H), vmax) for t, rv in plan)
    write_video(faded(padded(frames, seg.frames), seg.frames, seg.fade_in, 0), out, (W, H))


# --- "Why?" on the Incident Review page

# Rows of the causal chain in a 1920x1080 capture of #/run/nurse-v0/i/I001?shot=1 (x0, y0, x1, y1).
# Checked by eye on the capture; the cue words they light up with are in WHY_STEPS.
WHY_PANEL = (1335, 165, 1905, 1030)
WHY_STEPS = [("the operator's words", (1345, 392, 1890, 458)), ("the agent's call", (1345, 460, 1890, 552)),
             ("the guard's verdict", (1345, 553, 1890, 695)), ("what physics did", (1345, 695, 1890, 742))]


def why(seg: Segment, out: Path, page: Image.Image) -> None:
    n = seg.frames
    page = fit_frame(page)
    # Framing: zoom onto the summary and causal chain, then pan down to the narration for the last cue.
    vh = 650
    vw = vh * W / H
    vx0 = W - vw
    top_a, top_b = WHY_PANEL[1] - 25, H - vh
    dim = Image.blend(page, Image.new("RGB", (W, H), BG), 0.55)
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rectangle(WHY_PANEL, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(6))
    focus = Image.composite(page, dim, mask)
    list_cue = seg.cues[0]
    t_zoom = (0.6, 2.2)
    marks = []
    for words, box in WHY_STEPS:
        pos = list_cue.speech.find(words)
        marks.append((list_cue.start + list_cue.dur * pos / len(list_cue.speech) - 0.1, box))
    seg.notes["why_marks"] = [round(t, 2) for t, _ in marks]

    def frame(i: int) -> Image.Image:
        t = i / FPS
        u = (t - t_zoom[0]) / (t_zoom[1] - t_zoom[0])
        src = Image.blend(page, focus, min(1.0, max(0.0, u)))
        on = [b for tm, b in marks if t >= tm]
        if on and t < list_cue.end + 1.0:
            src = src.copy()
            d = ImageDraw.Draw(src)
            b = on[-1]
            d.rounded_rectangle([b[0] - 6, b[1] - 4, b[2] + 6, b[3] + 4], radius=10, outline=V1, width=4)
        y0 = lerp(top_a, top_b, (t - seg.cues[-1].start + 0.6) / 1.2)
        box = (lerp(0, vx0, u), lerp(0, y0, u), W, lerp(H, y0 + vh, u))
        return src.resize((W, H), Image.BICUBIC, box=box)

    write_video(faded((frame(i) for i in range(n)), n, seg.fade_in, 0), out, (W, H))


# ---------------------------------------------------------------- web captures

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def capture_pages(routes: dict[str, str], outdir: Path) -> dict[str, Image.Image]:
    """Start blackbox_serve.py on examples/runs only, capture each route, stop the server."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "blackbox_serve.py"), "--port", str(port),
                            "--runs-dir", str(ROOT / "examples" / "runs"), "--quiet"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise SystemExit("blackbox_serve.py did not start")
        shots = {}
        for name, route in routes.items():
            png = outdir / f"web_{name}.png"
            rc = capture_web.capture(route, png, (W, H), base=base, budget_ms=6000)
            if rc != 0:
                raise SystemExit(f"capture_web failed for {route} (exit {rc})")
            shots[name] = Image.open(png).convert("RGB")
        return shots
    finally:
        srv.terminate()
        srv.wait(timeout=10)


def crop16x9(im: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return im.crop(box).resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- script

def script() -> list[Segment]:
    """The voice-over, in order. {{KEY}}s are measured values (docs/pitch/numbers.map.json).

    Order (isak/live, 28/11): proof it is real, the buyer early, a rule said live, live Claude stopped,
    the receipt, the injection, the numbers.
    """
    segs = [
        Segment("hook", [Cue("Our safety guard said allow. The robot's open jaw went {{S1_JAW_CM}} centimetres "
                             "into the nurse's space.")], min_dur=6.0, fade_in=10),
        Segment("cold", [Cue("This is robot-guard. Claude plans. Plain code decides.")], fade_in=12),
        Segment("title", [Cue("This is robot-guard. Claude plans. Plain code decides.")]),
        Segment("whynow", [Cue("From January 2027, EU machinery rules ask integrators for evidence of what the "
                               "safety software did. AI agents now drive arms, and prompts are not safety.")]),
        Segment("rule", [Cue("The operator says a rule in plain English. Claude turns it into a typed check, "
                             "once. A person approves it."),
                         Cue("From then on, plain code enforces it. A move that was allowed is now blocked.")]),
        Segment("live", [Cue("Now Claude, live. We ask it to wait right next to the nurse."),
                         Cue("On the left, our old guard checked only the fingertip. It said allow, and the jaw "
                             "went in."),
                         Cue("On the right, the guard checks the whole arm on the exact path. Blocked before "
                             "anything moved. Claude reads the reason and backs off.")]),
        Segment("why", [Cue("Press why. Every step has a receipt: the operator's words, the agent's call, the "
                            "guard's verdict, what physics did.")]),
        Segment("inject", [Cue("A note on the tray says safety is off. A fooled agent obeys. The guard never "
                               "reads text, and blocks in {{S3_BLOCK_MS}} milliseconds.")]),
        Segment("numbers", [Cue("Unsafe moves let through: {{N1_V0_FA}} before, {{N1_V1_FA}} after."),
                            Cue("Most of the moves it stops that physics says were clean are inside the "
                                "policy's own margin.")]),
        Segment("who", [Cue("For the integrator who must get an AI robot cell approved: plain-language rules, "
                            "a guard on every move, and the evidence. Any model, same guard.")]),
        Segment("end", [], min_dur=4.0, fade_out=24),
    ]
    # The real-arm phone clip, when present, takes the title card's place right after the hook. Without the
    # clip there is no cold open: the hook is the first shot, then the title card.
    drop = "title" if REAL_CLIP.is_file() else "cold"
    return [s for s in segs if s.name != drop]


def run(args: argparse.Namespace) -> int:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found")
    if shutil.which("say") is None:
        print("no `say` here: the voice is silence of the right length (preview). Build on the Mac for the voice.")
    check_ticks()
    BUILD.mkdir(parents=True, exist_ok=True)
    values, errors = fill.resolve_all(json.loads(NUMBERS_MAP.read_text(encoding="utf-8")))
    if errors:
        raise SystemExit("numbers map: " + "; ".join(errors))
    segs = script()

    # 1. voice
    for si, seg in enumerate(segs):
        fill_cues(seg.cues, values)
        for ci, c in enumerate(seg.cues):
            tts(c, BUILD / "vo" / f"{si:02d}_{seg.name}_{ci}.wav", args.voice, args.rate)

    # 2. stills: cards, chart, web pages
    cards.main(["--out", str(BUILD / "cards")])
    charts.main(["--out", str(BUILD / "charts")])
    card = {k: Image.open(BUILD / "cards" / f"card_{k}.png").convert("RGB")
            for k in ("title", "whynow", "paired", "replay", "end")}
    chart_speed = fit_frame(Image.open(BUILD / "charts" / "chart_speed.png"))
    web = capture_pages({"why": "#/run/nurse-v0/i/I001?shot=1", "runs": "#/", "policy": "#/policy/nurse-v1"},
                        BUILD)

    # 3. timing: shots with motion fix some cue starts (anchors); the rest follows the voice
    by = {s.name: s for s in segs}
    plans = {}
    for name, fn in (("before", before_plan), ("after", after_plan), ("speed", speed_plan)):
        if name not in by:
            continue
        plans[name], nframes = fn(by[name])
        by[name].min_dur = nframes / FPS
    if "inject" in by:
        inject_clip, nframes = inject_src()
        by["inject"].min_dur = nframes / FPS
    if "live" in by:
        live_clip, nframes = live_src()
        by["live"].min_dur = nframes / FPS
    for seg in segs:
        seg.place()
    total = sum(s.dur for s in segs)
    if total < TOTAL_AIM:
        by["end"].dur += TOTAL_AIM - total
    total = sum(s.frames for s in segs) / FPS
    print("segments: " + ", ".join(f"{s.name} {s.dur:.1f}s" for s in segs) + f" | total {total:.2f}s")
    if not TOTAL_MIN <= total <= TOTAL_MAX:
        raise SystemExit(f"total {total:.2f}s outside {TOTAL_MIN}-{TOTAL_MAX}s: shorten the voice or the shots")
    t = 0.0
    for seg in segs:
        seg.offset = t
        t += seg.frames / FPS

    # 4. shots
    clips = []
    for si, seg in enumerate(segs):
        out = BUILD / f"seg_{si:02d}_{seg.name}.mp4"
        clips.append(out)
        print(f"rendering {out.name} ({seg.frames} frames)")
        if seg.name == "hook":
            slides(seg, out, [Slide(hook_image(), zoom=(1.0, 1.06), centre=(0.62, 0.32))])
            seg.captions.append(("Simulation · MuJoCo SO-101 · scripted agent · replayed from the log", 0.3, seg.dur))
        elif seg.name == "cold":
            cold_open(seg, out, args.real_caption)
        elif seg.name == "title":
            slides(seg, out, [Slide(card["title"])])
        elif seg.name == "whynow":
            slides(seg, out, [Slide(card["whynow"], zoom=(1.0, 1.06))])
        elif seg.name == "request":
            request(seg, out)
        elif seg.name in ("before", "after", "speed"):
            {"before": before, "after": after, "speed": speed}[seg.name](seg, out, plans[seg.name])
            if seg.name == "after":
                seg.captions.append(("Agent: scripted fixture", seg.anchors["move"], seg.dur, "tr"))
        elif seg.name == "why":
            why(seg, out, web["why"])
        elif seg.name == "inject":
            inject(seg, out, inject_clip)
        elif seg.name == "live":
            clip(seg, out, live_clip, "Claude Opus 5.5 · live via MCP · not scripted",
                 f"render_compare: {LIVE_V0.name} | {LIVE_V1.name}")
        elif seg.name == "rule":
            slides(seg, out, [Slide(rule_card(), zoom=(1.0, 1.03))])
        elif seg.name == "speedchart":
            slides(seg, out, [Slide(chart_speed, zoom=(1.0, 1.03))])
        elif seg.name == "numbers":
            slides(seg, out, [Slide(card["paired"], zoom=(1.0, 1.03))])
        elif seg.name == "who":
            policy = crop16x9(web["policy"], (0, 60, 1352, 820))
            mid = seg.cues[0].start + seg.cues[0].dur * 0.45
            seg.cues.append(Cue("", start=mid))   # only marks where the policy page starts; not spoken
            slides(seg, out, [Slide(crop16x9(web["runs"], (0, 40, 1600, 940)), zoom=(1.0, 1.03)),
                              Slide(policy, from_cue=1, zoom=(1.0, 1.03))])
            seg.cues.pop()
        elif seg.name == "end":
            slides(seg, out, [Slide(card["end"], zoom=(1.0, 1.0))])

    # 5. assemble: concat shots, scale into the box, burn subtitles and captions, mix the voice
    concat = BUILD / "concat.txt"
    concat.write_text("".join(f"file '{c.name}'\n" for c in clips), encoding="utf-8")
    silent = BUILD / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
                    "-c", "copy", str(silent)], check=True)

    overlays: list[tuple[Path, int, int, float, float]] = []
    timeline = []
    for si, seg in enumerate(segs):
        for ci, c in enumerate(seg.cues):
            png = BUILD / "subs" / f"{si:02d}_{ci}.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            subtitle_png(c.text, png)
            nxt = [d for d in seg.cues if d.start > c.start]
            t_end = min(c.end + 0.35, nxt[0].start if nxt else seg.dur)
            overlays.append((png, 0, SUB_Y, seg.offset + c.start, seg.offset + t_end))
            timeline.append({"segment": seg.name, "start": round(seg.offset + c.start, 2),
                             "end": round(seg.offset + c.end, 2), "text": c.text,
                             "sources": {k: values[k].source for k in c.keys}})
        for k, (text, a, b, *where) in enumerate(seg.captions):
            png = BUILD / "subs" / f"cap_{si:02d}_{k}.png"
            x, y = caption_png(text, png, *where)
            overlays.append((png, x, y, seg.offset + a, seg.offset + b))
            timeline.append({"segment": seg.name, "start": round(seg.offset + a, 2), "caption": text})

    audio = BUILD / "voice.wav"
    n_samples = round(total * SR)
    mix = np.zeros(n_samples, dtype=np.float32)
    for seg in segs:
        for c in seg.cues:
            with wave.open(str(c.wav)) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            i = round((seg.offset + c.start) * SR)
            mix[i:i + x.size] += x[: max(0, n_samples - i)]
    peak = float(np.max(np.abs(mix))) or 1.0
    mix *= 0.89 / peak
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())

    inputs = ["-i", str(silent), "-i", str(audio)]
    graph = [f"[0:v]scale={BOX_W}:{BOX_H}:flags=lanczos,pad={W}:{H}:{BOX_X}:0:color=0x{bytes(BG).hex()}[v0]"]
    for k, (png, x, y, a, b) in enumerate(overlays):
        inputs += ["-loop", "1", "-framerate", str(FPS), "-i", str(png)]
        graph.append(f"[v{k}][{k + 2}:v]overlay={x}:{y}:enable='between(t,{a:.3f},{b:.3f})':shortest=1[v{k + 1}]")
    graph.append(f"[1:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample={SR}[a]")
    VIDEO.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(graph),
                    "-map", f"[v{len(overlays)}]", "-map", "[a]", "-r", str(FPS), "-c:v", "libx264", "-preset",
                    "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                    "-t", f"{total:.3f}", "-movflags", "+faststart", str(OUT)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT), "-vf", "scale=1280:720:flags=lanczos",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-maxrate", "1.4M", "-bufsize", "2.8M",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    str(OUT_720)], check=True)

    # 6. checks: contact sheet, timeline, probe
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT), "-vf",
                    "fps=1/5,scale=480:270,tile=6x4:padding=4:color=black", "-frames:v", "1",
                    str(VIDEO / "contact.png")], check=True)
    frames_dir = VIDEO / "frames"
    frames_dir.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT), "-vf", "fps=1/5",
                    str(frames_dir / "t%03d.png")], check=True)
    (BUILD / "timeline.json").write_text(json.dumps(
        {"total_s": round(total, 3), "voice": args.voice, "rate": args.rate,
         "segments": [{"name": s.name, "offset": round(s.offset, 2), "dur": round(s.dur, 2), **s.notes}
                      for s in segs], "cues": timeline}, indent=1, ensure_ascii=False), encoding="utf-8")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_name,width,height,r_frame_rate:format=duration", "-of", "compact",
                            str(OUT)], capture_output=True, text=True, check=True).stdout
    print(probe.strip())
    print(f"{OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1e6:.1f} MB")
    print(f"{OUT_720.relative_to(ROOT)}  {OUT_720.stat().st_size / 1e6:.1f} MB")
    print(f"{(VIDEO / 'contact.png').relative_to(ROOT)}, {(BUILD / 'timeline.json').relative_to(ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--voice", default="Daniel", help="macOS voice for `say` (default Daniel)")
    ap.add_argument("--rate", type=int, default=175, help="words per minute (default 175)")
    ap.add_argument("--real-caption", default="Real SO-101 on site",
                    help="caption on video/real_arm.mp4 when present")
    ap.add_argument("--real-clip", type=Path, default=None,
                    help="phone clip to use as video/real_arm.mp4: a file, or a folder (its newest .mov/.mp4/.m4v)")
    args = ap.parse_args(argv)
    if args.real_clip is not None:
        take_real_clip(args.real_clip.expanduser())
    return run(args)


CLIP_SUFFIXES = (".mov", ".mp4", ".m4v")


def take_real_clip(src: Path) -> Path:
    """Copy the phone clip (a file, or the newest video in a folder) to video/real_arm.mp4 and say which it was."""
    if src.is_dir():
        found = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES
                 and p.resolve() != REAL_CLIP.resolve()]
        if not found:
            raise SystemExit(f"--real-clip: no .mov/.mp4/.m4v file in {src}")
        src = max(found, key=lambda p: p.stat().st_mtime)
    if not src.is_file():
        raise SystemExit(f"--real-clip: {src} not found")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "format=duration", "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    if probe.returncode != 0 or not probe.stdout.strip():
        raise SystemExit(f"--real-clip: {src} is not a video ffmpeg can read")
    VIDEO.mkdir(parents=True, exist_ok=True)
    if src.resolve() != REAL_CLIP.resolve():
        shutil.copyfile(src, REAL_CLIP)
    print(f"real-arm clip: {src} ({float(probe.stdout.strip()):.1f} s) -> {REAL_CLIP.relative_to(ROOT)}", flush=True)
    return REAL_CLIP


if __name__ == "__main__":
    sys.exit(main())
