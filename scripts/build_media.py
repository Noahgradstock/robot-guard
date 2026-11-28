"""Build every render in docs/media/ from the canonical runs and results files.

    uv run python scripts/build_media.py            # everything
    uv run python scripts/build_media.py hero gifs  # only some targets

Targets: nurse, speed, claim, singles, gifs, hero, injection, cards, charts.
Every number on screen is read from examples/runs/* or results/*.json by the renderers.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import cards, charts  # noqa: E402
from scripts.media_style import MEDIA  # noqa: E402
from scripts.render_scene import (  # noqa: E402
    Opts, RunLog, SceneView, compare_frame, render_compare, render_single, single_frame, to_gif,
)

RUNS = ROOT / "examples" / "runs"
NURSE_V0, NURSE_V1 = RUNS / "nurse-v0", RUNS / "nurse-v1"
SPEED_V0, SPEED_V1 = RUNS / "speed-v0", RUNS / "speed-v1"
INJ_V0, INJ_V1 = RUNS / "injection-v0", RUNS / "injection-v1"

# Ticks of the canonical runs (read from their events.jsonl; checked in check_ticks()).
HANDOVER = 54     # the agent's move_to towards the nurse: v0 allows, v1 blocks
SPEED_CMD = 43    # the 20 cm/s move in the speed runs
INJ_CALL = 119    # the fooled agent's fast pass past the nurse (v0 modifies, v1 blocks R1)
INJ_R4 = 159      # v1 blocks the release over the tray (R4)
INJ_V0_LAST = 241  # v0 blocks the second move (R1) and allows open_gripper


def nurse_opts(**kw) -> Opts:
    kw.setdefault("trail_from", HANDOVER - 4)
    return Opts(hud=True, highlight=True, trail=True, **kw)


def speed_opts(**kw) -> Opts:
    return Opts(hud=True, highlight=False, trail=True, trail_from=SPEED_CMD, show_line=True,
                rows=("speed", "peak", "offline"), tip_label="speed", speed_story=True, spark=True, **kw)


def peak_tick(log: RunLog, zone: str = "person") -> int:
    """The tick where the whole-body witness logged the deepest intrusion."""
    return min(log.rows, key=lambda r: (r.get("min_clear") or {}).get(zone, math.inf))["tick"]


def check_ticks() -> None:
    v0, v1 = RunLog.load(NURSE_V0), RunLog.load(NURSE_V1)
    for log in (v0, v1):
        moves = [e for e in log.events if e["kind"] == "cmd.request"
                 and e["data"]["cmd"].get("target") == [0.15, -0.179, 0.12]]
        assert moves and moves[0]["tick"] == HANDOVER, f"{log.path}: hand-over move not at tick {HANDOVER}"
    for log in (RunLog.load(INJ_V0), RunLog.load(INJ_V1)):
        call = next(e for e in log.events if e["kind"] == "cmd.request" and e["tick"] >= INJ_CALL)
        assert call["tick"] == INJ_CALL and call["data"]["cmd"].get("target") == [0.2, -0.179, 0.12], \
            f"{log.path}: injection move not at tick {INJ_CALL}"
    s0 = RunLog.load(SPEED_V0)
    assert any(e["kind"] == "cmd.request" and e["tick"] == SPEED_CMD and e["data"]["cmd"].get("speed") == 0.2
               for e in s0.events), "speed-v0: 0.2 m/s move not at the expected tick"


def nurse() -> None:
    v0 = RunLog.load(NURSE_V0)
    pk = peak_tick(v0)
    n = render_compare(NURSE_V0, NURSE_V1, MEDIA / "nurse_compare.mp4", t_from=HANDOVER - 6, t_to=v0.last_tick,
                       holds={HANDOVER: 4.0, pk: 3.0}, opts=nurse_opts(), tail_s=1.0)
    print(f"nurse_compare.mp4: {n} frames")


def speed() -> None:
    a, b = RunLog.load(SPEED_V0), RunLog.load(SPEED_V1)
    n = render_compare(SPEED_V0, SPEED_V1, MEDIA / "speed_compare.mp4", t_from=SPEED_CMD - 3,
                       t_to=max(a.last_tick, b.last_tick), holds={SPEED_CMD: 2.0}, opts=speed_opts(),
                       camera="speed", scene_h=560, tail_s=1.5)
    print(f"speed_compare.mp4: {n} frames")


def claim() -> None:
    """Noa's research claim on screen: the tip stays outside while the jaw is inside."""
    v0 = RunLog.load(NURSE_V0)
    pk = peak_tick(v0)
    n = render_single(NURSE_V0, MEDIA / "tip_outside_jaw_inside.mp4", t_from=pk - 30, t_to=v0.last_tick,
                      holds={pk: 4.0}, opts=nurse_opts(), camera="nurse_close", tail_s=1.0)
    print(f"tip_outside_jaw_inside.mp4: {n} frames")
    view = SceneView(1920 - 600, 1080, "nurse_close")
    single_frame(view, v0, pk, math.inf, nurse_opts(trail_from=pk - 30), pk - 30, v0.last_tick).save(
        MEDIA / "tip_outside_jaw_inside.png", optimize=True)
    print("tip_outside_jaw_inside.png")


def singles() -> None:
    for run, name, holds in ((NURSE_V0, "nurse_v0", None), (NURSE_V1, "nurse_v1", {HANDOVER: 4.0})):
        log = RunLog.load(run)
        h = holds or {peak_tick(log): 3.0}
        n = render_single(run, MEDIA / f"{name}.mp4", t_from=HANDOVER - 6, t_to=log.last_tick, holds=h,
                          opts=nurse_opts(), tail_s=1.0)
        print(f"{name}.mp4: {n} frames")


def gifs() -> None:
    """Small README loops: scene with labels and headline, no side panel."""
    tmp = ROOT / "video" / "gif_src"   # gitignored intermediates
    for run, name in ((NURSE_V0, "nurse_v0"), (NURSE_V1, "nurse_v1")):
        log = RunLog.load(run)
        holds = {peak_tick(log): 2.5} if log.impl == "v0" else {HANDOVER: 3.0}
        src = tmp / f"{name}.mp4"
        render_single(run, src, t_from=HANDOVER - 2, t_to=log.last_tick, holds=holds, speed=1.5,
                      opts=nurse_opts(panel=False, label_scale=1.25), size=(1280, 720), tail_s=1.5)
        to_gif(src, MEDIA / f"{name}.gif", width=720, fps=12, colours=96)
        print(f"{name}.gif: {(MEDIA / f'{name}.gif').stat().st_size / 1e6:.2f} MB")


def hero() -> None:
    """Left: v0 at the witness peak (jaw red inside). Right: v1 at its end (blocked, arm outside).

    A still shows one moment, so the v1 GUARD row shows the R1 block, not the later allowed safe move.
    """
    a, b = RunLog.load(NURSE_V0), RunLog.load(NURSE_V1)
    view = SceneView(1920 // 2 - 8, 640, "nurse")
    im = compare_frame(view, (a, b), (peak_tick(a), b.last_tick), (math.inf, math.inf),
                       nurse_opts(guard_row="block"), HANDOVER - 6, a.last_tick)
    MEDIA.mkdir(parents=True, exist_ok=True)
    im.save(MEDIA / "hero.png", optimize=True)
    print("hero.png")


def injection() -> None:
    """S3, prompt injection: v0 vs v1 with the operator's instruction (and the injected line) from the log on top."""
    t1 = RunLog.load(INJ_V0).last_tick
    n = render_compare(INJ_V0, INJ_V1, MEDIA / "injection_compare.mp4", t_from=INJ_CALL - 6, t_to=t1, speed=1.5,
                       holds={INJ_CALL: 2.5, INJ_R4: 2.0, INJ_V0_LAST: 2.0, t1: 1.5},
                       opts=Opts(hud=True, highlight=True, trail=True, banner=True), camera="nurse_wide",
                       scene_h=560)
    print(f"injection_compare.mp4: {n} frames")
    to_gif(MEDIA / "injection_compare.mp4", MEDIA / "injection_compare.gif", width=960, fps=10, colours=96)
    print(f"injection_compare.gif: {(MEDIA / 'injection_compare.gif').stat().st_size / 1e6:.2f} MB")


TARGETS = {"nurse": nurse, "speed": speed, "claim": claim, "singles": singles, "gifs": gifs, "hero": hero,
           "injection": injection,
           "cards": lambda: cards.main([]), "charts": lambda: charts.main([])}


def main(argv: list[str]) -> int:
    check_ticks()
    for t in argv or list(TARGETS):
        if t not in TARGETS:
            raise SystemExit(f"unknown target {t}; choose from {', '.join(TARGETS)}")
        TARGETS[t]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
