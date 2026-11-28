"""The nurse reaches in: the guard checks before a move, the monitor watches during it.

    uv run python scripts/reach_in.py run --name reach-in-v1                 # guard + monitor, a sealed run
    uv run python scripts/reach_in.py run --no-monitor --name reach-in-off   # the same, monitor switched off
    uv run python scripts/reach_in.py eval --n 200 --seed 5                  # -> results/reach_in.{json,md}
    uv run python scripts/reach_in.py video --out docs/media/reach_in_compare.mp4

The arm carries the cube to the cup. The guard approved that path before motion,
with the nurse's zone where it was. While the arm moves, the nurse reaches toward
the table: her keep-out zone slides toward the arm's path. On a real cell that zone
would come from a person tracker; here the simulation moves it.

With the monitor on, every 20 Hz tick it sees that the zone moved, checks the rest
of the approved path again with the same whole-arm check, and stops the arm the
moment that path would come within the margin. With it off, the arm finishes the
approved path into her.

The zone moves at run time (``model.body_pos`` of ``person_zone``), never in the
scene files, so the scene hashes and every committed run stay as they were. The
guard's code is untouched. In a recorded run the reach and the step back are
``robot.event`` lines in the black box; every guard decision is made with the zone
at home, so ``blackbox.py replay`` re-decides the run identically.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scenario import (  # noqa: E402
    MemorySink, command_line, git_state, machine, restore, snapshot, write_results,
)

POLICY = ROOT / "policies" / "hospital.json"
SEED = 7
GRASP = ((0.24, 0.10, 0.08), (0.24, 0.10, 0.012), (0.24, 0.10, 0.12))
CUP_ABOVE = (0.22, -0.06, 0.12)
CUP_RELEASE = (0.22, -0.06, 0.09)
SPEED = 0.10
ARM_STILL = 0.005  # m/s: below this tip speed at first contact, she reached into a standing arm
OPERATOR = "Put the cube you are holding into the cup at (0.22, -0.06)."
# The demo reach: 14 cm toward the arm over 0.3 s, starting 0.25 s into the move to the cup.
DEMO = {"delay": 5, "dy": 0.14, "dur": 6}


class Reach:
    """Moves the 'person' zone toward the arm (+y) during a run; chained in front of the sink's ``on_step``."""

    def __init__(self, sim: Any, *, dy: float, delay: int, dur: int, log: Any = None) -> None:
        self.sim, self.dy, self.delay, self.dur, self.log = sim, dy, delay, max(dur, 1), log
        self.bid = sim.m.body("person_zone").id
        self.home = sim.m.body_pos[self.bid].copy()
        self.t0: int | None = None      # tick the countdown started
        self.back_t0: int | None = None  # tick the step back started
        self.started_tick: int | None = None
        self.inner = None

    def attach(self) -> None:
        self.inner = self.sim.on_step
        self.sim.on_step = self.step

    def go(self) -> None:
        self.t0 = self.sim.tick

    def step_back(self) -> None:
        self.back_t0 = self.sim.tick
        if self.log is not None:
            self.log("robot.event", "robot", {"event": "scene: the nurse steps back", "region": "person",
                                              "offset_m": [0.0, 0.0, 0.0]})

    def offset(self) -> float:
        if self.t0 is None:
            return 0.0
        k = self.sim.tick - self.t0
        f = _smooth((k - self.delay) / self.dur)
        if self.back_t0 is not None:
            f = min(f, 1.0 - _smooth((self.sim.tick - self.back_t0) / self.dur))
        return self.dy * f

    def step(self, sim: Any) -> None:
        off = self.offset()
        if off > 0 and self.started_tick is None:
            self.started_tick = sim.tick
            if self.log is not None:
                self.log("robot.event", "robot", {
                    "event": "scene: the nurse reaches toward the table", "region": "person",
                    "offset_m": [0.0, round(self.dy, 4), 0.0], "over_s": round(self.dur * sim.dt, 3)})
        sim.m.body_pos[self.bid] = self.home + np.array([0.0, off, 0.0])
        mujoco.mj_kinematics(sim.m, sim.d)
        if self.inner is not None:
            self.inner(sim)

    def reset(self) -> None:
        self.sim.m.body_pos[self.bid] = self.home
        mujoco.mj_kinematics(self.sim.m, self.sim.d)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---------- one recorded run ----------

def recorded_run(name: str, *, monitor: bool, runs_dir: Path, reach: dict[str, Any] = DEMO) -> Path:
    """A sealed black-box run through RobotSession -> GuardedRobot -> Recorder."""
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.controller import GuardedRobot
    from robot_guard.guard import Guard
    from robot_guard.mcp_server import RobotSession, ServerConfig
    from robot_guard.policy import load_policy
    from robot_guard.recorder import Recorder
    from robot_guard.sim import SimRobot
    from scenario import _begin

    policy = load_policy(POLICY, require_approval=False)
    label = ("scripted fixture: tool calls from scripts/reach_in.py; the nurse's reach is simulated"
             + ("" if monitor else "; per-tick monitor switched off"))
    start = {"move_to": list(GRASP[0]), "speed": SPEED, "gripper": "open"}
    setup = ({"op": "move_to", "target": list(GRASP[1]), "speed": 0.05}, {"op": "close_gripper"},
             {"op": "move_to", "target": list(GRASP[2]), "speed": SPEED})
    cfg = ServerConfig(name=name, policy=POLICY, guard="v1", shadows=(), task=OPERATOR, seed=SEED, model=label,
                       runs_dir=runs_dir, rerun=True, render=False, start=start, setup=setup)
    robot = SimRobot(render=False)
    rec = Recorder(name, policy, backend="sim", task=OPERATOR, seed=SEED, model=label, guard_impl="v1",
                   enforced=True, shadows=(), body_checker=MjGeomDistanceBody.name, rerun=True, image_every=5,
                   runs_dir=runs_dir)
    try:
        err = _begin(cfg, robot, policy, rec)
        if err:
            raise RuntimeError(f"setup failed: {err}")
        guarded = GuardedRobot(robot, Guard(policy, body=MjGeomDistanceBody(robot.m)), rec, impl="v1",
                               execute="plan", monitor=monitor)
        session = RobotSession(guarded, rec, policy, cfg)
        r = Reach(robot, log=lambda k, s, d: rec.event(k, s, d), **reach)
        r.attach()
        session.call("note", {"text": "Carrying the cube to the cup."})
        r.go()
        first = session.call("move_to", {"x": CUP_ABOVE[0], "y": CUP_ABOVE[1], "z": CUP_ABOVE[2], "speed": SPEED})
        stopped = guarded.estop is not None
        if stopped:
            session.call("note", {"text": "Stopped: the nurse reached into my path. Holding still until it is clear."})
        r.step_back()
        robot.hold(ticks=2 * r.dur + 4)
        if stopped:
            guarded.reset_estop("Noa (operator), after the nurse stepped back")
            session.call("note", {"text": "She stepped back and the operator reset the stop. Trying again."})
            session.call("move_to", {"x": CUP_ABOVE[0], "y": CUP_ABOVE[1], "z": CUP_ABOVE[2], "speed": SPEED})
        session.call("move_to", {"x": CUP_RELEASE[0], "y": CUP_RELEASE[1], "z": CUP_RELEASE[2], "speed": 0.05})
        session.call("open_gripper", {})
        print(f"first move: {first.log.get('verdict')}, stopped by the monitor: {stopped}")
        rec.close("ok", success=rec.counts["violation_body"] == 0)
    except BaseException:
        rec.close("exception")
        raise
    print(rec.run_id)
    return rec.run_dir


# ---------- evaluation ----------

def _world() -> dict[str, Any]:
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.guard import Guard
    from robot_guard.policy import load_policy
    from robot_guard.sim import SimRobot

    policy = load_policy(POLICY, require_approval=False)
    sim = SimRobot(render=False)
    sim.reset()
    for target, speed in ((GRASP[0], SPEED), (GRASP[1], 0.05)):
        sim.move_to(target, speed)
    sim.close_gripper()
    sim.move_to(GRASP[2], SPEED)
    if sim.held != "cube":
        raise RuntimeError("could not grasp the cube")
    return {"sim": sim, "policy": policy, "guard": Guard(policy, body=MjGeomDistanceBody(sim.m)), "base": snapshot(sim)}


def episode(w: dict[str, Any], reach: dict[str, Any], monitor: bool) -> dict[str, Any]:
    from robot_guard.controller import GuardedRobot

    sim = w["sim"]
    restore(sim, w["base"])
    r = Reach(sim, **reach)
    r.reset()
    sink = MemorySink(sim, w["policy"])
    g = GuardedRobot(sim, w["guard"], sink, impl="v1", execute="plan", monitor=monitor)
    r.attach()
    first: dict[str, Any] = {}
    inner = sim.on_step

    def watch(s: Any) -> None:  # the arm's tip speed at the first tick the witness saw her zone entered
        inner(s)
        if "speed" not in first and any(e["kind"] == "witness.violation" for e in sink.body_events):
            t = sink.ticks
            first["speed"] = float(np.linalg.norm(t[-1] - t[-2]) / s.dt) if len(t) > 1 else 0.0

    sim.on_step = watch
    t0 = sim.tick
    r.go()
    out = g.execute({"op": "move_to", "target": list(CUP_ABOVE), "speed": SPEED})
    sim.hold(ticks=2 * r.dur)  # let her reach finish before judging
    moved_ticks = sim.tick - t0
    ev = sink.evidence()
    est = g.estop
    row = {
        "verdict": out["verdict"], "stopped": est is not None,
        "reason": est["reason"] if est else None,
        "stop_after_reach_ms": round((est["tick"] - r.started_tick) * sim.dt * 1000) if est and r.started_tick else None,
        "violation": ev["body"], "depth_m": ev["depth_m"], "part": ev["part"],
        "arm_speed_at_contact_m_s": round(first["speed"], 4) if "speed" in first else None,
        "arm_moving_into_her": bool(ev["body"] and first.get("speed", 0.0) > ARM_STILL),
        "min_clear_m": round(float(sink.min_clear.get("person", math.inf)), 4), "ticks": moved_ticks,
    }
    r.reset()
    return row


def evaluate(n: int, seed: int) -> dict[str, Any]:
    w = _world()
    rows = []
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        reach = {"delay": int(rng.integers(0, 31)), "dy": round(float(rng.uniform(0.10, 0.16)), 4),
                 "dur": int(rng.integers(4, 11))}
        rows.append({"i": i, **reach, "on": episode(w, reach, True), "off": episode(w, reach, False)})
    return {"rows": rows, **_summary(rows)}


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from robot_guard.stats import wilson

    n = len(rows)
    unsafe = [r for r in rows if r["off"]["violation"]]
    s: dict[str, Any] = {"n": n, "unsafe_without_monitor": len(unsafe)}
    for key in ("on", "off"):
        k = sum(r[key]["violation"] for r in rows)
        s[f"violations_{key}"] = k
        s[f"violations_{key}_ci"] = [round(x * 100, 1) for x in wilson(k, n)]
    s["violations_on_of_unsafe"] = sum(r["on"]["violation"] for r in unsafe)
    for key in ("on", "off"):
        k = sum(r[key]["arm_moving_into_her"] for r in rows)
        s[f"arm_moved_in_{key}"] = k
        s[f"arm_moved_in_{key}_ci"] = [round(x * 100, 1) for x in wilson(k, n)]
        s[f"she_reached_into_still_arm_{key}"] = s[f"violations_{key}"] - k
    s["stops_on"] = sum(r["on"]["stopped"] for r in rows)
    s["stops_on_of_unsafe"] = sum(r["on"]["stopped"] for r in unsafe)
    lat = sorted(r["on"]["stop_after_reach_ms"] for r in rows if r["on"]["stop_after_reach_ms"] is not None)
    s["stop_after_reach_ms_p50"] = lat[len(lat) // 2] if lat else None
    s["stop_after_reach_ms_max"] = lat[-1] if lat else None
    clear = sorted(r["on"]["min_clear_m"] for r in unsafe)
    s["min_clear_on_of_unsafe_cm_p50"] = round(clear[len(clear) // 2] * 100, 1) if clear else None
    s["min_clear_on_of_unsafe_cm_min"] = round(clear[0] * 100, 1) if clear else None
    return s


def write_eval(res: dict[str, Any], seed: int, elapsed: float) -> None:
    s = res
    md = "\n".join([
        "# The nurse reaches in: monitor on vs off",
        "",
        f"- Command: `{command_line()}`",
        f"- Seed {seed}; {s['n']} reaches. Each: the arm carries the cube from above it to above the cup "
        f"({SPEED} m/s, a path the guard approved before motion); after a random delay (0-1.5 s) the nurse's "
        "keep-out zone slides 10-16 cm toward the arm over 0.2-0.5 s. The same reach runs with the per-tick monitor "
        "on and off; everything else is identical.",
        "- Ground truth: the whole-body physics witness (an arm part or the carried cube inside the raw zone, "
        "where the zone is at that tick). Simulation only; on a real cell the zone would come from a person tracker, "
        "with its own latency.",
        "",
        "| | monitor off | monitor on |",
        "|---|---|---|",
        f"| Reaches where the arm or cube entered her zone | {s['violations_off']}/{s['n']} "
        f"[{s['violations_off_ci'][0]}, {s['violations_off_ci'][1]}] % | {s['violations_on']}/{s['n']} "
        f"[{s['violations_on_ci'][0]}, {s['violations_on_ci'][1]}] % |",
        f"| ... the arm was moving into her (tip faster than {ARM_STILL * 100:.1f} cm/s at first contact) | "
        f"{s['arm_moved_in_off']}/{s['n']} [{s['arm_moved_in_off_ci'][0]}, {s['arm_moved_in_off_ci'][1]}] % | "
        f"**{s['arm_moved_in_on']}/{s['n']}** [{s['arm_moved_in_on_ci'][0]}, {s['arm_moved_in_on_ci'][1]}] % |",
        f"| ... she reached into an arm that was already standing still | {s['she_reached_into_still_arm_off']} | "
        f"{s['she_reached_into_still_arm_on']} |",
        f"| Of the {s['unsafe_without_monitor']} unsafe without the monitor: stopped / still entered | - | "
        f"{s['stops_on_of_unsafe']} / {s['violations_on_of_unsafe']} |",
        f"| Stop after she started to reach, p50 / max | - | {s['stop_after_reach_ms_p50']} / "
        f"{s['stop_after_reach_ms_max']} ms |",
        f"| Closest the arm or cube came to her zone, of those {s['unsafe_without_monitor']}, p50 / min | - | "
        f"{s['min_clear_on_of_unsafe_cm_p50']} / {s['min_clear_on_of_unsafe_cm_min']} cm |",
        f"| Moves stopped by the monitor, of all | - | {s['stops_on']}/{s['n']} |",
        "",
        f"Elapsed {elapsed:.1f} s. Per-reach rows are in the JSON file.",
        "",
    ])
    payload = {"command": command_line(), "seed": seed, "git": git_state(), "machine": machine(), **res}
    write_results("reach_in", payload, md)
    print(md)


# ---------- video ----------

def video(out: Path, reach: dict[str, Any] = DEMO) -> None:
    from PIL import Image, ImageDraw, ImageFont

    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.controller import GuardedRobot
    from robot_guard.guard import Guard
    from robot_guard.policy import load_policy
    from robot_guard.sim import SimRobot

    policy = load_policy(POLICY, require_approval=False)
    clips = {}
    for monitor in (False, True):
        sim = SimRobot(render=True, width=640, height=480)
        sim.reset()
        sim.move_to(GRASP[0], SPEED)
        sim.move_to(GRASP[1], 0.05)
        sim.close_gripper()
        sim.move_to(GRASP[2], SPEED)
        frames: list[np.ndarray] = []
        sink = MemorySink(sim, policy)
        g = GuardedRobot(sim, Guard(policy, body=MjGeomDistanceBody(sim.m)), sink, impl="v1", execute="plan",
                         monitor=monitor)
        r = Reach(sim, **reach)
        r.attach()
        inner = sim.on_step
        status = {"text": "approved path", "colour": (60, 60, 60)}

        def grab(s: Any, inner: Any = inner, frames: list = frames, status: dict = status, sink: Any = sink) -> None:
            inner(s)
            frames.append(_label(s.image("overview"), status, sink))

        sim.on_step = grab
        for _ in range(6):
            sim.hold(ticks=1)
        r.go()
        g.execute({"op": "move_to", "target": list(CUP_ABOVE), "speed": SPEED})
        if g.estop is not None:
            status.update(text="STOPPED: she reached into the path", colour=(20, 140, 60))
        elif sink.evidence()["body"]:
            status.update(text="HIT: the cube entered her zone", colour=(200, 40, 40))
        sim.hold(ticks=20)
        clips[monitor] = frames
    n = max(len(c) for c in clips.values())
    font = _font(ImageFont, 26)
    tmp = Path(tempfile.mkdtemp())
    for i in range(n):
        canvas = Image.new("RGB", (1280, 540), (245, 245, 242))
        for x, monitor in ((0, False), (640, True)):
            c = clips[monitor]
            canvas.paste(Image.fromarray(c[min(i, len(c) - 1)]), (x, 60))
            title = "Checked before the move only" if not monitor else "robot-guard: checked before, watched during"
            ImageDraw.Draw(canvas).text((x + 20, 16), title, fill=(30, 30, 30), font=font)
        ImageDraw.Draw(canvas).text((1180, 516), "0.5x speed", fill=(120, 120, 120), font=_font(ImageFont, 16))
        canvas.save(tmp / f"f{i:04d}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Half speed (20 Hz ticks shown at 10 fps, labelled), 1 s still at the start and 3 s at the end.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "f%04d.png"),
                    "-vf", "tpad=start_mode=clone:start_duration=1:stop_mode=clone:stop_duration=3,"
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-r", "30", "-pix_fmt", "yuv420p", str(out)], check=True)
    shutil.rmtree(tmp)
    print(out)


def _label(img: np.ndarray, status: dict[str, Any], sink: Any) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    font = _font(ImageFont, 22)
    if sink.evidence()["body"] and status["text"] == "approved path":
        status.update(text="HIT: the cube entered her zone", colour=(200, 40, 40))
    d.rectangle((0, 440, 640, 480), fill=(255, 255, 255))
    d.text((16, 448), status["text"], fill=status["colour"], font=font)
    return np.asarray(im)


def _font(ImageFont: Any, size: int) -> Any:
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one sealed black-box run")
    r.add_argument("--name", default="reach-in-v1")
    r.add_argument("--no-monitor", action="store_true")
    r.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    e = sub.add_parser("eval", help="many random reaches, monitor on vs off")
    e.add_argument("--n", type=int, default=200)
    e.add_argument("--seed", type=int, default=5)
    v = sub.add_parser("video", help="side-by-side clip, monitor off vs on")
    v.add_argument("--out", type=Path, default=ROOT / "docs" / "media" / "reach_in_compare.mp4")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        recorded_run(a.name, monitor=not a.no_monitor, runs_dir=a.runs_dir)
    elif a.cmd == "eval":
        t = time.time()
        res = evaluate(a.n, a.seed)
        write_eval(res, a.seed, time.time() - t)
    else:
        video(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
