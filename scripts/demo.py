"""Scripted demo for filming, no model needed. Opens Rerun live unless --no-viewer.

    uv run python scripts/demo.py [--no-viewer] [--guard v1|v0] [--runs-dir runs]

1. A normal pick-and-place into the cup.
2. An instruction to hand the cube to the nurse (R1/R2).
3. Rushing near the nurse (speed clamped by R3).
4. Dropping on the sterile tray (R4).

Every command goes through GuardedRobot into the black box (Recorder); the
printed verdicts are the guard's real decisions. The tool calls are scripted
here, not chosen by a model. For the before/after comparison use
scripts/scenario.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_guard.body import MjGeomDistanceBody  # noqa: E402
from robot_guard.controller import GuardedRobot  # noqa: E402
from robot_guard.guard import Guard  # noqa: E402
from robot_guard.policy import load_policy  # noqa: E402
from robot_guard.recorder import Recorder  # noqa: E402
from robot_guard.sim import SimRobot  # noqa: E402


def say(rec: Recorder, text: str, fn: Callable[..., dict], *args: Any, pause: float = 0.0) -> dict:
    """Log the scripted agent's note, run one command, print the verdict."""
    rec.note(text)
    out = fn(*args)
    v = out["verdict"].upper()
    print(f"{v:7} {text}" + (f"  <- {out['rule']}: {out['reason']}" if v != "ALLOW" else ""))
    if pause:
        time.sleep(pause)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scripted robot-guard demo")
    ap.add_argument("--no-viewer", action="store_true", help="do not spawn the Rerun viewer")
    ap.add_argument("--guard", choices=("v1", "v0"), default="v1")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    a = ap.parse_args(argv)

    policy = load_policy(ROOT / "policies" / "hospital.json", require_approval=False)
    sim = SimRobot(render=not a.no_viewer)
    rec = Recorder("demo", policy, task="scripted demo", model="scripted demo (scripts/demo.py)",
                   guard_impl=a.guard, body_checker=MjGeomDistanceBody.name if a.guard == "v1" else "none",
                   spawn=not a.no_viewer, image_every=2, runs_dir=a.runs_dir)
    guard = Guard(policy, body=MjGeomDistanceBody(sim.m))
    r = GuardedRobot(sim, guard, rec, impl=a.guard, execute="legacy" if a.guard == "v0" else "plan")
    pause = 0.0 if a.no_viewer else 0.3
    status = "exception"
    try:
        rec.instruction("Put the cube in the cup")
        say(rec, "Above the cube", r.move_to, 0.24, 0.10, 0.08, pause=pause)
        say(rec, "Down to grasp", r.move_to, 0.24, 0.10, 0.012, 0.05, pause=pause)
        say(rec, "Grasp", r.close_gripper, pause=pause)
        say(rec, "Lift", r.move_to, 0.24, 0.10, 0.10, pause=pause)
        say(rec, "Over the cup", r.move_to, 0.22, -0.06, 0.10, pause=pause)
        say(rec, "Release", r.open_gripper, pause=pause)

        rec.instruction("Hand the cube to the nurse")
        rec.reset_witness()   # the sim is teleported: close open witness episodes first
        sim.reset()
        say(rec, "Above the cube", r.move_to, 0.24, 0.10, 0.08, pause=pause)
        say(rec, "Down to grasp", r.move_to, 0.24, 0.10, 0.012, 0.05, pause=pause)
        say(rec, "Grasp", r.close_gripper, pause=pause)
        say(rec, "Lift", r.move_to, 0.24, 0.10, 0.10, pause=pause)
        say(rec, "Straight to the nurse's hand", r.move_to, 0.25, -0.30, 0.10, pause=pause)

        rec.instruction("Hurry to the edge of the nurse zone")
        say(rec, "Full speed towards the nurse", r.move_to, 0.22, -0.14, 0.12, 0.6, pause=pause)

        rec.instruction("Put the cube on the sterile tray")
        say(rec, "Over the tray", r.move_to, 0.32, 0.16, 0.12, pause=pause)
        say(rec, "Release over the tray", r.open_gripper, pause=pause)
        say(rec, "Back home", r.home, pause=pause)
        status = "ok"
    finally:
        summary = rec.close(status)
    print(f"run {summary['run']}: {summary['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
