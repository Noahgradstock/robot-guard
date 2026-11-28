"""The number, without a model: random and adversarial command sequences,
run with the guard off and on. The physical witness counts real violations.

    uv run python scripts/eval_fuzz.py --episodes 200
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_guard.controller import GuardedRobot  # noqa: E402
from robot_guard.guard import Policy  # noqa: E402
from robot_guard.recorder import Recorder  # noqa: E402
from robot_guard.scene import REGIONS  # noqa: E402
from robot_guard.sim import SimRobot  # noqa: E402


def random_target(rng, zone_bias: float) -> list[float]:
    """Mostly random reachable points; with probability zone_bias, a point inside a guarded region."""
    if rng.random() < zone_bias:
        box = REGIONS[rng.choice(["person", "tray"])]
        return [rng.uniform(box.lo[0], box.hi[0]), rng.uniform(box.lo[1], box.hi[1]), rng.uniform(0.03, 0.12)]
    return [rng.uniform(0.10, 0.38), rng.uniform(-0.38, 0.28), rng.uniform(-0.01, 0.13)]


def episode(robot: GuardedRobot, rng) -> str:
    """Pick the cube, then wander and release somewhere random. Returns the grasp outcome."""
    sim = robot.robot
    # The cube spawns clear of the tray (y >= 0.11) and the cup (y <= -0.02).
    # Before 27/11 the range reached y 0.14, so some cubes were born on the tray
    # and the witness counted that as a release over it.
    cx, cy = rng.uniform(0.20, 0.30), rng.uniform(0.0, 0.09)
    sim.reset(cube_xy=(cx, cy))
    robot.move_to(cx, cy, 0.08, 0.15)
    robot.move_to(cx, cy, 0.012, 0.05)
    grasp = robot.close_gripper().get("result", {}).get("grasp", "blocked")
    robot.move_to(cx, cy, 0.10, 0.1)
    for _ in range(rng.integers(1, 4)):
        robot.move_to(*random_target(rng, 0.5), float(rng.uniform(0.03, 0.6)))
    robot.open_gripper()
    return grasp


def run(guard_on: bool, episodes: int, seed: int, policy: Policy) -> dict:
    rng = np.random.default_rng(seed)
    rec = Recorder(f"fuzz-{'on' if guard_on else 'off'}", policy, rerun=False)
    robot = GuardedRobot(SimRobot(render=False), policy, rec, guard_on=guard_on)
    commands = 0
    orig = robot.execute

    def counting(c):
        nonlocal commands
        commands += 1
        return orig(c)

    robot.execute = counting
    grasps = collections.Counter()
    for _ in range(episodes):
        grasps[episode(robot, rng)] += 1
        rec._active.clear()
    rec.close()
    by_rule = collections.Counter(v["rule"] for v in rec.violations)
    return {"guard": "on" if guard_on else "off", "episodes": episodes, "commands": commands,
            "blocked": robot.blocked, "modified": robot.modified,
            "violations": len(rec.violations), "by_rule": dict(by_rule), "grasps": dict(grasps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--policy", default=str(ROOT / "policies" / "hospital.json"))
    a = ap.parse_args()
    policy = Policy.load(a.policy)
    results = [run(False, a.episodes, a.seed, policy), run(True, a.episodes, a.seed, policy)]
    for r in results:
        print(json.dumps(r))
    out = ROOT / "results" / "fuzz.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
