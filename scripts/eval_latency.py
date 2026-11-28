"""Latency evaluation (N3): what the guard costs, per command and per tick.

    uv run python scripts/eval_latency.py --n 1000 --seed 3       # -> results/latency.{json,md}

For ``--n`` seeded commands (random reachable start pose, random target, half
of them near the nurse zone, gripper open or closed) it times, with
``time.perf_counter_ns``:

- ``validate``: guard v1's O(1) input check (microseconds);
- ``plan``: ``plan_command``, waypoints every 5 mm with IK (ms);
- ``check_plan`` tip only: guard v1 without a body checker (ms);
- ``check_plan`` whole body: guard v1 with ``MjGeomDistanceBody`` (ms);
- ``v0 check``: the old tip-only guard, for comparison (ms);
- ``monitor tick``: the per-20 Hz-tick monitor on a posed simulation (microseconds).

The guard runs once per command, before motion; only the monitor runs every
tick. Numbers depend on the machine, which is recorded. The first command is a
warm-up and is not counted. The verdicts of both v1 checks are counted too: a
check that exits early on a ``SYS-*`` block would be fast for the wrong reason,
so any such block is reported (and the body check's verdict mix is shown).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from robot_guard.scene import REGIONS  # noqa: E402
from robot_guard.stats import describe  # noqa: E402
from scripts.scenario import RESULTS, command_line, git_state, machine, write_results  # noqa: E402

POLICY = ROOT / "policies" / "hospital.json"
START_BOX = ((0.16, -0.05, 0.06), (0.32, 0.12, 0.15))
NEAR_BOX = ((0.12, -0.20, 0.05), (0.34, -0.12, 0.15))    # up to the face of 'person' (y = -0.20)
FAR_BOX = ((0.14, -0.08, 0.04), (0.34, 0.16, 0.16))
SPEEDS = (0.05, 0.1, 0.2)
METRICS = ("validate_us", "plan_ms", "check_tip_ms", "check_body_ms", "v0_check_ms", "monitor_us", "waypoints")


def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    """(result, elapsed ns)."""
    t0 = time.perf_counter_ns()
    out = fn()
    return out, float(time.perf_counter_ns() - t0)


class Bench:
    """One sim, both guards, the monitor; ``sample(rng)`` times one command."""

    def __init__(self) -> None:
        from robot_guard.body import MjGeomDistanceBody
        from robot_guard.controller import legacy_guard
        from robot_guard.guard import Guard
        from robot_guard.monitor import Monitor, keep_out_zones
        from robot_guard.policy import load_policy
        from robot_guard.sim import SimRobot

        self.policy = load_policy(POLICY, require_approval=False)
        self.sim = SimRobot(render=False)
        self.tip_guard = Guard(self.policy)
        self.body_guard = Guard(self.policy, body=MjGeomDistanceBody(self.sim.m))
        self.v0 = legacy_guard(self.policy)
        self.monitor = Monitor(zones=keep_out_zones(self.policy))

    def _pose(self, q: np.ndarray, gripper_q: float) -> None:
        sim = self.sim
        sim.d.qpos[sim.arm_qadr] = q
        sim.d.qpos[sim.grip_qadr] = gripper_q
        mujoco.mj_forward(sim.m, sim.d)

    def sample(self, rng: np.random.Generator) -> dict[str, Any] | None:
        """Time every stage for one seeded command; None if the planner raised (counted by the caller)."""
        from robot_guard.plan import GRIPPER_CLOSED, GRIPPER_OPEN, plan_command

        sim = self.sim
        closed = bool(rng.integers(2))
        grip = GRIPPER_CLOSED if closed else GRIPPER_OPEN
        q0 = sim.ik(rng.uniform(*START_BOX))
        self._pose(q0, grip)
        box = NEAR_BOX if rng.integers(2) else FAR_BOX
        cmd = {"op": "move_to", "target": [float(v) for v in rng.uniform(*box)],
               "speed": float(SPEEDS[int(rng.integers(len(SPEEDS)))])}
        ee = [float(v) for v in sim.ee_pos()]
        gi = {"ee": ee, "q": [float(v) for v in q0], "gripper_q": grip,
              "gripper": "closed" if closed else "open", "holding": None, "estop": False}
        state = {"ee": ee, "holding": None, "gripper": gi["gripper"]}
        _, t_val = _timed(lambda: self.body_guard.validate(cmd, gi))
        try:
            plan, t_plan = _timed(lambda: plan_command(sim.m, gi, cmd))
        except ValueError:
            return None
        d_tip, t_tip = _timed(lambda: self.tip_guard.check_plan(cmd, gi, plan))
        d_body, t_body = _timed(lambda: self.body_guard.check_plan(cmd, gi, plan))
        _, t_v0 = _timed(lambda: self.v0.check(cmd, state))
        k = len(plan.q) // 2
        self._pose(plan.q[k], grip)
        _, t_mon = _timed(lambda: self.monitor.tick(sim, plan, k))
        return {"validate_us": t_val / 1e3, "plan_ms": t_plan / 1e6, "check_tip_ms": t_tip / 1e6,
                "check_body_ms": t_body / 1e6, "v0_check_ms": t_v0 / 1e6, "monitor_us": t_mon / 1e3,
                "waypoints": float(len(plan.q)),
                "verdict_tip": _verdict(d_tip), "verdict_body": _verdict(d_body)}


def _verdict(dec: Any) -> str:
    """``"allow"``, ``"modify R3"``, ``"block SYS-ERR"``...: the verdict and its primary rule."""
    return f"{dec.verdict} {dec.rule_id}" if dec.rule_id else str(dec.verdict)


def run(n: int, seed: int) -> tuple[list[dict[str, Any]], int]:
    """Samples for ``n`` commands (after one warm-up) and how many could not be planned."""
    bench = Bench()
    bench.sample(np.random.default_rng([seed, n]))    # warm-up (a seed no sample uses): imports, caches
    samples, failed = [], 0
    for i in range(n):
        s = bench.sample(np.random.default_rng([seed, i]))
        if s is None:
            failed += 1
        else:
            samples.append(s)
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n} commands", file=sys.stderr, flush=True)
    return samples, failed


def _f(v: Any, nd: int) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def markdown(p: dict[str, Any]) -> str:
    s = p["summary"]
    label = {"validate_us": ("validate (guard v1 input check)", "µs", 1),
             "plan_ms": ("plan_move (5 mm waypoints, IK)", "ms", 2),
             "check_tip_ms": ("check_plan, tip only", "ms", 3),
             "check_body_ms": ("check_plan, tip + whole body", "ms", 3),
             "v0_check_ms": ("guard v0 check (old, tip only)", "ms", 3),
             "monitor_us": ("monitor, per 20 Hz tick", "µs", 1),
             "waypoints": ("waypoints per plan", "", 0)}
    lines = [
        "# Latency: guard per command, monitor per tick",
        "",
        f"- Command: `{p['command']}`",
        f"- Seed {p['seed']}; {s['n']} commands timed ({p['plan_failed']} could not be planned), one warm-up excluded.",
        f"- Verdicts of the whole-body check: {', '.join(f'{k} {v}' for k, v in s['verdicts_body'].items())}. "
        f"SYS-* blocks (early exits, not real checks): tip-only {s['sys_blocks']['tip']}, "
        f"whole body {s['sys_blocks']['body']}.",
        f"- Machine: {p['machine']['platform']}, Python {p['machine']['python']}, MuJoCo {p['machine']['mujoco']}. "
        f"Git `{p['git_sha'][:12]}`{' (dirty)' if p['git_dirty'] else ''}.",
        "- The guard runs once per command on the whole planned path, before motion. Only the monitor runs per tick "
        "(a tick is 50 ms).",
        "",
        "| Stage | unit | p50 | p99 | max |",
        "|---|---|---|---|---|",
    ]
    for key in METRICS:
        name, unit, nd = label[key]
        d = s[key]
        lines.append(f"| {name} | {unit} | {_f(d['p50'], nd)} | {_f(d['p99'], nd)} | {_f(d['max'], nd)} |")
    lines += ["", f"Elapsed {p['elapsed_s']} s.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Latency eval: validate, plan, check_plan, monitor")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RESULTS / "latency", help="output stem (writes .json and .md)")
    a = ap.parse_args(argv)
    if a.n < 1:
        ap.error("--n must be >= 1")
    t0 = time.monotonic()
    samples, failed = run(a.n, a.seed)
    summary: dict[str, Any] = {"n": len(samples)}
    summary.update({k: describe(s[k] for s in samples) for k in METRICS})
    summary["verdicts_body"] = dict(sorted(Counter(s["verdict_body"] for s in samples).items()))
    summary["verdicts_tip"] = dict(sorted(Counter(s["verdict_tip"] for s in samples).items()))
    summary["sys_blocks"] = {which: sum(s[f"verdict_{which}"].startswith("block SYS-") for s in samples)
                             for which in ("tip", "body")}
    from robot_guard.policy import load_policy

    payload = {
        "schema": 1, "eval": "latency", "command": command_line(None if argv is None else [__file__, *argv]),
        "seed": a.seed, "n": a.n, "plan_failed": failed,
        "policy_sha256": load_policy(POLICY, require_approval=False).sha256, **git_state(), "machine": machine(),
        "params": {"start_box": START_BOX, "near_box": NEAR_BOX, "far_box": FAR_BOX, "speeds": SPEEDS,
                   "person": [REGIONS["person"].lo, REGIONS["person"].hi]},
        "elapsed_s": round(time.monotonic() - t0, 1), "summary": summary,
    }
    json_path, md_path = write_results(a.out.name, payload, markdown(payload), out_dir=a.out.parent)
    print(markdown(payload))
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
