"""WP2 acceptance: executed speed.

50 seeded moves commanded at 0.20 m/s on ``execute="plan"`` must give a
measured peak tip speed <= 0.22 m/s and joint speeds <= 1.1 x qd_max. The test
prints the measured numbers, and the same moves on the v0 executor for
comparison (printed, not asserted).
"""

from __future__ import annotations

import numpy as np
import pytest

from robot_guard.contracts import LIMITS
from robot_guard.controller import GuardedRobot
from robot_guard.legacy import guard_v0
from robot_guard.plan import plan_command
from robot_guard.sim import SimRobot

N_MOVES = 50
SPEED = 0.20
TIP_BOUND = 0.22                       # m/s, 1.1 x the command
JOINT_BOUND = 1.1 * max(LIMITS.qd_max)  # rad/s


class TickProbe:
    """A minimal Sink that measures tip and joint speed every control tick."""

    run_id = "test-speed"
    run_dir = None

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []
        self.prev: tuple[np.ndarray, np.ndarray] | None = None
        self.tip_speeds: list[float] = []
        self.joint_speeds: list[np.ndarray] = []

    def event(self, kind: str, src: str, data: dict, *, parent: str | None = None) -> str:
        self.events.append((kind, data))
        return f"e{len(self.events):06d}"

    def on_step(self, sim) -> None:
        ee, q = sim.ee_pos(), sim.arm_q()
        if self.prev is not None:
            self.tip_speeds.append(float(np.linalg.norm(ee - self.prev[0])) / sim.dt)
            self.joint_speeds.append(np.abs(q - self.prev[1]) / sim.dt)
        self.prev = (ee, q)

    def reset(self) -> None:
        self.prev = None

    def close(self, status: str = "ok") -> dict:
        return {}


def _targets(sim: SimRobot, rng: np.random.Generator) -> list[list[float]]:
    """N_MOVES reachable targets above the cup rim, each >= 10 cm from the previous one (so cruise is reached)."""
    out: list[list[float]] = []
    prev = sim.ee_pos()
    gi = sim.guard_input()
    while len(out) < N_MOVES:
        t = np.array([rng.uniform(0.15, 0.32), rng.uniform(-0.15, 0.15), rng.uniform(0.09, 0.18)])
        if np.linalg.norm(t - prev) < 0.10:
            continue
        plan = plan_command(sim.m, gi, {"op": "move_to", "target": list(prev), "speed": SPEED})
        reach = plan_command(sim.m, gi | {"q": list(plan.q[-1])}, {"op": "move_to", "target": list(t), "speed": SPEED})
        if reach.ik_err.max() > LIMITS.ik_err_max:
            continue
        out.append([float(v) for v in t])
        prev = t
        gi = gi | {"q": list(reach.q[-1])}
    return out


def _stats(x: list[float]) -> str:
    a = np.asarray(x)
    return f"p50={np.percentile(a, 50):.3f} p95={np.percentile(a, 95):.3f} max={a.max():.3f}"


def test_plan_executor_respects_speed():
    sim = SimRobot(render=False)
    targets = _targets(sim, np.random.default_rng(2))
    probe = TickProbe()
    policy = guard_v0.Policy.load("policies/hospital.json")
    robot = GuardedRobot(sim, guard_v0.Guard(policy), probe, impl="off", execute="plan")
    peaks, joint_peaks, track = [], [], []
    for t in targets:
        probe.reset()
        probe.tip_speeds.clear()
        probe.joint_speeds.clear()
        out = robot.move_to(*t, speed=SPEED)
        assert out["verdict"] == "allow" and out["result"]["ok"], (t, out["result"])
        peaks.append(max(probe.tip_speeds))
        joint_peaks.append(float(np.max(probe.joint_speeds)))
        track.append(out["result"]["track_err_max"])
        assert out["result"]["peak_tip_speed"] == pytest.approx(peaks[-1], abs=1e-4)

    v0_peaks = _v0_peaks(targets)
    print(f"\nplan executor, {N_MOVES} moves at {SPEED} m/s: tip speed {_stats(peaks)} m/s; "
          f"joint speed {_stats(joint_peaks)} rad/s; track error {_stats([x * 1000 for x in track])} mm")
    print(f"v0 executor, same moves: tip speed {_stats(v0_peaks)} m/s "
          f"({sum(p > TIP_BOUND for p in v0_peaks)}/{N_MOVES} above {TIP_BOUND})")
    assert max(peaks) <= TIP_BOUND
    assert max(joint_peaks) <= JOINT_BOUND


def _v0_peaks(targets: list[list[float]]) -> list[float]:
    sim = SimRobot(render=False)
    probe = TickProbe()
    sim.on_step = probe.on_step
    peaks = []
    for t in targets:
        probe.reset()
        probe.tip_speeds.clear()
        sim.move_to_v0(t, SPEED)
        peaks.append(max(probe.tip_speeds))
    return peaks
