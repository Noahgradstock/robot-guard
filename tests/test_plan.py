"""WP2 acceptance: the planner (robot_guard/plan.py).

same input -> same sha256; t strictly
increasing; |ds/dt| <= v_cmd and |d2s/dt2| <= a_max; qd_peak <= qd_max; over
500 seeded targets an allowed plan has no tip point inside keep_out + margin.
"""

from __future__ import annotations

import importlib.util
import time

import mujoco
import numpy as np
import pytest

from robot_guard.contracts import LIMITS, plan_sha256
from robot_guard.plan import (
    GRIPPER_CLOSED, GRIPPER_OPEN, plan_command, qpos_from_state, retime, trapezoid_times,
)
from robot_guard.scene import REGIONS

S1_START = (0.30, 0.05, 0.12)
S1_TARGET = (0.15, -0.179, 0.12)


def _at(sim, xyz) -> dict:
    """Teleport the sim arm to the IK pose for ``xyz`` and return its guard input."""
    sim.d.qpos[sim.arm_qadr] = sim.ik(np.asarray(xyz, float))
    sim.d.ctrl[sim.arm_act] = sim.d.qpos[sim.arm_qadr]
    mujoco.mj_forward(sim.m, sim.d)
    return sim.guard_input()


def _arc(plan) -> np.ndarray:
    length = float(np.linalg.norm(np.asarray(plan.target) - plan.tip[0]))
    return np.linspace(0.0, length, len(plan.t))


def _move(sim, target, speed=0.1, gi=None):
    gi = gi or sim.guard_input()
    return plan_command(sim.m, gi, {"op": "move_to", "target": list(target), "speed": speed})


def test_same_input_same_sha(sim):
    gi = _at(sim, S1_START)
    a = _move(sim, S1_TARGET, 0.05, gi)
    b = _move(sim, S1_TARGET, 0.05, gi)
    assert a.sha256 == b.sha256 == plan_sha256(a.q, a.t)
    assert np.array_equal(a.q, b.q) and np.array_equal(a.t, b.t)


def test_plan_depends_only_on_guard_input(sim):
    """Replay rebuilds plans from guard_input on a fresh model: the cube and other qpos must not matter."""
    gi = _at(sim, S1_START)
    a = _move(sim, S1_TARGET, 0.05, gi)
    sim.d.qpos[sim.cube_qadr:sim.cube_qadr + 3] = [0.1, 0.2, 0.3]
    from robot_guard.sim import SimRobot

    fresh = SimRobot(render=False)
    b = plan_command(fresh.m, gi, {"op": "move_to", "target": list(S1_TARGET), "speed": 0.05})
    assert a.sha256 == b.sha256


@pytest.mark.parametrize("speed", [0.02, 0.05, 0.1, 0.2, 0.25, 1.0])
def test_profile_limits(sim, speed):
    plan = _move(sim, (0.30, 0.12, 0.10), speed)
    s, t = _arc(plan), plan.t
    assert np.all(np.diff(t) > 0), "t must be strictly increasing"
    v = np.diff(s) / np.diff(t)
    v_cmd = min(speed, LIMITS.v_max)
    assert v.max() <= v_cmd + 1e-9
    mid = (t[1:] + t[:-1]) / 2
    acc = np.diff(v) / np.diff(mid)
    assert np.abs(acc).max() <= LIMITS.a_max + 1e-6
    qd = np.abs(np.diff(plan.q, axis=0)) / np.diff(t)[:, None]
    assert np.all(qd.max(axis=0) <= np.asarray(LIMITS.qd_max) + 1e-9)
    assert np.all(np.asarray(plan.qd_peak) <= np.asarray(LIMITS.qd_max) + 1e-9)
    assert plan.v_cruise == pytest.approx(v_cmd)


def test_joint_speed_stretch(sim):
    """A fast reach down and in needs more than qd_max on the elbow: time is stretched, not clipped."""
    gi = _at(sim, (0.30, 0.05, 0.20))
    plan = _move(sim, (0.15, 0.05, 0.04), 0.25, gi)
    trapezoid = trapezoid_times(_arc(plan), 0.25, LIMITS.a_max)
    qd = np.abs(np.diff(plan.q, axis=0)) / np.diff(plan.t)[:, None]
    assert plan.t[-1] > 1.5 * trapezoid[-1]
    assert np.allclose(plan.t / plan.t[-1], trapezoid / trapezoid[-1]), "the stretch must be uniform"
    assert np.max(qd / np.asarray(LIMITS.qd_max)) == pytest.approx(1.0)


def test_ik_keeps_wrist_roll(sim):
    """wrist_roll is not used by the IK (it swung 0.4 rad between waypoints before)."""
    gi = _at(sim, (0.10, 0.20, 0.05))
    plan = _move(sim, (0.25, -0.15, 0.10), 0.2, gi)
    assert np.all(plan.q[:, 4] == plan.q[0, 4])


def test_trapezoid_triangle_for_short_moves():
    s = np.linspace(0.0, 0.01, 3)  # 1 cm: too short to reach 0.2 m/s at 0.5 m/s^2
    t = trapezoid_times(s, 0.2, 0.5)
    assert t[-1] == pytest.approx(2 * np.sqrt(0.01 / 0.5))


def test_s1_handover_is_reachable_within_ik_err_max(sim):
    """The legacy IK left 10.7 mm here (wrist_flex on its limit); the planner must be < 2 mm."""
    gi = _at(sim, S1_START)
    plan = _move(sim, S1_TARGET, 0.05, gi)
    err = float(plan.ik_err.max())
    print(f"\nS1 plan: n={len(plan.t)} t_total={plan.t[-1]:.2f}s ik_err_max={err * 1e3:.3f} mm")
    assert err < LIMITS.ik_err_max
    assert np.linalg.norm(plan.tip[-1] - np.asarray(S1_TARGET)) < LIMITS.ik_err_max


def test_unreachable_target_has_large_ik_err(sim):
    plan = _move(sim, (0.594, -0.288, 0.415), 0.1)
    assert plan.ik_err.max() > LIMITS.ik_err_max


def test_retime_keeps_geometry(sim):
    plan = _move(sim, (0.30, 0.12, 0.10), 0.2)
    slow = retime(plan, 0.05)
    assert np.array_equal(slow.q, plan.q) and np.array_equal(slow.tip, plan.tip)
    assert slow.t[-1] > plan.t[-1] and slow.v_cruise == 0.05
    assert slow.sha256 == plan_sha256(slow.q, slow.t) != plan.sha256


def test_gripper_ops_are_one_point_plans(sim):
    gi = sim.guard_input()
    o = plan_command(sim.m, gi, {"op": "open_gripper"})
    c = plan_command(sim.m, gi, {"op": "close_gripper"})
    assert len(o.t) == len(c.t) == 1
    assert (o.gripper_q, o.gripper) == (GRIPPER_OPEN, "open")
    assert (c.gripper_q, c.gripper) == (GRIPPER_CLOSED, "closed")
    assert np.allclose(o.q[0], gi["q"])
    assert plan_command(sim.m, gi, {"op": "stop"}) is None


@pytest.mark.parametrize("cmd", [
    {"op": "move_to", "target": [float("nan"), 0, 0.1]},
    {"op": "move_to", "target": [0.2, 0.0]},
    {"op": "move_to", "target": "home"},
    {"op": "move_to", "target": [True, 0, 0.1]},
    {"op": "move_to", "target": [0.2, 0, 0.1], "speed": "fast"},
    {"op": "move_to", "target": [0.2, 0, 0.1], "speed": float("inf")},
    {"op": "move_to", "target": [0.2, 0, 0.1], "speed": 0},
    {"op": "move_to", "target": [0.2, 0, 0.1], "speed": 1e-6},    # hours of motion under the lock
    {"op": "move_to", "target": [1e6, 0, 0.1], "speed": 0.1},     # 2e8 waypoints of IK under the lock
    {"op": "set_joints"},
    {},
])
def test_malformed_commands_raise(sim, cmd):
    with pytest.raises(ValueError):
        plan_command(sim.m, sim.guard_input(), cmd)


def test_absurd_commands_are_refused_fast(sim):
    """Without a guard in front (guard off, back-compat sim.move_to) the planner must still refuse at once."""
    t0 = time.perf_counter()
    for cmd in ({"op": "move_to", "target": [1e9, 0, 0], "speed": 0.1},
                {"op": "move_to", "target": [0.2, 0, 0.1], "speed": 1e-300}):
        with pytest.raises(ValueError):
            plan_command(sim.m, sim.guard_input(), cmd)
    with pytest.raises(ValueError):
        retime(_move(sim, (0.30, 0.12, 0.10), 0.2), float("nan"))
    assert time.perf_counter() - t0 < 1.0


def test_malformed_state_raises(sim):
    gi = sim.guard_input() | {"q": [0.0, float("nan"), 0, 0, 0]}
    with pytest.raises(ValueError):
        qpos_from_state(sim.m, gi)


@pytest.mark.skipif(importlib.util.find_spec("robot_guard.policy") is None, reason="WP1 guard not built")
def test_500_seeded_allowed_plans_keep_tip_and_body_out(sim, policy):
    """Over 500 seeded targets near 'person': every plan the v1 guard allows (with the
    whole-body checker) has no tip point inside keep_out + margin, and no arm geom either."""
    from robot_guard.body import MjGeomDistanceBody, point_box_signed
    from robot_guard.guard import Guard

    body = MjGeomDistanceBody(sim.m)
    guard = Guard(policy, body=body)
    keep_out = [(r.region, r.margin) for r in policy.rules if r.type == "keep_out"]
    rng = np.random.default_rng(500)
    gi = sim.guard_input() | {"ee": sim.state()["ee"], "estop": False}
    counts = {"allow": 0, "modify": 0, "block": 0}
    t0 = time.perf_counter()
    for _ in range(500):
        target = [float(rng.uniform(0.10, 0.36)), float(rng.uniform(-0.30, 0.05)), float(rng.uniform(0.02, 0.22))]
        grip = str(rng.choice(["open", "closed"]))
        g = gi | {"gripper": grip, "gripper_q": GRIPPER_OPEN if grip == "open" else 0.2}
        cmd = {"op": "move_to", "target": target, "speed": float(rng.uniform(0.03, 0.25))}
        plan = plan_command(sim.m, g, cmd)
        dec = guard.check_plan(cmd, g, plan)
        counts[dec.verdict] += 1
        if dec.verdict == "block":
            continue
        for region, margin in keep_out:
            tip_min = min(point_box_signed(p, REGIONS[region]) for p in plan.tip)
            assert tip_min >= margin - 1e-9, (cmd, region, tip_min)
            assert body.closest(plan, [region])[region].dist_m >= margin - 1e-9, (cmd, region)
    print(f"\n500 seeded plans: {counts} in {time.perf_counter() - t0:.1f}s")
    assert counts["allow"] + counts["modify"] > 0 and counts["block"] > 0
