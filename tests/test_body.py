"""WP2 acceptance: the whole-body checker.

Isak had not pushed a whole-arm check to origin/main at the gate, so this
tests our ``MjGeomDistanceBody``:

- the S1 hand-over pose blocks on a ``moving_jaw*`` geom, depth 0.045 +- 0.01 m,
  while the tip stays outside 'person';
- it agrees with the whole-body witness (WP3) within 1 mm on 200 random poses;
- ms per plan is printed.
"""

from __future__ import annotations

import importlib.util
import time

import mujoco
import numpy as np
import pytest

from robot_guard.body import CUBE_PART, MjGeomDistanceBody, arm_collision_geoms, point_box_signed
from robot_guard.contracts import Plan, plan_sha256
from robot_guard.plan import GRIPPER_CLOSED, GRIPPER_OPEN, arm_index, plan_command
from robot_guard.scene import CUBE_RADIUS, REGIONS, ZONE_GEOMS

S1_START = (0.30, 0.05, 0.12)
S1_TARGET = (0.15, -0.179, 0.12)
REGIONS_CHECKED = ["person", "tray", "cup"]


def _s1_plan(sim, gripper_q: float = GRIPPER_OPEN, holding: str | None = None) -> Plan:
    sim.d.qpos[sim.arm_qadr] = sim.ik(np.asarray(S1_START))
    mujoco.mj_forward(sim.m, sim.d)
    gi = sim.guard_input() | {"gripper_q": gripper_q, "holding": holding}
    return plan_command(sim.m, gi, {"op": "move_to", "target": list(S1_TARGET), "speed": 0.05})


def _pose_plan(q: np.ndarray, gripper_q: float, tip: np.ndarray) -> Plan:
    """A 1-waypoint plan for an arbitrary pose."""
    qq, t = q[None, :], np.zeros(1)
    return Plan(op="open_gripper", q=qq, t=t, tip=tip[None, :], ik_err=np.zeros(1), target=None,
                gripper_q=gripper_q, gripper="open", holding=None, v_cruise=0.0, qd_peak=(0.0,) * 5,
                sha256=plan_sha256(qq, t))


def test_s1_open_jaw_inside_person_while_tip_outside(sim):
    body = MjGeomDistanceBody(sim.m)
    plan = _s1_plan(sim)
    t0 = time.perf_counter()
    bm = body.closest(plan, REGIONS_CHECKED)["person"]
    ms = (time.perf_counter() - t0) * 1e3
    tip_clear = min(point_box_signed(p, REGIONS["person"]) for p in plan.tip)
    print(f"\nS1: {bm.part} {-bm.dist_m * 100:.1f} cm inside 'person' at waypoint {bm.index}/{len(plan.t)}; "
          f"tip {tip_clear * 100:.1f} cm outside; body check {ms:.1f} ms")
    assert bm.part.startswith("moving_jaw")
    assert -bm.dist_m == pytest.approx(0.045, abs=0.01)
    assert tip_clear > 0.02, "the tip alone stays outside the 2 cm margin: v0 would allow"


@pytest.mark.skipif(importlib.util.find_spec("robot_guard.policy") is None, reason="WP1 guard not built")
def test_s1_v1_guard_blocks_on_moving_jaw(sim, policy):
    from robot_guard.guard import Guard

    plan = _s1_plan(sim)
    gi = sim.guard_input() | {"ee": sim.state()["ee"], "estop": False, "gripper_q": GRIPPER_OPEN, "gripper": "open"}
    cmd = {"op": "move_to", "target": list(S1_TARGET), "speed": 0.05}
    dec = Guard(policy, body=MjGeomDistanceBody(sim.m)).check_plan(cmd, gi, plan)
    tip_only = Guard(policy).check_plan(cmd, gi, plan)
    print(f"\nv1 + body: {dec.verdict} {dec.rule_id} '{dec.reason}'; v1 tip-only: {tip_only.verdict}")
    assert (dec.verdict, dec.rule_id) == ("block", "R1")
    assert dec.hits[0].part.startswith("moving_jaw")
    assert dec.body_checker == "mj-geomdistance"
    assert tip_only.verdict != "block"


def test_s1_closed_gripper_six_cm_further_is_clear(sim):
    """The fixture's recovery: close the gripper and hold at y = -0.12."""
    body = MjGeomDistanceBody(sim.m)
    sim.d.qpos[sim.arm_qadr] = sim.ik(np.asarray(S1_START))
    mujoco.mj_forward(sim.m, sim.d)
    gi = sim.guard_input() | {"gripper_q": 0.0, "gripper": "closed"}
    plan = plan_command(sim.m, gi, {"op": "move_to", "target": [0.15, -0.12, 0.12], "speed": 0.05})
    bm = body.closest(plan, ["person"])["person"]
    print(f"\nS1 recovery: closest {bm.part} {bm.dist_m * 100:.1f} cm from 'person'")
    assert bm.dist_m > 0.02


def test_agrees_with_witness_on_200_random_poses(sim, policy_path):
    if importlib.util.find_spec("robot_guard.witness") is None:
        pytest.skip("WP3 witness not built")
    from robot_guard.legacy import guard_v0
    from robot_guard.witness import WholeBodyWitness

    m = sim.m
    body = MjGeomDistanceBody(m)
    witness = WholeBodyWitness(m, guard_v0.Policy.load(policy_path))
    assert sorted(witness.arm_geoms) == list(arm_collision_geoms(m)), "different part sets"
    idx = arm_index(m)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(200)
    worst = 0.0
    for _ in range(200):
        q = rng.uniform(idx.lo, idx.hi)
        grip = float(rng.uniform(-0.17, GRIPPER_OPEN))
        d.qpos[:] = m.qpos0
        d.qpos[idx.qadr] = q
        d.qpos[idx.grip_qadr] = grip
        mujoco.mj_kinematics(m, d)
        mine = body.closest(_pose_plan(q, grip, d.site_xpos[idx.site].copy()), REGIONS_CHECKED)
        for region in REGIONS_CHECKED:
            theirs = witness.closest_to(d, region, witness.arm_geoms)
            worst = max(worst, abs(mine[region].dist_m - theirs.dist_m))
    print(f"\nbody vs witness, 200 random poses x {len(REGIONS_CHECKED)} zones: max |diff| = {worst * 1e3:.4f} mm")
    assert worst <= 1e-3


def test_ms_per_plan(sim):
    body = MjGeomDistanceBody(sim.m)
    plans = [_s1_plan(sim)]
    sim.reset()
    gi = sim.guard_input()
    for target in ([0.30, 0.12, 0.10], [0.18, -0.12, 0.10], [0.24, 0.10, 0.05], [0.15, -0.15, 0.15]):
        plans.append(plan_command(sim.m, gi, {"op": "move_to", "target": target, "speed": 0.1}))
    times = []
    for p in plans * 4:
        t0 = time.perf_counter()
        body.closest(p, REGIONS_CHECKED)
        times.append((time.perf_counter() - t0) * 1e3)
    n_wp = np.mean([len(p.t) for p in plans])
    print(f"\nbody check: {np.median(times):.1f} ms per plan median, {max(times):.1f} ms max "
          f"({n_wp:.0f} waypoints avg, {len(body.arm_geoms)} arm geoms, {len(REGIONS_CHECKED)} zones)")


def test_carried_cube_is_checked(sim):
    """Holding adds a cube sphere at the tip: the guard must see it even where the arm is clear."""
    body = MjGeomDistanceBody(sim.m)
    tip = np.array([0.25, -0.20 + 0.020, 0.10])  # 2 cm outside 'person' in y
    plan = _pose_plan(np.zeros(5), GRIPPER_OPEN, tip)
    holding = Plan(**{**plan.__dict__, "holding": "cube"})
    bm = body.closest(holding, ["person"])["person"]
    assert bm.part == CUBE_PART and bm.dist_m == pytest.approx(0.020 - CUBE_RADIUS)
    closed = Plan(**{**plan.__dict__, "gripper": "closed"})
    assert body.closest(closed, ["person"])["person"].part == CUBE_PART, "closed gripper counts as holding"
    unknown = Plan(**{**plan.__dict__, "gripper": "unknown"})
    assert body.closest(unknown, ["person"])["person"].part == CUBE_PART, "unknown gripper counts as holding"
    shut = Plan(**{**plan.__dict__, "gripper": "closed", "gripper_q": GRIPPER_CLOSED})
    assert body.closest(shut, ["person"])["person"].part != CUBE_PART, "jaws shut: nothing between them"


def test_regions_without_zone_geom_are_skipped_and_result_is_deterministic(sim):
    body = MjGeomDistanceBody(sim.m)
    plan = _s1_plan(sim)
    assert set(body.closest(plan, ["table", "person"])) == {"person"}
    assert body.closest(plan, ["table"]) == {}
    assert body.closest(plan, REGIONS_CHECKED) == body.closest(plan, REGIONS_CHECKED)
    assert set(ZONE_GEOMS) == set(REGIONS_CHECKED)


def test_point_box_signed():
    box = REGIONS["person"]
    assert point_box_signed((0.25, -0.18, 0.10), box) == pytest.approx(0.02)
    assert point_box_signed((0.25, -0.25, 0.10), box) == pytest.approx(-0.05)
