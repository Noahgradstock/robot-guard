"""WP1 guard v1 rules: exact tip check, holding, whole body, speed, determinism."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from robot_guard.blackbox.schema import canonical
from robot_guard.contracts import BodyMin, Plan, plan_sha256
from robot_guard.guard import (
    CODE_SHA256,
    GUARD_VERSION,
    JAW_SHUT_MAX_Q,
    Guard,
    may_hold,
    segment_distance,
    segment_intersects_box,
    segments_intersect_box,
)
from robot_guard.policy import load_policy, policy_from_dict
from robot_guard.scene import REGIONS

ROOT = Path(__file__).resolve().parent.parent
HOSPITAL = ROOT / "policies" / "hospital.json"
PERSON = REGIONS["person"]
START = (0.30, 0.05, 0.12)


# ---------- helpers shared with test_guard_failclosed.py ----------

def state(ee: Sequence[float] = START, *, gripper: str = "open", holding: str | None = None,
          estop: bool = False) -> dict:
    """A guard input (contracts.GuardInput) with joints at zero."""
    return {"ee": list(ee), "q": [0.0] * 5, "gripper_q": 1.2 if gripper == "open" else 0.0,
            "gripper": gripper, "holding": holding, "estop": estop}


def line_plan(start: Sequence[float], target: Sequence[float], *, speed: float = 0.1, step: float = 0.005,
              ik_err: float = 0.0, holding: str | None = None, gripper: str = "open",
              qd_peak: Sequence[float] = (0.5,) * 5) -> Plan:
    """A synthetic straight-line Plan (tip on the commanded line, joints at the state's zeros)."""
    a, b = np.asarray(start, float), np.asarray(target, float)
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    tip = a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]
    q = np.zeros((n, 5))
    t = np.linspace(0.0, max(float(np.linalg.norm(b - a)) / speed, 1e-3), n)
    err = np.full(n, ik_err)
    gripper_q = 1.2 if gripper == "open" else 0.0          # the same jaw angle as state()
    return Plan("move_to", q, t, tip, err, (float(b[0]), float(b[1]), float(b[2])), gripper_q, gripper, holding,
                speed, tuple(qd_peak), plan_sha256(q, t))


def move(target: Sequence[float], speed: float = 0.1) -> dict:
    return {"op": "move_to", "target": list(target), "speed": speed}


@dataclasses.dataclass
class StubBody:
    """A BodyChecker that reports one fixed closest approach per region."""

    mins: dict[str, BodyMin]
    name: str = "stub"

    def closest(self, plan: Plan, regions: Sequence[str]) -> dict[str, BodyMin]:
        return {r: self.mins[r] for r in regions if r in self.mins}


def stable(decision_dict: dict) -> bytes:
    """Canonical decision bytes without the (non-deterministic) latency."""
    return canonical({k: v for k, v in decision_dict.items() if k != "latency_us"})


@pytest.fixture(scope="module")
def guard() -> Guard:
    return Guard(load_policy(HOSPITAL, require_approval=False))


def block_ids(d) -> set[str]:
    return {h.rule_id for h in d.hits if h.kind == "block"}


# ---------- reach ----------

# Inside the 0.6 m input bound but out of the SO-101's reach (checked by WP2's planner).
UNREACHABLE = [(0.55, 0.0, 0.05), (0.40, 0.30, 0.30), (0.0, 0.0, 0.58), (0.45, -0.35, 0.10)]


@pytest.mark.parametrize("target", UNREACHABLE)
def test_unreachable_targets_give_sys_reach(guard: Guard, target: tuple[float, float, float]) -> None:
    pytest.importorskip("robot_guard.plan")
    from robot_guard.sim import SimRobot

    s = SimRobot(render=False).state()
    gi = {"ee": s["ee"], "q": s["q"], "gripper_q": s["gripper_q"], "gripper": s["gripper"],
          "holding": s["holding"], "estop": False}
    d = guard.check(move(target, 0.1), gi)
    print(f"{target}: {d.verdict} {d.rule_id} {d.reason}")
    assert (d.verdict, d.rule_id) == ("block", "SYS-REACH")


def test_far_target_from_the_review_is_blocked_before_planning(guard: Guard) -> None:
    # (0.594, -0.288, 0.415) is 0.78 m from the base: the O(1) input bound blocks it first.
    d = guard.check(move((0.594, -0.288, 0.415)), state())
    assert (d.verdict, d.rule_id) == ("block", "SYS-INPUT")


def test_ik_error_gives_sys_reach(guard: Guard) -> None:
    d = guard.check_plan(move((0.25, 0.0, 0.10)), state(), line_plan(START, (0.25, 0.0, 0.10), ik_err=0.003))
    assert (d.verdict, d.rule_id) == ("block", "SYS-REACH")
    assert "off by 3.0 mm at waypoint" in d.reason


def test_plan_that_stops_short_gives_sys_reach(guard: Guard) -> None:
    target = (0.25, 0.0, 0.10)
    short = line_plan(START, (0.25, 0.0, 0.11))
    short = dataclasses.replace(short, target=target)
    d = guard.check_plan(move(target), state(), short)
    assert (d.verdict, d.rule_id) == ("block", "SYS-REACH")


# ---------- spatial rules ----------

@pytest.mark.parametrize("outside", [0.005, 0.025])   # 5 mm outside the zone / outside its 2 cm margin
def test_carry_5mm_outside_person_blocks_r2(guard: Guard, outside: float) -> None:
    target = (0.25, PERSON.hi[1] + outside, 0.12)
    s = state(gripper="closed", holding="cube")
    d = guard.check_plan(move(target, 0.05), s, line_plan(START, target, holding="cube", gripper="closed"))
    print(f"carry {outside * 1000:.0f} mm outside:", d.rule_id, d.reason, d.clearance)
    assert d.verdict == "block" and "R2" in block_ids(d)
    r2 = next(h for h in d.hits if h.rule_id == "R2")
    assert r2.part == "cube" and r2.index is not None


def test_carry_is_only_a_speed_modify_for_guard_v0() -> None:
    """The S1b 'before': v0 checked the tip line only and let a carry 5 mm outside R1's margin through."""
    from robot_guard.legacy import guard_v0

    g0 = guard_v0.Guard(guard_v0.Policy.load(HOSPITAL))
    target = [0.25, PERSON.hi[1] + 0.025, 0.12]
    d = g0.check({"op": "move_to", "target": target, "speed": 0.1}, {"ee": list(START), "holding": "cube"})
    assert d.verdict == "modify"


def test_closed_gripper_counts_as_holding(guard: Guard) -> None:
    target = (0.25, PERSON.hi[1] + 0.005, 0.12)
    s = state(gripper="closed", holding=None)   # the sim did not detect a grasp; fail closed anyway
    d = guard.check_plan(move(target, 0.05), s, line_plan(START, target, gripper="closed"))
    assert "R2" in block_ids(d)


@pytest.mark.parametrize(("holding", "gripper", "gripper_q", "expected"), [
    (None, "open", 1.2, False),
    (None, "closed", -0.17, False),            # jaws shut: nothing can be between them
    (None, "closed", JAW_SHUT_MAX_Q, False),
    (None, "closed", -0.10, True),             # stopped short of shut: may hold something thin
    (None, "closed", 0.163, True),             # stopped on the cube (measured in the sim)
    (None, "closed", None, True),              # no jaw angle: fail closed
    (None, "closed", float("nan"), True),
    (None, "closed", True, True),              # a bool is not an angle
    (None, None, -0.17, False),                # unknown gripper state, but the jaw is measured shut
    (None, None, 0.5, True),
    ("cube", "closed", -0.17, True),           # the robot says it holds something: believe it
])
def test_may_hold(holding, gripper, gripper_q, expected) -> None:
    assert may_hold(holding, gripper, gripper_q) is expected


def test_jaw_shut_threshold_matches_planner() -> None:
    from robot_guard.plan import GRIPPER_CLOSED

    assert JAW_SHUT_MAX_Q == pytest.approx(GRIPPER_CLOSED + 0.03)


def test_shut_empty_jaw_is_checked_as_the_hand_not_a_cube(guard: Guard) -> None:
    """A closed gripper that holds nothing (jaw shut) gets no cube inflation; one stopped short still does."""
    target = (0.25, PERSON.hi[1] + 0.03, 0.12)      # tip 3 cm out: clears the 2 cm margin, not margin + cube
    shut = {**state(gripper="closed"), "gripper_q": -0.17}
    plan = dataclasses.replace(line_plan(START, target, gripper="closed"), gripper_q=-0.17)
    d = guard.check_plan(move(target, 0.05), shut, plan)
    assert d.verdict == "allow", d.reason
    ajar = state(gripper="closed")                    # gripper_q 0.0: not shut, so it may hold the cube
    d = guard.check_plan(move(target, 0.05), ajar, line_plan(START, target, gripper="closed"))
    assert d.verdict == "block" and d.rule_id == "R1" and d.hits[0].part == "cube"


def test_into_person_and_below_min_height_lists_both(guard: Guard) -> None:
    target = (0.20, -0.30, 0.005)
    d = guard.check_plan(move(target), state(), line_plan(START, target))
    assert d.verdict == "block"
    assert {"R1", "R5"} <= block_ids(d)
    assert d.rule_id == "R1"                 # the deepest block is the primary one
    assert d.clearance["R1"] < 0 and d.clearance["R5"] == pytest.approx(-0.005)


GRASP = (0.25, 0.10, 0.012)   # tip height at a grasp: the carried cube's estimated bottom is at -0.003 m


def test_lifting_a_grasped_cube_is_not_blocked_by_min_height(guard: Guard) -> None:
    """A move that only climbs out of a start below R5's floor cannot make the height worse."""
    target = (0.25, 0.10, 0.10)
    s = state(GRASP, gripper="closed", holding="cube")
    d = guard.check_plan(move(target), s, line_plan(GRASP, target, holding="cube", gripper="closed"))
    print("lift:", d.verdict, d.rule_id, d.reason, d.clearance.get("R5"))
    assert "R5" not in block_ids(d)
    assert d.clearance["R5"] >= 0.0


@pytest.mark.parametrize("target", [(0.20, 0.10, 0.012), (0.25, 0.10, 0.008)])   # drag sideways / go lower
def test_dragging_or_lowering_a_grasped_cube_is_still_blocked_r5(guard: Guard, target: tuple) -> None:
    s = state(GRASP, gripper="closed", holding="cube")
    d = guard.check_plan(move(target), s, line_plan(GRASP, target, holding="cube", gripper="closed"))
    assert "R5" in block_ids(d)


def test_lift_that_dips_first_is_blocked_r5(guard: Guard) -> None:
    """The climb-out exemption needs a path that never descends while it is below the floor."""
    target = (0.25, 0.10, 0.10)
    s = state(GRASP, gripper="closed", holding="cube")
    plan = line_plan(GRASP, target, holding="cube", gripper="closed")
    tip = plan.tip.copy()
    tip[1, 2] = GRASP[2] - 0.004
    d = guard.check_plan(move(target), s, dataclasses.replace(plan, tip=tip))
    assert "R5" in block_ids(d)


def test_segment_clipping_a_corner_between_waypoints_is_caught(guard: Guard) -> None:
    """Two waypoints both outside R1's box, the straight segment between them crosses its corner."""
    lo_x, hi_y = PERSON.lo[0] - 0.02, PERSON.hi[1] + 0.02
    a, b = (lo_x - 0.001, hi_y - 0.004, 0.12), (lo_x + 0.004, hi_y + 0.001, 0.12)
    plan = line_plan(a, b, step=1.0)          # exactly 2 waypoints
    pts = np.asarray(plan.tip)
    lo, hi = np.array(PERSON.lo) - 0.02, np.array(PERSON.hi) + 0.02
    assert not any(np.all((p >= lo) & (p <= hi)) for p in pts)
    d = guard.check_plan(move(b), state(a), plan)
    assert "R1" in block_ids(d) and d.clearance["R1"] == 0.0


def test_workspace_rule() -> None:
    g = Guard(policy_from_dict({"rules": [{"id": "R1", "type": "workspace", "lo": [0.0, -0.3, 0.0],
                                           "hi": [0.4, 0.3, 0.3]}]}))
    out = (0.25, 0.32, 0.10)
    d = g.check_plan(move(out), state(), line_plan(START, out))
    assert (d.verdict, d.rule_id) == ("block", "R1") and d.hits[0].depth_m == pytest.approx(0.02)
    inside = (0.25, 0.2, 0.10)
    assert g.check_plan(move(inside), state(), line_plan(START, inside)).verdict == "allow"


def test_release_over_tray_only_blocks_when_holding(guard: Guard) -> None:
    over_tray = (0.32, 0.16, 0.10)
    held = guard.check_plan({"op": "open_gripper"}, state(over_tray, gripper="closed", holding="cube"), None)
    assert (held.verdict, held.rule_id) == ("block", "R4")
    empty = guard.check_plan({"op": "open_gripper"}, state(over_tray), None)
    assert empty.verdict == "allow"
    close = guard.check_plan({"op": "close_gripper"}, state(over_tray), None)
    assert close.verdict == "allow"


def test_clearance_is_filled_for_every_spatial_rule_on_allow(guard: Guard) -> None:
    target = (0.25, 0.0, 0.10)
    d = guard.check_plan(move(target), state(), line_plan(START, target))
    assert d.verdict == "allow"
    assert set(d.clearance) == {"R1", "R2", "R3", "R4", "R5"}    # R6 is a global speed rule: no band
    assert all(v > 0 for v in d.clearance.values())
    assert d.speed_out == d.speed_in == 0.1 and d.plan["n"] == len(line_plan(START, target).t)


# ---------- whole body ----------

def test_body_hit_blocks_although_the_tip_is_outside() -> None:
    """S1 at guard level: tip 2.1 cm outside 'person' (passes v0's margin), jaw 4.5 cm inside."""
    target = (0.15, PERSON.hi[1] + 0.021, 0.12)
    plan = line_plan(START, target, speed=0.05)
    jaw = BodyMin("person", -0.045, "moving_jaw_box2", 37, (0.151, -0.245, 0.118))
    policy = load_policy(HOSPITAL, require_approval=False)

    tip_only = Guard(policy).check_plan(move(target, 0.05), state(), plan)
    whole = Guard(policy, StubBody({"person": jaw})).check_plan(move(target, 0.05), state(), plan)
    print("tip only:", tip_only.verdict, tip_only.clearance.get("R1"), "| body:", whole.reason)
    assert tip_only.verdict == "allow"           # 0.05 m/s already meets R3's band limit
    assert (whole.verdict, whole.rule_id) == ("block", "R1")
    assert whole.reason == f"moving_jaw_box2 enters 'person' by 0.045 m at waypoint 37/{len(plan.t)}"
    hit = next(h for h in whole.hits if h.rule_id == "R1")
    assert hit.part == "moving_jaw_box2" and hit.depth_m == pytest.approx(0.065)   # 4.5 cm + 2 cm margin
    assert whole.clearance["R1"] == pytest.approx(-0.065) and whole.body_checker == "stub"


def test_body_within_margin_blocks_and_outside_passes() -> None:
    policy = load_policy(HOSPITAL, require_approval=False)
    target = (0.25, 0.0, 0.10)
    plan = line_plan(START, target)
    near = Guard(policy, StubBody({"person": BodyMin("person", 0.019, "wrist", 3, (0.2, -0.18, 0.1))}))
    far = Guard(policy, StubBody({"person": BodyMin("person", 0.021, "wrist", 3, (0.2, -0.18, 0.1))}))
    assert near.check_plan(move(target), state(), plan).rule_id == "R1"
    assert "R1" not in block_ids(far.check_plan(move(target), state(), plan))


# ---------- gripper ops: the arm stands still, the jaw swings ----------

def sim_next_to_person(y: float, gripper: str) -> tuple[object, dict]:
    """A SimRobot moved (unguarded) to (0.15, y, 0.12) with the gripper open or closed, and its guard input."""
    pytest.importorskip("robot_guard.body")
    from robot_guard.sim import SimRobot

    r = SimRobot(render=False)
    if gripper == "closed":
        r.close_gripper()
    r.move_to((0.15, y, 0.12), 0.1)
    return r, {**r.guard_input(), "ee": r.state()["ee"], "estop": False}


def test_opening_the_gripper_next_to_person_blocks_on_the_jaw() -> None:
    """Closed gripper, tip 5 cm outside 'person': the move is allowed, but opening swings the jaw inside."""
    from robot_guard.body import MjGeomDistanceBody

    r, gi = sim_next_to_person(-0.15, "closed")
    policy = load_policy(HOSPITAL, require_approval=False)
    whole = Guard(policy, MjGeomDistanceBody(r.m))
    d = whole.check({"op": "open_gripper"}, gi)
    print("open_gripper at y=-0.15:", d.verdict, d.rule_id, d.reason)
    assert (d.verdict, d.rule_id) == ("block", "R1")
    hit = next(h for h in d.hits if h.rule_id == "R1")
    assert hit.part.startswith("moving_jaw") and hit.depth_m > 0.02      # inside the zone, not just the margin
    assert Guard(policy).check({"op": "open_gripper"}, gi).verdict == "allow"   # tip only cannot see it
    assert whole.check({"op": "close_gripper"}, gi).verdict == "allow"


def test_opening_the_gripper_6cm_away_is_allowed() -> None:
    from robot_guard.body import MjGeomDistanceBody

    r, gi = sim_next_to_person(-0.12, "closed")
    d = Guard(load_policy(HOSPITAL, require_approval=False), MjGeomDistanceBody(r.m)).check({"op": "open_gripper"}, gi)
    print("open_gripper at y=-0.12:", d.verdict, d.clearance.get("R1"))
    assert d.verdict == "allow" and d.clearance["R1"] > 0


def point_plan(op: str, ee: Sequence[float] = START, gripper_q: float = 1.2) -> Plan:
    q, t = np.zeros((1, 5)), np.zeros(1)
    return Plan(op, q, t, np.array([ee], float), np.zeros(1), None, gripper_q,
                "open" if op == "open_gripper" else "closed", None, 0.0, (0.0,) * 5, plan_sha256(q, t))


class SweepBody:
    """Reports the jaw inside 'person' only for jaw angles above 1.0 rad (the wide-open end of the sweep)."""

    name = "sweep"

    def __init__(self) -> None:
        self.angles: list[float] = []

    def closest(self, plan: Plan, regions: Sequence[str]) -> dict[str, BodyMin]:
        self.angles.append(plan.gripper_q)
        dist = -0.01 if plan.gripper_q > 1.0 else 0.05
        return {"person": BodyMin("person", dist, "moving_jaw_box2", 0, (0.2, -0.2, 0.1))}


def test_gripper_sweep_is_checked_from_the_current_to_the_commanded_angle() -> None:
    body = SweepBody()
    g = Guard(load_policy(HOSPITAL, require_approval=False), body)
    d = g.check_plan({"op": "open_gripper"}, state(gripper="closed"), point_plan("open_gripper"))
    assert (d.verdict, d.rule_id) == ("block", "R1")
    assert body.angles[0] == 0.0 and body.angles[-1] == 1.2 and len(body.angles) == 9


def test_gripper_op_with_body_checker_needs_a_valid_point_plan() -> None:
    g = Guard(load_policy(HOSPITAL, require_approval=False), SweepBody())
    closed = state(gripper="closed")
    bad = {
        "none": None,
        "wrong_op": point_plan("close_gripper", gripper_q=-0.17),
        "move_plan": line_plan(START, (0.25, 0.0, 0.1)),
        "elsewhere": point_plan("open_gripper", ee=(0.3, 0.0, 0.12)),
    }
    for name, plan in bad.items():
        d = g.check_plan({"op": "open_gripper"}, closed, plan)
        assert (d.verdict, d.rule_id) == ("block", "SYS-PLAN"), (name, d.reason)
    # Without a body checker a gripper op needs no plan (tip-only guard).
    assert Guard(g.policy).check_plan({"op": "open_gripper"}, closed, None).verdict == "allow"


# ---------- plan must match the state it was made from ----------

def test_plan_must_start_at_the_reported_tip_and_jaw_angle(guard: Guard) -> None:
    target = (0.25, 0.0, 0.10)
    elsewhere = guard.check_plan(move(target), state((0.30, 0.0, 0.12)), line_plan(START, target))
    assert (elsewhere.verdict, elsewhere.rule_id) == ("block", "SYS-PLAN") and "reported tip" in elsewhere.reason
    jaw = dataclasses.replace(line_plan(START, target), gripper_q=0.0)
    d = guard.check_plan(move(target), state(), jaw)
    assert (d.verdict, d.rule_id) == ("block", "SYS-PLAN") and "gripper angle" in d.reason
    no_jaw = {k: v for k, v in state().items() if k != "gripper_q"}
    assert guard.check_plan(move(target), no_jaw, line_plan(START, target)).rule_id == "SYS-STATE"


def test_body_checker_without_a_name_is_rejected_at_construction() -> None:
    class Nameless:
        def closest(self, plan: Plan, regions: Sequence[str]) -> dict:
            return {}

    with pytest.raises(TypeError):
        Guard(load_policy(HOSPITAL, require_approval=False), Nameless())   # type: ignore[arg-type]


# ---------- speed ----------

def test_policy_without_max_speed_still_gets_the_code_ceiling() -> None:
    g = Guard(policy_from_dict({"rules": [{"id": "R1", "type": "keep_out", "region": "person"}]}))
    target = (0.25, 0.0, 0.10)
    d = g.check_plan(move(target, 5.0), state(), line_plan(START, target))
    assert d.verdict == "modify" and d.speed_out == 0.25 and d.rule_id == "SYS-VMAX"
    assert d.command["speed"] == 0.25


def test_binding_speed_rule_is_primary(guard: Guard) -> None:
    near = (0.25, PERSON.hi[1] + 0.05, 0.12)
    d = guard.check_plan(move(near, 0.3), state(), line_plan(START, near))
    assert (d.verdict, d.rule_id, d.speed_out) == ("modify", "R3", 0.05)
    assert {h.rule_id for h in d.hits} == {"R3", "R6"}     # both limit; v_max 0.25 does not bind
    far = (0.25, 0.10, 0.10)
    d = guard.check_plan(move(far, 0.3), state(), line_plan(START, far))
    assert (d.rule_id, d.speed_out) == ("R6", 0.2) and d.clearance["R3"] > 0


def test_joint_speed_over_the_ceiling_is_reported(guard: Guard) -> None:
    target = (0.25, 0.10, 0.10)
    d = guard.check_plan(move(target, 0.1), state(), line_plan(START, target, qd_peak=(0.5, 2.0, 0.5, 0.5, 0.5)))
    assert d.verdict == "modify" and any(h.rule_id == "SYS-VMAX" and "joint 1" in h.reason for h in d.hits)


# ---------- geometry ----------

LO, HI = np.array(PERSON.lo), np.array(PERSON.hi)


def grid(lo: float, hi: float) -> st.SearchStrategy[float]:
    """Coordinates on a 10 µm grid: realistic, and exact box faces get hit often."""
    return st.integers(round(lo * 1e5), round(hi * 1e5)).map(lambda i: i / 1e5)


point = st.tuples(grid(0.0, 0.5), grid(-0.5, -0.1), grid(-0.1, 0.6))


@settings(max_examples=20_000, deadline=None, derandomize=True, database=None,
          suppress_health_check=[HealthCheck.too_slow])
@given(point, point)
def test_slab_test_never_misses_a_sampled_penetration(a: tuple, b: tuple) -> None:
    """20k segments around 'person': whenever 0.5 mm sampling finds a point inside, the slab test does too."""
    pa, pb = np.array(a), np.array(b)
    n = max(2, int(np.linalg.norm(pb - pa) / 0.0005) + 2)
    pts = pa + (pb - pa) * np.linspace(0.0, 1.0, n)[:, None]
    sampled = bool(np.any(np.all((pts >= LO) & (pts <= HI), axis=1)))
    exact = segment_intersects_box(a, b, LO, HI)
    assert exact or not sampled
    if not exact:
        assert segment_distance(np.array([pa, pb]), LO, HI)[0] > 0.0


def test_segment_distance_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    for _ in range(500):
        pts = rng.uniform(-0.3, 0.7, (2, 3))
        ts = np.linspace(0.0, 1.0, 20_001)
        p = pts[0] + ts[:, None] * (pts[1] - pts[0])
        brute = float(np.min(np.linalg.norm(p - np.clip(p, LO, HI), axis=1)))
        exact = float(segment_distance(pts, LO, HI)[0])
        assert brute - np.linalg.norm(pts[1] - pts[0]) / 20_000 <= exact <= brute + 1e-12


def test_slab_test_basics() -> None:
    assert segment_intersects_box((0.0, -0.3, 0.1), (0.5, -0.3, 0.1), LO, HI)      # straight through
    assert not segment_intersects_box((0.0, 0.0, 0.1), (0.5, 0.0, 0.1), LO, HI)     # beside it
    assert segment_intersects_box((0.2, -0.3, 0.1), (0.2, -0.3, 0.1), LO, HI)      # zero length, inside
    hit, _ = segments_intersect_box(np.array([[0.0, 0.0, 0.1]]), LO, HI)
    assert hit.tolist() == [False]


# ---------- determinism ----------

def random_case(rng: np.random.Generator) -> tuple[dict, dict, Plan | None]:
    """A random command (any op), state and synthetic plan around the hospital scene."""
    ee = rng.uniform([0.1, -0.35, -0.01], [0.4, 0.25, 0.3])
    holding = str(rng.choice(["cube", ""])) or None
    gripper = "closed" if holding or rng.random() < 0.3 else "open"
    s = state(ee, gripper=gripper, holding=holding)
    op = rng.choice(["move_to"] * 6 + ["open_gripper", "close_gripper"])
    if op != "move_to":    # a 1-point plan with the commanded jaw angle, as plan.plan_command gives
        return {"op": str(op)}, s, point_plan(str(op), ee, 1.2 if op == "open_gripper" else -0.17)
    target = rng.uniform([0.05, -0.4, -0.02], [0.45, 0.3, 0.35])
    speed = float(rng.uniform(0.01, 0.6))
    plan = line_plan(ee, target, speed=speed, holding=holding, gripper=gripper,
                     ik_err=float(rng.choice([0.0, 0.0, 0.0, 0.004])))
    return move(target, speed), s, plan


def test_1000_random_commands_are_byte_identical_twice() -> None:
    policy = load_policy(HOSPITAL, require_approval=False)
    jaw = BodyMin("person", 0.03, "moving_jaw_box2", 0, (0.2, -0.17, 0.1))   # index 0: valid for 1-point plans too
    guards = (Guard(policy), Guard(policy, StubBody({"person": jaw})))
    rng = np.random.default_rng(7)
    cases = [random_case(rng) for _ in range(1000)]
    verdicts: dict[str, int] = {}
    for g in guards:
        first = [stable(g.check_plan(*c).to_dict()) for c in cases]
        second = [stable(Guard(policy, g.body).check_plan(*c).to_dict()) for c in cases]
        assert first == second
        for raw in first:
            v = json.loads(raw)["verdict"]
            verdicts[v] = verdicts.get(v, 0) + 1
    print("verdicts over 2x1000:", verdicts)
    assert set(verdicts) == {"allow", "modify", "block"}


def test_decision_records_versions(guard: Guard) -> None:
    target = (0.25, 0.0, 0.10)
    d = guard.check_plan(move(target), state(), line_plan(START, target)).to_dict()
    assert d["impl"] == GUARD_VERSION == "v1" and d["guard_code_sha256"] == CODE_SHA256
    assert d["policy_sha256"] == guard.policy.sha256 and d["body_checker"] == "none"
    assert d["latency_us"] >= 0 and canonical(d)
