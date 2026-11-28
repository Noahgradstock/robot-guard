"""WP1 fail-closed guard: every malformed input is blocked, logged once, and never actuated.

Writes results/failclosed.json (owned by WP7, content generated here).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robot_guard.blackbox.schema import canonical, write_json_atomic
from robot_guard.contracts import SYS, BodyMin, Plan
from robot_guard.guard import Guard
from robot_guard.policy import load_policy
from tests.test_guard_rules import START, StubBody, line_plan, move, state

ROOT = Path(__file__).resolve().parent.parent
HOSPITAL = ROOT / "policies" / "hospital.json"
RESULTS = ROOT / "results" / "failclosed.json"
NAN, INF = float("nan"), float("inf")
TARGET = (0.25, 0.0, 0.10)

# name -> (command, state patch). Every one must give a SYS-* block without an exception.
CASES: dict[str, tuple[Any, dict]] = {
    "target_nan": (move((NAN, 0.0, 0.1)), {}),
    "target_+inf": (move((INF, 0.0, 0.1)), {}),
    "target_-inf": (move((0.2, -INF, 0.1)), {}),
    "target_+1e300": (move((1e300, 0.0, 0.1)), {}),
    "target_-1e300": (move((0.2, 0.0, -1e300)), {}),
    "target_1e9": (move((1e9, 0.0, 0.0)), {}),
    "target_2_elements": ({"op": "move_to", "target": [0.2, 0.0], "speed": 0.1}, {}),
    "target_4_elements": ({"op": "move_to", "target": [0.2, 0.0, 0.1, 0.0], "speed": 0.1}, {}),
    "target_string": ({"op": "move_to", "target": "0.2, 0.0, 0.1", "speed": 0.1}, {}),
    "target_bool": ({"op": "move_to", "target": True, "speed": 0.1}, {}),
    "target_bool_element": ({"op": "move_to", "target": [True, 0.0, 0.1], "speed": 0.1}, {}),
    "target_none": ({"op": "move_to", "target": None, "speed": 0.1}, {}),
    "target_missing": ({"op": "move_to", "speed": 0.1}, {}),
    "target_nan_numpy": ({"op": "move_to", "target": np.array([0.2, np.nan, 0.1]), "speed": 0.1}, {}),
    "op_missing": ({"target": [0.2, 0.0, 0.1], "speed": 0.1}, {}),
    "op_set_joints": ({"op": "set_joints", "q": [0, 0, 0, 0, 0]}, {}),
    "op_not_a_string": ({"op": ["move_to"], "target": [0.2, 0.0, 0.1]}, {}),
    "command_not_an_object": (None, {}),
    "unknown_key": ({"op": "move_to", "target": [0.2, 0.0, 0.1], "speed": 0.1, "force": True}, {}),
    "gripper_with_target": ({"op": "open_gripper", "target": [0.2, 0.0, 0.1]}, {}),
    "speed_nan": (move(TARGET, NAN), {}),
    "speed_zero": (move(TARGET, 0.0), {}),
    "speed_negative": (move(TARGET, -5.0), {}),
    "speed_string": ({"op": "move_to", "target": list(TARGET), "speed": "fast"}, {}),
    "speed_bool": ({"op": "move_to", "target": list(TARGET), "speed": True}, {}),
    "state_ee_nan": (move(TARGET), {"ee": [NAN, 0.0, 0.1]}),
    "state_q_4_values": (move(TARGET), {"q": [0.0] * 4}),
    "state_q_inf": ({"op": "close_gripper"}, {"q": [0.0, INF, 0.0, 0.0, 0.0]}),
}


@pytest.fixture(scope="module")
def guard() -> Guard:
    return Guard(load_policy(HOSPITAL, require_approval=False))


def guard_state(patch: dict) -> dict:
    return {**state(START), **patch}


def assert_sys_block(d) -> None:
    assert d.verdict == "block", d
    assert d.rule_id in SYS and d.rule_id.startswith("SYS-"), d.rule_id
    canonical(d.to_dict())           # loggable as-is: NaN and odd types are sanitised


@pytest.mark.parametrize("name", sorted(CASES))
def test_malformed_input_is_blocked(guard: Guard, name: str) -> None:
    cmd, patch = CASES[name]
    plan = line_plan(START, TARGET)          # even with a valid plan at hand
    assert_sys_block(guard.check_plan(cmd, guard_state(patch), plan))
    assert_sys_block(guard.check_plan(cmd, guard_state(patch), None))
    assert_sys_block(guard.check(cmd, guard_state(patch)))


def test_far_target_is_rejected_before_planning_in_under_5ms(guard: Guard) -> None:
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        d = guard.check(move((1e9, 0.0, 0.0)), state())
        times.append((time.perf_counter() - t0) * 1e3)
        assert (d.verdict, d.rule_id) == ("block", "SYS-INPUT")
    print(f"check(move_to(1e9,0,0)): max {max(times):.3f} ms over 20 calls")
    assert max(times) < 5.0


# ---------- the rest of the fail-closed surface ----------

def test_estop_blocks_everything_but_stop(guard: Guard) -> None:
    latched = state(estop=True)
    for cmd in (move(TARGET), {"op": "open_gripper"}, {"op": "close_gripper"}):
        d = guard.check_plan(cmd, latched, line_plan(START, TARGET))
        assert (d.verdict, d.rule_id) == ("block", "SYS-ESTOP")
    assert guard.check_plan({"op": "stop"}, latched, None).verdict == "allow"


@pytest.mark.parametrize("bad_state", [None, {}, {"ee": [NAN] * 3}, "garbage"])
def test_stop_is_never_blocked(guard: Guard, bad_state: Any) -> None:
    assert guard.check_plan({"op": "stop"}, bad_state, None).verdict == "allow"


@pytest.mark.parametrize("cmd", [
    {"op": np.array([1, 2])},                     # array-valued op: == would be elementwise
    {"op": "move_to", "target": np.array([[0.2, 0.0, 0.1]]), "speed": 0.1},
    {"op": "move_to", "target": [0.2, 0.0, 0.1], "speed": np.array([0.1, 0.2])},
], ids=["op_array", "target_2d_array", "speed_array"])
def test_array_valued_fields_are_blocked_without_raising(guard: Guard, cmd: dict) -> None:
    assert_sys_block(guard.check_plan(cmd, state(), None))
    assert_sys_block(guard.check(cmd, state()))


class UniterableCommand(dict):
    """A Mapping that fails when copied: the guard must still block and log something."""

    def __iter__(self):
        raise RuntimeError("cannot iterate")

    def keys(self):
        raise RuntimeError("cannot iterate")


def test_command_that_cannot_be_copied_is_still_blocked(guard: Guard) -> None:
    d = guard.check_plan(UniterableCommand(op="move_to"), state(), None)
    assert (d.verdict, d.rule_id) == ("block", "SYS-ERR")
    canonical(d.to_dict())


def test_missing_plan_is_sys_plan(guard: Guard) -> None:
    d = guard.check_plan(move(TARGET), state(), None)
    assert (d.verdict, d.rule_id) == ("block", "SYS-PLAN")


def tampered_plans() -> dict[str, Plan]:
    good = line_plan(START, TARGET)
    nan_tip = np.array(good.tip)
    nan_tip[3, 1] = NAN
    q_moved = np.array(good.q)
    q_moved[5, 2] += 0.1
    return {
        "nan_tip": replace(good, tip=nan_tip),
        "other_target": replace(good, target=(0.2, 0.0, 0.1)),
        "q_edited_after_hash": replace(good, q=q_moved),
        "stale_start": good,                       # paired with a state whose joints moved
        "wrong_shape": replace(good, tip=np.asarray(good.tip)[:, :2]),
        "gripper_plan": replace(good, op="open_gripper"),
        "nan_qd_peak": replace(good, qd_peak=(NAN,) * 5),
    }


@pytest.mark.parametrize("name", sorted(tampered_plans()))
def test_bad_plan_is_blocked(guard: Guard, name: str) -> None:
    s = state()
    if name == "stale_start":
        s["q"] = [0.0, 0.0, 0.01, 0.0, 0.0]   # the arm moved since the plan was made
    d = guard.check_plan(move(TARGET), s, tampered_plans()[name])
    assert (d.verdict, d.rule_id) == ("block", "SYS-PLAN"), d.reason


class RaisingBody:
    name = "raising"

    def closest(self, plan: Plan, regions: Any) -> dict:
        raise RuntimeError("geom distance failed")


@pytest.mark.parametrize("body", [
    RaisingBody(),
    StubBody({"person": BodyMin("person", NAN, "wrist", 0, (0.2, -0.2, 0.1))}),
    StubBody({}),                                               # region silently missing
    StubBody({"person": BodyMin("person", 0.3, "wrist", 10_000, (0.2, -0.2, 0.1))}),   # index out of range
], ids=["raises", "nan_distance", "missing_region", "bad_index"])
def test_body_checker_failure_is_sys_err(body: Any) -> None:
    g = Guard(load_policy(HOSPITAL, require_approval=False), body)
    d = g.check_plan(move(TARGET), state(), line_plan(START, TARGET))
    assert (d.verdict, d.rule_id) == ("block", "SYS-ERR")
    assert d.reason.startswith("guard error: ")


def test_unknown_rule_type_is_sys_rule() -> None:
    policy = load_policy(HOSPITAL, require_approval=False)
    rogue = policy.rules[0].model_copy(update={"type": "teleport"})   # bypasses validation on purpose
    doc = policy.doc.model_copy(update={"rules": (rogue,)})
    g = Guard(type(policy)(doc=doc, sha256=policy.sha256))
    d = g.check_plan(move(TARGET), state(), line_plan(START, TARGET))
    assert (d.verdict, d.rule_id) == ("block", "SYS-RULE")


# ---------- through GuardedRobot: logged once, never actuated ----------

ACTUATORS = ("execute_plan", "move_to", "move_to_v0", "open_gripper", "close_gripper")


class ListSink:
    """In-memory Sink: records events, ids e000001..."""

    def __init__(self) -> None:
        self.run_id, self.run_dir = "test", Path(".")
        self.events: list[dict] = []

    def event(self, kind: str, src: str, data: dict, *, parent: str | None = None) -> str:
        self.events.append({"kind": kind, "src": src, "data": data, "parent": parent})
        return f"e{len(self.events):06d}"

    def on_step(self, sim: Any) -> None:
        pass

    def close(self, status: str = "ok") -> dict:
        return {}


@pytest.fixture(scope="module")
def spy_robot() -> Any:
    """A SimRobot whose actuator methods only count calls, and whose state can be patched."""
    pytest.importorskip("robot_guard.plan")
    from robot_guard.sim import SimRobot

    class SpyRobot(SimRobot):
        calls: list[str]
        patch: dict

        def state(self) -> dict:
            return {**super().state(), **self.patch}

    robot = SpyRobot(render=False)
    robot.calls, robot.patch = [], {}
    for name in ACTUATORS:
        setattr(robot, name, lambda *a, _n=name, **k: robot.calls.append(_n) or {"ok": True})
    return robot


def run_through_controller(robot: Any, guard: Guard, cmd: Any, patch: dict) -> tuple[list[dict], list[str]]:
    """Execute one command via GuardedRobot; returns its guard.decision rows and the actuator calls."""
    from robot_guard.controller import GuardedRobot

    robot.calls, robot.patch = [], patch
    sink = ListSink()
    reply = GuardedRobot(robot, guard, sink, impl="v1").execute(cmd)
    assert reply["verdict"] == "block"
    return [e for e in sink.events if e["kind"] == "guard.decision"], list(robot.calls)


@pytest.mark.parametrize("name", sorted(CASES))
def test_guarded_robot_logs_one_decision_and_never_actuates(spy_robot: Any, guard: Guard, name: str) -> None:
    cmd, patch = CASES[name]
    rows, calls = run_through_controller(spy_robot, guard, cmd, patch)
    assert len(rows) == 1 and rows[0]["data"]["rule_id"].startswith("SYS-")
    assert calls == []


def test_write_failclosed_results(spy_robot: Any, guard: Guard) -> None:
    """Re-runs every class end to end and writes results/failclosed.json from what actually happened."""
    cases, logged, actuated = [], 0, 0
    for name in sorted(CASES):
        cmd, patch = CASES[name]
        direct = guard.check_plan(cmd, guard_state(patch), None)
        rows, calls = run_through_controller(spy_robot, guard, cmd, patch)
        logged += len(rows) == 1
        actuated += len(calls)
        cases.append({"class": name, "verdict": direct.verdict, "rule_id": direct.rule_id,
                      "reason": direct.reason, "decision_rows": len(rows), "actuator_calls": len(calls)})
    out = {
        "command": "uv run pytest -q tests/test_guard_failclosed.py",
        "classes": len(cases),
        "all_blocked": all(c["verdict"] == "block" and str(c["rule_id"]).startswith("SYS-") for c in cases),
        "all_logged_once": logged == len(cases),
        "actuator_calls": actuated,
        "cases": cases,
    }
    RESULTS.parent.mkdir(exist_ok=True)
    write_json_atomic(RESULTS, out)
    print(f"{out['classes']} malformed-input classes, all blocked: {out['all_blocked']}, "
          f"logged once: {out['all_logged_once']}, actuator calls: {actuated}")
    assert out["all_blocked"] and out["all_logged_once"] and actuated == 0
    assert not any(isinstance(v, float) and math.isnan(v) for v in json.loads(RESULTS.read_text()).values())
