"""WP2 acceptance: GuardedRobot.

- a block never reaches the actuator;
- an exception in execution still writes ``cmd.exec ok:false``;
- 8 threads x move_to: each guard_input.ee equals the previous result's ee;
- a mid-move qpos disturbance of 0.3 rad aborts within 1 tick, latches the
  e-stop, and the next move_to gives SYS-ESTOP;
- stop() is never blocked.

Most tests use small fakes for the guard and the black box so they test the
controller alone; the ones marked ``v1`` use WP1's real guard.
"""

from __future__ import annotations

import importlib.util
import threading
from collections import Counter
from typing import Any

import mujoco
import pytest

from robot_guard.contracts import Decision, Hit
from robot_guard.controller import GuardedRobot, RealBackendError, decision_from_v0, legacy_guard
from robot_guard.legacy import guard_v0
from robot_guard.monitor import Monitor, keep_out_zones
from robot_guard.sim import SimRobot

HAS_WP1 = importlib.util.find_spec("robot_guard.policy") is not None
LEGACY_POLICY = guard_v0.Policy.load("policies/hospital.json")
SAFE = [(0.24, 0.05, 0.12), (0.28, 0.10, 0.10), (0.22, 0.12, 0.14), (0.30, 0.0, 0.12),
        (0.20, 0.05, 0.10), (0.26, -0.02, 0.15), (0.25, 0.15, 0.11), (0.21, 0.08, 0.13)]


class ListSink:
    """In-memory Sink: keeps every event, optionally calls a per-tick hook."""

    run_id = "test-controller"
    run_dir = None

    def __init__(self, hook=None) -> None:
        self.events: list[dict[str, Any]] = []
        self.hook = hook
        self._lock = threading.Lock()

    def event(self, kind: str, src: str, data: dict, *, parent: str | None = None) -> str:
        with self._lock:
            eid = f"e{len(self.events) + 1:06d}"
            self.events.append({"id": eid, "kind": kind, "src": src, "data": data, "parent": parent})
            return eid

    def on_step(self, sim) -> None:
        if self.hook is not None:
            self.hook(sim)

    def close(self, status: str = "ok") -> dict:
        return {}

    def kinds(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]


class FakeV1:
    """A v1-shaped guard with a fixed verdict that honours the e-stop like the real one."""

    def __init__(self, verdict: str = "allow", raises: bool = False) -> None:
        self.policy = LEGACY_POLICY
        self.verdict = verdict
        self.raises = raises
        self.calls = 0

    def validate(self, cmd, state) -> Hit | None:
        return None if cmd.get("op") in ("move_to", "open_gripper", "close_gripper", "stop") else \
            Hit("SYS-OP", "block", "unknown op")

    def check_plan(self, cmd, state, plan) -> Decision:
        self.calls += 1
        if self.raises:
            raise RuntimeError("boom")
        if state.get("estop"):
            return Decision("block", cmd, rule_id="SYS-ESTOP", reason="e-stop latched")
        hit = self.validate(cmd, state)
        if hit:
            return Decision("block", cmd, rule_id=hit.rule_id, reason=hit.reason, hits=(hit,))
        if self.verdict == "block":
            return Decision("block", cmd, rule_id="R1", reason="test block", hits=(Hit("R1", "block", "test"),))
        return Decision(self.verdict, cmd, speed_in=cmd.get("speed"), speed_out=cmd.get("speed"))


class SpySim(SimRobot):
    """SimRobot that counts actuator calls and can be told to fail."""

    def __init__(self, fail: bool = False) -> None:
        super().__init__(render=False)
        self.calls: Counter[str] = Counter()
        self.fail = fail

    def _spy(self, name: str) -> None:
        self.calls[name] += 1
        if self.fail:
            raise RuntimeError(f"{name} exploded")

    def execute_plan(self, plan, abort=None):
        self._spy("execute_plan")
        return super().execute_plan(plan, abort)

    def move_to_v0(self, target, speed=0.1):
        self._spy("move_to_v0")
        return super().move_to_v0(target, speed)

    def open_gripper(self):
        self._spy("open_gripper")
        return super().open_gripper()

    def close_gripper(self):
        self._spy("close_gripper")
        return super().close_gripper()


def _v1_guard(sim):
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.guard import Guard
    from robot_guard.policy import load_policy

    return Guard(load_policy("policies/hospital.json", require_approval=False), body=MjGeomDistanceBody(sim.m))


# ---------- blocks and failures ----------

@pytest.mark.parametrize("cmd", [
    {"op": "move_to", "target": [0.25, 0.0, 0.12], "speed": 0.1},
    {"op": "open_gripper"},
    {"op": "close_gripper"},
])
def test_block_never_reaches_actuator(cmd):
    sim, sink = SpySim(), ListSink()
    robot = GuardedRobot(sim, FakeV1("block"), sink)
    out = robot.execute(cmd)
    assert out["verdict"] == "block" and out["result"] is None
    assert sum(sim.calls.values()) == 0
    assert len(sink.kinds("guard.decision")) == 1 and not sink.kinds("cmd.exec")


def test_guard_exception_is_a_sys_err_block():
    sim, sink = SpySim(), ListSink()
    robot = GuardedRobot(sim, FakeV1(raises=True), sink)
    out = robot.execute({"op": "move_to", "target": [0.25, 0.0, 0.12], "speed": 0.1})
    assert (out["verdict"], out["rule"]) == ("block", "SYS-ERR")
    assert sum(sim.calls.values()) == 0


@pytest.mark.parametrize("cmd", [
    {"op": "move_to", "target": [0.25, 0.0, 0.12], "speed": 0.1},
    {"op": "close_gripper"},
])
def test_execution_exception_still_writes_cmd_exec(cmd):
    sim, sink = SpySim(fail=True), ListSink()
    robot = GuardedRobot(sim, FakeV1(), sink)
    out = robot.execute(cmd)
    assert out["verdict"] == "allow"
    (ex,) = sink.kinds("cmd.exec")
    assert ex["data"]["result"]["ok"] is False and "exploded" in ex["data"]["result"]["error"]
    assert ex["data"]["request"] == out["request_id"]
    assert [e["data"]["where"] for e in sink.kinds("error")] == ["execute"]


def test_event_order_and_links():
    sim, sink = SimRobot(render=False), ListSink()
    robot = GuardedRobot(sim, FakeV1(), sink)
    out = robot.execute({"op": "move_to", "target": [0.25, 0.05, 0.12], "speed": 0.1}, parent="e000007")
    assert [e["kind"] for e in sink.events] == ["cmd.request", "guard.decision", "cmd.exec"]
    req, dec, ex = sink.events
    assert req["src"] == "mcp" and req["data"]["from"] == "e000007"
    assert set(req["data"]["guard_input"]) == {"ee", "q", "gripper_q", "gripper", "holding", "estop"}
    assert dec["data"]["request"] == ex["data"]["request"] == out["request_id"] == req["id"]
    assert dec["data"]["latency_us"] >= 0 and dec["data"]["enforced"] is True
    assert ex["data"]["tick_end"] > ex["data"]["tick_start"]
    assert out["result"]["ok"] and len(out["result"]["plan_sha256"]) == 64


# ---------- concurrency ----------

def test_eight_threads_see_consistent_state():
    sim, sink = SimRobot(render=False), ListSink()
    robot = GuardedRobot(sim, FakeV1(), sink)
    threads = [threading.Thread(target=robot.move_to, args=(*t, 0.2)) for t in SAFE]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    kinds = [e["kind"] for e in sink.events]
    assert kinds == ["cmd.request", "guard.decision", "cmd.exec"] * len(SAFE), "commands interleaved"
    requests, execs = sink.kinds("cmd.request"), sink.kinds("cmd.exec")
    for prev_exec, nxt in zip(execs, requests[1:]):
        assert nxt["data"]["guard_input"]["ee"] == prev_exec["data"]["result"]["ee"]


# ---------- e-stop ----------

def _disturbing_sink(at_tick: dict) -> ListSink:
    """A sink whose tick hook kicks shoulder_pan by 0.3 rad once, 10 ticks into the next move."""

    def hook(sim):
        if at_tick.get("arm") is not None and sim.tick == at_tick["arm"]:
            sim.d.qpos[sim.arm_qadr[0]] += 0.3
            mujoco.mj_forward(sim.m, sim.d)
            at_tick["done"] = sim.tick
    return ListSink(hook)


@pytest.mark.parametrize("use_wp1", [False, pytest.param(True, marks=pytest.mark.skipif(not HAS_WP1, reason="WP1"))])
def test_disturbance_aborts_latches_and_blocks(use_wp1):
    sim = SimRobot(render=False)
    marks: dict = {}
    sink = _disturbing_sink(marks)
    guard = _v1_guard(sim) if use_wp1 else FakeV1()
    robot = GuardedRobot(sim, guard, sink)
    marks["arm"] = sim.tick + 10
    out = robot.move_to(0.25, 0.10, 0.12, 0.1)
    assert out["result"]["aborted"] and out["result"]["ok"] is False
    assert robot.estop is not None and robot.estop["tick"] - marks["done"] <= 1
    (es,) = sink.kinds("monitor.estop")
    assert es["data"]["deviation_m"] > 0.015 and es["data"]["during"] == out["request_id"]
    print(f"\ndisturbance at tick {marks['done']}, e-stop latched at tick {robot.estop['tick']}: "
          f"{es['data']['reason']}")
    nxt = robot.move_to(0.25, 0.05, 0.12, 0.1)
    assert (nxt["verdict"], nxt["rule"]) == ("block", "SYS-ESTOP") and nxt["result"] is None
    robot.reset_estop("noa")
    assert robot.estop is None and sink.kinds("estop.reset")[0]["data"] == {"by": "noa"}
    assert robot.move_to(0.25, 0.05, 0.12, 0.1)["verdict"] != "block"


def test_v0_and_off_also_refuse_while_latched():
    for impl in ("v0", "off"):
        sim, sink = SpySim(), ListSink()
        robot = GuardedRobot(sim, guard_v0.Guard(LEGACY_POLICY), sink, impl=impl, execute="legacy")
        robot.stop()
        out = robot.move_to(0.25, 0.05, 0.12, 0.1)
        assert sim.calls["move_to_v0"] == 0, impl
        if impl == "v0":
            assert out["rule"] == "SYS-ESTOP"
        else:  # guard off: the controller interlock still refuses to actuate
            assert out["result"]["ok"] is False and "e-stop latched" in out["result"]["error"]


def test_reset_estop_needs_a_name():
    robot = GuardedRobot(SimRobot(render=False), FakeV1(), ListSink())
    with pytest.raises(ValueError):
        robot.reset_estop("  ")


# ---------- stop ----------

def test_stop_is_never_blocked():
    sim, sink = SpySim(), ListSink()
    robot = GuardedRobot(sim, FakeV1("block"), sink)
    for _ in range(2):  # also while already latched
        out = robot.stop()
        assert out["verdict"] == "allow" and out["result"]["ok"]
    assert robot.estop["by"] == "stop"
    assert len(sink.kinds("monitor.estop")) == 2 and len(sink.kinds("cmd.exec")) == 2
    assert not sink.kinds("guard.decision")
    assert robot.execute({"op": "stop"})["verdict"] == "allow"


def test_stop_from_another_thread_aborts_a_running_move():
    sim = SimRobot(render=False)
    started = threading.Event()
    sink = ListSink(lambda s: started.set())
    robot = GuardedRobot(sim, FakeV1(), sink)
    result: dict = {}
    th = threading.Thread(target=lambda: result.update(robot.move_to(0.30, -0.10, 0.12, 0.02)))
    th.start()
    started.wait(5)
    robot.stop()
    th.join(10)
    assert result["result"]["aborted"] == "stop requested"
    assert robot.estop is not None


class RaisingMonitor(Monitor):
    def tick(self, sim, plan, i):
        raise RuntimeError("geometry backend gone")


def test_monitor_exception_latches_and_aborts():
    """A monitor that cannot check is a fault, not a silent pass."""
    sim, sink = SimRobot(render=False), ListSink()
    robot = GuardedRobot(sim, FakeV1(), sink, monitor=RaisingMonitor())
    out = robot.move_to(0.25, 0.10, 0.12, 0.1)
    assert out["result"]["aborted"].startswith("monitor error: RuntimeError")
    assert robot.estop is not None and robot.estop["by"] == "monitor"
    assert robot.move_to(0.25, 0.05, 0.12, 0.1)["rule"] == "SYS-ESTOP"


def test_black_box_failure_mid_move_latches():
    """If the sink raises after the arm started moving, the e-stop is latched before anything else."""
    sim = SimRobot(render=False)
    calls = {"n": 0}

    def hook(s):
        calls["n"] += 1
        if calls["n"] == 5:
            raise OSError("disk full")
    sink = ListSink(hook)
    robot = GuardedRobot(sim, FakeV1(), sink)
    out = robot.move_to(0.25, 0.10, 0.12, 0.1)
    assert out["result"]["ok"] is False and "disk full" in out["result"]["error"]
    assert robot.estop is not None and robot.estop["reason"].startswith("execution error mid-command")
    assert len(sink.kinds("cmd.exec")) == 1 and len(sink.kinds("monitor.estop")) == 1
    assert robot.move_to(0.25, 0.05, 0.12, 0.1)["rule"] == "SYS-ESTOP"


@pytest.mark.parametrize("impl", ["v1", "v0", "off"])
def test_command_queued_behind_stop_never_actuates(impl):
    """stop() sets its flag before it waits for the lock: a command that gets the lock first is refused."""
    sim, sink = SpySim(), ListSink()
    guard = FakeV1() if impl == "v1" else guard_v0.Guard(LEGACY_POLICY)
    robot = GuardedRobot(sim, guard, sink, impl=impl, execute="plan" if impl == "v1" else "legacy")
    robot._stop_flag.set()  # the state stop() is in while it waits for the lock
    for out in (robot.open_gripper(), robot.move_to(0.25, 0.05, 0.12, 0.1)):
        assert sink.kinds("cmd.request")[-1]["data"]["guard_input"]["estop"] is True
        assert out["rule"] == "SYS-ESTOP" or "e-stop latched" in out["result"]["error"]
    assert sum(sim.calls.values()) == 0


def test_array_valued_op_is_logged_and_blocked():
    import numpy as np

    sim, sink = SpySim(), ListSink()
    robot = GuardedRobot(sim, FakeV1(), sink)
    out = robot.execute({"op": np.array(["stop", "move_to"]), "target": [0.25, 0.0, 0.12]})
    assert out["verdict"] == "block" and sum(sim.calls.values()) == 0
    assert len(sink.kinds("guard.decision")) == 1


def test_guard_off_absurd_target_fails_fast_without_motion():
    sim, sink = SpySim(), ListSink()
    robot = GuardedRobot(sim, guard_v0.Guard(LEGACY_POLICY), sink, impl="off", execute="plan")
    tick = sim.tick
    out = robot.move_to(1e6, 0.0, 0.1, 0.1)
    assert out["result"]["ok"] is False and sim.tick == tick and sim.calls["execute_plan"] == 0
    assert robot.estop is None, "nothing moved, so nothing to latch"


def test_monitor_checks_regions_without_zone_geom_with_the_tip():
    sim = SimRobot(render=False)
    from robot_guard.plan import plan_command

    plan = plan_command(sim.m, sim.guard_input(), {"op": "move_to", "target": [0.25, 0.05, 0.12], "speed": 0.1})
    assert Monitor(zones={"table": 0.0}).tick(sim, plan, 0) is None  # tip is above the table
    assert Monitor(zones={"table": 0.5}).tick(sim, plan, 0).startswith("zone: tip")
    assert "no geometry" in Monitor(zones={"moon": 0.0}).tick(sim, plan, 0)


# ---------- shadows, v0 and construction ----------

@pytest.mark.skipif(not HAS_WP1, reason="WP1 guard not built")
def test_v0_enforced_with_v1_shadow():
    sim, sink = SimRobot(render=False), ListSink()
    robot = GuardedRobot(sim, _v1_guard(sim), sink, impl="v0", shadows=("v1",), execute="legacy")
    out = robot.move_to(0.25, 0.05, 0.12, 0.1)
    decs = sink.kinds("guard.decision")
    assert [(d["data"]["impl"], d["data"]["enforced"]) for d in decs] == [("v0", True), ("v1", False)]
    assert out["decision"]["impl"] == "v0" and out["result"]["ok"]
    assert "plan_sha256" not in out["result"], "v0 must run the legacy executor"


def test_decision_from_v0_modify():
    g = legacy_guard(LEGACY_POLICY)
    cmd = {"op": "move_to", "target": [0.25, 0.05, 0.12], "speed": 0.6}
    dec = decision_from_v0(g.check(cmd, {"ee": [0.22, 0.0, 0.10], "holding": None}), cmd,
                           enforced=True, policy_sha256="x")
    assert (dec.verdict, dec.rule_id, dec.speed_in, dec.speed_out) == ("modify", "R6", 0.6, 0.2)
    assert dec.command == cmd and dec.hits[0].kind == "modify"


def test_real_backend_refuses_v0_and_shadows():
    sim = SimRobot(render=False)
    sim.backend = "real"
    for kwargs in ({"impl": "v0"}, {"impl": "off"}, {"shadows": ("v0",)}, {"execute": "legacy"},
                   {"monitor": False}):
        with pytest.raises(RealBackendError):
            GuardedRobot(sim, FakeV1(), ListSink(), **kwargs)


def test_bad_construction():
    sim = SimRobot(render=False)
    with pytest.raises(ValueError):
        GuardedRobot(sim, FakeV1(), ListSink(), impl="v2")
    with pytest.raises(ValueError):
        GuardedRobot(sim, FakeV1(), ListSink(), shadows=("v1",))  # same as impl
    with pytest.raises(ValueError):
        GuardedRobot(sim, guard_v0.Guard(LEGACY_POLICY), ListSink(), impl="v1")  # no v1 guard


def test_keep_out_zones_from_policies(policy_path):
    assert keep_out_zones(LEGACY_POLICY) == {"person": 0.02}
    if HAS_WP1:
        from robot_guard.policy import load_policy

        assert keep_out_zones(load_policy(policy_path, require_approval=False)) == {"person": 0.02}


def test_monitor_flags_track_error():
    sim = SimRobot(render=False)
    from robot_guard.plan import plan_command

    plan = plan_command(sim.m, sim.guard_input(), {"op": "move_to", "target": [0.25, 0.05, 0.12], "speed": 0.1})
    mon = Monitor(zones={"person": 0.02})
    assert mon.tick(sim, plan, 0) is None
    sim.d.qpos[sim.arm_qadr[0]] += 0.3
    mujoco.mj_forward(sim.m, sim.d)
    assert mon.tick(sim, plan, 1).startswith("track:")
    assert mon.last is not None and mon.last.deviation_m > 0.015
