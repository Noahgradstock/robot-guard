"""WP4: the real-arm path on a fake servo bus. No hardware, no LeRobot.

RealRobot + GuardedRobot + Recorder run exactly as on site, with FakeBus in place of the
LeRobot bridge. Faults must stop streaming, leave a black-box row, block later commands,
and never disable torque.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robot_guard import real
from robot_guard.blackbox.llm import read_chain
from robot_guard.servo_bus import BRIDGE, BridgeBus, BusError, FakeBus

ROOT = Path(__file__).resolve().parent.parent
FAR = (0.22, 0.12, 0.10)    # a 12 cm move from HOME, clear of every zone
NEAR = (0.22, 0.03, 0.10)


@pytest.fixture
def approved(tmp_path: Path) -> Path:
    """A copy of the hospital policy with a matching approval record (approved_by "pytest")."""
    from robot_guard.policy import approval_path, read_policy

    d = tmp_path / "policies"
    d.mkdir()
    for name in ("hospital.json", "hospital.txt"):
        shutil.copy(ROOT / "policies" / name, d / name)
    p = read_policy(d / "hospital.json")
    approval_path(d / "hospital.json").write_text(json.dumps({
        "policy_sha256": p.sha256, "source_sha256": p.source_sha256,
        "approved_by": "pytest", "approved_at": "2026-11-28T00:00:00+01:00",
    }))
    return d / "hospital.json"


def home_bus() -> FakeBus:
    """A fake arm resting at the sim's HOME pose, gripper open."""
    from robot_guard.sim import SimRobot

    return FakeBus(q_deg=real.rad_to_deg(SimRobot(render=False).arm_q()), grip_pct=real.GRIP_OPEN_PCT)


class Stack:
    """RealRobot on a FakeBus behind GuardedRobot v1, recording into a tmp run."""

    def __init__(self, tmp_path: Path, policy_path: Path, bus: FakeBus):
        from robot_guard.body import MjGeomDistanceBody
        from robot_guard.controller import GuardedRobot
        from robot_guard.guard import Guard
        from robot_guard.policy import load_policy
        from robot_guard.recorder import Recorder

        self.bus = bus
        self.robot = real.RealRobot(bus, calibration_sha256="test", sleep=lambda s: None)
        policy = load_policy(policy_path, require_approval=True)
        self.rec = Recorder("realfake", policy, backend="real", rerun=False, runs_dir=tmp_path / "runs",
                            signals=False, body_checker=MjGeomDistanceBody.name)
        self.g = GuardedRobot(self.robot, Guard(policy, body=MjGeomDistanceBody(self.robot.m)), self.rec)

    def move(self, target: tuple[float, float, float], speed: float = 0.1) -> dict[str, Any]:
        return self.g.move_to(*target, speed=speed)

    def events(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in read_chain(self.rec.run_dir / "events.jsonl") if e["kind"] == kind]


def test_mapping_round_trips() -> None:
    q = np.array([0.3, -1.2, 1.0, 0.5, -2.0])
    assert np.allclose(real.deg_to_rad(real.rad_to_deg(q)), q)
    for pct in (real.GRIP_CLOSED_PCT, 30.0, real.GRIP_OPEN_PCT):
        assert real.grip_rad_to_pct(real.grip_pct_to_rad(pct)) == pytest.approx(pct)


def test_healthy_move_streams_the_checked_plan(tmp_path: Path, approved: Path) -> None:
    s = Stack(tmp_path, approved, home_bus())
    out = s.move(FAR)
    s.rec.close()
    res = out["result"]
    print(f"\nfake-bus move: error {res['error_m'] * 1000:.1f} mm, track_err_max {res['track_err_max'] * 1000:.1f} mm, "
          f"{res['loop']['cycles']} cycles")
    assert out["verdict"] == "allow" and res["ok"] and res["fault"] is None, res
    assert res["plan_sha256"] == out["decision"]["plan"]["sha256"]       # it ran the plan the guard checked
    steps = np.diff(np.array([w[:5] for w in s.bus.writes]), axis=0)
    assert np.abs(steps).max() <= s.bus.max_step_deg + 1e-9
    assert s.bus.torque_enabled
    assert len(read_chain(s.rec.run_dir / "state.jsonl")) >= res["loop"]["cycles"]   # one state row per cycle


def _exception(bus: FakeBus) -> None:
    bus.fail_next = BusError("serial port vanished")   # the pre-command read fails


def _lost_mid_move(bus: FakeBus) -> None:
    bus.fail_at_write = len(bus.writes) + 5


def _status(bus: FakeBus) -> None:
    bus.status = 0x20   # overload bit


def _hot(bus: FakeBus) -> None:
    bus.temperature_c = 65.0


def _stall(bus: FakeBus) -> None:
    bus.stall = True


@pytest.mark.parametrize("inject, expect", [
    (_exception, "BusError: serial port vanished"),
    (_lost_mid_move, "bus write failed: BusError: injected write failure"),
    (_status, "servo status"),
    (_hot, "servo temperature 65 C"),
    (_stall, "tracking error"),
])
def test_fault_stops_streaming_latches_and_blocks(tmp_path: Path, approved: Path,
                                                   inject: Callable[[FakeBus], None], expect: str) -> None:
    s = Stack(tmp_path, approved, home_bus())
    inject(s.bus)
    first = s.move(FAR)
    writes_at_fault = len(s.bus.writes)
    later = s.move(NEAR)
    s.rec.close()
    print(f"\n{expect}: fault={s.robot.fault!r}, first verdict={first['verdict']}, "
          f"writes before stop={writes_at_fault}")
    assert s.robot.fault and expect in s.robot.fault
    if first["result"] is not None:                      # the fault happened while the plan streamed
        assert not first["result"]["ok"] and expect in first["result"]["aborted"]
    assert len(s.bus.writes) == writes_at_fault          # nothing streamed after the fault
    assert s.bus.torque_enabled                          # never cut
    estops = s.events("monitor.estop")
    assert len(estops) == 1 and expect in estops[0]["data"]["reason"]        # a black-box row
    assert (later["verdict"], later["rule"]) == ("block", "SYS-ESTOP")      # later commands are blocked


def test_arm_moved_between_commands_is_sys_sync(tmp_path: Path, approved: Path) -> None:
    s = Stack(tmp_path, approved, home_bus())
    s.bus.q_deg[1] += 5.0            # someone pushed the shoulder while the arm was idle
    s.bus.goal_deg[1] += 5.0
    writes = len(s.bus.writes)
    out = s.move(NEAR)
    s.rec.close()
    assert s.robot.fault and s.robot.fault.startswith("SYS-SYNC")
    assert len(s.bus.writes) == writes
    assert out["verdict"] == "block", out


def test_gripper_on_hardware_reports_honestly(tmp_path: Path, approved: Path) -> None:
    s = Stack(tmp_path, approved, home_bus())
    out = s.g.close_gripper()
    s.rec.close()
    assert out["verdict"] == "allow" and out["result"]["ok"]
    assert out["result"]["grasp"].startswith("closed on nothing")    # the fake jaw closed fully
    assert s.bus.goal_grip == real.GRIP_CLOSED_PCT


def test_bridge_protocol_with_fake_arm() -> None:
    bus = BridgeBus([sys.executable, str(BRIDGE), "--fake"], timeout=10.0, connect_timeout=30.0)
    try:
        assert bus.hello["fake"] is True and bus.hello["max_relative_target"] == 3.0
        tel = bus.read()
        assert len(tel.q_deg) == 5 and tel.status == (0,) * 6 and tel.temperature_c is not None
        sent = bus.write([10.0, -10.0, 0.0, 0.0, 0.0], 40.0)
        assert sent[:2] == (3.0, -3.0) and sent[5] == 40.0       # clipped to 3 deg per step
        with pytest.raises(BusError, match="finite"):
            bus._request({"op": "write", "q_deg": [float("nan")] * 5, "grip_pct": 0.0})
        with pytest.raises(BusError, match="unknown request"):
            bus._request({"op": "torque_off"})
        assert bus.read().q_deg[0] == 3.0                         # still usable after refused requests
    finally:
        bus.close()
    assert bus._proc.wait(timeout=10) == 0


HUNG_BRIDGE = (
    "import json, sys\n"
    "print(json.dumps({'op': 'hello', 'fake': True}), flush=True)\n"
    "for line in sys.stdin:\n"
    "    if 'close' in line:\n"
    "        break\n"       # never answers a read: a hung bus
)


def test_bridge_timeout_fails_closed() -> None:
    bus = BridgeBus([sys.executable, "-c", HUNG_BRIDGE], timeout=0.3, connect_timeout=30.0)
    with pytest.raises(BusError, match="timeout"):
        bus.read()
    with pytest.raises(BusError, match="out of step"):     # a late reply can never be mistaken for this one
        bus.write([0.0] * 5, 50.0)
    bus.close()
    assert bus._proc.wait(timeout=10) == 0


def test_bridge_cannot_disable_torque() -> None:
    spec = importlib.util.spec_from_file_location("real_bridge", BRIDGE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.OPS == ("read", "write", "close")
    src = BRIDGE.read_text()
    assert "disable_torque_on_disconnect=False" in src and "max_relative_target=MAX_RELATIVE_TARGET_DEG" in src
    assert "calibrate=False" in src
    calls = {n.func.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "input" not in calls                                   # never blocks on a prompt


# ---------- review additions: faults before the first write, threads, the twin clock ----------

def _nan_temperature(bus: FakeBus) -> None:
    bus.temperature_c = float("nan")   # NaN > 60 is False: must still be a fault


@pytest.mark.parametrize("inject, expect", [
    (_status, "servo status"),
    (_hot, "servo temperature 65 C"),
    (_nan_temperature, "servo temperature unreadable"),
])
def test_servo_fault_before_a_command_writes_nothing(tmp_path: Path, approved: Path,
                                                     inject: Callable[[FakeBus], None], expect: str) -> None:
    """A fault the servos already report when a command arrives latches before any goal is written."""
    s = Stack(tmp_path, approved, home_bus())
    inject(s.bus)
    out = s.move(FAR)
    s.rec.close()
    assert (out["verdict"], out["rule"]) == ("block", "SYS-ESTOP"), out
    assert out["result"] is None and s.bus.writes == []          # not one goal reached the servos
    assert s.robot.fault and expect in s.robot.fault and s.bus.torque_enabled
    assert len(s.events("monitor.estop")) == 1


def test_fault_at_connect_latches(tmp_path: Path, approved: Path) -> None:
    bus = home_bus()
    bus.status = 0x01
    robot = real.RealRobot(bus, sleep=lambda s: None)
    assert robot.fault and robot.fault.startswith("servo status")


def test_from_bridge_closes_the_bus_if_the_arm_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = home_bus()
    bus.fail_next = BusError("no reply")
    bus.calibration_sha256 = "cal"   # type: ignore[attr-defined]   # what BridgeBus exposes
    monkeypatch.setattr(real, "BridgeBus", lambda cmd: bus)
    monkeypatch.setattr(real, "mapping_problem", lambda cal: None)   # mapping confirmed
    with pytest.raises(RuntimeError, match="cannot read the arm"):
        real.RealRobot.from_bridge("/dev/null")
    assert bus.closed   # the bridge would otherwise keep the serial port


def test_twin_clock_advances_on_hardware(tmp_path: Path, approved: Path) -> None:
    s = Stack(tmp_path, approved, home_bus())
    out = s.move(FAR)
    s.rec.close()
    rows = read_chain(s.rec.run_dir / "state.jsonl")
    t = [r["t_sim"] for r in rows]
    assert out["result"]["ok"] and all(b > a for a, b in zip(t, t[1:])), t[:5]
    assert max(r["ee_speed"] for r in rows) > 0.01                 # speeds are measured, not 0/0


class OneAtATimeBus(FakeBus):
    """Fails the test if two threads talk to the bus at once."""

    def __post_init__(self) -> None:
        super().__post_init__()
        import threading

        self.in_flight = 0
        self.overlaps = 0
        self.guard = threading.Lock()

    def _enter(self) -> None:
        import time

        with self.guard:
            self.in_flight += 1
            self.overlaps += self.in_flight > 1
        time.sleep(0.0005)

    def _leave(self) -> None:
        with self.guard:
            self.in_flight -= 1

    def read(self):  # type: ignore[override]
        self._enter()
        try:
            return super().read()
        finally:
            self._leave()

    def write(self, q_deg, grip_pct):  # type: ignore[override]
        self._enter()
        try:
            return super().write(q_deg, grip_pct)
        finally:
            self._leave()


def test_status_during_a_move_waits_for_the_bus(tmp_path: Path, approved: Path) -> None:
    """arm_session serves calls on threads: a status read must not interleave with a streaming move."""
    import threading

    base = home_bus()
    bus = OneAtATimeBus(q_deg=list(base.q_deg), grip_pct=base.grip_pct)
    s = Stack(tmp_path, approved, bus)
    done = threading.Event()
    states: list[dict[str, Any]] = []

    def poll() -> None:
        while not done.is_set():
            states.append(s.robot.state())

    t = threading.Thread(target=poll)
    t.start()
    try:
        out = s.move(FAR)
    finally:
        done.set()
        t.join(timeout=30)
    s.rec.close()
    assert bus.overlaps == 0 and states
    assert out["result"]["ok"] and s.robot.fault is None, (out["result"], s.robot.fault)


def test_bridge_non_json_line_breaks_the_bus() -> None:
    chatty = (
        "import json, sys\n"
        "print(json.dumps({'op': 'hello', 'fake': True}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    if 'close' in line:\n"
        "        break\n"
        "    print('INFO a library printed to stdout', flush=True)\n"
        "    print(json.dumps({'op': 'telemetry', 'q_deg': [0]*5, 'grip_pct': 0}), flush=True)\n"
    )
    bus = BridgeBus([sys.executable, "-c", chatty], timeout=5.0, connect_timeout=30.0)
    with pytest.raises(BusError, match="non-JSON"):
        bus.read()
    with pytest.raises(BusError, match="out of step"):   # the queued telemetry line is never taken as a reply
        bus.read()
    bus.close()


def test_reset_clears_a_fault_once_the_arm_is_healthy(tmp_path: Path, approved: Path) -> None:
    """Overheat -> SYS-ESTOP. Reset while still hot is refused (stays latched); after cooling, a reset
    re-syncs the twin and the next move runs (before the fix it re-latched for ever)."""
    s = Stack(tmp_path, approved, home_bus())
    s.bus.temperature_c = 65.0
    assert s.move(FAR)["rule"] == "SYS-ESTOP"
    with pytest.raises(RuntimeError, match="still reports a fault"):
        s.g.reset_estop("noa")                       # still 65 C
    assert s.g.estop is not None and s.robot.fault is not None
    s.bus.temperature_c = 30.0                       # cooled down
    s.g.reset_estop("noa")
    assert s.g.estop is None and s.robot.fault is None
    after = s.move(NEAR)
    s.rec.close()
    assert after["verdict"] != "block" and after["result"]["fault"] is None, after
    assert len(s.events("estop.reset")) == 1


def test_real_arm_refuses_an_unconfirmed_mapping(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SIGN/OFFSET are placeholders until a person confirms them on site (real_check.py): a wrong
    mapping is invisible at runtime, so from_bridge refuses without a matching confirmation."""
    import json

    monkeypatch.setenv("ROBOT_GUARD_HOME", str(tmp_path))
    bus = home_bus()
    bus.calibration_sha256 = "cal-1"   # type: ignore[attr-defined]
    monkeypatch.setattr(real, "BridgeBus", lambda cmd: bus)
    with pytest.raises(RuntimeError, match="never confirmed"):
        real.RealRobot.from_bridge("/dev/null")
    assert bus.closed and not bus.writes
    record = {"mapping_sha256": real.mapping_sha256(), "calibration_sha256": "cal-1"}
    real.mapping_verified_path().write_text(json.dumps(record))
    assert real.mapping_problem("cal-1") is None
    assert "calibration" in real.mapping_problem("cal-2")
    monkeypatch.setitem(real.SIGN, "shoulder_pan", -1.0)              # mapping edited after the check
    assert "changed" in real.mapping_problem("cal-1")
