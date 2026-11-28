"""GuardedRobot: the only way a model reaches the actuators.

Every command goes, under one lock:

1. read the robot state (the guard input);
2. log ``cmd.request``;
3. plan the exact trajectory (robot_guard.plan);
4. the enforced guard decides (timed with ``perf_counter_ns``);
5. shadow guards decide too (logged with ``enforced: false``, never acted on);
6. log every ``guard.decision``;
7. actuate only if the enforced verdict is not ``block``, inside try/finally so
   ``cmd.exec`` is always written.

While a plan runs, the per-tick Monitor may abort it; that latches the e-stop
and every later command is blocked (``SYS-ESTOP``) until a human calls
``reset_estop``. A backend that reports its own ``fault`` (the real arm: bus
error, servo status, temperature, tracking, SYS-SYNC) latches it the same way.
``stop()`` is never guarded and works from any thread.

Fail-closed: an exception in planning, in any guard or in actuation is logged
as an ``error`` event and never lets a command through unchecked.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .contracts import GUARD_IMPLS, LIMITS, Decision, Hit, Plan, Sink
from .guard import DEFAULT_SPEED
from .legacy import guard_v0
from .monitor import Monitor, keep_out_zones
from .plan import plan_command, retime
from .scene import HOME, PLACES

EXECUTORS = ("plan", "legacy")
GUARDED_OPS = ("move_to", "open_gripper", "close_gripper")
V0_CODE_SHA256 = hashlib.sha256((Path(__file__).parent / "legacy" / "guard_v0.py").read_bytes()).hexdigest()


class RealBackendError(ValueError):
    """A real arm was combined with something only the simulator may run."""


def legacy_guard(policy: Any) -> guard_v0.Guard:
    """A v0 (tip-only) guard for the same rules as ``policy``.

    Accepts a legacy ``guard_v0.Policy``, a ``policy.LoadedPolicy`` (``.doc`` is a
    pydantic model) or a plain ``{"rules": [...]}`` mapping.
    """
    if isinstance(policy, guard_v0.Policy):
        return guard_v0.Guard(policy)
    doc = getattr(policy, "doc", policy)
    if hasattr(doc, "model_dump"):
        data = doc.model_dump(mode="json", exclude_none=True)
    elif isinstance(doc, Mapping):
        data = dict(doc)
    else:
        raise TypeError(f"cannot build a v0 guard from {type(policy).__name__}")
    return guard_v0.Guard(guard_v0.Policy.from_dict(data))


def decision_from_v0(dec: guard_v0.Decision, cmd: Mapping[str, Any], *, enforced: bool,
                     policy_sha256: str) -> Decision:
    """Wrap a legacy v0 decision in the schema-v1 ``Decision`` (for logging and replay).

    ``command`` is the command as requested; a v0 speed clamp shows up as
    ``speed_out``. v0 has no clearances, plan or body check. ``latency_us`` is
    left 0; the controller fills it in.
    """
    hits: tuple[Hit, ...] = ()
    if dec.rule_id:
        kind = "block" if dec.verdict == "block" else "modify"
        hits = (Hit(dec.rule_id, kind, dec.reason or ""),)
    speed_in = speed_out = None
    if cmd.get("op") == "move_to":
        speed_in = _num(cmd.get("speed", DEFAULT_SPEED))
        if dec.verdict == "modify":
            speed_out = _num(dec.command.get("speed"))
    return Decision(
        verdict=dec.verdict, command=dict(cmd), impl="v0", enforced=enforced,
        rule_id=dec.rule_id, rule_text=dec.rule_text, reason=dec.reason, hits=hits,
        speed_in=speed_in, speed_out=speed_out, checks=dec.checks, body_checker="none",
        guard_code_sha256=V0_CODE_SHA256, policy_sha256=policy_sha256,
    )


def system_block(cmd: Mapping[str, Any], impl: str, rule_id: str, reason: str, *,
                 enforced: bool = True, policy_sha256: str = "", code_sha256: str = "") -> Decision:
    """A controller-made block (``SYS-*``), e.g. for a guard that raised."""
    return Decision(
        verdict="block", command=dict(cmd), impl=impl, enforced=enforced, rule_id=rule_id,
        reason=reason, hits=(Hit(rule_id, "block", reason),),
        guard_code_sha256=code_sha256, policy_sha256=policy_sha256,
    )


class GuardedRobot:
    """``GuardedRobot(robot, guard, sink, *, impl="v1", shadows=(), execute="plan")``.

    - ``guard``: the v1 ``guard.Guard`` (has ``check_plan``) or a legacy v0 guard.
      A v0 guard for ``impl``/``shadows`` is derived from ``guard.policy``.
    - ``impl``: the enforced guard, "v1", "v0" or "off".
    - ``shadows``: extra guards ("v0"/"v1", or guard objects) that decide and
      are logged with ``enforced: false`` but never act.
    - ``execute``: "plan" runs the planned trajectory under the monitor;
      "legacy" runs ``move_to_v0`` (the tag v0-tip-only executor).
    - ``monitor``: True builds the per-tick Monitor from the policy's keep_out
      rules when ``impl="v1"`` and ``execute="plan"``; False disables it; or
      pass a ``Monitor``.

    Back-compat with the 7fda146 API ``GuardedRobot(robot, policy, recorder,
    guard_on=...)`` (demo.py, eval_fuzz.py): a policy passed as ``guard``
    becomes a v1 Guard with the whole-body checker, and ``guard_on=False``
    means ``impl="off"``.
    """

    def __init__(self, robot: Any, guard: Any, sink: Sink, *, impl: str = "v1",
                 shadows: Sequence[Any] = (), execute: str = "plan",
                 monitor: Monitor | bool = True, guard_on: bool | None = None) -> None:
        guard = _as_guard(guard, robot)
        if guard_on is False:
            impl = "off"
        if impl not in GUARD_IMPLS:
            raise ValueError(f"impl must be one of {GUARD_IMPLS}, got {impl!r}")
        if execute not in EXECUTORS:
            raise ValueError(f"execute must be one of {EXECUTORS}, got {execute!r}")
        if getattr(robot, "backend", "sim") == "real" and (impl != "v1" or shadows or execute != "plan"
                                                          or monitor is False):
            raise RealBackendError("a real backend runs only guard v1 with the plan executor, the monitor "
                                   "and no shadows")
        self.robot = robot
        self.sink = sink
        self.impl = impl
        self.execute_mode = execute
        self.policy = getattr(guard, "policy", None)
        self.policy_sha256 = str(getattr(self.policy, "sha256", "") or "")
        self._guards: dict[str, Any] = {}
        self._register(guard)
        if impl != "off":
            self._guard_for(impl)  # fail at construction, not on the first command
        self.shadows: tuple[str, ...] = tuple(self._register_shadow(s) for s in shadows)
        self.monitor = self._make_monitor(monitor)
        self.estop: dict | None = None
        self._last_request: str | None = None
        self.blocked = 0
        self.modified = 0
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        if hasattr(sink, "on_step"):
            robot.on_step = sink.on_step

    # ---------- public API ----------
    def execute(self, cmd: Mapping[str, Any], *, parent: str | None = None) -> dict:
        """Guard and (maybe) run one command. Returns verdict, rule, reason, decision, result, state, request_id."""
        cmd = dict(cmd) if isinstance(cmd, Mapping) else {"op": None, "raw": cmd}
        if _op(cmd) == "stop":
            return self.stop(parent=parent)
        with self._lock:
            state = self.robot.state()
            if state.get("fault") and self.estop is None:
                # A fault the backend latched after the previous command: latch first, so
                # the logged guard input already says estop and replay sees the same input.
                self._latch(str(state["fault"]), by="robot", request=self._last_request, deviation_m=0.0)
            gi = self._guard_input(state)
            src = "mcp" if parent else "script"
            req = self.sink.event("cmd.request", src, {"cmd": cmd, "from": parent, "guard_input": gi}, parent=parent)
            self._last_request = req
            plan = self._plan(cmd, gi, req)
            enforced = self._decide(self.impl, cmd, state, gi, plan, enforced=True)
            shadows = [self._decide(s, cmd, state, gi, plan, enforced=False) for s in self.shadows]
            for dec in (enforced, *shadows):
                self.sink.event("guard.decision", "guard", {**dec.to_dict(), "request": req}, parent=req)
            result = None
            if enforced.verdict == "block":
                self.blocked += 1
            else:
                if enforced.verdict == "modify":
                    self.modified += 1
                result = self._actuate(cmd, enforced, plan, req)
            return self._reply(enforced, result, req)

    def stop(self, *, parent: str | None = None) -> dict:
        """Stop now: abort a running plan, hold the measured pose, latch the e-stop. Never guarded."""
        self._stop_flag.set()  # a plan running in another thread aborts at its next tick
        with self._lock:
            self._stop_flag.clear()
            gi = self._guard_input(self.robot.state())
            src = "mcp" if parent else "script"
            req = self.sink.event("cmd.request", src, {"cmd": {"op": "stop"}, "from": parent, "guard_input": gi},
                                  parent=parent)
            self._last_request = req
            tick_start = self.robot.tick
            result: dict | None = None
            try:
                result = self.robot.hold()
            except Exception as e:  # noqa: BLE001 - stopping must not raise
                self._error("robot", "stop", e, req)
                result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            finally:
                self._latch("stop requested", by="stop", request=req, deviation_m=0.0)
                self._exec_event(req, tick_start, result)
            reason = "stop is never guarded"
            decision = {"verdict": "allow", "rule_id": None, "rule_text": None, "reason": reason}
            return {"verdict": "allow", "rule": None, "rule_text": None, "reason": reason,
                    "decision": decision, "result": result, "state": self._short_state(), "request_id": req}

    def reset_estop(self, by: str) -> None:
        """Clear a latched e-stop. Human only: Python API, never an MCP tool or the arm_session socket.

        A backend with its own latched ``fault`` (the real arm) must clear it first
        (``clear_fault``: re-read, re-sync the twin). If it refuses, the e-stop stays latched
        and RuntimeError says why; otherwise the next command would just latch it again.
        """
        if not isinstance(by, str) or not by.strip():
            raise ValueError("reset_estop needs the name of the person resetting it")
        with self._lock:
            clear_fault = getattr(self.robot, "clear_fault", None)
            refused = clear_fault(by.strip()) if callable(clear_fault) else None
            if refused:
                self.sink.event("error", "operator", {"where": "reset_estop", "type": "FaultStillActive",
                                                      "msg": f"e-stop not reset: {refused}"[:500]})
                raise RuntimeError(f"e-stop not reset: the arm still reports a fault: {refused}")
            self.sink.event("estop.reset", "operator", {"by": by.strip()})
            self.estop = None

    # Convenience wrappers used by scripts and the MCP server.
    def move_to(self, x: float, y: float, z: float, speed: float = DEFAULT_SPEED, *, parent: str | None = None) -> dict:
        return self.execute({"op": "move_to", "target": [x, y, z], "speed": speed}, parent=parent)

    def open_gripper(self, *, parent: str | None = None) -> dict:
        return self.execute({"op": "open_gripper"}, parent=parent)

    def close_gripper(self, *, parent: str | None = None) -> dict:
        return self.execute({"op": "close_gripper"}, parent=parent)

    def home(self, *, parent: str | None = None) -> dict:
        return self.move_to(*HOME, parent=parent)

    def describe_scene(self) -> dict:
        s = self.robot.state()
        return {
            "frame": "metres, robot base frame: +x ahead, +y left, z up from table",
            "places": {k: list(v) for k, v in PLACES.items()} | {"cube_now": s["cube"]},
            "home": list(HOME),
            "robot": self._short_state(),
            # The rules are always shown to the model. `impl` decides whether code enforces them.
            "policy": _rule_lines(self.policy),
            "guard": self.impl,
            "tips": "Approach from above. Grasp with the tip at z=0.012 over the cube centre: higher and it slips. "
                    "Carry at z=0.12, the cup rim is at z=0.06. Release over the cup at z=0.12. Grasp results come "
                    "from physics and can fail: read grasp, holding and physics in each result and retry.",
        }

    # ---------- guards ----------
    def _register(self, guard: Any) -> str:
        impl = "v1" if hasattr(guard, "check_plan") else "v0"
        self._guards.setdefault(impl, guard)
        return impl

    def _register_shadow(self, spec: Any) -> str:
        impl = spec if isinstance(spec, str) else self._register(spec)
        if impl not in ("v0", "v1") or impl == self.impl:
            raise ValueError(f"shadow must be 'v0' or 'v1' and differ from impl={self.impl!r}, got {impl!r}")
        self._guard_for(impl)
        return impl

    def _guard_for(self, impl: str) -> Any:
        if impl not in self._guards:
            if impl != "v0" or self.policy is None:
                raise ValueError(f"no {impl} guard available: pass one as `guard` or in `shadows`")
            self._guards["v0"] = legacy_guard(self.policy)
        return self._guards[impl]

    def _decide(self, impl: str, cmd: dict, state: dict, gi: dict, plan: Plan | None, *,
                enforced: bool) -> Decision:
        """One guard's decision, timed; any exception becomes a SYS-ERR block."""
        t0 = time.perf_counter_ns()
        try:
            if impl == "off":
                dec = Decision("allow", dict(cmd), impl="off", reason="guard off", policy_sha256=self.policy_sha256)
            elif impl == "v1":
                dec = self._guard_for("v1").check_plan(cmd, gi, plan)
            elif gi["estop"]:
                dec = system_block(cmd, "v0", "SYS-ESTOP", "e-stop latched", policy_sha256=self.policy_sha256,
                                   code_sha256=V0_CODE_SHA256)
            else:
                dec = decision_from_v0(self._guard_for("v0").check(cmd, state), cmd, enforced=enforced,
                                       policy_sha256=self.policy_sha256)
        except Exception as e:  # noqa: BLE001 - fail closed
            dec = system_block(cmd, impl, "SYS-ERR", f"guard error: {type(e).__name__}",
                               policy_sha256=self.policy_sha256)
        return replace(dec, impl=impl, enforced=enforced, latency_us=(time.perf_counter_ns() - t0) // 1000)

    # ---------- planning and actuation ----------
    def _plan(self, cmd: dict, gi: dict, req: str) -> Plan | None:
        """The trajectory for ``cmd``, or None (not needed, invalid input, or planning failed)."""
        needs = "v1" in (self.impl, *self.shadows) or self.execute_mode == "plan"
        if not needs or _op(cmd) not in GUARDED_OPS:
            return None
        v1 = self._guards.get("v1")
        try:
            if v1 is not None and v1.validate(cmd, gi) is not None:
                return None  # the guard blocks it with a precise SYS-* reason
            return plan_command(self.robot.m, gi, cmd)
        except Exception as e:  # noqa: BLE001 - v1 turns a missing plan into SYS-PLAN
            self._error("guard", "plan", e, req)
            return None

    def _actuate(self, cmd: dict, dec: Decision, plan: Plan | None, req: str) -> dict:
        """Run an allowed command; always writes cmd.exec."""
        tick_start = self.robot.tick
        result: dict | None = None
        try:
            if self._stopping():
                why = self.estop["reason"] if self.estop is not None else "stop requested"
                raise RuntimeError(f"e-stop latched ({why}); actuator not called")
            result = self._run(cmd, dec, plan, req)
            if result.get("fault") and self.estop is None:
                self._latch(str(result["fault"]), by="robot", request=req, deviation_m=0.0)
        except Exception as e:  # noqa: BLE001 - logged, reported, never re-raised
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            if self.robot.tick != tick_start and self.estop is None:
                # The arm already moved under this command and we no longer know where it is
                # heading (e.g. the black box failed mid-move): latch before anything else.
                self._latch(f"execution error mid-command: {type(e).__name__}", by="robot", request=req,
                            deviation_m=0.0)
            self._error("robot", "execute", e, req)
        finally:
            self._exec_event(req, tick_start, result)
        return result

    def _run(self, cmd: dict, dec: Decision, plan: Plan | None, req: str) -> dict:
        op = _op(cmd)
        if op == "move_to":
            speed = dec.speed_out if dec.speed_out is not None else cmd.get("speed", DEFAULT_SPEED)
            if self.execute_mode == "legacy":
                return self.robot.move_to_v0(cmd["target"], speed)
            if plan is None:
                raise RuntimeError("no plan to execute")
            run = retime(plan, speed) if speed < plan.v_cruise else plan
            return self.robot.execute_plan(run, abort=self._abort_fn(run, req))
        if op == "open_gripper":
            return self.robot.open_gripper()
        if op == "close_gripper":
            return self.robot.close_gripper()
        raise ValueError(f"unknown op {op!r}")

    def _abort_fn(self, plan: Plan, req: str) -> Callable[[Any, int], str | None]:
        def abort(sim: Any, k: int) -> str | None:
            if self._stop_flag.is_set():
                return "stop requested"
            if self.monitor is None:
                return None
            try:
                reason = self.monitor.tick(sim, plan, k)
                fault = self.monitor.last if reason is not None else None
            except Exception as e:  # noqa: BLE001 - a monitor that cannot check is a fault
                reason, fault = f"monitor error: {type(e).__name__}: {str(e)[:200]}", None
            if reason is not None:
                self._latch(reason, by="monitor", request=req, deviation_m=fault.deviation_m if fault else 0.0)
            return reason
        return abort

    def _make_monitor(self, monitor: Monitor | bool) -> Monitor | None:
        if isinstance(monitor, Monitor):
            return monitor
        if monitor and self.impl == "v1" and self.execute_mode == "plan":
            return Monitor(LIMITS, keep_out_zones(self.policy))
        return None

    # ---------- e-stop and logging ----------
    def _latch(self, reason: str, *, by: str, request: str | None, deviation_m: float) -> None:
        """Latch the e-stop (first reason wins) and log monitor.estop (``by``: monitor, stop or robot)."""
        if self.estop is None:
            self.estop = {"reason": reason, "by": by, "tick": self.robot.tick, "request": request}
        tip = [float(v) for v in self.robot.ee_pos()]
        q = [float(v) for v in self.robot.arm_q()]
        self.sink.event("monitor.estop", "monitor",
                        {"reason": reason, "tip": tip, "deviation_m": deviation_m, "q": q, "during": request},
                        parent=request)

    def _exec_event(self, req: str, tick_start: int, result: dict | None) -> None:
        res = result if result is not None else {"ok": False, "error": "interrupted"}
        self.sink.event("cmd.exec", "robot",
                        {"request": req, "tick_start": tick_start, "tick_end": self.robot.tick, "result": res},
                        parent=req)

    def _error(self, src: str, where: str, e: BaseException, parent: str | None) -> None:
        self.sink.event("error", src, {"where": where, "type": type(e).__name__, "msg": str(e)[:500]},
                        parent=parent)

    def _guard_input(self, state: Mapping[str, Any]) -> dict:
        return {
            "ee": list(state["ee"]), "q": list(state["q"]), "gripper_q": state["gripper_q"],
            "gripper": state["gripper"], "holding": state["holding"], "estop": self._stopping(),
        }

    def _stopping(self) -> bool:
        """E-stop latched, or a stop() is waiting for the lock (it latches as soon as it gets it)."""
        return self.estop is not None or self._stop_flag.is_set()

    def _short_state(self) -> dict:
        s = self.robot.state()
        return {"ee": s["ee"], "gripper": s["gripper"], "holding": s["holding"], "cube": s["cube"],
                "estop": self.estop is not None}

    def _reply(self, dec: Decision, result: dict | None, req: str) -> dict:
        return {"verdict": dec.verdict, "rule": dec.rule_id, "rule_text": dec.rule_text, "reason": dec.reason,
                "decision": dec.to_dict(), "result": result, "state": self._short_state(), "request_id": req}


def _as_guard(guard: Any, robot: Any) -> Any:
    """``guard`` itself, or a v1 Guard (whole-body checker) when a policy was passed instead."""
    if hasattr(guard, "check_plan") or hasattr(guard, "check"):
        return guard
    from .body import MjGeomDistanceBody
    from .guard import Guard

    return Guard(guard, body=MjGeomDistanceBody(robot.m))


def _op(cmd: Mapping[str, Any]) -> str | None:
    """The command's op if it is a string, else None (an array-valued op must not raise here)."""
    op = cmd.get("op")
    return op if isinstance(op, str) else None


def _num(v: Any) -> float | None:
    """A float for logging, or None for something that is not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _rule_lines(policy: Any) -> list[str]:
    """``"R1: <text>"`` for each rule of any policy shape (v1 LoadedPolicy, doc, legacy)."""
    doc = getattr(policy, "doc", policy)
    lines = []
    for r in getattr(doc, "rules", ()):
        text = getattr(r, "text", "") or f"{getattr(r, 'type', '')} {getattr(r, 'region', '') or ''}".strip()
        lines.append(f"{r.id}: {text}")
    return lines
