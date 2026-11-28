"""The real SO-101 behind the SimRobot interface. UNTESTED ON HARDWARE until on site.

The MuJoCo model is a digital twin: every control cycle the measured joint angles
are mirrored into it (kinematics only, no physics step), so the guard, the
planner, the monitor and the black box's witness all work on what the arm did.

- ``execute_plan`` streams the guard-checked ``Plan`` at a fixed 25 Hz with a
  ``perf_counter`` deadline. It never re-solves IK.
- Fail-closed: a bus exception, any servo Status bit, a temperature above
  ``TEMP_MAX_C`` (or a non-finite one) or a tracking error above ``TRACK_MAX_DEG``
  stops streaming at once and latches ``fault``. Torque is never cut: the servos
  keep holding their last goal. Nothing moves again until a human resets the e-stop.
- Before every command ``state()``/``guard_input()`` re-read the arm: a servo
  fault found then latches before anything is written, and if the twin and the
  measured arm disagree by more than ``SYNC_MAX_DEG`` (something moved the arm),
  that is a ``SYS-SYNC`` fault.
- Bus and twin access is serialised by one re-entrant lock, so a ``status`` call
  from another thread (arm_session) waits for a running move instead of
  interleaving bus requests or comparing the twin against a moving arm.
- The twin's clock advances by the nominal ``PERIOD_S`` per cycle, so state rows
  get a real timeline (late cycles are counted in ``loop["overruns"]``).

Joint mapping, checked on site with ``scripts/real_check.py``:
    deg = SIGN[j] * degrees(rad) + OFFSET[j]

A wrong mapping cannot be seen at runtime (tracking and SYS-SYNC compare through the
same mapping), so ``from_bridge`` refuses the real arm until a person has confirmed it:
``real_check.py --port ...`` passes and the person types ``yes`` to "the picture matches
the arm", which writes ``~/.robot-guard/mapping_verified.json`` pinning ``mapping_sha256``
and the calibration's sha256. Any later edit to SIGN/OFFSET or the calibration needs a new check.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .contracts import Plan
from .plan import GRIPPER_CLOSED, GRIPPER_OPEN
from .servo_bus import MOTORS, STATUS_FAULT_MASK, BridgeBus, ServoBus, Telemetry, bridge_command
from .sim import ABORT_SETTLE_TICKS, ARM_JOINTS, SETTLE_TICKS, AbortFn, SimRobot, _Tracker, plan_q_at

# Per-joint mapping sim radians -> LeRobot degrees. Defaults until measured on site.
SIGN: dict[str, float] = {j: 1.0 for j in ARM_JOINTS}
OFFSET: dict[str, float] = {j: 0.0 for j in ARM_JOINTS}
GRIP_OPEN_PCT, GRIP_CLOSED_PCT = 60.0, 5.0   # LeRobot gripper percent for sim GRIPPER_OPEN / GRIPPER_CLOSED

PERIOD_S = 0.04          # 25 Hz streaming
TEMP_MAX_C = 60.0
TRACK_MAX_DEG = 8.0      # commanded vs measured, any arm joint
SYNC_MAX_DEG = 2.0       # twin vs measured before a command
HOLD_GAP_PCT = 8.0       # measured gripper this far above a closed command = something is held
GRIP_TICKS = 25          # 1 s to open or close the gripper
OK_ERR = 0.015           # m; a move ends "ok" within this of its target


def mapping_sha256() -> str:
    """Hash of the joint mapping in use (SIGN, OFFSET, gripper percents)."""
    blob = json.dumps({"sign": SIGN, "offset": OFFSET, "grip": [GRIP_OPEN_PCT, GRIP_CLOSED_PCT]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


MAPPING_VERIFIED_FILE = "mapping_verified.json"


def mapping_verified_path() -> Path:
    """Where real_check.py records a person's confirmation (``ROBOT_GUARD_HOME`` overrides ``~/.robot-guard``)."""
    home = os.environ.get("ROBOT_GUARD_HOME")
    return (Path(home) if home else Path.home() / ".robot-guard") / MAPPING_VERIFIED_FILE


def mapping_problem(calibration_sha256: str | None) -> str | None:
    """Why the real arm must not start on this mapping and calibration (None: a person confirmed them)."""
    path = mapping_verified_path()
    fix = "run `uv run python scripts/real_check.py --port $PORT` and confirm the picture (docs/RUNBOOK.md step 10)"
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"joint mapping never confirmed on this arm ({path} missing): {fix}"
    if not isinstance(rec, dict) or rec.get("mapping_sha256") != mapping_sha256():
        return f"joint mapping (SIGN/OFFSET in real.py) changed since it was confirmed: {fix}"
    if not calibration_sha256 or rec.get("calibration_sha256") != calibration_sha256:
        return f"calibration file changed since the mapping was confirmed: {fix}"
    return None


def rad_to_deg(q: np.ndarray) -> list[float]:
    return [SIGN[j] * math.degrees(float(v)) + OFFSET[j] for j, v in zip(ARM_JOINTS, q)]


def deg_to_rad(q_deg: tuple[float, ...] | list[float]) -> np.ndarray:
    return np.array([math.radians((float(v) - OFFSET[j]) / SIGN[j]) for j, v in zip(ARM_JOINTS, q_deg)])


def grip_rad_to_pct(g: float) -> float:
    u = (g - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
    return GRIP_CLOSED_PCT + min(1.0, max(0.0, u)) * (GRIP_OPEN_PCT - GRIP_CLOSED_PCT)


def grip_pct_to_rad(p: float) -> float:
    u = (p - GRIP_CLOSED_PCT) / (GRIP_OPEN_PCT - GRIP_CLOSED_PCT)
    return GRIPPER_CLOSED + u * (GRIPPER_OPEN - GRIPPER_CLOSED)


def telemetry_fault(tel: Telemetry) -> str | None:
    """A reason if the servos report a fault (Status bit, over- or unreadable temperature), else None."""
    if tel.status is not None:
        bad = [(m, s) for m, s in zip(MOTORS, tel.status) if s & STATUS_FAULT_MASK]
        if bad:
            return "servo status " + ", ".join(f"{m}=0x{s:02x}" for m, s in bad)
    if tel.temperature_c is not None:
        if not all(math.isfinite(t) for t in tel.temperature_c):   # NaN > 60 is False: never fail open
            return f"servo temperature unreadable: {list(tel.temperature_c)}"
        if max(tel.temperature_c, default=0.0) > TEMP_MAX_C:
            return f"servo temperature {max(tel.temperature_c):.0f} C > {TEMP_MAX_C:.0f} C"
    return None


class RealRobot(SimRobot):
    """SO-101 hardware through a ServoBus, with the MuJoCo model as its twin."""

    backend = "real"

    def __init__(self, bus: ServoBus, *, calibration_sha256: str | None = None,
                 clock: Callable[[], float] = time.perf_counter, sleep: Callable[[float], None] = time.sleep):
        super().__init__(render=False)
        self.bus = bus
        self.calibration_sha256 = calibration_sha256
        self.mapping_sha256 = mapping_sha256()
        self.dt = PERIOD_S
        self.clock, self.sleep = clock, sleep
        self.fault: str | None = None
        self.telemetry: Telemetry | None = None
        self.loop: dict[str, float] = {"cycles": 0, "overruns": 0, "dt_max_ms": 0.0}
        self.grip_cmd_pct = GRIP_OPEN_PCT
        self._io = threading.RLock()   # one bus conversation and one twin update at a time
        tel = self._read()
        if tel is None:
            raise RuntimeError(f"cannot read the arm: {self.fault}")
        q = deg_to_rad(tel.q_deg)
        self.grip_cmd_pct = tel.grip_pct
        self._mirror(tel, q)
        reason = telemetry_fault(tel)
        if reason:   # a servo already in fault at connect: every command will be refused
            self._latch(reason)

    @classmethod
    def from_bridge(cls, port: str, robot_id: str = "hack_arm", *, dry_run: bool = False) -> RealRobot:
        """Start the LeRobot bridge (its own uv env) and connect. Raises if the arm is not calibrated,
        or (not dry-run) if no person has confirmed this joint mapping and calibration (``mapping_problem``).

        ``dry_run``: the bridge builds LeRobot's SO-101 follower and looks up its calibration
        but never opens the port; fake motors start at the twin's HOME pose.
        """
        extra: tuple[str, ...] = ()
        if dry_run:
            home = SimRobot(render=False)
            start = [*rad_to_deg(home.arm_q()), GRIP_OPEN_PCT]
            extra = ("--dry-run", "--start-deg=" + ",".join(f"{v:.4f}" for v in start))
        bus = BridgeBus(bridge_command(port, robot_id, extra=extra))
        try:
            problem = None if dry_run else mapping_problem(bus.calibration_sha256)
            if problem:
                raise RuntimeError(problem)
            return cls(bus, calibration_sha256=bus.calibration_sha256)
        except BaseException:
            bus.close()   # do not leave a bridge holding the serial port
            raise

    # ---------- one bus cycle ----------

    def _latch(self, reason: str) -> str:
        if self.fault is None:
            self.fault = reason
        return self.fault

    def _read(self) -> Telemetry | None:
        try:
            tel = self.bus.read()
        except Exception as e:   # any bus failure is a fault: stop streaming, keep torque
            self._latch(f"bus read failed: {type(e).__name__}: {e}")
            return None
        self.telemetry = tel
        return tel

    def _mirror(self, tel: Telemetry, q_cmd: np.ndarray) -> None:
        """Put the measured arm into the twin."""
        self.d.qpos[self.arm_qadr] = deg_to_rad(tel.q_deg)
        self.d.qpos[self.grip_qadr] = grip_pct_to_rad(tel.grip_pct)
        self.d.ctrl[self.arm_act] = q_cmd
        self.d.ctrl[self.grip_act] = grip_pct_to_rad(self.grip_cmd_pct)
        mujoco.mj_forward(self.m, self.d)
        closed_cmd = self.grip_cmd_pct < (GRIP_OPEN_PCT + GRIP_CLOSED_PCT) / 2
        self.held = "object" if closed_cmd and tel.grip_pct > self.grip_cmd_pct + HOLD_GAP_PCT else None

    def _cycle(self, q_cmd: np.ndarray) -> str | None:
        """Write one goal, read back, mirror, check. Returns the latched fault reason, or None."""
        if self.fault:
            return self.fault
        try:
            self.bus.write(rad_to_deg(q_cmd), self.grip_cmd_pct)
        except Exception as e:
            return self._latch(f"bus write failed: {type(e).__name__}: {e}")
        tel = self._read()
        if tel is None:
            return self.fault
        self._mirror(tel, q_cmd)
        self.d.time += PERIOD_S   # the twin's clock: one nominal control period per cycle
        self.tick += 1
        self.loop["cycles"] += 1
        if self.on_step:
            self.on_step(self)
        reason = telemetry_fault(tel)
        if reason is None:
            err = np.abs(np.array(rad_to_deg(q_cmd)) - np.array(tel.q_deg))
            if float(err.max()) > TRACK_MAX_DEG:
                j = int(err.argmax())
                reason = f"tracking error {err[j]:.1f} deg on {ARM_JOINTS[j]} > {TRACK_MAX_DEG:.0f} deg"
        return self._latch(reason) if reason else None

    def _pace(self, deadline: float) -> float:
        """Sleep until ``deadline``; returns the next one. Late cycles are counted, never skipped."""
        now = self.clock()
        late = now - deadline
        if late > 0:
            self.loop["overruns"] += 1
            self.loop["dt_max_ms"] = max(self.loop["dt_max_ms"], round((PERIOD_S + late) * 1e3, 2))
        else:
            self.sleep(-late)
        return max(deadline, now) + PERIOD_S

    def _tick(self, n: int = 1, ctrl_at: Callable[[int], np.ndarray] | None = None):
        """One real cycle at the current arm command, for SimRobot code paths that call ``_tick``."""
        q_cmd = ctrl_at(n - 1) if ctrl_at is not None else self.d.ctrl[self.arm_act].copy()
        self._cycle(np.asarray(q_cmd, float))
        self.sleep(PERIOD_S)

    # ---------- commands ----------

    def clear_fault(self, by: str) -> str | None:
        """A human clears a latched backend fault (called by ``GuardedRobot.reset_estop``).

        Re-reads the arm first and refuses (returns the reason, ``fault`` stays latched) while the
        servos still report a fault or the bus cannot be read. Otherwise the twin and the
        commands are re-synced to the measured arm (joints and jaw, so a gripper stopped half-way
        is not taken for open) and ``fault`` is cleared. Returns None when cleared.
        """
        with self._io:
            if self.fault is None:
                return None
            try:
                tel = self.bus.read()
            except Exception as e:   # still no bus: stay latched
                return f"bus read failed: {type(e).__name__}: {e}"
            reason = telemetry_fault(tel)
            if reason:
                return reason
            self.telemetry = tel
            q = deg_to_rad(tel.q_deg)
            self.grip_cmd_pct = tel.grip_pct   # what the jaw is, not what was last commanded
            self._mirror(tel, q)
            self.fault = None
            return None

    def refresh(self) -> None:
        """Re-read the arm before a command. A servo fault, or twin vs measured over SYNC_MAX_DEG
        (SYS-SYNC), latches ``fault`` before anything is written."""
        with self._io:
            if self.fault:
                return
            tel = self._read()
            if tel is None:
                return
            reason = telemetry_fault(tel)
            if reason:
                self._latch(reason)
            diff = np.abs(np.degrees(deg_to_rad(tel.q_deg) - self.arm_q()))
            if float(diff.max()) > SYNC_MAX_DEG:
                j = int(diff.argmax())
                self._latch(f"SYS-SYNC: twin and arm differ by {diff[j]:.1f} deg on {ARM_JOINTS[j]}")
            self._mirror(tel, self.d.ctrl[self.arm_act].copy())

    def state(self) -> dict:
        with self._io:
            self.refresh()
            s = super().state()
        s["cube"] = None   # the twin's cube is not tracked on hardware
        s["fault"] = self.fault
        return s

    def guard_input(self) -> dict[str, Any]:
        with self._io:
            self.refresh()
            return super().guard_input()

    def hold(self, ticks: int = ABORT_SETTLE_TICKS) -> dict:
        with self._io:
            return super().hold(ticks)

    def execute_plan(self, plan: Plan, abort: AbortFn | None = None) -> dict:
        """Stream ``plan.q`` at 25 Hz. Stops at the first fault or abort; never cuts torque."""
        if plan.op != "move_to" or plan.target is None:
            raise ValueError(f"execute_plan runs move_to plans, got {plan.op!r}")
        with self._io:
            return self._stream(plan, abort)

    def _stream(self, plan: Plan, abort: AbortFn | None) -> dict:
        track = _Tracker(plan, self.ee_pos(), PERIOD_S)
        n_ticks = math.ceil(float(plan.t[-1]) / PERIOD_S - 1e-9) + SETTLE_TICKS
        reason = self.fault
        deadline = self.clock() + PERIOD_S
        for k in range(1, n_ticks + 1):
            if reason:
                break
            reason = self._cycle(plan_q_at(plan, k * PERIOD_S))
            track.update(self.ee_pos())
            if reason is None and abort is not None:
                reason = abort(self, k)
                if reason:
                    self._hold_measured()
            deadline = self._pace(deadline)
        err = float(np.linalg.norm(self.ee_pos() - np.asarray(plan.target)))
        return {
            "ok": reason is None and err < OK_ERR,
            "error_m": round(err, 4),
            "ee": [round(float(v), 4) for v in self.ee_pos()],
            "holding": self.held,
            "plan_sha256": plan.sha256,
            "peak_tip_speed": round(track.peak_speed, 4),
            "track_err_max": round(track.err_max, 4),
            "aborted": reason,
            "fault": self.fault,
            "loop": dict(self.loop),
        }

    def _hold_measured(self) -> None:
        """After a monitor abort (bus healthy): one goal at the measured pose, so the arm stops there."""
        q = self.arm_q()
        try:
            self.bus.write(rad_to_deg(q), self.grip_cmd_pct)
        except Exception as e:
            self._latch(f"bus write failed: {type(e).__name__}: {e}")
        self.d.ctrl[self.arm_act] = q

    def _gripper(self, pct: float) -> dict:
        with self._io:
            return self._grip_cycles(pct)

    def _grip_cycles(self, pct: float) -> dict:
        if self.fault:
            return {"ok": False, "holding": self.held, "aborted": self.fault, "fault": self.fault}
        self.grip_cmd_pct = pct
        q_hold = self.d.ctrl[self.arm_act].copy()
        reason = None
        deadline = self.clock() + PERIOD_S
        for _ in range(GRIP_TICKS):
            reason = self._cycle(q_hold)
            if reason:
                break
            deadline = self._pace(deadline)
        return {"ok": reason is None, "holding": self.held, "aborted": reason, "fault": self.fault,
                "grip_pct": None if self.telemetry is None else round(self.telemetry.grip_pct, 1)}

    def close_gripper(self) -> dict:
        out = self._gripper(GRIP_CLOSED_PCT)
        out["grasp"] = "holding something" if self.held else "closed on nothing (by gripper position)"
        return out

    def open_gripper(self) -> dict:
        return self._gripper(GRIP_OPEN_PCT)

    def move_to_v0(self, target, speed: float = 0.1) -> dict:
        raise RuntimeError("the v0 executor never runs on hardware")

    def close(self) -> None:
        """Stop talking to the arm. Torque stays on; the servos hold their last goal."""
        self.bus.close()
