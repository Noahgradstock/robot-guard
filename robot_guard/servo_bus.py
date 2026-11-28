"""Servo bus for the real SO-101: one small protocol, a fake for tests, a bridge for the arm.

LeRobot cannot live in this repo's environment (numpy conflict), so the real bus
runs ``scripts/real_bridge.py`` in its own uv environment and talks JSON lines
over stdin/stdout:

    uv run --no-project --with "lerobot[feetech]==0.7.0" python scripts/real_bridge.py --port ... --id ...

Units on the bus follow LeRobot with ``use_degrees=True``: the five arm joints in
degrees, the gripper in percent (0 = closed, 100 = open). Motor order is
``MOTORS``. Nothing here can disable torque: the bridge has no such operation and
connects with ``disable_torque_on_disconnect=False``, so a fault leaves the
servos holding their last goal.
"""

from __future__ import annotations

import contextlib
import json
import math
import queue
import shlex
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parent.parent
BRIDGE = ROOT / "scripts" / "real_bridge.py"
LEROBOT_SPEC = "lerobot[feetech]==0.7.0"

ARM_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
MOTORS = ARM_MOTORS + ("gripper",)

# Feetech STS3215 "Status" register: any set bit is a servo-side fault
# (voltage, sensor, temperature, current, angle, overload).
STATUS_FAULT_MASK = 0xFF


class BusError(RuntimeError):
    """The bus failed (I/O error, timeout, bridge died, malformed reply)."""


@dataclass(frozen=True)
class Telemetry:
    """One read of the bus. Slow fields (temperature, voltage, status) may be None between 1 Hz samples."""

    q_deg: tuple[float, ...]                    # 5 arm joints, degrees
    grip_pct: float                             # gripper, 0..100
    load: tuple[float, ...] = ()                # Present_Load per motor (raw units)
    current: tuple[float, ...] = ()             # Present_Current per motor (raw units)
    temperature_c: tuple[float, ...] | None = None
    voltage_v: tuple[float, ...] | None = None
    status: tuple[int, ...] | None = None
    t: float = 0.0                              # bridge-side monotonic time, s

    def to_dict(self) -> dict[str, Any]:
        return {
            "q_deg": list(self.q_deg), "grip_pct": self.grip_pct, "load": list(self.load),
            "current": list(self.current),
            "temperature_c": None if self.temperature_c is None else list(self.temperature_c),
            "voltage_v": None if self.voltage_v is None else list(self.voltage_v),
            "status": None if self.status is None else list(self.status), "t": self.t,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Telemetry:
        """Parse a bridge reply; raises BusError on anything malformed (fail-closed)."""
        try:
            q = tuple(float(v) for v in d["q_deg"])
            grip = float(d["grip_pct"])
            tel = cls(
                q_deg=q, grip_pct=grip,
                load=tuple(float(v) for v in d.get("load") or ()),
                current=tuple(float(v) for v in d.get("current") or ()),
                temperature_c=_opt_tuple(d.get("temperature_c"), float),
                voltage_v=_opt_tuple(d.get("voltage_v"), float),
                status=_opt_tuple(d.get("status"), int),
                t=float(d.get("t", 0.0)),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise BusError(f"malformed telemetry: {e}") from e
        if len(q) != len(ARM_MOTORS) or not all(math.isfinite(v) for v in (*q, grip)):
            raise BusError(f"malformed telemetry: q_deg={d.get('q_deg')!r} grip_pct={d.get('grip_pct')!r}")
        return tel


def _opt_tuple(v: Any, cast: type) -> tuple | None:
    return None if v is None else tuple(cast(x) for x in v)


class ServoBus(Protocol):
    """What RealRobot needs from the servos."""

    def read(self) -> Telemetry: ...

    def write(self, q_deg: Sequence[float], grip_pct: float) -> tuple[float, ...]:
        """Send goal positions; returns what was actually sent (after the hardware-side step clip)."""
        ...

    def close(self) -> None:
        """Stop talking to the bus. Torque stays on."""
        ...


# ---------- fake ----------

@dataclass
class FakeBus:
    """A first-order-lag servo model with injectable faults, for tests and dry runs.

    Each ``read`` advances the motors one control period ``dt`` toward their goals.
    Faults: ``fail_next`` (exception on the next read or write), ``fail_at_write``
    (exception once that many writes have succeeded), ``status``, ``temperature_c``,
    and ``stall`` (motors stop following their goals).
    ``torque_enabled`` models the servos' torque; no code path can clear it, and
    tests assert that it stays True.
    """

    q_deg: list[float] = field(default_factory=lambda: [0.0] * len(ARM_MOTORS))
    grip_pct: float = 50.0
    tau: float = 0.05
    dt: float = 0.04
    max_step_deg: float = 3.0           # mirrors the bridge's max_relative_target
    temperature_c: float = 35.0
    voltage_v: float = 12.0
    status: int = 0
    stall: bool = False
    fail_next: BaseException | None = None
    fail_at_write: int | None = None
    torque_enabled: bool = True
    closed: bool = False
    goal_deg: list[float] = field(init=False)
    goal_grip: float = field(init=False)
    writes: list[tuple[float, ...]] = field(default_factory=list)
    reads: int = 0

    def __post_init__(self) -> None:
        self.goal_deg = list(self.q_deg)
        self.goal_grip = self.grip_pct

    def _maybe_fail(self) -> None:
        if self.closed:
            raise BusError("bus closed")
        if self.fail_next is not None:
            err, self.fail_next = self.fail_next, None
            raise err

    def read(self) -> Telemetry:
        self._maybe_fail()
        self.reads += 1
        if not self.stall:
            k = 1.0 - math.exp(-self.dt / self.tau)
            self.q_deg = [q + (g - q) * k for q, g in zip(self.q_deg, self.goal_deg)]
            self.grip_pct += (self.goal_grip - self.grip_pct) * k
        n = len(MOTORS)
        return Telemetry(
            q_deg=tuple(self.q_deg), grip_pct=self.grip_pct,
            load=(0.0,) * n, current=(0.0,) * n,
            temperature_c=(self.temperature_c,) * n, voltage_v=(self.voltage_v,) * n,
            status=(self.status,) * n, t=self.reads * self.dt,
        )

    def write(self, q_deg: Sequence[float], grip_pct: float) -> tuple[float, ...]:
        self._maybe_fail()
        if self.fail_at_write is not None and len(self.writes) >= self.fail_at_write:
            raise BusError("injected write failure")
        sent = [_clip_step(g, cur, self.max_step_deg) for g, cur in zip(q_deg, self.q_deg)]
        self.goal_deg = sent
        self.goal_grip = float(grip_pct)
        out = (*sent, self.goal_grip)
        self.writes.append(out)
        return out

    def close(self) -> None:
        self.closed = True


def _clip_step(goal: float, present: float, max_step: float) -> float:
    return present + max(-max_step, min(max_step, float(goal) - present))


# ---------- bridge ----------

def bridge_command(port: str, robot_id: str, *, extra: Sequence[str] = ()) -> list[str]:
    """The command that starts the LeRobot bridge in its own uv environment."""
    return [
        "uv", "run", "--no-project", "--with", LEROBOT_SPEC, "python", str(BRIDGE),
        "--port", port, "--id", robot_id, *extra,
    ]


class BridgeBus:
    """ServoBus over a ``real_bridge.py`` subprocess (JSON lines on stdin/stdout).

    Every request has a timeout; a timeout, a dead bridge or an ``error`` reply
    raises BusError, which RealRobot turns into a latched e-stop. After a timeout,
    a non-JSON line or a dead bridge, a late reply could be paired with the wrong
    request, so the bus refuses every further request (fail-closed) until it is
    closed. One request is in flight at a time (a lock pairs each send with its reply).
    """

    def __init__(self, cmd: Sequence[str], *, timeout: float = 2.0, connect_timeout: float = 120.0):
        self.cmd = list(cmd)
        self.timeout = timeout
        self._proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: list[str] = []
        self._broken: str | None = None
        self._lock = threading.Lock()
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()
        try:
            self.hello = self._reply(connect_timeout)
            if self.hello.get("op") != "hello":
                raise BusError(f"bridge did not say hello: {self.hello}")
        except BusError:
            self.close()
            raise

    @property
    def calibration_sha256(self) -> str | None:
        return self.hello.get("calibration_sha256")

    def _pump_stdout(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _pump_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            self._stderr = (self._stderr + [line.rstrip()])[-20:]

    def _reply(self, timeout: float) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty as e:
            self._broken = f"timeout after {timeout:.1f} s"
            raise BusError(f"bridge {self._broken}") from e
        if line is None:
            self._broken = "bridge exit"
            tail = " | ".join(self._stderr[-5:])
            raise BusError(f"bridge exited (code {self._proc.poll()}): {tail}")
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            self._broken = "non-JSON line"
            raise BusError(f"bridge sent non-JSON: {line[:120]!r}") from e
        if not isinstance(msg, dict):
            self._broken = "non-object reply"
            raise BusError(f"bridge sent {type(msg).__name__}, not an object")
        if msg.get("op") == "error":
            raise BusError(f"bridge error: {msg.get('msg')}")
        return msg

    def _send(self, req: dict[str, Any]) -> None:
        if self._proc.poll() is not None:
            raise BusError(f"bridge is not running (code {self._proc.returncode})")
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
        except OSError as e:
            raise BusError(f"bridge write failed: {e}") from e

    def _request(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._broken:
                raise BusError(f"bridge out of step since a {self._broken}; reconnect")
            self._send(req)
            return self._reply(self.timeout)

    def read(self) -> Telemetry:
        return Telemetry.from_dict(self._request({"op": "read"}))

    def write(self, q_deg: Sequence[float], grip_pct: float) -> tuple[float, ...]:
        reply = self._request({"op": "write", "q_deg": [float(v) for v in q_deg], "grip_pct": float(grip_pct)})
        try:
            return tuple(float(v) for v in reply["sent"])
        except (KeyError, TypeError, ValueError) as e:
            raise BusError(f"malformed write reply: {reply}") from e

    def close(self) -> None:
        """Ask the bridge to disconnect (torque stays on); terminate it if it does not exit."""
        if self._proc.poll() is None:
            with contextlib.suppress(BusError):   # a broken bridge gets the request anyway, then the wait
                self._send({"op": "close"})
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.terminate()

    def __repr__(self) -> str:
        return f"BridgeBus({shlex.join(self.cmd)})"

