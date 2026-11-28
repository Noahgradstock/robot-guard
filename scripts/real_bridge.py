"""JSON-lines bridge between robot-guard and a real SO-101 through LeRobot.

Runs in its own uv environment, because LeRobot's numpy pin conflicts with this repo:

    uv run --no-project --with "lerobot[feetech]==0.7.0" python scripts/real_bridge.py \\
        --port /dev/tty.usbmodem... --id hack_arm

Imports only the standard library (and LeRobot, unless ``--fake``). Protocol, one
JSON object per line:

    -> (on start)                 {"op":"hello", "calibration_sha256":..., ...}
    <- {"op":"read"}              -> {"op":"telemetry", "q_deg":[5], "grip_pct":..., "load":[6], "current":[6],
                                      "temperature_c":[6]|null, "voltage_v":[6]|null, "status":[6]|null, "t":...}
    <- {"op":"write","q_deg":[5],"grip_pct":x}  -> {"op":"sent", "sent":[6]}
    <- {"op":"close"}             -> {"op":"closed"}, then exit 0
    any failure                   -> {"op":"error", "msg":...}

Safety:
- ``connect(calibrate=False)``; a missing or mismatched calibration is fatal (exit 4). Never ``input()``.
- ``max_relative_target=3.0``: LeRobot clips every goal to within 3 degrees of the present position.
- ``disable_torque_on_disconnect=False`` and there is no operation that disables torque:
  on any fault the servos keep holding their last goal.
- Present_Position, Present_Load and Present_Current every read; Present_Temperature,
  Present_Voltage and Status at most once per second.
- Before LeRobot's ``connect()`` (which switches torque off and on again to configure
  the motors) the bridge opens the bus once, checks the calibration against the motors
  and sets every Goal_Position to the present position, so torque coming back on cannot
  drive a joint to a stale goal.
- ``--fake`` serves the same protocol from an in-process model (no LeRobot), for tests.
- ``--dry-run`` imports LeRobot and builds the exact SO-101 follower config, robot object
  and calibration lookup used on the arm, but never opens the serial port: the motors are
  the fake model. ``hello`` then says ``"dry_run": true``.
- ``--start-deg`` puts the fake arm at a given pose (5 joints in degrees + gripper percent).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Protocol, TextIO

ARM_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
MOTORS = ARM_MOTORS + ("gripper",)
MAX_RELATIVE_TARGET_DEG = 3.0
SLOW_PERIOD_S = 1.0
OPS = ("read", "write", "close")   # deliberately no torque operation

EXIT_CONNECT = 3
EXIT_UNCALIBRATED = 4


class Arm(Protocol):
    def hello(self) -> dict[str, Any]: ...
    def fast(self) -> dict[str, list[float]]: ...
    def slow(self) -> dict[str, list[float] | list[int]]: ...
    def write(self, goal: dict[str, float]) -> dict[str, float]: ...
    def close(self) -> None: ...


class LeRobotArm:
    """The real SO-101 follower via LeRobot 0.7.0 (``lerobot.robots.so_follower``)."""

    def __init__(self, port: str, robot_id: str):
        self.robot = make_follower(port, robot_id)
        self.port, self.robot_id = port, robot_id
        self.calibration_path, self.calibration_sha256 = calibration_file(self.robot, robot_id)
        self._precheck()
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            raise Uncalibrated(f"motors do not match {self.calibration_path}; run lerobot-calibrate for id {robot_id!r}")
        self._hold_present()

    def _precheck(self) -> None:
        """Open the bus once before LeRobot's connect(): check calibration, pin goals to the present pose.

        LeRobot's connect() runs configure() inside torque_disabled(), so torque goes off
        and back on; a servo then drives to whatever its Goal_Position register holds. Raw
        (unnormalised) values, so this works before the calibration is trusted. Torque is
        left as it was.
        """
        bus = self.robot.bus
        bus.connect()   # handshake: every motor answers with the right model, else it raises
        try:
            if not bus.is_calibrated:
                raise Uncalibrated(f"motors do not match {self.calibration_path}; "
                                   f"run lerobot-calibrate for id {self.robot_id!r}")
            present = bus.sync_read("Present_Position", normalize=False, num_retry=2)
            bus.sync_write("Goal_Position", present, normalize=False)
        finally:
            bus.disconnect(disable_torque=False)

    def _hold_present(self) -> None:
        """Set every goal to the present position, so nothing moves until robot-guard commands it."""
        present = self.robot.bus.sync_read("Present_Position", num_retry=2)
        self.robot.bus.sync_write("Goal_Position", present)

    def hello(self) -> dict[str, Any]:
        import lerobot

        return {
            "robot_id": self.robot_id, "port": self.port, "fake": False,
            "lerobot_version": getattr(lerobot, "__version__", "?"),
            "calibration_path": str(self.calibration_path), "calibration_sha256": self.calibration_sha256,
            "max_relative_target": MAX_RELATIVE_TARGET_DEG, "motors": list(MOTORS),
        }

    def _raw(self, register: str) -> list[float]:
        vals = self.robot.bus.sync_read(register, normalize=False, num_retry=2)
        return [float(vals[m]) for m in MOTORS]

    def fast(self) -> dict[str, list[float]]:
        pos = self.robot.bus.sync_read("Present_Position", num_retry=2)
        return {
            "pos": [float(pos[m]) for m in MOTORS],
            "load": self._raw("Present_Load"),
            "current": self._raw("Present_Current"),
        }

    def slow(self) -> dict[str, list[float] | list[int]]:
        return {
            "temperature_c": self._raw("Present_Temperature"),
            "voltage_v": [v / 10.0 for v in self._raw("Present_Voltage")],   # register unit is 0.1 V
            "status": [int(v) for v in self._raw("Status")],
        }

    def write(self, goal: dict[str, float]) -> dict[str, float]:
        sent = self.robot.send_action({f"{m}.pos": v for m, v in goal.items()})
        return {k.removesuffix(".pos"): float(v) for k, v in sent.items()}

    def close(self) -> None:
        self.robot.disconnect()   # disable_torque_on_disconnect=False: torque stays on


def make_follower(port: str, robot_id: str) -> Any:
    """LeRobot's SO-101 follower with our safety settings. Does not open the port."""
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    cfg = SOFollowerRobotConfig(
        port=port, id=robot_id, use_degrees=True,
        max_relative_target=MAX_RELATIVE_TARGET_DEG, disable_torque_on_disconnect=False,
    )
    return SOFollower(cfg)


def calibration_file(robot: Any, robot_id: str) -> tuple[Path, str]:
    """The calibration file LeRobot will use for ``robot_id`` and its sha256; Uncalibrated if missing."""
    cal = Path(robot.calibration_fpath)
    if not cal.is_file():
        raise Uncalibrated(f"no calibration file at {cal}; run lerobot-calibrate for id {robot_id!r} first "
                           f"(or copy the arm's calibration JSON there)")
    return cal, hashlib.sha256(cal.read_bytes()).hexdigest()


class FakeArm:
    """Protocol test double: present position follows the (clipped) goal immediately."""

    def __init__(self, start: list[float] | None = None) -> None:
        self.pos = {m: 0.0 for m in MOTORS}
        self.pos["gripper"] = 50.0
        if start is not None:
            self.pos.update(zip(MOTORS, start))

    def hello(self) -> dict[str, Any]:
        return {"robot_id": "fake", "port": "fake", "fake": True, "calibration_sha256": None,
                "max_relative_target": MAX_RELATIVE_TARGET_DEG, "motors": list(MOTORS)}

    def fast(self) -> dict[str, list[float]]:
        return {"pos": [self.pos[m] for m in MOTORS], "load": [0.0] * 6, "current": [0.0] * 6}

    def slow(self) -> dict[str, list[float] | list[int]]:
        return {"temperature_c": [30.0] * 6, "voltage_v": [12.0] * 6, "status": [0] * 6}

    def write(self, goal: dict[str, float]) -> dict[str, float]:
        for m, g in goal.items():
            step = max(-MAX_RELATIVE_TARGET_DEG, min(MAX_RELATIVE_TARGET_DEG, g - self.pos[m]))
            self.pos[m] += step if m != "gripper" else g - self.pos[m]
        return dict(self.pos)

    def close(self) -> None:
        pass


class DryRunArm(FakeArm):
    """Everything LeRobot does before the serial port opens, then the fake motors.

    Imports LeRobot, builds the same SO101 follower config and robot object as LeRobotArm
    and looks up the same calibration file; no byte goes to a port.
    """

    def __init__(self, port: str, robot_id: str, start: list[float] | None = None) -> None:
        super().__init__(start)
        self.robot = make_follower(port, robot_id)
        self.port, self.robot_id = port, robot_id
        try:
            self.calibration_path: Path | None
            self.calibration_path, self.calibration_sha256 = calibration_file(self.robot, robot_id)
            self.calibration_note = "found"
        except Uncalibrated as e:   # a dry run reports it; the real arm refuses to start
            self.calibration_path, self.calibration_sha256 = None, None
            self.calibration_note = str(e)
        motors = self.robot.bus.motors
        if tuple(motors) != MOTORS:
            raise RuntimeError(f"LeRobot's SO-101 motors are {tuple(motors)}, expected {MOTORS}")

    def hello(self) -> dict[str, Any]:
        import lerobot

        return {
            "robot_id": self.robot_id, "port": self.port, "fake": True, "dry_run": True,
            "lerobot_version": getattr(lerobot, "__version__", "?"),
            "robot_class": type(self.robot).__name__,
            "calibration_path": str(self.robot.calibration_fpath),
            "calibration_sha256": self.calibration_sha256, "calibration": self.calibration_note,
            "max_relative_target": MAX_RELATIVE_TARGET_DEG, "motors": list(MOTORS),
        }


class Uncalibrated(RuntimeError):
    pass


class BadRequest(ValueError):
    pass


def parse_write(req: dict[str, Any]) -> dict[str, float]:
    """Validate a write request; anything but 5 finite joint values and a finite gripper is refused."""
    q = req.get("q_deg")
    grip = req.get("grip_pct")
    if not isinstance(q, list) or len(q) != len(ARM_MOTORS):
        raise BadRequest(f"q_deg must be a list of {len(ARM_MOTORS)} numbers")
    vals = [*q, grip]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
        raise BadRequest("q_deg and grip_pct must be finite numbers")
    return {m: float(v) for m, v in zip(MOTORS, vals)}


class Server:
    """Serves one arm over a pair of text streams."""

    def __init__(self, arm: Arm, out: TextIO):
        self.arm = arm
        self.out = out
        self._last_slow = -math.inf

    def send(self, msg: dict[str, Any]) -> None:
        self.out.write(json.dumps(msg, allow_nan=False) + "\n")
        self.out.flush()

    def read(self) -> dict[str, Any]:
        fast = self.arm.fast()
        now = time.monotonic()
        tel: dict[str, Any] = {
            "op": "telemetry", "q_deg": fast["pos"][:5], "grip_pct": fast["pos"][5],
            "load": fast["load"], "current": fast["current"],
            "temperature_c": None, "voltage_v": None, "status": None, "t": now,
        }
        if now - self._last_slow >= SLOW_PERIOD_S:
            tel.update(self.arm.slow())
            self._last_slow = now
        return tel

    def handle(self, line: str) -> bool:
        """Handle one request line; returns False after close."""
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or req.get("op") not in OPS:
                raise BadRequest(f"unknown request {str(line)[:80]!r}")
            if req["op"] == "read":
                self.send(self.read())
            elif req["op"] == "write":
                sent = self.arm.write(parse_write(req))
                self.send({"op": "sent", "sent": [sent[m] for m in MOTORS]})
            else:
                self.arm.close()
                self.send({"op": "closed"})
                return False
        except Exception as e:   # every failure is reported; the caller fails closed
            self.send({"op": "error", "msg": f"{type(e).__name__}: {e}"})
        return True

    def serve(self, inp: TextIO) -> None:
        self.send({"op": "hello", **self.arm.hello()})
        for line in inp:
            if line.strip() and not self.handle(line):
                return
        self.arm.close()   # stdin closed without "close": still never cuts torque


def parse_start(text: str | None) -> list[float] | None:
    """``"a,b,c,d,e,g"`` -> six finite floats (or None)."""
    if not text:
        return None
    vals = [float(v) for v in text.split(",")]
    if len(vals) != len(MOTORS) or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"--start-deg needs {len(MOTORS)} finite numbers, got {text!r}")
    return vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", default="fake")
    ap.add_argument("--id", default="hack_arm", dest="robot_id")
    ap.add_argument("--fake", action="store_true", help="serve a fake arm (no LeRobot), for tests")
    ap.add_argument("--dry-run", action="store_true",
                    help="LeRobot config, robot object and calibration lookup, fake motors; never opens the port")
    ap.add_argument("--start-deg", help="fake/dry-run start pose: 5 joint degrees and gripper percent, comma-separated")
    a = ap.parse_args()
    proto = sys.stdout
    sys.stdout = sys.stderr   # library prints must never corrupt the protocol stream
    try:
        start = parse_start(a.start_deg)
        if a.fake:
            arm: Arm = FakeArm(start)
        elif a.dry_run:
            arm = DryRunArm(a.port, a.robot_id, start)
        else:
            arm = LeRobotArm(a.port, a.robot_id)
    except Uncalibrated as e:
        proto.write(json.dumps({"op": "error", "msg": f"uncalibrated: {e}"}) + "\n")
        proto.flush()
        return EXIT_UNCALIBRATED
    except Exception as e:
        proto.write(json.dumps({"op": "error", "msg": f"connect failed: {type(e).__name__}: {e}"}) + "\n")
        proto.flush()
        return EXIT_CONNECT
    Server(arm, proto).serve(sys.stdin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
