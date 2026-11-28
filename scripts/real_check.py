"""On-site check of the real SO-101: read-only. Nothing is written to the motors.

    uv run python scripts/real_check.py --port /dev/tty.usbmodem5A7A0185431 --id hack_arm

It starts the LeRobot bridge (scripts/real_bridge.py, its own uv environment), reads
the arm for a few seconds and prints:

1. the calibration file in use and its sha256;
2. every joint in LeRobot degrees and in model radians (via real.SIGN / real.OFFSET),
   and whether it is inside the MuJoCo model's joint range;
3. servo temperature, voltage and Status bits;
4. the read loop time (p50 / p95 / max) against the 25 Hz budget;
5. where the twin puts the gripper tip, plus a rendered picture of the twin
   (``~/.robot-guard/real_check.png``) to compare with the real arm by eye.

On the real arm, when every check passes, it asks whether the twin picture matches the arm;
typing ``yes`` writes ``~/.robot-guard/mapping_verified.json`` (mapping and calibration sha256).
Without that record the MCP server refuses BACKEND=real (``real.mapping_problem``).

Exit codes: 0 every check passed, 1 a check failed (read the FAIL lines), 3 no connection.
``--fake`` runs the same check against the bridge's built-in fake arm (no hardware, no LeRobot).
``--dry-run`` also runs LeRobot in its own environment: the SO-101 follower config, robot
object and calibration lookup that the real arm uses, but the serial port is never opened
(fake motors at the twin's HOME pose). A missing calibration file is a FAIL line, not a crash.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_guard import real  # noqa: E402
from robot_guard.servo_bus import BRIDGE, BridgeBus, BusError, Telemetry, bridge_command  # noqa: E402
from robot_guard.sim import ARM_JOINTS, SimRobot  # noqa: E402

PNG = Path.home() / ".robot-guard" / "real_check.png"
BUDGET_MS = real.PERIOD_S * 1e3

INSTRUCTIONS = """\
Before you run this (once per arm):
  1. Plug in the arm's USB cable and its 12 V power supply.
  2. Find the port:            uv run --no-project --with "lerobot[feetech]==0.7.0" lerobot-find-port
  3. Calibrate if never done:  uv run --no-project --with "lerobot[feetech]==0.7.0" lerobot-calibrate \\
                                   --robot.type=so101_follower --robot.port=<port> --robot.id=hack_arm
     (LeRobot 0.7.0 reads ~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json)
  4. Put the arm in its rest pose (folded, as in LeRobot's calibration picture) before connecting.
This check only reads. The servos hold their pose (torque on) while it runs.
"""


def percentile(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))]


def read_for(bus: BridgeBus, seconds: float) -> tuple[list[Telemetry], list[float]]:
    """Read back-to-back for ``seconds`` (at least one read). Returns the readings and each round trip in ms."""
    tels, rtt = [], []
    t_end = time.perf_counter() + seconds
    while not tels or time.perf_counter() < t_end:
        t0 = time.perf_counter()
        tels.append(bus.read())
        rtt.append((time.perf_counter() - t0) * 1e3)
    return tels, rtt


def check_joints(twin: SimRobot, tel: Telemetry) -> list[str]:
    """Print each joint; return FAIL lines for joints outside the model's range."""
    fails = []
    q = real.deg_to_rad(tel.q_deg)
    print("\nJoints (LeRobot degrees -> model radians, model range):")
    for j, deg, rad in zip(ARM_JOINTS, tel.q_deg, q):
        lo, hi = twin.m.jnt_range[twin.m.joint(j).id]
        ok = lo <= rad <= hi
        print(f"  {j:14s} {deg:8.2f} deg -> {rad:7.3f} rad   [{lo:6.3f}, {hi:6.3f}]  {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"FAIL {j} at {rad:.3f} rad is outside the model range: check SIGN/OFFSET in real.py")
    print(f"  {'gripper':14s} {tel.grip_pct:8.2f} %   (model: {real.grip_pct_to_rad(tel.grip_pct):.3f} rad)")
    return fails


def check_health(tels: list[Telemetry]) -> list[str]:
    """Print the slow telemetry; return FAIL lines for Status bits or heat."""
    slow = [t for t in tels if t.temperature_c is not None]
    if not slow:
        return ["FAIL no temperature/voltage/status sample arrived (the bridge samples them at 1 Hz)"]
    last = slow[-1]
    print("\nServos (shoulder_pan .. gripper):")
    print(f"  temperature C: {[round(v) for v in last.temperature_c or ()]}")
    print(f"  voltage V:     {[round(v, 1) for v in last.voltage_v or ()]}")
    print(f"  status:        {[f'0x{s:02x}' for s in last.status or ()]}")
    reason = real.telemetry_fault(last)
    return [f"FAIL {reason}"] if reason else []


def check_loop(rtt: list[float]) -> list[str]:
    p50, p95, mx = percentile(rtt, 50), percentile(rtt, 95), max(rtt)
    print(f"\nRead round trip over {len(rtt)} reads: p50 {p50:.1f} ms, p95 {p95:.1f} ms, max {mx:.1f} ms")
    # A streaming cycle is a write (LeRobot reads Present_Position again before it writes) plus a read.
    est = 2 * p95
    print(f"  estimated 25 Hz cycle (write + read) at p95: {est:.1f} ms of a {BUDGET_MS:.0f} ms budget")
    return [] if est <= BUDGET_MS else [f"FAIL loop too slow for 25 Hz: ~{est:.1f} ms per cycle at p95"]


def show_twin(tel: Telemetry, png: Path) -> None:
    twin = SimRobot(render=True)
    twin.d.qpos[twin.arm_qadr] = real.deg_to_rad(tel.q_deg)
    twin.d.qpos[twin.grip_qadr] = real.grip_pct_to_rad(tel.grip_pct)
    import mujoco

    mujoco.mj_forward(twin.m, twin.d)
    x, y, z = twin.ee_pos()
    print(f"\nThe twin puts the gripper tip at x={x:.3f} y={y:.3f} z={z:.3f} m")
    print("  (x straight ahead of the arm, y to its left, z up from the table; origin under the base centre)")
    img = twin.image()
    if img is None:
        print("  no renderer: skipped the picture")
        return
    from PIL import Image

    png.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    Image.fromarray(img).save(png)
    print(f"  picture of the twin: {png}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", default="")
    ap.add_argument("--id", default="hack_arm", dest="robot_id")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--png", type=Path, default=PNG)
    ap.add_argument("--fake", action="store_true", help="check against the bridge's fake arm (no hardware)")
    ap.add_argument("--dry-run", action="store_true",
                    help="LeRobot config and calibration lookup with fake motors; never opens the port")
    a = ap.parse_args()
    print(INSTRUCTIONS)
    if not (a.fake or a.dry_run) and not a.port:
        ap.error("--port is required (see step 2 above), or use --dry-run / --fake")
    home = SimRobot(render=False)
    start = ",".join(f"{v:.4f}" for v in [*real.rad_to_deg(home.arm_q()), real.GRIP_OPEN_PCT])
    if a.fake:
        cmd = [sys.executable, str(BRIDGE), "--fake", f"--start-deg={start}"]
    elif a.dry_run:
        cmd = bridge_command(a.port or "dry-run", a.robot_id, extra=("--dry-run", f"--start-deg={start}"))
    else:
        cmd = bridge_command(a.port, a.robot_id)
    print("Starting the bridge (the first run downloads LeRobot, which can take a few minutes)...")
    try:
        bus = BridgeBus(cmd, connect_timeout=600.0)
    except BusError as e:
        print(f"\nCANNOT CONNECT: {e}")
        print("Check: power on, USB port (step 2), calibration for this --id (step 3).")
        return 3
    try:
        hello = bus.hello
        print(f"Connected: id={hello.get('robot_id')} port={hello.get('port')} fake={hello.get('fake')} "
              f"dry_run={hello.get('dry_run', False)}")
        if hello.get("dry_run"):
            print(f"  LeRobot {hello.get('lerobot_version')} {hello.get('robot_class')}: config and robot built, "
                  f"port never opened")
        print(f"  calibration: {hello.get('calibration_path')}  sha256={hello.get('calibration_sha256')}")
        print(f"  joint mapping sha256 (real.SIGN/OFFSET): {real.mapping_sha256()}")
        tels, rtt = read_for(bus, a.seconds)
    except BusError as e:
        print(f"\nFAIL reading the arm: {e}")
        return 1
    finally:
        bus.close()   # torque stays on
    fails = check_joints(home, tels[-1]) + check_health(tels) + check_loop(rtt)
    if hello.get("dry_run") and not hello.get("calibration_sha256"):
        fails.append(f"FAIL calibration: {hello.get('calibration')}")
    spread = max(statistics.pstdev([t.q_deg[i] for t in tels]) for i in range(len(ARM_JOINTS)))
    print(f"  joint noise while still: max std {spread:.2f} deg")
    show_twin(tels[-1], a.png)
    print("\nNext, by eye:")
    print("  1. Open the picture above and compare it with the real arm from the same side.")
    print("  2. A joint bent the other way: set its SIGN to -1.0 in robot_guard/real.py.")
    print("  3. A joint bent the same way but by a different angle: set OFFSET (degrees) for it.")
    print("  4. Run this check again until the picture matches the arm; then the guard sees the real pose.")
    print("\n" + ("\n".join(fails) if fails else "ALL CHECKS PASSED"))
    if fails:
        return 1
    if not (a.fake or hello.get("fake") or hello.get("dry_run")):
        confirm_mapping(hello.get("calibration_sha256"))
    return 0


def confirm_mapping(calibration_sha256: str | None) -> None:
    """A person confirms the twin picture matches the arm: record it, so the real arm may start."""
    path = real.mapping_verified_path()
    if not calibration_sha256:
        print(f"\nNo calibration sha256 from the bridge: the mapping cannot be confirmed ({path} not written).")
        return
    if not sys.stdin.isatty():
        print(f"\nNot a terminal: the mapping is not confirmed ({path} not written). Run this check yourself.")
        return
    answer = input("\nDoes the picture match the real arm, every joint bent the same way? Type yes: ").strip()
    if answer.lower() != "yes":
        print(f"Not confirmed: the real arm stays refused until the mapping is confirmed ({path}).")
        return
    import datetime as dt
    import json

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "mapping_sha256": real.mapping_sha256(), "calibration_sha256": calibration_sha256,
        "confirmed_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }, indent=1) + "\n")
    print(f"Mapping confirmed: {path}. The real arm may start (until SIGN/OFFSET or the calibration change).")


if __name__ == "__main__":
    sys.exit(main())
