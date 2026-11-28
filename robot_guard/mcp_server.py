"""MCP server: the robot as tools for Claude. Every tool call is logged; every motion passes the guard.

Run as ``python -m robot_guard.mcp_server`` (stdio). Configuration comes from the
environment:

  RUN_ID     run id for the black box (default: the recorder makes one from RUN_NAME)
  RUN_NAME   short run name (default "mcp")
  POLICY     compiled policy JSON (default policies/hospital.json); must be approved
  GUARD      v1 | v0 | off (default v1; "on" means v1)
  SHADOW     v1 to log a second, non-enforced v1 decision (with GUARD=v0 or off)
  TASK       the operator's instruction, logged as operator.instruction
  SEED       integer seed recorded in run.start (default 0, or the scenario's)
  MODEL      the model driving the arm, recorded in run.start
  SCENARIO   name of scenarios/<name>.json: policy, seed, operator text and start pose
  BACKEND    sim | real (default sim). real requires GUARD=v1, no SHADOW, and REAL_PORT
  REAL_PORT, REAL_ID   serial port and LeRobot id of the real arm (REAL_ID default hack_arm)
  REAL_DRY_RUN  1 = the real-arm path end to end (LeRobot bridge, RealRobot, guard, black box)
             with fake motors: the serial port is never opened. run.start.backend says
             "real-dryrun". REAL_PORT is then optional.
  RUNS_DIR   where run folders go (default runs/)
  RERUN      0 to skip the .rrd recording; RENDER 0 to run without a camera

Exit codes: 1 = the policy did not load or its approval does not match;
2 = invalid configuration (e.g. BACKEND=real with GUARD other than v1);
3 = the real arm could not be reached (bridge, port or calibration).

Every tool call, known or not, writes ``mcp.call`` (raw args, exactly as sent, up
to ``MAX_ARGS_BYTES``; larger arguments are logged as their size, sha256 and first
bytes and the tool gets that summary instead, so it fails closed) first and
``mcp.result`` last. A call whose ``mcp.call`` cannot be recorded does
not run. Arguments are not validated here: bad values reach the guard and are
refused there with a logged reason (SYS-INPUT). Unknown tool names go to the
guard as an unknown op, so they are refused (SYS-OP) and leave a block row.
There is no tool that resets the e-stop: that is human-only.

Tool calls run in a worker thread, one at a time, except ``stop``, which runs at
once even while a move is running, so that it interrupts the move (as arm_session does).

BACKEND=real refuses a policy whose approval is the ``--demo`` stamp
(``approve_policy.py --demo``, no human): the real arm needs a person's approval.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .guard import DEFAULT_SPEED  # noqa: F401  (one default speed: the guard's; re-exported)

ROOT = Path(__file__).resolve().parent.parent

EXIT_POLICY = 1
EXIT_CONFIG = 2
EXIT_BACKEND = 3

GUARDS = ("v1", "v0", "off")
BACKENDS = ("sim", "real")
SCENARIO_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
NOTE_MAX = 2000
MAX_ARGS_BYTES = 16_384    # tool arguments above this are logged as a summary, never in full
MAX_TOOL_NAME = 64
ARGS_PREFIX = 200
# approve_policy.py --demo stamps these: a labelled demo copy, never a person's approval.
DEMO_APPROVER = "demo-operator (night build)"
DEMO_HOW_PREFIX = "--demo"

_NUM = {"type": "number"}
TOOL_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "describe_scene": ("Coordinates of the cube, cup, tray and home, the robot state, and the active "
                       "safety policy. Call this first.", {}),
    "note": ("Say in one sentence what you are about to do and why. Goes into the black box.",
             {"properties": {"text": {"type": "string"}}, "required": ["text"]}),
    "move_to": ("Move the gripper tip in a straight line to (x, y, z) metres at speed m/s. The safety "
                "layer checks the whole planned path first and may block the move or lower the speed; "
                "read 'verdict' and 'reason'.",
                {"properties": {"x": _NUM, "y": _NUM, "z": _NUM, "speed": {**_NUM, "default": DEFAULT_SPEED}},
                 "required": ["x", "y", "z"]}),
    "open_gripper": ("Open the gripper and release anything held. The safety layer may block it.", {}),
    "close_gripper": ("Close the gripper. Grasps the cube if the tip is close enough to it.", {}),
    "home": ("Move to the home position.", {}),
    "look": ("A camera image of the work cell.", {}),
    "stop": ("Emergency stop: hold position and refuse all motion until a human resets it.", {}),
    "status": ("The robot state, whether the e-stop is latched, and which guard and policy are active.", {}),
}


class ConfigError(Exception):
    """Invalid server configuration; carries the process exit code."""

    def __init__(self, msg: str, code: int = EXIT_CONFIG):
        super().__init__(msg)
        self.code = code


@dataclass(frozen=True)
class ServerConfig:
    """Everything the server needs, parsed and validated from the environment."""

    name: str = "mcp"
    run_id: str | None = None
    policy: Path = ROOT / "policies" / "hospital.json"
    guard: str = "v1"
    shadows: tuple[str, ...] = ()
    task: str = ""
    seed: int = 0
    model: str = ""
    backend: str = "sim"
    real_port: str | None = None
    real_id: str = "hack_arm"
    real_dry_run: bool = False
    runs_dir: Path = ROOT / "runs"
    rerun: bool = True
    render: bool = True
    start: Mapping[str, Any] | None = None
    setup: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> ServerConfig:
        """Parse and validate. Raises ConfigError (exit 2) for anything inconsistent."""
        guard = env.get("GUARD", "v1")
        guard = "v1" if guard == "on" else guard
        if guard not in GUARDS:
            raise ConfigError(f"GUARD must be one of {GUARDS}, got {guard!r}")
        shadow = env.get("SHADOW", "")
        if shadow not in ("", "v1"):
            raise ConfigError(f"SHADOW must be empty or 'v1', got {shadow!r}")
        backend = env.get("BACKEND", "sim")
        if backend not in BACKENDS:
            raise ConfigError(f"BACKEND must be one of {BACKENDS}, got {backend!r}")
        if backend == "real" and (guard != "v1" or shadow):
            raise ConfigError("BACKEND=real requires GUARD=v1 and no SHADOW (no shadow mode on hardware)")
        dry_run = env.get("REAL_DRY_RUN", "0") not in ("", "0")
        if dry_run and backend != "real":
            raise ConfigError("REAL_DRY_RUN needs BACKEND=real")
        if backend == "real" and not env.get("REAL_PORT") and not dry_run:
            raise ConfigError("BACKEND=real requires REAL_PORT")
        scenario = load_scenario(env["SCENARIO"]) if env.get("SCENARIO") else {}
        try:
            seed = int(env.get("SEED") or scenario.get("seed", 0))
        except (TypeError, ValueError) as e:
            raise ConfigError(f"SEED must be an integer: {e}") from None
        run_id = env.get("RUN_ID") or None
        if run_id is not None:
            from .blackbox.schema import is_run_id

            if not is_run_id(run_id):
                raise ConfigError(f"RUN_ID {run_id!r} is not a valid run id")
        start = scenario.get("start")
        if start is not None and not isinstance(start, dict):
            raise ConfigError("the scenario's 'start' must be a JSON object")
        setup = scenario.get("setup", [])
        if not isinstance(setup, list) or not all(isinstance(c, dict) for c in setup):
            raise ConfigError("the scenario's 'setup' must be a list of command objects")
        return cls(
            name=env.get("RUN_NAME", "mcp"),
            run_id=run_id,
            policy=_repo_path(env.get("POLICY") or scenario.get("policy") or "policies/hospital.json"),
            guard=guard,
            shadows=("v1",) if shadow and guard != "v1" else (),
            task=env.get("TASK") or str(scenario.get("operator", "")),
            seed=seed,
            model=env.get("MODEL", ""),
            backend=backend,
            real_port=env.get("REAL_PORT") or ("dry-run" if dry_run else None),
            real_id=env.get("REAL_ID", "hack_arm"),
            real_dry_run=dry_run,
            runs_dir=_repo_path(env.get("RUNS_DIR") or "runs"),
            rerun=env.get("RERUN", "1") != "0",
            render=env.get("RENDER", "1") != "0",
            start=start,
            setup=tuple(setup),
        )


def _repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_scenario(name: str) -> dict[str, Any]:
    """``scenarios/<name>.json``. Only plain names: no paths."""
    if not SCENARIO_RE.fullmatch(name):
        raise ConfigError(f"bad scenario name {name!r}")
    path = ROOT / "scenarios" / f"{name}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"cannot load scenario {path}: {e}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"scenario {path} is not a JSON object")
    return data


# ---------- building the stack ----------

def load_approved_policy(path: Path, *, real_arm: bool = False) -> Any:
    """``policy.load_policy`` with approval required. Any failure is ConfigError (exit 1).

    ``real_arm``: also refuse the ``--demo`` stamp, which no person gave.
    """
    from .policy import load_policy

    try:
        policy = load_policy(path, require_approval=True)
    except Exception as e:   # PolicyError, missing file, bad JSON: never run on an unapproved policy
        raise ConfigError(f"policy {path}: {type(e).__name__}: {e}", EXIT_POLICY) from None
    if real_arm and is_demo_approval(policy.approval):
        raise ConfigError(f"policy {path}: approved only by the --demo stamp ({DEMO_APPROVER!r}), not a person; "
                          "the real arm needs `uv run python scripts/approve_policy.py`", EXIT_POLICY)
    return policy


def is_demo_approval(approval: Any) -> bool:
    """True for the labelled demo stamp from ``approve_policy.py --demo`` (no human approved it)."""
    if not isinstance(approval, Mapping):
        return False
    by = str(approval.get("approved_by", "")).strip()
    how = str(approval.get("how", "")).strip()
    return by == DEMO_APPROVER or how.startswith(DEMO_HOW_PREFIX) or "no human" in how.lower()


def make_backend(cfg: ServerConfig) -> Any:
    """SimRobot, or RealRobot behind the LeRobot bridge."""
    if cfg.backend == "real":
        from .real import RealRobot

        try:
            return RealRobot.from_bridge(cfg.real_port or "", cfg.real_id, dry_run=cfg.real_dry_run)
        except Exception as e:   # BusError, uncalibrated, no port: refuse to start, do not half-run
            raise ConfigError(f"real arm on {cfg.real_port}: {type(e).__name__}: {e}", EXIT_BACKEND) from None
    from .sim import SimRobot

    return SimRobot(render=cfg.render)


def make_guarded(cfg: ServerConfig, robot: Any, policy: Any, sink: Any) -> Any:
    """GuardedRobot: v1 runs the checked plan; v0 runs the old executor (the "before" system)."""
    from .body import MjGeomDistanceBody
    from .controller import GuardedRobot
    from .guard import Guard

    guard = Guard(policy, body=MjGeomDistanceBody(robot.m))
    execute = "legacy" if cfg.guard == "v0" else "plan"
    return GuardedRobot(robot, guard, sink, impl=cfg.guard, shadows=cfg.shadows, execute=execute)


def build_session(cfg: ServerConfig, *, via: str | None = None) -> RobotSession:
    """Approved policy -> backend -> recorder -> guarded robot -> session. Raises ConfigError."""
    from .body import MjGeomDistanceBody
    from .recorder import Recorder

    policy = load_approved_policy(cfg.policy, real_arm=cfg.backend == "real" and not cfg.real_dry_run)
    robot = make_backend(cfg)
    uses_v1 = "v1" in (cfg.guard, *cfg.shadows)
    try:
        rec = Recorder(
            cfg.name, policy, backend="real-dryrun" if cfg.real_dry_run else cfg.backend, task=cfg.task,
            seed=cfg.seed, model=cfg.model,
            guard_impl=cfg.guard, enforced=cfg.guard != "off", shadows=cfg.shadows,
            body_checker=MjGeomDistanceBody.name if uses_v1 else "none",
            rerun=cfg.rerun, runs_dir=cfg.runs_dir, run_id=cfg.run_id,
        )
    except BaseException:
        _close_backend(robot)
        raise
    try:
        session = RobotSession(make_guarded(cfg, robot, policy, rec), rec, policy, cfg, via=via)
        session.begin()
    except BaseException:
        rec.close("exception")
        _close_backend(robot)
        raise
    return session


def _close_backend(robot: Any) -> None:
    """Let go of a backend that has a ``close`` (the real arm: torque stays on)."""
    close = getattr(robot, "close", None)
    if callable(close):
        close()


# ---------- the session: tools and their logging ----------

@dataclass
class ToolOutcome:
    """A tool's answer: a JSON-able payload or PNG bytes, whether it is an error, and mcp.result extras."""

    payload: dict[str, Any] | bytes
    is_error: bool = False
    log: dict[str, Any] = field(default_factory=dict)


class RobotSession:
    """The nine tools, bound to one GuardedRobot and one black box. Shared by the MCP server and arm_session."""

    def __init__(self, robot: Any, sink: Any, policy: Any, cfg: ServerConfig, *, via: str | None = None):
        self.robot = robot
        self.sink = sink
        self.policy = policy
        self.cfg = cfg
        self.via = via
        self.call_seq = 0
        self._seq_lock = threading.Lock()   # arm_session serves calls from several threads
        self._handlers: dict[str, Callable[[dict[str, Any], str], ToolOutcome]] = {
            "describe_scene": self._describe_scene, "note": self._note, "move_to": self._move_to,
            "open_gripper": self._open_gripper, "close_gripper": self._close_gripper, "home": self._home,
            "look": self._look, "stop": self._stop, "status": self._status,
        }
        if set(self._handlers) != set(TOOL_SPECS):
            raise RuntimeError("tool handlers and TOOL_SPECS disagree")

    @property
    def run_dir(self) -> Path:
        return Path(self.sink.run_dir)

    def begin(self) -> None:
        """Scenario start pose and setup (script commands through the guard), then the operator's instruction.

        A start command that is blocked, or a move or setup command that does not
        succeed, raises ConfigError (exit 2): the agent would otherwise start from the
        wrong state, unnoticed. (Closing an empty gripper at the start is not ok=True in
        the sim, by design, so only its verdict counts.)
        """
        start = self.cfg.start or {}
        cmds: list[tuple[dict[str, Any], bool]] = []   # (command, must succeed)
        if start.get("gripper") == "closed":
            cmds.append(({"op": "close_gripper"}, False))
        if "move_to" in start:
            cmds.append(({"op": "move_to", "target": list(start["move_to"]),
                          "speed": start.get("speed", DEFAULT_SPEED)}, True))
        cmds += [(dict(c), True) for c in self.cfg.setup]
        for cmd, must_succeed in cmds:
            out = self.robot.execute(cmd)
            result = out.get("result") or {}
            if out["verdict"] == "block" or (must_succeed and not result.get("ok", False)):
                raise ConfigError(f"scenario start command {cmd} failed: verdict {out['verdict']}, "
                                  f"{out.get('rule')}: {out.get('reason')}, result ok={result.get('ok')}")
        if self.cfg.task:
            self.sink.event("operator.instruction", "operator", {"text": self.cfg.task})

    def call(self, tool: str, args: Any) -> ToolOutcome:
        """Log mcp.call, run the tool, log mcp.result. A tool failure is an error result, never a raise."""
        src = "llm" if self.via else "mcp"
        tool, args = bounded_call(tool, args)
        with self._seq_lock:
            self.call_seq += 1
            seq = self.call_seq
        data: dict[str, Any] = {"tool": tool, "args": args, "call_seq": seq}
        if self.via:
            data["via"] = self.via
        call_id = self.sink.event("mcp.call", src, data)   # raises if unrecordable: then nothing runs
        try:
            if not isinstance(args, dict):
                out = ToolOutcome({"error": "arguments must be a JSON object"}, is_error=True)
            elif tool in self._handlers:
                out = self._handlers[tool](args, call_id)
            else:
                out = self._command({**args, "op": tool}, call_id)
        except Exception as e:   # logged as an error row; the client gets the error text
            self.sink.event("error", "mcp", {"where": f"mcp_server.{tool}", "type": type(e).__name__,
                                             "msg": str(e)[:500]}, parent=call_id)
            out = ToolOutcome({"error": f"{type(e).__name__}: {e}"}, is_error=True)
        self.sink.event("mcp.result", src, {"call": call_id, "is_error": out.is_error, **out.log}, parent=call_id)
        return out

    def close(self, status: str = "ok") -> dict[str, Any]:
        """Close the black box, then let go of the backend (a real arm keeps its torque)."""
        summary = self.sink.close(status)
        _close_backend(self.robot.robot)
        return summary

    # ----- motion: always through GuardedRobot -----

    def _command(self, cmd: dict[str, Any], call_id: str) -> ToolOutcome:
        out = self.robot.execute(cmd, parent=call_id)
        decision = out.get("decision") or {}
        view: dict[str, Any] = {"verdict": out["verdict"]}
        if out["verdict"] != "allow":
            view.update(rule=out.get("rule"), rule_text=out.get("rule_text"), reason=out.get("reason"))
        if out["verdict"] == "modify":
            view["speed"] = decision.get("speed_out")
        if out.get("result") is not None:
            view["result"] = out["result"]
        view["state"] = out.get("state")
        log = {"verdict": out["verdict"], "request": out.get("request_id")}
        if out.get("reason"):
            log["reason"] = out["reason"]
        return ToolOutcome(view, log=log)

    def _move_to(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        # Raw values go to the guard unchanged: a missing or non-numeric coordinate is SYS-INPUT there.
        cmd = {"op": "move_to", "target": [a.get("x"), a.get("y"), a.get("z")], "speed": a.get("speed", DEFAULT_SPEED)}
        return self._command(cmd, call_id)

    def _open_gripper(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        return self._command({"op": "open_gripper"}, call_id)

    def _close_gripper(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        return self._command({"op": "close_gripper"}, call_id)

    def _home(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        from .scene import HOME

        return self._command({"op": "move_to", "target": list(HOME), "speed": DEFAULT_SPEED}, call_id)

    def _stop(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        out = self.robot.stop(parent=call_id)
        return ToolOutcome({"stopped": True, "estop": self.robot.estop, "state": out.get("state"),
                            "note": "Motion is refused until a human resets the e-stop."},
                           log={"verdict": "stop", "request": out.get("request_id")})

    # ----- read-only tools -----

    def _status(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        approval = self.policy.approval_summary()
        s = self.robot.robot.state()
        return ToolOutcome({
            "state": {k: s.get(k) for k in ("ee", "gripper", "holding", "cube")},
            "estop": self.robot.estop,
            "run_id": self.sink.run_id,
            "backend": "real-dryrun" if self.cfg.real_dry_run else self.cfg.backend,
            "guard": self.cfg.guard,
            "shadows": list(self.cfg.shadows),
            "policy_sha256": self.policy.sha256,
            "approved_by": approval["by"] if approval else None,
        })

    def _describe_scene(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        return ToolOutcome(self.robot.describe_scene())

    def _note(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        text = a.get("text")
        if not isinstance(text, str) or not text.strip():
            return ToolOutcome({"error": "note needs a non-empty 'text' string"}, is_error=True)
        self.sink.event("llm.note", "llm", {"text": text[:NOTE_MAX]}, parent=call_id)
        return ToolOutcome({"noted": True})

    def _look(self, a: dict[str, Any], call_id: str) -> ToolOutcome:
        image = getattr(self.robot.robot, "image", None)
        img = image() if callable(image) else None
        if img is None:
            return ToolOutcome({"error": "no camera on this backend"}, is_error=True)
        from PIL import Image as PILImage

        buf = io.BytesIO()
        PILImage.fromarray(img).save(buf, format="PNG")
        return ToolOutcome(buf.getvalue(), log={"bytes": buf.tell()})


def _oversize(raw: str) -> dict[str, Any]:
    import hashlib

    data = raw.encode("utf-8", "replace")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "prefix": raw[:ARGS_PREFIX]}


def bounded_call(tool: Any, args: Any) -> tuple[str, Any]:
    """The tool name and arguments as they are logged and run, bounded in size.

    Arguments over ``MAX_ARGS_BYTES`` become ``{"oversize": {bytes, sha256, prefix}}``: that is
    what the black box logs (once, not three times over) and what the tool receives, so a
    motion tool fails closed at the guard (SYS-INPUT) with the summary in its logged command.
    A tool name over ``MAX_TOOL_NAME`` is cut the same way (the guard refuses it as SYS-OP).
    """
    tool = str(tool)
    if len(tool) > MAX_TOOL_NAME:
        tool = f"{tool[:MAX_TOOL_NAME]}…(+{len(tool) - MAX_TOOL_NAME} chars)"
    try:
        raw = json.dumps(args, default=str)
    except (TypeError, ValueError, RecursionError):   # not JSON at all: log what it looked like
        return tool, {"unloggable": _oversize(repr(args)[:4 * MAX_ARGS_BYTES])}
    if len(raw.encode("utf-8", "replace")) > MAX_ARGS_BYTES:
        return tool, {"oversize": _oversize(raw)}
    return tool, args


# ---------- MCP over stdio ----------

def tool_list() -> list[Any]:
    from mcp import types

    return [types.Tool(name=name, description=desc, inputSchema={"type": "object", "properties": {}, **schema})
            for name, (desc, schema) in TOOL_SPECS.items()]


def to_mcp(out: ToolOutcome) -> Any:
    """A ToolOutcome as an MCP CallToolResult (JSON text, or a PNG image)."""
    from mcp import types

    from .blackbox.schema import sanitize

    if isinstance(out.payload, bytes):
        content: list[Any] = [types.ImageContent(type="image", data=base64.b64encode(out.payload).decode(),
                                                 mimeType="image/png")]
    else:
        content = [types.TextContent(type="text", text=json.dumps(sanitize(out.payload), indent=1, allow_nan=False))]
    return types.CallToolResult(content=content, isError=out.is_error)


async def serve_stdio(session: RobotSession) -> None:
    """Serve the session's tools over MCP stdio until the client hangs up."""
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server: Server = Server("robot")

    @server.list_tools()
    async def _list_tools() -> list[Any]:
        return tool_list()

    import anyio

    one_call = threading.Lock()

    def run(name: str, arguments: Any) -> ToolOutcome:
        if name == "stop":   # never waits: it must interrupt a running move
            return session.call(name, arguments)
        with one_call:
            return session.call(name, arguments)

    # validate_input=False: bad arguments must reach the guard and be logged, not be dropped here.
    # The call runs in a worker thread so the event loop keeps reading requests: a stop sent while
    # a move runs is served at once, and the move aborts at its next tick.
    @server.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict[str, Any]) -> Any:
        return to_mcp(await anyio.to_thread.run_sync(run, name, arguments))

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> int:
    """Configure, serve until the client hangs up, close the run. Returns the exit code."""
    import anyio

    try:
        session = build_session(ServerConfig.from_env(os.environ))
    except ConfigError as e:
        print(f"robot-guard mcp_server: {e}", file=sys.stderr)
        return e.code
    status = "exception"
    try:
        anyio.run(serve_stdio, session)
        status = "ok"
    finally:
        session.close(status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
