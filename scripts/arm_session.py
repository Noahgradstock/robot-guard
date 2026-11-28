"""Drive the guarded arm from a shell, one tool call at a time (for a Claude Code session when `claude -p` is down).

    uv run python scripts/arm_session.py serve --name live-v1 [--guard v1|v0|off] [--shadow v1] \\
        [--scenario nurse_handover] &
    uv run python scripts/arm_session.py call describe_scene
    uv run python scripts/arm_session.py call note "Moving to the hand-over point with the gripper open."
    uv run python scripts/arm_session.py call move_to 0.22 0 0.1 [speed]
    uv run python scripts/arm_session.py call stop
    uv run python scripts/arm_session.py close          # ends the run (run.end status ok) and the server

``serve`` runs the same tools as the MCP server (robot_guard.mcp_server.RobotSession)
on one black-box run and listens on a Unix socket (default ``~/.robot-guard/arm.sock``,
directory 0700, socket 0600). Every call is logged as ``mcp.call`` with ``src:"llm"``
and ``data.via:"arm_session"``, so the run says honestly how it was driven.
There is no call that resets the e-stop: the agent driving this socket has a shell, so
anything the socket accepted it could send itself. A human resets by ending the run
(``close``) and starting a new ``serve``; the latch never carries over to a new run.
``serve`` passes BACKEND, REAL_PORT, REAL_ID and REAL_DRY_RUN from the environment
through to the session, exactly as the MCP server reads them (real arm: BACKEND=real).

``call`` prints the JSON result. Exit codes: 0 ok, 1 tool error, 3 no server.
``look`` writes the image to ``~/.robot-guard/look.png`` and prints that path.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import stat
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_guard.mcp_server import ConfigError, RobotSession, ServerConfig, build_session  # noqa: E402

HOME_DIR = Path.home() / ".robot-guard"
DEFAULT_SOCK = HOME_DIR / "arm.sock"
LOOK_PNG = HOME_DIR / "look.png"
MAX_REQUEST = 65_536
POSITIONAL = {"move_to": ("x", "y", "z", "speed")}   # note: all words are the text
EXIT_TOOL_ERROR = 1
EXIT_NO_SERVER = 3


# ---------- server ----------

class _Handler(socketserver.StreamRequestHandler):
    timeout = 60

    def handle(self) -> None:
        server: ArmServer = self.server  # type: ignore[assignment]
        line = self.rfile.readline(MAX_REQUEST + 1)
        try:
            if len(line) > MAX_REQUEST:
                raise ValueError("request too large")
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            reply = server.dispatch(req)
        except ValueError as e:   # includes JSONDecodeError
            reply = {"is_error": True, "result": {"error": f"bad request: {e}"}}
        except Exception as e:   # e.g. the black box refused the mcp.call: nothing ran; say so
            reply = {"is_error": True, "result": {"error": f"refused: {type(e).__name__}: {e}"}}
        self.wfile.write((json.dumps(reply, allow_nan=False) + "\n").encode())


class ArmServer(socketserver.ThreadingUnixStreamServer):
    """One RobotSession behind a Unix socket.

    Calls run one at a time, except ``stop``, which may arrive while a move runs so
    that it interrupts it. (A ``status`` or ``look`` during a move would otherwise
    read the model while the move thread changes it.)
    """

    daemon_threads = True

    def __init__(self, sock: Path, session: RobotSession):
        self.session = session
        self.sock_path = sock
        self._one_call = threading.Lock()
        old = os.umask(0o177)   # the socket is created 0600
        try:
            super().__init__(str(sock), _Handler)
        finally:
            os.umask(old)
        os.chmod(sock, 0o600)

    def dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        from robot_guard.blackbox.schema import sanitize

        if req.get("op") == "close":
            with self._one_call:   # never close the black box under a running move
                summary = self.session.close("ok")
            threading.Thread(target=self.shutdown, daemon=True).start()
            return {"is_error": False, "result": {"closed": self.session.sink.run_id,
                                                  "counts": summary.get("counts")}}
        if "op" in req or not isinstance(req.get("tool"), str):
            # Not a tool call. In particular {"op": "reset_estop"} is refused on purpose: the agent
            # driving this socket has a shell, so a reset the socket accepted it could send itself.
            # Refused here, before anything is logged as a model call the model never made.
            why = ("there is no e-stop reset over the arm session; a human ends the run (`arm_session.py "
                   "close`) and starts a new `serve`" if req.get("op") == "reset_estop"
                   else f"unknown request: op {req.get('op')!r}" if "op" in req
                   else "a request needs a string 'tool' (or op 'close')")
            return {"is_error": True, "result": {"error": f"refused: {why}"}}
        tool = req["tool"]
        if tool == "stop":
            out = self.session.call(tool, req.get("args", {}))
        else:
            with self._one_call:
                out = self.session.call(tool, req.get("args", {}))
        if isinstance(out.payload, bytes):
            LOOK_PNG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            LOOK_PNG.write_bytes(out.payload)
            os.chmod(LOOK_PNG, 0o600)
            return {"is_error": out.is_error, "result": {"image": str(LOOK_PNG), "bytes": len(out.payload)}}
        return {"is_error": out.is_error, "result": sanitize(out.payload)}


def _prepare_socket(sock: Path) -> None:
    """Private directory; refuse if a live server already owns the socket; clear a stale one.

    Only a socket is ever removed: any other file at that path is refused, never deleted.
    """
    sock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not sock.exists():
        return
    if not stat.S_ISSOCK(sock.lstat().st_mode):
        raise ConfigError(f"{sock} exists and is not a socket; choose another --sock")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(str(sock))
    except OSError:
        sock.unlink()   # stale socket left by a killed server (our own runtime file)
        return
    finally:
        probe.close()
    raise ConfigError(f"an arm session is already serving on {sock}")


def serve(a: argparse.Namespace) -> int:
    sock = Path(a.sock)
    env = {"RUN_NAME": a.name, "GUARD": a.guard, "SHADOW": a.shadow or "", "RERUN": "0" if a.no_rerun else "1",
           "RENDER": "1", "MODEL": a.model or "claude-code-session (arm_session)"}
    for key, val in (("SCENARIO", a.scenario), ("POLICY", a.policy), ("RUNS_DIR", a.runs_dir), ("TASK", a.task)):
        if val:
            env[key] = val
    for key in ("BACKEND", "REAL_PORT", "REAL_ID", "REAL_DRY_RUN"):   # the real arm, as for the MCP server
        if os.environ.get(key):
            env[key] = os.environ[key]
    try:
        _prepare_socket(sock)
        session = build_session(ServerConfig.from_env(env), via="arm_session")
    except ConfigError as e:
        print(f"arm_session: {e}", file=sys.stderr)
        return e.code
    with ArmServer(sock, session) as server:
        print(f"ready {session.sink.run_id} {sock}", flush=True)
        try:
            server.serve_forever()
        finally:
            session.close("ok")   # idempotent: a `close` call already closed it
            if sock.exists():
                sock.unlink()     # our own socket
    print(session.sink.run_id)
    return 0


# ---------- client ----------

def parse_value(word: str) -> Any:
    """A CLI word as JSON when it parses (numbers, true, null, NaN), else the string itself."""
    try:
        return json.loads(word)
    except json.JSONDecodeError:
        return word


def tool_args(tool: str, words: list[str]) -> dict[str, Any]:
    """`key=value` words, or positional words in the tool's order (note: all words are the text)."""
    if tool == "note":
        return {"text": " ".join(words)}
    if words and all("=" in w for w in words):
        return {k: parse_value(v) for k, v in (w.split("=", 1) for w in words)}
    names = POSITIONAL.get(tool, ())
    if len(words) > len(names):
        raise SystemExit(f"{tool} takes at most {len(names)} positional args: {' '.join(names) or '(none)'}")
    return {n: parse_value(w) for n, w in zip(names, words)}


def request(sock: Path, req: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(sock))
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65_536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf)


def client(sock: Path, req: dict[str, Any]) -> int:
    try:
        reply = request(sock, req)
    except OSError as e:   # missing, refused, or an unusable socket path
        print(f"arm_session: no server on {sock} ({type(e).__name__}: {e}); start one with `serve`",
              file=sys.stderr)
        return EXIT_NO_SERVER
    except ValueError as e:   # the server hung up mid-reply
        print(f"arm_session: no valid reply from {sock}: {e}", file=sys.stderr)
        return EXIT_NO_SERVER
    if not isinstance(reply, dict) or "result" not in reply:
        print(f"arm_session: malformed reply from {sock}: {reply!r:.200}", file=sys.stderr)
        return EXIT_NO_SERVER
    print(json.dumps(reply["result"], indent=1))
    return EXIT_TOOL_ERROR if reply.get("is_error") else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sock", default=str(DEFAULT_SOCK), help="Unix socket path")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start a run and serve the tools")
    s.add_argument("--name", required=True)
    s.add_argument("--guard", default="v1", choices=["v1", "v0", "off"])
    s.add_argument("--shadow", choices=["v1"])
    s.add_argument("--scenario")
    s.add_argument("--policy")
    s.add_argument("--task", help="operator instruction (default: the scenario's)")
    s.add_argument("--model", help="who drives, recorded in run.start")
    s.add_argument("--runs-dir")
    s.add_argument("--no-rerun", action="store_true")
    c = sub.add_parser("call", help="call one tool")
    c.add_argument("tool")
    c.add_argument("args", nargs="*")
    sub.add_parser("close", help="end the run and stop the server")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        return serve(a)
    if a.cmd == "close":
        return client(Path(a.sock), {"op": "close"})
    return client(Path(a.sock), {"tool": a.tool, "args": tool_args(a.tool, a.args)})


if __name__ == "__main__":
    sys.exit(main())
