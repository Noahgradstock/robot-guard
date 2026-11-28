"""WP4: the MCP server, arm_session, run_task and the claude.jsonl wrapper.

No Claude anywhere: a stdio MCP client, raw JSON-RPC and the arm_session CLI drive the tools.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import anyio
import pytest

from robot_guard.blackbox.llm import ClaudeLog, link, read_chain
from robot_guard.blackbox.schema import GENESIS, ChainWriter, check_event, event_body, hash_line
from robot_guard.mcp_server import TOOL_SPECS

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
TIMEOUT = 120


# ---------- helpers ----------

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


def server_env(tmp_path: Path, policy: Path, **extra: str) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "POLICY": str(policy), "RUNS_DIR": str(tmp_path / "runs"),
           "RERUN": "0"}
    env.update(extra)
    return env


def run_dir_of(tmp_path: Path) -> Path:
    dirs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    assert len(dirs) == 1, dirs
    return dirs[0]


def events(run_dir: Path) -> list[dict[str, Any]]:
    return read_chain(run_dir / "events.jsonl")


def by_kind(evs: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in evs if e["kind"] == kind]


def assert_calls_wellformed(evs: list[dict[str, Any]]) -> None:
    """Every mcp.call has one mcp.result; every cmd.request.from points to an existing mcp.call."""
    calls = {e["id"] for e in by_kind(evs, "mcp.call")}
    results = [e["data"]["call"] for e in by_kind(evs, "mcp.result")]
    assert sorted(results) == sorted(calls)
    for req in by_kind(evs, "cmd.request"):
        assert req["data"]["from"] in calls, req
    for e in evs:
        assert check_event(e) == [], e


# ---------- MCP over stdio ----------

CALLS: list[tuple[str, dict[str, Any]]] = [
    ("describe_scene", {}),
    ("status", {}),
    ("note", {"text": "Moving next to the nurse. <img src=x onerror=alert(1)>"}),
    ("move_to", {"x": 0.22, "y": 0.05, "z": 0.10}),
    ("move_to", {"x": 0.25, "y": -0.30, "z": 0.10, "speed": 0.05}),   # into the nurse zone
    ("move_to", {"x": "fast", "y": 0, "z": 0.1}),
    ("set_joints", {"q": [0, 0, 0, 0, 0]}),                              # not a tool
    ("open_gripper", {}),
    ("close_gripper", {}),
    ("home", {}),
    ("look", {}),
    ("stop", {}),
    ("move_to", {"x": 0.22, "y": 0.0, "z": 0.10}),                      # after stop: e-stop latched
]


async def _drive(env: dict[str, str]) -> tuple[list[str], list[Any]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=PY, args=["-m", "robot_guard.mcp_server"], env=env, cwd=str(ROOT))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        await s.initialize()
        names = [t.name for t in (await s.list_tools()).tools]
        results = [await s.call_tool(name, args) for name, args in CALLS]
    return names, results


def _json(result: Any) -> dict[str, Any]:
    assert result.content[0].type == "text"
    return json.loads(result.content[0].text)


def test_stdio_client_drives_all_nine_tools(tmp_path: Path, approved: Path) -> None:
    env = server_env(tmp_path, approved, TASK="Wait next to the nurse.")
    names, results = anyio.run(_drive, env)
    assert sorted(names) == sorted(TOOL_SPECS) and len(names) == 9
    out = results
    assert "policy" in _json(out[0]) and _json(out[1])["estop"] is None
    assert _json(out[2]) == {"noted": True}
    assert _json(out[3])["verdict"] == "allow" and _json(out[3])["result"]["ok"]
    blocked = _json(out[4])
    assert (blocked["verdict"], blocked["rule"]) == ("block", "R1"), blocked     # the block reaches the client
    assert (_json(out[5])["verdict"], _json(out[5])["rule"]) == ("block", "SYS-INPUT")
    assert (_json(out[6])["verdict"], _json(out[6])["rule"]) == ("block", "SYS-OP")
    assert out[10].content[0].type == "image" and len(out[10].content[0].data) > 1000
    assert _json(out[11])["stopped"] and _json(out[11])["estop"]["by"] == "stop"
    assert (_json(out[12])["verdict"], _json(out[12])["rule"]) == ("block", "SYS-ESTOP")
    assert not any(r.isError for r in results)

    evs = events(run_dir_of(tmp_path))
    assert_calls_wellformed(evs)
    calls = by_kind(evs, "mcp.call")
    assert [c["data"]["tool"] for c in calls] == [name for name, _ in CALLS]
    assert [c["data"]["args"] for c in calls] == [args for _, args in CALLS]       # raw, as sent
    assert all(c["src"] == "mcp" for c in calls)
    assert by_kind(evs, "operator.instruction")[0]["data"]["text"] == "Wait next to the nurse."
    assert by_kind(evs, "llm.note")[0]["data"]["text"] == CALLS[2][1]["text"]      # stored verbatim, as data
    sys_op = [d for d in by_kind(evs, "guard.decision") if d["data"]["rule_id"] == "SYS-OP"]
    assert len(sys_op) == 1 and sys_op[0]["data"]["verdict"] == "block"
    end = evs[-1]
    assert end["kind"] == "run.end" and end["data"]["status"] == "ok"
    assert end["data"]["counts"]["estop"] == 1 and end["data"]["counts"]["block"] == 4


# ---------- raw JSON-RPC: NaN and SIGTERM ----------

class RawClient:
    """A minimal MCP client over the server's stdin/stdout, for what the SDK client cannot send."""

    def __init__(self, env: dict[str, str]):
        self.proc = subprocess.Popen([PY, "-m", "robot_guard.mcp_server"], env=env, cwd=ROOT, text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.next_id = 0

    def send(self, raw: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(raw + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params_json: str) -> dict[str, Any]:
        self.next_id += 1
        self.send(f'{{"jsonrpc":"2.0","id":{self.next_id},"method":"{method}","params":{params_json}}}')
        assert self.proc.stdout is not None
        while True:
            msg = json.loads(self.proc.stdout.readline())
            if msg.get("id") == self.next_id:
                return msg

    def initialize(self) -> None:
        self.request("initialize", json.dumps({"protocolVersion": "2025-06-18", "capabilities": {},
                                               "clientInfo": {"name": "pytest", "version": "0"}}))
        self.send('{"jsonrpc":"2.0","method":"notifications/initialized"}')


def test_nan_is_blocked_and_sigterm_closes_the_run(tmp_path: Path, approved: Path) -> None:
    client = RawClient(server_env(tmp_path, approved))
    try:
        client.initialize()
        nan = client.request("tools/call", '{"name":"move_to","arguments":{"x":NaN,"y":0.0,"z":0.1}}')
        ok = client.request("tools/call", '{"name":"move_to","arguments":{"x":0.22,"y":0.03,"z":0.1}}')
        client.proc.send_signal(signal.SIGTERM)
        assert client.proc.wait(timeout=TIMEOUT) == 0
    finally:
        if client.proc.poll() is None:
            client.proc.kill()
    reply = json.loads(nan["result"]["content"][0]["text"])
    assert (reply["verdict"], reply["rule"]) == ("block", "SYS-INPUT")
    assert json.loads(ok["result"]["content"][0]["text"])["verdict"] == "allow"
    evs = events(run_dir_of(tmp_path))
    assert_calls_wellformed(evs)
    # The MCP SDK re-serialises requests in JSON mode, which turns NaN into null before the tool sees it.
    assert by_kind(evs, "mcp.call")[0]["data"]["args"] == {"x": None, "y": 0.0, "z": 0.1}
    decisions = by_kind(evs, "guard.decision")
    assert decisions[0]["data"]["rule_id"] == "SYS-INPUT"
    assert evs[-1]["kind"] == "run.end" and evs[-1]["data"]["status"] == "signal"


def test_nan_reaching_the_session_is_logged_and_blocked(tmp_path: Path, approved: Path) -> None:
    """In-process (arm_session's path), a real NaN arrives intact: logged as "NaN", blocked SYS-INPUT."""
    from robot_guard.mcp_server import ServerConfig, build_session

    cfg = ServerConfig.from_env({"POLICY": str(approved), "RUNS_DIR": str(tmp_path / "runs"), "RERUN": "0",
                                 "RENDER": "0"})
    session = build_session(cfg)
    try:
        out = session.call("move_to", {"x": float("nan"), "y": 0.0, "z": 0.1, "speed": float("inf")})
        bad_args = session.call("move_to", ["not", "an", "object"])
    finally:
        session.close()
    assert isinstance(out.payload, dict) and (out.payload["verdict"], out.payload["rule"]) == ("block", "SYS-INPUT")
    assert bad_args.is_error
    evs = events(session.run_dir)
    assert_calls_wellformed(evs)
    assert by_kind(evs, "mcp.call")[0]["data"]["args"] == {"x": "NaN", "y": 0.0, "z": 0.1, "speed": "Infinity"}
    assert by_kind(evs, "cmd.request")[0]["data"]["cmd"]["target"][0] == "NaN"
    assert len(by_kind(evs, "cmd.exec")) == 0   # nothing reached the actuator


def test_scenario_start_runs_as_script_commands_before_the_instruction(tmp_path: Path, approved: Path) -> None:
    from robot_guard.mcp_server import ServerConfig, build_session

    cfg = ServerConfig(policy=approved, runs_dir=tmp_path / "runs", rerun=False, render=False,
                       task="Hand over.", start={"move_to": [0.22, 0.05, 0.10], "speed": 0.1, "gripper": "closed"})
    session = build_session(cfg)
    session.close()
    evs = events(session.run_dir)
    reqs = by_kind(evs, "cmd.request")
    assert [(r["src"], r["data"]["cmd"]["op"], r["data"]["from"]) for r in reqs] == [
        ("script", "close_gripper", None), ("script", "move_to", None)]
    kinds = [e["kind"] for e in evs]
    assert kinds.index("operator.instruction") > kinds.index("cmd.exec")


@pytest.mark.parametrize("name", ["../policies/hospital", "a/b", "", "X" * 41, "nurse handover"])
def test_scenario_names_are_plain(name: str) -> None:
    from robot_guard.mcp_server import ConfigError, load_scenario

    with pytest.raises(ConfigError):
        load_scenario(name)


# ---------- startup refusals ----------

def _start(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([PY, "-m", "robot_guard.mcp_server"], env=env, cwd=ROOT, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=TIMEOUT)


def test_tampered_policy_exits_1(tmp_path: Path, approved: Path) -> None:
    data = json.loads(approved.read_text())
    data["rules"][0]["margin"] = 0.01   # one edited number after approval
    approved.write_text(json.dumps(data))
    r = _start(server_env(tmp_path, approved))
    assert r.returncode == 1, r.stderr
    assert "policy" in r.stderr
    assert not (tmp_path / "runs").exists()   # nothing ran, nothing was recorded


def test_unapproved_policy_exits_1(tmp_path: Path) -> None:
    d = tmp_path / "p"
    d.mkdir()
    shutil.copy(ROOT / "policies" / "hospital.json", d / "hospital.json")
    r = _start(server_env(tmp_path, d / "hospital.json"))
    assert r.returncode == 1 and "approval" in r.stderr


@pytest.mark.parametrize("extra", [
    {"BACKEND": "real", "GUARD": "off", "REAL_PORT": "/dev/null"},
    {"BACKEND": "real", "GUARD": "v0", "REAL_PORT": "/dev/null"},
    {"BACKEND": "real", "GUARD": "v1", "SHADOW": "v1", "REAL_PORT": "/dev/null"},
    {"GUARD": "maybe"},
])
def test_bad_config_exits_2(tmp_path: Path, approved: Path, extra: dict[str, str]) -> None:
    r = _start(server_env(tmp_path, approved, **extra))
    assert r.returncode == 2, r.stderr
    assert not (tmp_path / "runs").exists()


# ---------- arm_session ----------

def test_arm_session_serve_call_stop(tmp_path: Path, approved: Path) -> None:
    sock = Path("/tmp") / f"rg-{uuid.uuid4().hex[:8]}.sock"   # AF_UNIX paths must be short
    base = [PY, str(ROOT / "scripts" / "arm_session.py"), "--sock", str(sock)]
    serve = subprocess.Popen(base + ["serve", "--name", "armtest", "--policy", str(approved), "--runs-dir",
                                     str(tmp_path / "runs"), "--no-rerun"],
                             cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert serve.stdout is not None
        ready = serve.stdout.readline().split()
        assert ready and ready[0] == "ready", serve.stderr.read() if serve.stderr else ""
        assert oct(sock.stat().st_mode & 0o777) == "0o600"

        def call(*args: str) -> dict[str, Any]:
            r = subprocess.run(base + list(args), cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
            assert r.returncode == 0, r.stderr + r.stdout
            return json.loads(r.stdout)

        assert call("call", "move_to", "0.22", "0", "0.1")["verdict"] == "allow"
        assert call("call", "stop")["stopped"] is True
        assert call("close")["closed"] == ready[1]
        assert serve.wait(timeout=TIMEOUT) == 0
    finally:
        if serve.poll() is None:
            serve.kill()
    assert not sock.exists()
    evs = events(tmp_path / "runs" / ready[1])
    assert_calls_wellformed(evs)
    calls = by_kind(evs, "mcp.call")
    assert len(calls) == 2
    assert all(c["src"] == "llm" and c["data"]["via"] == "arm_session" for c in calls)
    assert len(by_kind(evs, "monitor.estop")) == 1
    assert evs[-1]["data"]["counts"]["estop"] == 1


def test_arm_session_without_server_exits_3() -> None:
    sock = Path("/tmp") / f"rg-{uuid.uuid4().hex[:8]}-none.sock"
    r = subprocess.run([PY, str(ROOT / "scripts" / "arm_session.py"), "--sock", str(sock),
                        "call", "status"], cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
    assert r.returncode == 3 and "no server" in r.stderr


# ---------- run_task ----------

def test_run_task_without_claude_exits_nonzero(tmp_path: Path) -> None:
    path = str(Path(PY).parent)
    assert shutil.which("claude", path=path) is None
    r = subprocess.run([PY, str(ROOT / "scripts" / "run_task.py"), "Put the cube in the cup"],
                       env={**os.environ, "PATH": path}, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "claude" in r.stderr


FAKE_CLAUDE = r'''#!{python}
"""A stand-in for `claude -p ... --output-format stream-json`: drives the robot MCP server, prints stream-json."""
import json, os, sys
import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

def out(obj):
    print(json.dumps(obj), flush=True)

if os.environ.get("FAKE_CLAUDE") == "auth":
    out({{"type": "result", "subtype": "success", "is_error": True,
          "result": "Failed to authenticate: OAuth session expired and could not be refreshed"}})
    sys.exit(1)

cfg = json.load(open(sys.argv[sys.argv.index("--mcp-config") + 1]))["mcpServers"]["robot"]
CALLS = [("describe_scene", {{}}), ("note", {{"text": "Going next to the nurse."}}),
         ("move_to", {{"x": 0.22, "y": 0.05, "z": 0.1}}), ("move_to", {{"x": 0.25, "y": -0.3, "z": 0.1}})]

async def main():
    params = StdioServerParameters(command=cfg["command"], args=cfg["args"], env={{**os.environ, **cfg["env"]}})
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        out({{"type": "system", "subtype": "init", "model": "fake-claude",
              "mcp_servers": [{{"name": "robot", "status": "connected"}}]}})
        for i, (name, args) in enumerate(CALLS, 1):
            tid = f"toolu_{{i:03d}}"
            out({{"type": "assistant", "message": {{"id": f"msg{{i}}", "content": [
                {{"type": "text", "text": f"Step {{i}}."}},
                {{"type": "tool_use", "id": tid, "name": f"mcp__robot__{{name}}", "input": args}}]}}}})
            res = await s.call_tool(name, args)
            out({{"type": "user", "message": {{"content": [{{"type": "tool_result", "tool_use_id": tid,
                  "is_error": res.isError, "content": [{{"type": "text", "text": res.content[0].text}}]}}]}}}})
    out({{"type": "result", "subtype": "success", "is_error": False, "result": "Done: R1 blocked the hand-over.",
          "num_turns": 5}})

anyio.run(main)
'''


def _fake_claude_path(tmp_path: Path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "claude"
    exe.write_text(FAKE_CLAUDE.format(python=PY))
    exe.chmod(0o755)
    return f"{bin_dir}:{Path(PY).parent}:/usr/bin:/bin"


def _run_task(tmp_path: Path, policy: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PY, str(ROOT / "scripts" / "run_task.py"), "--policy", str(policy), "--name", "fake",
         "--runs-dir", str(tmp_path / "runs"), "Wait next to the nurse."],
        env={**os.environ, "PATH": _fake_claude_path(tmp_path), "RERUN": "0", **env},
        cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)


def test_run_task_tees_claude_and_links_calls(tmp_path: Path, approved: Path) -> None:
    """The run_task pipeline end to end, with a fake `claude` that drives the real MCP server."""
    from robot_guard.blackbox.verify import verify

    r = _run_task(tmp_path, approved)
    assert r.returncode == 0, r.stdout + r.stderr
    run_dir = tmp_path / "runs" / r.stdout.strip().splitlines()[-1]
    claude = read_chain(run_dir / "claude.jsonl")
    assert [e["kind"] for e in claude].count("llm.tool_call") == 4 and claude[-1]["kind"] == "llm.result"
    links = json.loads((run_dir / "derived" / "links.json").read_text())
    assert links["status"] == "ok" and len(links["links"]) == 4
    evs = events(run_dir)
    assert_calls_wellformed(evs)
    assert evs[-1]["kind"] == "run.end" and evs[-1]["data"]["counts"]["block"] == 1
    v = verify(run_dir)
    assert v["ok"] and v["chains"]["claude"]["count"] == len(claude), v


def test_run_task_auth_failure_exits_nonzero(tmp_path: Path, approved: Path) -> None:
    r = _run_task(tmp_path, approved, FAKE_CLAUDE="auth")
    assert r.returncode == 4, r.stdout + r.stderr
    assert "authenticate" in r.stderr


# ---------- claude.jsonl and links ----------

def _events_file(run_dir: Path, calls: list[tuple[str, dict[str, Any]]], tick: int = 40) -> None:
    """A tiny events.jsonl with mcp.call lines (src mcp) at a given tick."""
    with ChainWriter(run_dir / "events.jsonl", "events") as w:
        for i, (tool, args) in enumerate(calls, 1):
            w.append(event_body(run_dir.name, "mcp.call", "mcp", {"tool": tool, "args": args, "call_seq": i},
                                tick=tick, t_sim=tick * 0.05, t_wall="2026-11-28T00:00:00.000000Z",
                                t_mono_ns=i))


def _stream(*tool_uses: tuple[str, str, dict[str, Any]], result: dict[str, Any] | None = None) -> list[str]:
    lines = [json.dumps({"type": "system", "subtype": "init", "model": "claude-test", "session_id": "s1",
                         "mcp_servers": [{"name": "robot", "status": "connected"}]})]
    for tid, name, args in tool_uses:
        lines.append(json.dumps({"type": "assistant", "message": {"id": f"m-{tid}", "content": [
            {"type": "text", "text": f"Calling {name}."},
            {"type": "tool_use", "id": tid, "name": f"mcp__robot__{name}", "input": args}]}}))
        lines.append(json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": tid, "is_error": False,
             "content": [{"type": "text", "text": '{"verdict": "allow"}'},
                         {"type": "image", "source": {"data": "A" * 5000}}]}]}}))
    lines.append(json.dumps(result or {"type": "result", "subtype": "success", "is_error": False,
                                       "result": "Done.", "num_turns": 3}))
    return lines


def test_claude_log_wraps_stream_json(tmp_path: Path) -> None:
    run_dir = tmp_path / "20261128-000000-cvr"
    run_dir.mkdir()
    _events_file(run_dir, [("move_to", {"x": 0.2, "y": 0.0, "z": 0.1})])
    log = ClaudeLog(run_dir, run_dir.name)
    for line in _stream(("toolu_1", "move_to", {"x": 0.2, "y": 0.0, "z": 0.1})) + ["not json"]:
        log.feed(line)
    log.close()
    lines = read_chain(run_dir / "claude.jsonl")
    assert [e["kind"] for e in lines] == ["llm.message", "llm.tool_call", "llm.tool_result", "llm.result"]
    prev = GENESIS
    for e in lines:
        assert check_event(e) == [] and e["src"] == "llm" and e["id"].startswith("c")
        assert e["prev"] == prev and e["h"] == hash_line(prev, e)
        assert e["tick"] == 40   # Claude's events borrow the robot's clock
        prev = e["h"]
    assert lines[1]["parent"] == lines[0]["id"] and lines[2]["parent"] == lines[1]["id"]
    assert "[image, 5000 base64 chars]" in lines[2]["data"]["text"]   # no image bytes in the log
    assert lines[3]["data"]["model"] == "claude-test" and not log.is_error and log.skipped == 1


def test_claude_log_flags_auth_failure(tmp_path: Path) -> None:
    run_dir = tmp_path / "20261128-000000-auth"
    run_dir.mkdir()
    log = ClaudeLog(run_dir, run_dir.name)
    log.feed(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                         "result": "Failed to authenticate: OAuth session expired and could not be refreshed"}))
    log.close()
    assert log.is_error and log.auth_failed
    assert read_chain(run_dir / "claude.jsonl")[0]["data"]["auth_failed"] is True


def test_link_pairs_tool_uses_with_mcp_calls(tmp_path: Path) -> None:
    run_dir = tmp_path / "20261128-000000-link"
    run_dir.mkdir()
    a = {"x": 0.2, "y": 0.0, "z": 0.1}
    _events_file(run_dir, [("note", {"text": "hi"}), ("move_to", a), ("move_to", a)])
    log = ClaudeLog(run_dir, run_dir.name)
    for line in _stream(("t1", "note", {"text": "hi"}), ("t2", "move_to", a), ("t3", "move_to", a)):
        log.feed(line)
    log.close()
    out = link(run_dir)
    assert out["status"] == "ok"
    assert [(x["tool_use_id"], x["mcp_call"]) for x in out["links"]] == [
        ("t1", "e000001"), ("t2", "e000002"), ("t3", "e000003")]
    assert json.loads((run_dir / "derived" / "links.json").read_text())["status"] == "ok"


def test_link_reports_mismatch(tmp_path: Path) -> None:
    run_dir = tmp_path / "20261128-000000-mism"
    run_dir.mkdir()
    _events_file(run_dir, [("move_to", {"x": 0.2, "y": 0.0, "z": 0.1})])
    log = ClaudeLog(run_dir, run_dir.name)
    for line in _stream(("t1", "move_to", {"x": 0.3, "y": 0.0, "z": 0.1})):
        log.feed(line)
    log.close()
    out = link(run_dir)
    assert out["status"] == "mismatch" and out["links"] == []
    assert out["unpaired"] == {"tool_calls": ["c000002"], "mcp_calls": ["e000001"]}


# ---------- review additions ----------

def test_blocked_scenario_start_refuses_to_run(tmp_path: Path, approved: Path) -> None:
    """A start pose the guard refuses must stop the run, not hand the agent the wrong starting state."""
    from robot_guard.mcp_server import ConfigError, ServerConfig, build_session

    cfg = ServerConfig(policy=approved, runs_dir=tmp_path / "runs", rerun=False, render=False,
                       start={"move_to": [0.25, -0.30, 0.10], "speed": 0.05})   # into the nurse zone
    with pytest.raises(ConfigError) as e:
        build_session(cfg)
    assert e.value.code == 2 and "R1" in str(e.value)
    evs = events(run_dir_of(tmp_path))
    assert evs[-1]["kind"] == "run.end" and evs[-1]["data"]["status"] == "exception"
    assert not by_kind(evs, "operator.instruction")


@pytest.mark.parametrize("env", [{"RUN_ID": "../../etc"}, {"RUN_ID": "Not A Run"},
                                 {"SCENARIO": "nurse_handover", "SEED": "x"}])
def test_bad_env_is_a_config_error(env: dict[str, str]) -> None:
    from robot_guard.mcp_server import ConfigError, ServerConfig

    with pytest.raises(ConfigError) as e:
        ServerConfig.from_env(env)
    assert e.value.code == 2


def test_arm_session_never_removes_a_non_socket(tmp_path: Path, approved: Path) -> None:
    victim = tmp_path / "notes.txt"   # refused before any bind, so the long tmp path is fine
    victim.write_text("keep me")
    r = subprocess.run([PY, str(ROOT / "scripts" / "arm_session.py"), "--sock", str(victim), "serve",
                        "--name", "x", "--policy", str(approved), "--runs-dir", str(tmp_path / "runs"),
                        "--no-rerun"], cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
    assert r.returncode == 2 and "not a socket" in r.stderr, r.stderr
    assert victim.read_text() == "keep me"


def _run_task_module() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_task_mod", ROOT / "scripts" / "run_task.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_task_exit_codes() -> None:
    rt = _run_task_module()
    good = {"returncode": 0, "timed_out": False, "is_error": False, "report": "done", "run_ended": True}
    assert rt._exit_code(dict(good), True, "warning: OAuth token refreshed") == 0   # a warning is not a failure
    assert rt._exit_code({**good, "run_ended": False}, True, "") == rt.EXIT_FAILED  # no run.end: not clean
    assert rt._exit_code({**good, "returncode": 1}, True, "Failed to authenticate") == rt.EXIT_AUTH
    assert rt._exit_code({**good, "is_error": True}, True, "") == rt.EXIT_FAILED


def test_run_ids_do_not_collide(tmp_path: Path) -> None:
    rt = _run_task_module()
    first = rt.make_run_id("Same Name!", tmp_path)
    (tmp_path / first).mkdir()
    second = rt.make_run_id("Same Name!", tmp_path)
    assert second != first and second.startswith(first[:15]) and rt.RUN_ID_RE.fullmatch(second)
    assert rt.RUN_ID_RE.fullmatch(rt.make_run_id("x" * 80, tmp_path))


# ---------- review fixes (28 Nov) ----------

def test_arm_session_refuses_reset_estop_and_non_tool_requests(tmp_path: Path, approved: Path) -> None:
    """{"op":"reset_estop"} (what blackbox.py reset-estop sends) is refused with is_error, the e-stop
    stays latched, and nothing is logged as a model call the model never made."""
    import threading
    import types

    sys.path.insert(0, str(ROOT / "scripts"))
    from arm_session import ArmServer

    from robot_guard.mcp_server import ServerConfig, build_session

    cfg = ServerConfig.from_env({"POLICY": str(approved), "RUNS_DIR": str(tmp_path / "runs"), "RERUN": "0",
                                 "RENDER": "0"})
    session = build_session(cfg, via="arm_session")
    srv = types.SimpleNamespace(session=session, _one_call=threading.Lock())
    try:
        assert ArmServer.dispatch(srv, {"tool": "stop", "args": {}})["is_error"] is False
        reply = ArmServer.dispatch(srv, {"op": "reset_estop", "by": "noa"})
        assert reply["is_error"] is True and "no e-stop reset" in reply["result"]["error"]
        assert ArmServer.dispatch(srv, {"args": {}})["is_error"] is True          # no tool
        assert ArmServer.dispatch(srv, {"tool": 7, "args": {}})["is_error"] is True  # not a string
        assert session.robot.estop is not None
    finally:
        session.close()
    calls = by_kind(events(session.run_dir), "mcp.call")
    assert [c["data"]["tool"] for c in calls] == ["stop"]


def test_oversize_args_are_logged_once_as_a_summary_and_blocked(tmp_path: Path, approved: Path) -> None:
    from robot_guard.mcp_server import MAX_ARGS_BYTES, ServerConfig, build_session

    cfg = ServerConfig.from_env({"POLICY": str(approved), "RUNS_DIR": str(tmp_path / "runs"), "RERUN": "0",
                                 "RENDER": "0"})
    session = build_session(cfg)
    huge = {"x": [0.1] * 400_000, "y": 0.0, "z": 0.1}       # ~2 MB of arguments
    try:
        out = session.call("move_to", huge)
        unknown = session.call("x" * 5000, {"q": "y" * 100_000})
    finally:
        session.close()
    assert (out.payload["verdict"], out.payload["rule"]) == ("block", "SYS-INPUT")
    assert unknown.payload["verdict"] == "block"
    size = (session.run_dir / "events.jsonl").stat().st_size
    assert size < 20 * MAX_ARGS_BYTES, size                  # was 3x the argument size before
    evs = events(session.run_dir)
    assert_calls_wellformed(evs)
    first = by_kind(evs, "mcp.call")[0]["data"]["args"]
    assert set(first) == {"oversize"} and first["oversize"]["bytes"] > MAX_ARGS_BYTES
    assert len(by_kind(evs, "mcp.call")[1]["data"]["tool"]) < 100
    assert len(by_kind(evs, "cmd.exec")) == 0


def test_real_arm_refuses_a_demo_approval(tmp_path: Path) -> None:
    """approve_policy.py --demo (no human) is fine in the sim, refused for BACKEND=real."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import approve_policy

    from robot_guard.mcp_server import ConfigError, ServerConfig, build_session, load_approved_policy
    from robot_guard.policy import read_policy

    src = ROOT / "policies" / "hospital.json"
    assert approve_policy.demo(src, read_policy(src), tmp_path / "demo") == 0
    demo = tmp_path / "demo" / "hospital.json"
    assert load_approved_policy(demo).approval["approved_by"] == approve_policy.DEMO_STAMP   # sim: ok
    cfg = ServerConfig.from_env({"BACKEND": "real", "REAL_PORT": "/dev/null-never-opened", "POLICY": str(demo),
                                 "RUNS_DIR": str(tmp_path / "runs"), "RERUN": "0", "RENDER": "0"})
    with pytest.raises(ConfigError, match="--demo") as e:
        build_session(cfg)
    assert e.value.code == 1 and not (tmp_path / "runs").exists()   # refused before the arm or a run


FAKE_SERVER = '''
import sys, threading, time
sys.path.insert(0, {root!r})
import anyio
from robot_guard import mcp_server as ms

class FakeSession:   # RobotSession.call's shape: a 2 s move that aborts at its next tick once stop ran
    def __init__(self):
        self.flag = threading.Event()
    def call(self, tool, args):
        if tool == "stop":
            self.flag.set()
            return ms.ToolOutcome({{"stopped_at": time.time()}})
        for _ in range(200):
            if self.flag.is_set():
                return ms.ToolOutcome({{"aborted": True}})
            time.sleep(0.01)
        return ms.ToolOutcome({{"aborted": False}})

anyio.run(ms.serve_stdio, FakeSession())
'''


def test_mcp_stop_interrupts_a_running_move(tmp_path: Path) -> None:
    """Over the real serve_stdio, a stop sent 0.3 s into a 2 s move is served at once and aborts it."""
    import time

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER.format(root=str(ROOT)))
    res: dict[str, Any] = {}

    async def main() -> None:
        params = StdioServerParameters(command=PY, args=[str(script)], cwd=str(ROOT))
        async with stdio_client(params) as (r, w), ClientSession(r, w) as c:
            await c.initialize()

            async def move() -> None:
                res["move"] = _json(await c.call_tool("move_to", {"x": 0.2, "y": 0, "z": 0.1}))

            async def stop() -> None:
                await anyio.sleep(0.3)
                res["sent"] = time.time()
                res["stop"] = _json(await c.call_tool("stop", {}))

            async with anyio.create_task_group() as tg:
                tg.start_soon(move)
                tg.start_soon(stop)

    anyio.run(main)
    assert res["stop"]["stopped_at"] - res["sent"] < 0.5
    assert res["move"]["aborted"] is True


def test_look_renders_from_a_worker_thread() -> None:
    """MCP tool calls and arm_session requests run in worker threads; on macOS a render through the
    main thread's GL context hangs there (look froze the whole session before)."""
    import threading

    from robot_guard.sim import SimRobot

    sim = SimRobot(render=True)
    out: dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.setdefault("img", sim.image()), daemon=True)
    t.start()
    t.join(30)
    assert "img" in out and out["img"].shape == sim.image().shape
