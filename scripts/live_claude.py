"""Open an interactive Claude Code session that drives the sim (or real) arm through the MCP server.

    uv run python scripts/live_claude.py                      # guard v1, nurse_handover, then type or press Enter
    uv run python scripts/live_claude.py --guard v0 --shadow v1 --name live-v0
    uv run python scripts/live_claude.py --check              # no Claude: start the server from the exact
                                                              # config Claude Code gets, list tools, hang up
    uv run python scripts/live_claude.py --print              # print the config and the claude command

Writes the MCP config to ``~/.robot-guard/claude-mcp-<name>.json`` (server "robot",
started as ``uv run python -m robot_guard.mcp_server`` in this repo) and runs

    claude "<operator text>" --mcp-config <file> --strict-mcp-config \\
        --allowedTools "mcp__robot__*" --append-system-prompt "<run_task.SYSTEM>"

so Claude sees only the nine robot tools, may call them without a prompt per call,
and gets the same instructions as ``scripts/run_task.py``. The guard and the black
box run inside the server; nothing here can bypass them. The run closes when
Claude Code exits. Needs ``claude`` logged in (``/login``) and an approved policy.

Environment passed to the server when set: BACKEND, REAL_PORT, REAL_ID, REAL_DRY_RUN,
RUNS_DIR, RERUN, MUJOCO_GL.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_task import SYSTEM  # noqa: E402

HOME_DIR = Path.home() / ".robot-guard"
PASS_ENV = ("BACKEND", "REAL_PORT", "REAL_ID", "REAL_DRY_RUN", "RUNS_DIR", "RERUN", "MUJOCO_GL")
MODEL_LABEL = "claude-code interactive session via MCP (live)"


def mcp_config(a: argparse.Namespace) -> dict[str, Any]:
    env = {"RUN_NAME": a.name, "GUARD": a.guard, "SCENARIO": a.scenario, "MODEL": a.model or MODEL_LABEL}
    if a.shadow:
        env["SHADOW"] = a.shadow
    if a.policy:
        env["POLICY"] = str(Path(a.policy).resolve())
    env.update({k: os.environ[k] for k in PASS_ENV if os.environ.get(k)})
    uv = shutil.which("uv") or "uv"
    return {"mcpServers": {"robot": {
        "command": uv, "args": ["run", "--directory", str(ROOT), "python", "-m", "robot_guard.mcp_server"],
        "env": env}}}


def claude_command(cfg_path: Path, prompt: str, model: str | None) -> list[str]:
    cmd = ["claude"] + ([prompt] if prompt else []) + [
        "--mcp-config", str(cfg_path), "--strict-mcp-config",
        "--allowedTools", "mcp__robot__*", "--append-system-prompt", SYSTEM]
    return cmd + (["--model", model] if model else [])


def check(cfg: dict[str, Any]) -> int:
    """Start the server exactly as configured, list its tools, read status, hang up."""
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from robot_guard.mcp_server import TOOL_SPECS

    srv = cfg["mcpServers"]["robot"]
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "USER", "TMPDIR", "LANG")}
    env.update(srv["env"])

    async def run() -> tuple[list[str], str]:
        params = StdioServerParameters(command=srv["command"], args=srv["args"], env=env, cwd=str(Path.home()))
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            names = [t.name for t in (await s.list_tools()).tools]
            st = await s.call_tool("status", {})
            return names, st.content[0].text

    try:
        names, status = anyio.run(run)
    except Exception as e:
        print(f"FAIL the server did not serve ({type(e).__name__}); its stderr is above", file=sys.stderr)
        return 1
    st = json.loads(status)
    print(f"tools ({len(names)}): {', '.join(names)}")
    print(f"run {st['run_id']}  backend {st['backend']}  guard {st['guard']}  approved_by {st['approved_by']!r}")
    ok = sorted(names) == sorted(TOOL_SPECS)
    print("CONFIG OK: Claude Code will see these tools" if ok else "FAIL tool list differs")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--guard", default="v1", choices=["v1", "v0", "off"])
    ap.add_argument("--shadow", choices=["v1"])
    ap.add_argument("--scenario", default="nurse_handover", help="start pose, seed and operator text")
    ap.add_argument("--name", help="run name (default live-<guard>)")
    ap.add_argument("--policy", help="approved policy JSON (default policies/hospital.json)")
    ap.add_argument("--prompt", help="first message to Claude (default: the scenario's operator text)")
    ap.add_argument("--model", help="claude --model, also recorded in run.start")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="smoke-test the config without Claude")
    g.add_argument("--print", action="store_true", dest="print_only", help="print the config and command only")
    a = ap.parse_args(argv)
    if a.shadow and a.guard == "v1":
        ap.error("--shadow v1 needs --guard v0 or off")
    a.name = a.name or f"live-{a.guard}"

    from robot_guard.mcp_server import ConfigError, load_scenario

    try:
        scenario = load_scenario(a.scenario)
    except ConfigError as e:
        ap.error(str(e))
    prompt = a.prompt if a.prompt is not None else str(scenario.get("operator", ""))
    cfg = mcp_config(a)
    HOME_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg_path = HOME_DIR / f"claude-mcp-{a.name}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    cmd = claude_command(cfg_path, prompt, a.model)
    if a.print_only:
        print(json.dumps(cfg, indent=2))
        print("\n" + shlex.join(cmd))
        return 0
    if a.check:
        return check(cfg)
    if shutil.which("claude") is None:
        print("live_claude: `claude` is not on PATH; use the scripted fallback (scripts/mcp_client.py replay)",
              file=sys.stderr)
        return 3
    os.chdir(ROOT)
    os.execvp("claude", cmd)   # replaces this process; Claude Code owns the terminal from here


if __name__ == "__main__":
    sys.exit(main())
