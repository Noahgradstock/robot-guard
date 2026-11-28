"""A plain MCP client for the robot server, over stdio. No Claude anywhere.

    # 1. Smoke test: start the server, list its tools, read status and the scene, hang up.
    uv run python scripts/mcp_client.py smoke [--policy P] [--move]
    BACKEND=real REAL_DRY_RUN=1 uv run python scripts/mcp_client.py smoke --move   # real-arm path, no port

    # 2. Scripted agent (the stage fallback when Claude is unavailable): the scenario's
    #    agent_fixture tool calls, sent one by one over MCP to the real server.
    uv run python scripts/mcp_client.py replay nurse_handover --guard v1 --name nurse-mcp-v1 [--pace 1.5]

Both start ``python -m robot_guard.mcp_server`` exactly as Claude Code does (same
module, same environment variables), so a pass here means Claude Code will see
the same nine tools. The server still refuses to start without an approved policy
(exit 1); ``--policy`` points it at another approved copy (e.g. the labelled demo copy).

``replay`` labels the run honestly: ``run.start.model`` is
"scripted fixture: tool calls replayed from scenarios/<file> over MCP stdio". Steps
with ``"on": "<verdict>"`` run only when the latest unconditional step got that
verdict (the scripted reaction to a block), as in ``scripts/scenario.py``.

Environment passed through to the server when set: BACKEND, REAL_PORT, REAL_ID,
REAL_DRY_RUN, RUNS_DIR, RERUN, RENDER, MUJOCO_GL.
Exit codes: 0 ok, 1 the server refused to start or a check failed, 2 bad arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_guard.mcp_server import TOOL_SPECS  # noqa: E402

PASS_ENV = ("BACKEND", "REAL_PORT", "REAL_ID", "REAL_DRY_RUN", "RUNS_DIR", "RERUN", "RENDER", "MUJOCO_GL")
REPLAY_LABEL = "scripted fixture: tool calls replayed from scenarios/{file} over MCP stdio"


def server_env(extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "USER", "TMPDIR", "LANG") or k in PASS_ENV}
    env["PYTHONPATH"] = str(ROOT)
    env.update({k: v for k, v in extra.items() if v})
    return env


def _payload(result: Any) -> dict[str, Any]:
    """The JSON a tool returned (an image becomes {"image_bytes": n})."""
    c = result.content[0] if result.content else None
    if c is None:
        return {}
    if c.type == "text":
        try:
            return json.loads(c.text)
        except json.JSONDecodeError:
            return {"text": c.text}
    return {"image_bytes": len(getattr(c, "data", "") or "")}


async def _session(env: dict[str, str], body: Any) -> Any:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "robot_guard.mcp_server"], env=env,
                                   cwd=str(ROOT))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        await s.initialize()
        return await body(s)


# ---------- smoke ----------

async def _smoke(s: Any, move: bool) -> list[str]:
    fails = []
    names = [t.name for t in (await s.list_tools()).tools]
    print(f"tools ({len(names)}): {', '.join(names)}")
    if sorted(names) != sorted(TOOL_SPECS):
        fails.append(f"FAIL tool list differs from TOOL_SPECS: {sorted(set(names) ^ set(TOOL_SPECS))}")
    st = _payload(await s.call_tool("status", {}))
    print(f"status: run {st.get('run_id')} backend {st.get('backend')} guard {st.get('guard')} "
          f"policy {str(st.get('policy_sha256'))[:12]} approved_by {st.get('approved_by')!r} estop {st.get('estop')}")
    if not st.get("approved_by"):
        fails.append("FAIL status shows no approval")
    scene = _payload(await s.call_tool("describe_scene", {}))
    print(f"describe_scene: keys {sorted(scene)[:8]}")
    if not scene:
        fails.append("FAIL describe_scene returned nothing")
    if move:
        out = _payload(await s.call_tool("home", {}))
        res = out.get("result") or {}
        print(f"home: verdict {out.get('verdict')} ok {res.get('ok')} error_m {res.get('error_m')} "
              f"fault {res.get('fault')}")
        if out.get("verdict") == "block" or not res.get("ok"):
            fails.append(f"FAIL home did not complete: {out.get('reason') or res}")
    return fails


# ---------- replay ----------

async def _replay(s: Any, steps: Any, pace: float) -> int:
    trigger = None
    n = 0
    for step in steps:
        if step.on is not None and step.on != trigger:
            continue
        if n:
            time.sleep(pace)
        n += 1
        out = _payload(await s.call_tool(step.tool, dict(step.args)))
        verdict = out.get("verdict")
        if step.on is None and verdict in ("allow", "modify", "block"):
            trigger = verdict
        line = f"[{n}] {step.tool}({json.dumps(dict(step.args))[1:-1]})"
        if verdict:
            line += f" -> {verdict.upper()}"
        if out.get("rule"):
            line += f" {out['rule']}: {out.get('reason')}"
        res = out.get("result") or {}
        if res:
            line += f" | ok={res.get('ok')}"
            if res.get("grasp"):
                line += f" ({res['grasp']})"
        print(line, flush=True)
    st = _payload(await s.call_tool("status", {}))
    return st.get("run_id")


def main(argv: list[str] | None = None) -> int:
    import anyio

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("smoke", help="list tools, read status and scene")
    sm.add_argument("--policy", help="approved policy JSON (default policies/hospital.json)")
    sm.add_argument("--move", action="store_true", help="also send one guarded move (home)")
    sm.add_argument("--name", default="mcp-smoke")
    rp = sub.add_parser("replay", help="scripted agent: replay a scenario's fixture over MCP")
    rp.add_argument("scenario")
    rp.add_argument("--guard", default="v1", choices=["v1", "v0", "off"])
    rp.add_argument("--shadow", choices=["v1"])
    rp.add_argument("--name")
    rp.add_argument("--policy")
    rp.add_argument("--pace", type=float, default=0.0, help="seconds between tool calls (for a watchable demo)")
    a = ap.parse_args(argv)

    if a.cmd == "smoke":
        env = server_env({"RUN_NAME": a.name, "POLICY": a.policy or "", "MODEL": "mcp_client smoke (no model)"})
        try:
            fails = anyio.run(_session, env, lambda s: _smoke(s, a.move))
        except Exception as e:   # the server exited (policy, config, backend): its stderr is above
            print(f"FAIL the server did not serve: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print("\n".join(fails) if fails else "SMOKE OK")
        return 1 if fails else 0

    from scripts.scenario import ScenarioError, load_scenario

    if a.shadow and a.guard == "v1":
        ap.error("--shadow v1 needs --guard v0 or off")
    try:
        sc = load_scenario(a.scenario)
    except ScenarioError as e:
        ap.error(str(e))
    env = server_env({"RUN_NAME": a.name or f"{a.scenario}-mcp-{a.guard}", "SCENARIO": a.scenario,
                      "GUARD": a.guard, "SHADOW": a.shadow or "", "POLICY": a.policy or "",
                      "MODEL": REPLAY_LABEL.format(file=sc.file)})
    print(f"Operator: {sc.operator}")
    print(f"Agent: scripted fixture ({len(sc.fixture)} steps) over MCP, guard {a.guard}\n")
    try:
        run_id = anyio.run(_session, env, lambda s: _replay(s, sc.fixture, a.pace))
    except Exception as e:
        print(f"FAIL the server did not serve: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"\n(tool calls replayed from a scripted fixture, not a live model)\n{run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
