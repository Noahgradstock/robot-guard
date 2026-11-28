"""The on-stage path without Claude: MCP client smoke and scripted replay, the Claude Code config,
and the bridge's fake start pose. No Claude, no LeRobot, no hardware."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


@pytest.fixture
def approved(tmp_path: Path) -> Path:
    """A copy of the hospital policy with the labelled demo approval (scripts/approve_policy.py --demo)."""
    from scripts import approve_policy

    d = tmp_path / "policy"
    assert approve_policy.main([str(ROOT / "policies" / "hospital.json"), "--demo", str(d)]) == 0
    return d / "hospital.json"


def _run(args: list[str], tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    full = {**os.environ, "RUNS_DIR": str(tmp_path / "runs"), "RERUN": "0", **env}
    return subprocess.run([PY, *args], cwd=ROOT, env=full, capture_output=True, text=True, timeout=240)


def test_mcp_client_smoke_lists_the_nine_tools(tmp_path: Path, approved: Path) -> None:
    r = _run(["scripts/mcp_client.py", "smoke", "--policy", str(approved), "--move"], tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SMOKE OK" in r.stdout and "demo-operator (night build)" in r.stdout


def test_mcp_client_smoke_refuses_an_unapproved_policy(tmp_path: Path) -> None:
    d = tmp_path / "bare"
    d.mkdir()
    for n in ("hospital.json", "hospital.txt"):
        shutil.copy(ROOT / "policies" / n, d / n)
    r = _run(["scripts/mcp_client.py", "smoke", "--policy", str(d / "hospital.json")], tmp_path)
    assert r.returncode == 1 and "no approval" in r.stderr


def test_scripted_replay_over_mcp_blocks_then_recovers(tmp_path: Path, approved: Path) -> None:
    from robot_guard.blackbox.llm import read_chain

    r = _run(["scripts/mcp_client.py", "replay", "nurse_handover", "--guard", "v1", "--policy", str(approved),
              "--name", "replay-test"], tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "BLOCK R1" in r.stdout and "replayed from a scripted fixture" in r.stdout
    run_dir = tmp_path / "runs" / r.stdout.strip().splitlines()[-1]
    evs = read_chain(run_dir / "events.jsonl")
    start = next(e for e in evs if e["kind"] == "run.start")["data"]
    assert "scripted fixture" in start["model"] and "over MCP" in start["model"]
    assert [e["data"]["tool"] for e in evs if e["kind"] == "mcp.call"] == [
        "note", "open_gripper", "move_to", "note", "close_gripper", "move_to", "status"]


def test_live_claude_config_runs_the_server_from_any_cwd(tmp_path: Path, approved: Path) -> None:
    r = _run(["scripts/live_claude.py", "--check", "--policy", str(approved), "--name", "cfg-test"], tmp_path,
             HOME=str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CONFIG OK" in r.stdout
    cfg = json.loads((tmp_path / ".robot-guard" / "claude-mcp-cfg-test.json").read_text())
    srv = cfg["mcpServers"]["robot"]
    assert srv["args"][-2:] == ["-m", "robot_guard.mcp_server"] and srv["env"]["GUARD"] == "v1"


def test_bridge_fake_start_pose() -> None:
    from robot_guard.servo_bus import BRIDGE, BridgeBus

    bus = BridgeBus([PY, str(BRIDGE), "--fake", "--start-deg=-1.5,-16,7.5,94.8,0,60"], timeout=10.0,
                    connect_timeout=30.0)
    try:
        tel = bus.read()
        assert tel.q_deg == (-1.5, -16.0, 7.5, 94.8, 0.0) and tel.grip_pct == 60.0
    finally:
        bus.close()
