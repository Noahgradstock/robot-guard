"""WP3 crash safety: SIGTERM/SIGINT close the run cleanly; SIGKILL leaves a valid, parseable record."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from robot_guard.blackbox.verify import verify
from tests.conftest import ROOT

# A recorder process: 3 commands with real sim ticks, then "READY", then it keeps
# logging (state rows and notes) until it is signalled, so the signal lands mid-write.
CHILD = textwrap.dedent("""
    import json, sys
    import mujoco
    from robot_guard.recorder import Recorder
    from robot_guard.sim import SimRobot

    policy = json.load(open(sys.argv[2]))
    rec = Recorder("crash", policy, runs_dir=sys.argv[1], rerun=False, guard_impl="v0")
    sim = SimRobot(render=False)

    def tick():
        for _ in range(10):
            mujoco.mj_step(sim.m, sim.d)
        mujoco.mj_forward(sim.m, sim.d)
        rec.on_step(sim)

    for i in range(3):
        req = rec.event("cmd.request", "script", {"cmd": {"op": "move_to", "target": [0.2, 0.0, 0.1]},
                                                 "from": None, "guard_input": None})
        rec.event("guard.decision", "guard", {"verdict": "allow", "command": {}, "impl": "v0", "enforced": True,
                  "rule_id": None, "rule_text": None, "reason": None, "hits": [], "clearance": {},
                  "speed_in": 0.1, "speed_out": 0.1, "checks": 6, "plan": None, "body_checker": "none",
                  "guard_code_sha256": "", "policy_sha256": "", "latency_us": 1, "request": req})
        t0 = rec.tick
        for _ in range(5):
            tick()
        rec.event("cmd.exec", "robot", {"request": req, "tick_start": t0, "tick_end": rec.tick,
                                        "result": {"ok": True}})
    print("READY", rec.run_dir, flush=True)
    while True:
        tick()
        rec.note("still here")
""")


@pytest.fixture(autouse=True)
def key_home(tmp_path, monkeypatch) -> Path:
    """Children seal with this key; verify here compares against the same key (key_trusted)."""
    home = tmp_path / "keyhome"
    monkeypatch.setenv("ROBOT_GUARD_HOME", str(home))
    return home


def start_child(tmp_path: Path) -> tuple[subprocess.Popen[str], Path]:
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    runs = tmp_path / "runs"
    env = {**os.environ, "ROBOT_GUARD_HOME": str(tmp_path / "keyhome"), "PYTHONPATH": str(ROOT)}
    proc = subprocess.Popen([sys.executable, str(script), str(runs), str(ROOT / "policies" / "hospital.json")],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if not line.startswith("READY"):
        proc.kill()
        pytest.fail(f"child did not start: {line!r} {proc.stderr.read() if proc.stderr else ''}")
    return proc, Path(line.split(maxsplit=1)[1].strip())


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_writes_run_end_and_both_summaries(tmp_path, sig):
    proc, run_dir = start_child(tmp_path)
    proc.send_signal(sig)
    assert proc.wait(timeout=30) == 0
    v = verify(run_dir)
    print(f"\n{sig.name}: events {v['chains']['events']['count']}, state rows {v['chains']['state']['count']}")
    assert v["ok"] and v["terminated"] and v["status"] == "signal" and v["heads_ok"]
    assert v["sealed"] and v["sig_ok"] and v["key_trusted"]
    for path in (run_dir / "summary.json", run_dir.parent / f"{run_dir.name}.summary.json"):
        summary = json.loads(path.read_text())
        assert summary["status"] == "signal" and summary["counts"]["allow"] == 3


def test_sigkill_leaves_valid_prefix_and_parseable_summary(tmp_path):
    proc, run_dir = start_child(tmp_path)
    proc.send_signal(signal.SIGKILL)
    assert proc.wait(timeout=30) == -signal.SIGKILL
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "running" and summary["counts"]["allow"] == 3
    v = verify(run_dir)
    events = v["chains"]["events"]
    print(f"\nSIGKILL: events {events['count']} (truncated tail {events['truncated_tail']}), "
          f"state rows {v['chains']['state']['count']}")
    assert v["terminated"] is False and v["heads_ok"] is None and v["sealed"] is False
    assert all(c["first_bad_seq"] is None for c in v["chains"].values())
    assert v["chain_ok"] and not v["ok"]   # intact prefix; unsealed, so not verified
    assert events["count"] >= summary["events"]


def test_uncaught_exception_closes_run_as_exception(tmp_path):
    script = tmp_path / "boom.py"
    script.write_text(textwrap.dedent("""
        import json, sys
        from robot_guard.recorder import Recorder
        rec = Recorder("boom", json.load(open(sys.argv[2])), runs_dir=sys.argv[1], rerun=False)
        print(rec.run_dir, flush=True)
        raise RuntimeError("controller crashed")
    """))
    env = {**os.environ, "ROBOT_GUARD_HOME": str(tmp_path / "keyhome"), "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, str(script), str(tmp_path / "runs"), str(ROOT / "policies" / "hospital.json")],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 1 and "controller crashed" in out.stderr
    run_dir = Path(out.stdout.strip())
    v = verify(run_dir)
    assert v["ok"] and v["terminated"] and v["status"] == "exception"
    events = [json.loads(raw) for raw in (run_dir / "events.jsonl").read_bytes().splitlines()]
    error = next(e for e in events if e["kind"] == "error")
    assert error["data"] == {"where": "uncaught", "type": "RuntimeError", "msg": "controller crashed"}
    assert events[-1]["data"]["closed_by"] == "atexit"


def test_signal_handlers_installed_after_a_worker_thread_recorder(tmp_path):
    """A first recorder made in a worker thread cannot install handlers; the next main-thread one must."""
    script = tmp_path / "thread_first.py"
    script.write_text(textwrap.dedent("""
        import json, sys, threading, time
        from robot_guard.recorder import Recorder
        policy = json.load(open(sys.argv[2]))
        made = []
        t = threading.Thread(target=lambda: made.append(Recorder("worker", policy, runs_dir=sys.argv[1], rerun=False)))
        t.start(); t.join()
        made[0].close()
        rec = Recorder("main", policy, runs_dir=sys.argv[1], rerun=False)
        print("READY", rec.run_dir, flush=True)
        while True:
            rec.note("waiting"); time.sleep(0.01)
    """))
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.Popen([sys.executable, str(script), str(tmp_path / "runs"), str(ROOT / "policies" / "hospital.json")],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert line.startswith("READY"), proc.stderr.read() if proc.stderr else ""
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    v = verify(Path(line.split(maxsplit=1)[1].strip()))
    assert v["ok"] and v["status"] == "signal"
