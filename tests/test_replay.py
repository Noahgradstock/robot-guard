"""WP5: replay re-decides every logged guard decision from the log alone.

A small real run is recorded here through GuardedRobot (guard v1 + body checker,
shadow v0) with a minimal chained sink, so the test does not depend on the
recorder. examples/runs/* are replayed too once WP7 has committed them.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from robot_guard.blackbox.replay import replay
from robot_guard.blackbox.schema import ChainWriter, event_body, sha256_hex
from robot_guard.contracts import LIMITS

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted(p for p in (ROOT / "examples" / "runs").glob("*") if (p / "events.jsonl").is_file())

COMMANDS = [
    {"op": "open_gripper"},
    {"op": "move_to", "target": [0.15, -0.179, 0.12], "speed": 0.05},     # S1: open jaw into 'person'
    {"op": "close_gripper"},
    {"op": "move_to", "target": [0.22, 0.0, 0.10], "speed": 0.2},          # speed clamp
    {"op": "move_to", "target": [float("nan"), 0.0, 0.1], "speed": 0.1},  # SYS-INPUT
    {"op": "set_joints"},                                                 # SYS-OP
]


class ChainSink:
    """The smallest Sink: chained events.jsonl, tick from the robot, run.end on close."""

    def __init__(self, run_dir: Path, robot) -> None:
        run_dir.mkdir(parents=True)
        self.run_id, self.run_dir, self.robot = run_dir.name, run_dir, robot
        self.w = ChainWriter(run_dir / "events.jsonl", "events")

    def event(self, kind: str, src: str, data: dict, *, parent: str | None = None) -> str:
        tick = int(getattr(self.robot, "tick", 0))
        body = event_body(self.run_id, kind, src, data, tick=tick, t_sim=round(tick * 0.05, 2),
                          t_wall="2026-11-28T00:00:00.000000Z", t_mono_ns=0, parent=parent)
        return self.w.append(body)["id"]

    def on_step(self, sim) -> None:
        pass

    def close(self, status: str = "ok") -> dict:
        self.event("run.end", "recorder", {"status": status, "counts": {}, "success": True, "ticks": 0,
                                           "heads": {"events": self.w.head}})
        self.w.close()
        return {}


@pytest.fixture(scope="module")
def real_run(tmp_path_factory) -> Path:
    """A short run recorded by the real guard v1 (+ mj-geomdistance body) with shadow v0."""
    pytest.importorskip("robot_guard.body")
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.controller import GuardedRobot
    from robot_guard.guard import CODE_SHA256, Guard
    from robot_guard.policy import load_policy
    from robot_guard.sim import SCENE, SimRobot

    policy = load_policy(ROOT / "policies" / "hospital.json", require_approval=False)
    sim = SimRobot(render=False)
    sink = ChainSink(tmp_path_factory.mktemp("runs") / "replay-real", sim)
    sink.event("run.start", "recorder", {
        "schema": 1, "backend": "sim", "rig_id": "so101-sim", "task": "replay test", "seed": 0, "model": "script",
        "guard_impl": "v1", "enforced": True, "shadows": ["v0"], "guard_code_sha256": CODE_SHA256,
        "body_checker": "mj-geomdistance", "policy_sha256": policy.sha256, "policy_approval": None,
        "git_sha": "0" * 40, "git_dirty": True, "scene_sha256": sha256_hex(SCENE.read_bytes()), "mjcf_sha256": "",
        "units": {"len": "m", "angle": "rad"}, "rate_hz": 20, "limits": dataclasses.asdict(LIMITS)})
    sink.event("policy.loaded", "recorder", policy.loaded_event())
    robot = GuardedRobot(sim, Guard(policy, body=MjGeomDistanceBody(sim.m)), sink, impl="v1", shadows=("v0",))
    verdicts = [robot.execute(c)["verdict"] for c in COMMANDS]
    sink.close()
    assert "block" in verdicts and "allow" in verdicts
    return sink.run_dir


def _rechain(run: Path, edit) -> None:
    """Apply ``edit(lines)`` to events.jsonl and write it back as a valid chain."""
    path = run / "events.jsonl"
    lines = [json.loads(ln) for ln in path.read_text().splitlines()]
    edit(lines)
    path.replace(run / "events.orig.jsonl")
    with ChainWriter(path, "events") as w:
        for line in lines:
            w.append(line)


def test_real_run_replays_identically(real_run):
    res = replay(real_run)
    print(f"\nreplay of a recorded v1+shadow-v0 run: {res['identical']}/{res['n']} identical, "
          f"scene_match={res['scene_match']}")
    assert res["status"] == "ok", res["diffs"][:3]
    assert res["n"] == 2 * len(COMMANDS) and res["identical"] == res["n"]
    assert res["scene_match"] is True


def test_tampered_decision_is_a_diff(real_run, tmp_path):
    run = Path(shutil.copytree(real_run, tmp_path / "tampered"))

    def flip_first_block(lines: list[dict]) -> None:
        dec = next(ln for ln in lines if ln["kind"] == "guard.decision" and ln["data"]["verdict"] == "block")
        dec["data"]["verdict"] = "allow"

    _rechain(run, flip_first_block)
    res = replay(run)
    assert res["status"] == "diff" and res["identical"] == res["n"] - 1
    assert any(d["field"] == "verdict" and d["logged"] == "allow" and d["replayed"] == "block" for d in res["diffs"])


def test_policy_comes_from_the_log(real_run, tmp_path):
    run = Path(shutil.copytree(real_run, tmp_path / "policy-edit"))

    def loosen_r1(lines: list[dict]) -> None:
        pol = next(ln for ln in lines if ln["kind"] == "policy.loaded")
        next(r for r in pol["data"]["rules"] if r["id"] == "R1")["margin"] = 0.0

    _rechain(run, loosen_r1)
    res = replay(run)
    assert res["status"] == "error" and "PolicyError" in res["error"]


def test_synthetic_fixture_is_not_replayed(run_demo):
    res = replay(run_demo)
    assert res["status"] == "synthetic" and res["n"] == res["identical"] == 0 and res["skipped"] > 0


@pytest.mark.parametrize("run", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_example_runs_replay_identically(run):
    res = replay(run)
    assert res["status"] == "ok" and res["identical"] == res["n"], res["diffs"][:3]


def test_broken_chain_is_not_ok(real_run, tmp_path):
    """A partial last line: the verified prefix replays identically, but the run is not ok."""
    run = Path(shutil.copytree(real_run, tmp_path / "partial"))
    with open(run / "events.jsonl", "ab") as f:
        f.write(b'{"seq": 99, "half')
    res = replay(run)
    assert res["identical"] == res["n"] > 0
    assert res["status"] == "error" and res["chain_ok"] is False and "not intact" in res["error"]


def test_run_start_policy_hash_must_match(real_run, tmp_path):
    run = Path(shutil.copytree(real_run, tmp_path / "start-hash"))

    def other_hash(lines: list[dict]) -> None:
        next(ln for ln in lines if ln["kind"] == "run.start")["data"]["policy_sha256"] = "f" * 64

    _rechain(run, other_hash)
    res = replay(run)
    assert res["status"] == "error" and "run.start says" in res["error"]
