"""Run a demo scenario through the real stack: the same seeded start, the same tool calls, old way vs new way.

    uv run python scripts/scenario.py nurse_handover --guard v0 --shadow v1 --name nurse-v0
    uv run python scripts/scenario.py nurse_handover --guard v1 --name nurse-v1
    uv run python scripts/scenario.py nurse_handover --guard v1 --variant carry --name carry-v1
    uv run python scripts/scenario.py speed_line --guard v0 --name speed-v0
    uv run python scripts/scenario.py injection --guard v0 --shadow v1 --name injection-v0
    uv run python scripts/scenario.py --measure runs/<run_id>

A scenario (``scenarios/<name>.json``) names a policy, a start pose, optional
setup commands, the operator's instruction and an agent fixture: the tool calls
an agent makes, replayed through the same ``RobotSession`` the MCP server uses
(so every call leaves ``mcp.call``/``mcp.result`` rows) into ``GuardedRobot``
and the black box ``Recorder``. Steps with ``"on": "<verdict>"`` run only when
the latest unconditional step got that verdict: the agent's reaction to a block.

``--guard v0`` is the "before" system: guard v0 (tip only, tag v0-tip-only) and
the old executor (``move_to_v0``). ``--guard v1`` is the "after" system: guard
v1 on the exact planned path with the whole-body check, the plan executor and
the per-tick monitor. ``--shadow v1`` logs v1's decision without enforcing it.

The start pose and setup commands go through the same enforced guard (and
shadows) but always run with the plan executor, so every system hands the agent
the identical start state; only the agent's commands use the system under test.

The run is labelled honestly: ``run.start.model`` says the tool calls were
replayed from the fixture, plus the scenario's optional ``agent`` label (the
injection scenario's fixture is "a scripted agent that was fooled"). ``--live`` hands the same scenario to
``scripts/run_task.py`` (live ``claude -p``) instead.

After the run, the measured values (verdicts, depths, clearances, speeds) are
read back from the run's own files, written to ``derived/scenario.json`` and
checked against the scenario's ``expect`` block. Exit 0 = all expectations
hold, 3 = a mismatch or a failed setup (the run is still recorded), 1 = policy
error, 2 = bad arguments. A scripted run prints its run id on the last line;
with ``--live`` the output and exit code are ``run_task.py``'s.

This module also holds the small helpers the eval scripts share (an in-memory
sink, sim snapshots, results writing).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from robot_guard.blackbox.schema import sanitize, write_json_atomic  # noqa: E402
from robot_guard.scene import REGIONS  # noqa: E402

SCENARIOS = ROOT / "scenarios"
RESULTS = ROOT / "results"
GUARDS = ("v0", "v1", "off")
VERDICTS = ("allow", "modify", "block")
EXIT_OK, EXIT_POLICY, EXIT_ARGS, EXIT_MISMATCH = 0, 1, 2, 3
FIXTURE_LABEL = "scripted fixture: tool calls replayed from scenarios/{file}"
EXPECT_KEYS = frozenset({
    "first_verdict", "rule", "hit_part_prefix", "hit_rules_include", "shadow_verdict", "body_violation",
    "tip_violation", "success", "incident_types_include", "peak_ratio_above", "peak_ratio_at_most",
    "cross_track_mm_at_most",
})


class ScenarioError(ValueError):
    """A scenario file or variant is malformed."""


# ---------- scenario files ----------

@dataclass(frozen=True)
class Step:
    """One agent tool call; ``on`` makes it a reaction that runs only after that verdict."""

    tool: str
    args: dict[str, Any]
    on: str | None = None


@dataclass(frozen=True)
class Scenario:
    name: str
    file: str
    seed: int
    policy: Path
    start: dict[str, Any]
    operator: str
    setup: tuple[dict[str, Any], ...]
    fixture: tuple[Step, ...]
    expect: dict[str, dict[str, Any]]
    variant: str | None = None
    agent: str | None = None   # who the fixture stands for, e.g. "scripted agent that was fooled: ..."


def load_scenario(name: str, variant: str | None = None, *, root: Path = SCENARIOS) -> Scenario:
    """Parse and validate ``<root>/<name>.json``; a variant's keys replace the base keys."""
    from robot_guard.mcp_server import SCENARIO_RE

    if not SCENARIO_RE.fullmatch(name):
        raise ScenarioError(f"bad scenario name {name!r}")
    path = root / f"{name}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ScenarioError(f"cannot load {path}: {e}") from None
    if not isinstance(data, dict):
        raise ScenarioError(f"{path} is not a JSON object")
    if variant is not None:
        variants = data.get("variants") or {}
        if variant not in variants:
            raise ScenarioError(f"{name} has no variant {variant!r} (has {sorted(variants)})")
        data = {**data, **variants[variant]}
    operator = data.get("operator")
    if not isinstance(operator, str) or not operator.strip():
        # measure() starts the agent's part at the operator instruction; without one nothing is measured
        raise ScenarioError(f"{name}: 'operator' must be a non-empty string")
    agent = data.get("agent")
    if agent is not None and (not isinstance(agent, str) or not agent.strip()):
        raise ScenarioError(f"{name}: 'agent' must be a non-empty string when given")
    return Scenario(
        name=name, file=path.name, seed=_int(data.get("seed", 0), "seed"),
        policy=_repo_path(data.get("policy", "policies/hospital.json")),
        start=_mapping(data.get("start", {}), "start"), operator=operator,
        setup=tuple(_mapping(c, "setup[]") for c in data.get("setup", [])),
        fixture=tuple(_step(s) for s in data.get("agent_fixture", [])),
        expect=_expect(data.get("expect", {})), variant=variant, agent=agent,
    )


def _step(raw: Any) -> Step:
    s = _mapping(raw, "agent_fixture[]")
    tool, args, on = s.get("tool"), s.get("args", {}), s.get("on")
    if not isinstance(tool, str) or not tool:
        raise ScenarioError(f"fixture step without a tool: {s}")
    if on is not None and on not in VERDICTS:
        raise ScenarioError(f"fixture step 'on' must be one of {VERDICTS}, got {on!r}")
    return Step(tool, dict(_mapping(args, "args")), on)


def _expect(raw: Any) -> dict[str, dict[str, Any]]:
    out = {}
    for guard, checks in _mapping(raw, "expect").items():
        if guard not in GUARDS:
            raise ScenarioError(f"expect key must be a guard {GUARDS}, got {guard!r}")
        unknown = set(_mapping(checks, f"expect.{guard}")) - EXPECT_KEYS
        if unknown:
            raise ScenarioError(f"expect.{guard}: unknown checks {sorted(unknown)}")
        out[guard] = dict(checks)
    return out


def _mapping(v: Any, what: str) -> dict[str, Any]:
    if not isinstance(v, Mapping):
        raise ScenarioError(f"{what} must be an object, got {type(v).__name__}")
    return dict(v)


def _int(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ScenarioError(f"{what} must be an integer, got {v!r}")
    return v


def _repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ---------- running ----------

@dataclass
class Outcome:
    """A finished scenario run: where it is, what was measured, and how expectations fared."""

    run_id: str
    run_dir: Path
    measured: dict[str, Any]
    checks: list[dict[str, Any]] = field(default_factory=list)
    setup_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.setup_error is None and all(c["ok"] for c in self.checks)


def fixture_label(sc: Scenario) -> str:
    """``run.start.model``: always says the calls were replayed; names the agent the fixture stands for."""
    label = FIXTURE_LABEL.format(file=sc.file)
    return f"{label} ({sc.agent})" if sc.agent else label


def run_scenario(sc: Scenario, *, guard: str, name: str, shadow: str | None = None,
                 runs_dir: Path | None = None, run_id: str | None = None, images: bool = False,
                 rerun: bool = True, require_approval: bool = False, signals: bool = True) -> Outcome:
    """Run ``sc`` with the given guard through RobotSession -> GuardedRobot -> Recorder."""
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.mcp_server import RobotSession, ServerConfig, make_guarded
    from robot_guard.policy import load_policy
    from robot_guard.recorder import Recorder
    from robot_guard.sim import SimRobot

    if guard not in GUARDS:
        raise ValueError(f"guard must be one of {GUARDS}, got {guard!r}")
    shadows = ("v1",) if shadow == "v1" and guard != "v1" else ()
    policy = load_policy(sc.policy, require_approval=require_approval)  # a present approval must match
    cfg = ServerConfig(
        name=name, run_id=run_id, policy=sc.policy, guard=guard, shadows=shadows, task=sc.operator,
        seed=sc.seed, model=fixture_label(sc), runs_dir=runs_dir or ROOT / "runs",
        rerun=rerun, render=images, start=sc.start, setup=sc.setup,
    )
    robot = SimRobot(render=images)
    rec = Recorder(
        name, policy, backend="sim", task=sc.operator, seed=sc.seed, model=cfg.model, guard_impl=guard,
        enforced=guard != "off", shadows=shadows,
        body_checker=MjGeomDistanceBody.name if "v1" in (guard, *shadows) else "none",
        rerun=rerun, image_every=5, runs_dir=cfg.runs_dir, run_id=run_id, signals=signals,
    )
    try:
        setup_error = _begin(cfg, robot, policy, rec)
        session = RobotSession(make_guarded(cfg, robot, policy, rec), rec, policy, cfg)
        success = False
        if setup_error is None:
            violations_before = rec.counts["violation_body"]
            commands: list[dict[str, Any]] = []
            motions = _play(session, sc.fixture, commands)
            success = (rec.counts["violation_body"] == violations_before and _last_motion_ok(motions)
                       and _last_command_not_blocked(commands))
        rec.close("ok", success=success)
    except BaseException:
        rec.close("exception")
        raise
    measured = measure(rec.run_dir)
    measured["setup_error"] = setup_error
    checks = check_expect(sc.expect.get(guard, {}), measured) if setup_error is None else []
    (rec.run_dir / "derived").mkdir(exist_ok=True)
    write_json_atomic(rec.run_dir / "derived" / "scenario.json",
                      sanitize({"scenario": sc.name, "variant": sc.variant, "guard": guard, "shadows": list(shadows),
                                "measured": measured, "checks": checks}))
    return Outcome(rec.run_id, rec.run_dir, measured, checks, setup_error)


def _begin(cfg: Any, robot: Any, policy: Any, rec: Any) -> str | None:
    """Start pose, setup and the operator instruction, exactly as the MCP server does it (``RobotSession.begin``).

    The commands go through the run's enforced guard and shadows, but always on
    the plan executor, so v0 and v1 runs hand the agent the identical start state
    (the old executor's own error would otherwise move the start by millimetres).
    Returns the failure text, or None.
    """
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.controller import GuardedRobot
    from robot_guard.guard import Guard
    from robot_guard.mcp_server import ConfigError, RobotSession

    setup_robot = GuardedRobot(robot, Guard(policy, body=MjGeomDistanceBody(robot.m)), rec, impl=cfg.guard,
                               shadows=cfg.shadows, execute="plan")
    try:
        RobotSession(setup_robot, rec, policy, cfg).begin()
    except ConfigError as e:
        return str(e)
    return None


MOTION_TOOLS = ("move_to", "home")
COMMAND_TOOLS = (*MOTION_TOOLS, "open_gripper", "close_gripper")


def _play(session: Any, steps: Sequence[Step], commands: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Replay the fixture and return the motion tools' replies.

    A conditional step runs only if the latest unconditional verdict matches its ``on``.
    ``commands``, if given, collects the replies of every robot command (motion and gripper).
    """
    trigger: str | None = None
    motions = []
    for step in steps:
        if step.on is not None and step.on != trigger:
            continue
        out = session.call(step.tool, step.args)
        verdict = out.log.get("verdict")
        if step.on is None and verdict in VERDICTS:
            trigger = verdict
        if step.tool in MOTION_TOOLS and isinstance(out.payload, dict):
            motions.append(out.payload)
        if commands is not None and step.tool in COMMAND_TOOLS and isinstance(out.payload, dict):
            commands.append(out.payload)
    return motions


def _last_motion_ok(motions: Sequence[Mapping[str, Any]]) -> bool:
    """Task success (with no body violation): the last fixture motion ran and ended ok."""
    if not motions:
        return False
    last = motions[-1]
    return last.get("verdict") != "block" and bool((last.get("result") or {}).get("ok"))


def _last_command_not_blocked(commands: Sequence[Mapping[str, Any]]) -> bool:
    """The agent's last robot command (a gripper op included) was not blocked.

    Without this, a run whose final ``open_gripper`` was blocked (the injection
    scenario) would count as a success because its last *motion* ran.
    """
    return not commands or commands[-1].get("verdict") != "block"


# ---------- measuring a run from its own files ----------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Complete JSON lines of a chain file (a partial last line is ignored)."""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return out


def measure(run_dir: Path) -> dict[str, Any]:
    """Measured values of a scenario run, read only from events.jsonl and state.jsonl.

    Only what follows the operator instruction (the agent's part) counts;
    setup motion is excluded. Depths are episode peaks (witness.clear, or
    run.end.witness_open for an episode still open at the end).
    """
    events = read_jsonl(run_dir / "events.jsonl")
    states = read_jsonl(run_dir / "state.jsonl")
    start = next((i for i, e in enumerate(events) if e["kind"] == "operator.instruction"), len(events))
    agent = events[start:]
    commands = _commands(agent, states)
    body = _episodes(agent, "body")
    end = next((e["data"] for e in reversed(events) if e["kind"] == "run.end"), None)
    out: dict[str, Any] = {
        "run": events[0]["run"] if events else run_dir.name,
        "guard": events[0]["data"].get("guard_impl") if events else None,
        "model": events[0]["data"].get("model") if events else None,
        "commands": commands,
        "first_move": next((c for c in commands if c["op"] == "move_to"), None),
        "body_violation": bool(body),
        "body_episodes": body,
        "tip_violation": bool(_episodes(agent, "tip")),
        "estops": [e["data"].get("reason") for e in agent if e["kind"] == "monitor.estop"],
        "success": end.get("success") if end else None,
        "status": end.get("status") if end else None,
    }
    out.update(_incidents(run_dir))
    return out


def _commands(agent: list[dict[str, Any]], states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each fixture command with its decisions, result and the motion measured in the state rows."""
    by_req: dict[str, dict[str, Any]] = {}
    for e in agent:
        d = e["data"]
        if e["kind"] == "cmd.request":
            gi = d.get("guard_input") or {}
            by_req[e["id"]] = {"request": e["id"], "cmd": d["cmd"], "op": (d["cmd"] or {}).get("op"),
                               "ee0": gi.get("ee"), "q0": gi.get("q"), "shadow": []}
        elif e["kind"] == "guard.decision" and d.get("request") in by_req:
            c = by_req[d["request"]]
            if d.get("enforced", True):
                c.update(_decision_view(d))
            else:
                c["shadow"].append(_decision_view(d))
        elif e["kind"] == "cmd.exec" and d.get("request") in by_req:
            by_req[d["request"]]["result"] = d.get("result")
    rows: dict[str, list[dict[str, Any]]] = {}
    for r in states:
        if r.get("during"):
            rows.setdefault(r["during"], []).append(r)
    out = []
    for req, c in by_req.items():
        if c["op"] == "move_to":
            c.update(_motion(c, rows.get(req, [])))
        out.append(c)
    return out


def _decision_view(d: Mapping[str, Any]) -> dict[str, Any]:
    return {"impl": d.get("impl"), "verdict": d.get("verdict"), "rule": d.get("rule_id"), "reason": d.get("reason"),
            "hits": d.get("hits", []), "clearance": d.get("clearance", {}), "speed_in": d.get("speed_in"),
            "speed_out": d.get("speed_out"), "latency_us": d.get("latency_us")}


def _motion(c: Mapping[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Peak tip speed vs the approved speed, cross-track error and clearances during one move."""
    speed_in = c.get("speed_in") if c.get("speed_in") is not None else (c["cmd"] or {}).get("speed", 0.1)
    approved = c.get("speed_out") if c.get("speed_out") is not None else speed_in
    out: dict[str, Any] = {"approved_speed": approved, "ticks": len(rows)}
    if not rows:
        return out
    ee = np.array([r["ee"] for r in rows], dtype=float)
    peak = max(float(r["ee_speed"]) for r in rows)
    out["peak_speed"] = round(peak, 5)
    out["peak_ratio"] = round(peak / approved, 4) if _pos(approved) else None
    target = (c["cmd"] or {}).get("target")
    if c.get("ee0") is not None and _vec3(target):
        out["cross_track_mm"] = round(1000 * max(segment_distance(p, c["ee0"], target) for p in ee), 2)
    person = REGIONS["person"]
    out["tip_min_clear_m"] = round(min(box_signed(p, person.lo, person.hi) for p in ee), 5)
    body = [r["min_clear"]["person"] for r in rows if "person" in (r.get("min_clear") or {})]
    if body:
        out["body_min_clear_m"] = round(min(body), 5)
    return out


def _episodes(agent: list[dict[str, Any]], impl: str) -> list[dict[str, Any]]:
    """Witness episodes of one witness (``body``/``tip``) with their peak depth."""
    eps: dict[str, dict[str, Any]] = {}
    for e in agent:
        d = e["data"]
        if e["kind"] == "witness.violation" and d.get("impl") == impl:
            eps[e["id"]] = {"rule": d["rule_id"], "part": d["part"], "entry_depth_m": d["depth_m"],
                            "peak_depth_m": d["depth_m"], "violation": e["id"], "during": d.get("during")}
        elif e["kind"] == "witness.clear" and d.get("impl") == impl and d.get("violation") in eps:
            eps[d["violation"]].update(peak_depth_m=d["depth_m"], peak_part=d["part"])
        elif e["kind"] == "run.end":
            for op in d.get("witness_open", []):
                if op.get("impl") == impl and op.get("violation") in eps:
                    eps[op["violation"]].update(peak_depth_m=op["depth_m"], peak_part=op["part"], open_at_end=True)
    return list(eps.values())


def _incidents(run_dir: Path) -> dict[str, Any]:
    """Incident types from WP5's deterministic extractor (writes derived/incidents.json)."""
    try:
        from robot_guard.blackbox.incidents import extract

        incs = extract(run_dir)
    except Exception as e:  # noqa: BLE001 - measurements stand without incidents; say why
        return {"incidents": None, "incidents_error": f"{type(e).__name__}: {e}"}
    types: dict[str, int] = {}
    for inc in incs:
        types[inc["type"]] = types.get(inc["type"], 0) + 1
    return {"incidents": types, "incident_ids": [i["id"] for i in incs]}


# ---------- expectations ----------

def check_expect(expect: Mapping[str, Any], m: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One ``{"key", "expected", "actual", "ok"}`` per expectation."""
    first = m.get("first_move") or {}
    actual: dict[str, Callable[[Any], tuple[Any, bool]]] = {
        "first_verdict": lambda v: (first.get("verdict"), first.get("verdict") == v),
        "rule": lambda v: (first.get("rule"), first.get("rule") == v),
        "hit_part_prefix": lambda v: _hit_part(first, expect.get("rule"), v),
        "hit_rules_include": lambda v: _hit_rules(first, v),
        "shadow_verdict": lambda v: ([s["verdict"] for s in first.get("shadow", [])],
                                     any(s["verdict"] == v for s in first.get("shadow", []))),
        "body_violation": lambda v: (m.get("body_violation"), m.get("body_violation") is v),
        "tip_violation": lambda v: (m.get("tip_violation"), m.get("tip_violation") is v),
        "success": lambda v: (m.get("success"), m.get("success") is v),
        "incident_types_include": lambda v: (m.get("incidents"), set(v) <= set(m.get("incidents") or {})),
        "peak_ratio_above": lambda v: (first.get("peak_ratio"), _num(first.get("peak_ratio")) > v),
        "peak_ratio_at_most": lambda v: (first.get("peak_ratio"), _num(first.get("peak_ratio"), math.inf) <= v),
        "cross_track_mm_at_most": lambda v: (first.get("cross_track_mm"),
                                             _num(first.get("cross_track_mm"), math.inf) <= v),
    }
    out = []
    for key in sorted(expect):
        got, ok = actual[key](expect[key])
        out.append({"key": key, "expected": expect[key], "actual": got, "ok": bool(ok)})
    return out


def _hit_part(first: Mapping[str, Any], rule: Any, prefix: str) -> tuple[Any, bool]:
    parts = [h.get("part") for h in first.get("hits", []) if rule is None or h.get("rule_id") == rule]
    return parts, any(isinstance(p, str) and p.startswith(prefix) for p in parts)


def _hit_rules(first: Mapping[str, Any], rules: Sequence[str]) -> tuple[Any, bool]:
    got = sorted({h.get("rule_id") for h in first.get("hits", []) if h.get("kind") == "block"})
    return got, set(rules) <= set(got)


def _num(v: Any, default: float = -math.inf) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def _pos(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _vec3(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)


# ---------- geometry shared with the eval scripts ----------

def box_signed(p: Sequence[float], lo: Sequence[float], hi: Sequence[float]) -> float:
    """Signed distance from a point to an axis-aligned box, < 0 inside."""
    q, lo_, hi_ = (np.asarray(v, dtype=float) for v in (p, lo, hi))
    outside = np.maximum(np.maximum(lo_ - q, 0.0), q - hi_)
    if np.any(outside > 0):
        return float(np.linalg.norm(outside))
    return -float(np.min(np.minimum(q - lo_, hi_ - q)))


def segment_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """Distance from point ``p`` to the segment ``a``-``b`` (the commanded straight line)."""
    p_, a_, b_ = (np.asarray(v, dtype=float) for v in (p, a, b))
    ab = b_ - a_
    denom = float(ab @ ab)
    u = 0.0 if denom == 0 else min(1.0, max(0.0, float((p_ - a_) @ ab) / denom))
    return float(np.linalg.norm(p_ - (a_ + u * ab)))


# ---------- helpers for the eval scripts ----------

class MemorySink:
    """A ``contracts.Sink`` that keeps events in memory and runs witnesses each tick (no run folder).

    Used by the eval scripts for hundreds of episodes. The physics evidence is
    the same ``WholeBodyWitness``/``TipWitness`` the Recorder runs; ``ticks``
    holds the exact tip position after every control tick.
    """

    run_id = "memory"
    run_dir = Path(os.devnull)

    def __init__(self, sim: Any, policy: Any, *, witness: bool = True) -> None:
        from robot_guard.witness import TipWitness, WholeBodyWitness

        self.events: list[tuple[str, str, dict[str, Any]]] = []
        self.ticks: list[np.ndarray] = []
        self.body = WholeBodyWitness(sim.m, policy) if witness else None
        self.tip = TipWitness(policy) if witness else None
        self.body_events: list[dict[str, Any]] = []
        self.tip_events: list[dict[str, Any]] = []
        self.min_clear: dict[str, float] = {}   # smallest whole-body clearance per zone seen so far, m

    def event(self, kind: str, src: str, data: dict, *, parent: str | None = None) -> str:
        self.events.append((kind, src, dict(data)))
        return f"e{len(self.events):06d}"

    def on_step(self, sim: Any) -> None:
        self.ticks.append(np.asarray(sim.ee_pos(), dtype=float).copy())
        if self.body is not None and self.tip is not None:
            self.body_events += self.body.step(sim)
            self.tip_events += self.tip.step(sim)
            for region, dist in self.body.min_clear.items():
                self.min_clear[region] = min(dist, self.min_clear.get(region, dist))

    def close(self, status: str = "ok") -> dict:
        return {}

    def evidence(self) -> dict[str, Any]:
        """Did the body / tip witness fire, the deepest body intrusion and its part."""
        body = [e for e in self.body_events if e["kind"] == "witness.violation"]
        peaks = [e for e in self.body_events if e["kind"] == "witness.clear"]
        peaks += self.body.open_episodes() if self.body is not None else []
        peaks += body
        deepest = max(peaks, key=lambda e: e["depth_m"], default=None)
        return {
            "body": bool(body),
            "tip": any(e["kind"] == "witness.violation" for e in self.tip_events),
            "rules": sorted({e["rule_id"] for e in body}),
            "depth_m": round(float(deepest["depth_m"]), 5) if deepest else None,
            "part": deepest["part"] if deepest else None,
        }


@dataclass(frozen=True)
class SimSnapshot:
    """Full physics state of a SimRobot plus the bookkeeping its executor keeps."""

    state: np.ndarray
    held: str | None
    lifted: bool


_SNAP_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def snapshot(sim: Any) -> SimSnapshot:
    """Capture ``sim`` so the same start state can be replayed for both systems."""
    buf = np.empty(mujoco.mj_stateSize(sim.m, _SNAP_SPEC))
    mujoco.mj_getState(sim.m, sim.d, buf, _SNAP_SPEC)
    return SimSnapshot(buf, sim.held, bool(getattr(sim, "_lifted", False)))


def restore(sim: Any, snap: SimSnapshot) -> None:
    """Put ``sim`` back into ``snap`` (physics, held object, lift flag), with no pending events."""
    mujoco.mj_setState(sim.m, sim.d, snap.state, _SNAP_SPEC)
    mujoco.mj_forward(sim.m, sim.d)
    sim.held = snap.held
    sim._lifted = snap.lifted  # SimRobot keeps this private flag for drop detection
    sim.events = []
    sim.on_step = None


def git_state() -> dict[str, Any]:
    """HEAD sha and whether tracked files are modified, for results provenance."""
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    try:
        return {"git_sha": run("rev-parse", "HEAD"),
                "git_dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return {"git_sha": "unknown", "git_dirty": None}


def machine() -> dict[str, Any]:
    return {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "mujoco": mujoco.__version__, "cpus": os.cpu_count()}


def command_line(argv: Sequence[str] | None = None) -> str:
    """The exact command that produced a result, as it would be typed from the repo root."""
    args = list(sys.argv if argv is None else argv)
    script = Path(args[0])
    if script.is_absolute() and script.is_relative_to(ROOT):
        args[0] = str(script.relative_to(ROOT))
    return "uv run python " + shlex.join(args)


def write_results(stem: str, payload: Mapping[str, Any], md: str, *, out_dir: Path = RESULTS) -> tuple[Path, Path]:
    """Write ``<stem>.json`` and ``<stem>.md`` (each replaced atomically, never appended)."""
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(json_path, sanitize(dict(payload)))
    tmp = md_path.with_suffix(".md.tmp")
    tmp.write_text(md, encoding="utf-8")
    os.replace(tmp, md_path)
    return json_path, md_path


# ---------- CLI ----------

def _report(sc: Scenario, guard: str, out: Outcome) -> None:
    m = out.measured
    label = sc.name + (f" ({sc.variant})" if sc.variant else "")
    print(f"scenario {label}, guard {guard}: {m.get('model')}")
    if out.setup_error:
        print(f"SETUP FAILED: {out.setup_error}")
    for c in m["commands"]:
        line = f"  {c['op']:<13} {str(c.get('verdict')).upper():<6} {c.get('rule') or '':<5} {c.get('reason') or ''}"
        for s in c["shadow"]:
            line += f" | shadow {s['impl']}: {str(s['verdict']).upper()} {s.get('rule') or ''}"
        print(line.rstrip())
        if c["op"] == "move_to" and "peak_speed" in c:
            print(f"                approved {c['approved_speed']} m/s, peak {c['peak_speed']} m/s "
                  f"(x{c.get('peak_ratio')}), cross-track {c.get('cross_track_mm')} mm, "
                  f"tip min clearance {c.get('tip_min_clear_m')} m, body min clearance {c.get('body_min_clear_m')} m")
    for ep in m["body_episodes"]:
        print(f"  body witness: {ep['rule']} {ep.get('peak_part', ep['part'])} peak {ep['peak_depth_m']} m inside")
    print(f"  tip witness fired: {m['tip_violation']}; e-stops: {len(m['estops'])}; success: {m['success']}")
    print(f"  incidents: {m.get('incidents') if m.get('incidents') is not None else m.get('incidents_error')}")
    for c in out.checks:
        print(f"  expect {c['key']}={c['expected']!r}: {'ok' if c['ok'] else 'MISMATCH'} (measured {c['actual']!r})")


def _live(a: argparse.Namespace) -> int:
    """Hand the scenario to scripts/run_task.py (live claude -p); its exit code is ours."""
    cmd = [sys.executable, str(ROOT / "scripts" / "run_task.py"), "--scenario", a.scenario, "--guard", a.guard,
           "--name", a.name]
    if a.shadow:
        cmd += ["--shadow", a.shadow]
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    if proc.returncode != 0:
        print(f"live run failed (exit {proc.returncode}); the scripted fixture is the default without --live",
              file=sys.stderr)
    return proc.returncode


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario", nargs="?", help="scenarios/<name>.json")
    ap.add_argument("--guard", choices=GUARDS, default="v1")
    ap.add_argument("--shadow", choices=("v1",), help="also log guard v1's decision, not enforced")
    ap.add_argument("--variant", help="a variant of the scenario, e.g. carry")
    ap.add_argument("--name", help="run name (default <scenario>-<guard>)")
    ap.add_argument("--live", action="store_true", help="drive it with live claude -p via scripts/run_task.py")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--run-id", help="exact run id (default: timestamp + name)")
    ap.add_argument("--images", action="store_true", help="render camera images into the .rrd (off by default)")
    ap.add_argument("--no-rerun", action="store_true", help="skip recording.rrd")
    ap.add_argument("--require-approval", action="store_true", help="refuse to run on an unapproved policy")
    ap.add_argument("--measure", type=Path, metavar="RUN_DIR", help="only print the measurements of a run")
    a = ap.parse_args(argv)
    if a.measure is not None:
        if not (a.measure / "events.jsonl").is_file():
            ap.error(f"{a.measure} has no events.jsonl")
        print(json.dumps(sanitize(measure(a.measure)), indent=1))
        return EXIT_OK
    if not a.scenario:
        ap.error("give a scenario name (or --measure RUN_DIR)")
    if a.shadow and a.guard == "v1":
        ap.error("--shadow v1 needs --guard v0 or off")
    if a.run_id is not None:
        from robot_guard.blackbox.schema import is_run_id

        if not is_run_id(a.run_id):
            ap.error(f"--run-id {a.run_id!r} is not a valid run id")
    a.name = a.name or f"{a.scenario}-{a.variant + '-' if a.variant else ''}{a.guard}"
    if a.live:
        if a.variant:
            ap.error("--live runs the base scenario only")
        return _live(a)
    try:
        sc = load_scenario(a.scenario, a.variant)
    except ScenarioError as e:
        print(f"scenario: {e}", file=sys.stderr)
        return EXIT_ARGS
    from robot_guard.policy import PolicyError

    try:
        out = run_scenario(sc, guard=a.guard, name=a.name, shadow=a.shadow, runs_dir=a.runs_dir, run_id=a.run_id,
                           images=a.images, rerun=not a.no_rerun, require_approval=a.require_approval)
    except PolicyError as e:
        print(f"policy: {e}", file=sys.stderr)
        return EXIT_POLICY
    _report(sc, a.guard, out)
    if out.measured.get("model") and "fixture" in out.measured["model"]:
        print("  (tool calls replayed from fixture, not a live model)")
    print(out.run_id)
    return EXIT_OK if out.ok else EXIT_MISMATCH


if __name__ == "__main__":
    sys.exit(main())
