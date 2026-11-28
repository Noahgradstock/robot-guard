"""Export a run as an MCAP file (ROS 2 profile) plus episode sidecars.

``export_mcap(run_dir)`` writes ``export/run.mcap``, ``export/episode.json`` and
``export/meta/ingest.toml``:

- ``/joint_states``    sensor_msgs/msg/JointState, measured q + gripper, one per state row
- ``/joint_commands``  sensor_msgs/msg/JointState, commanded q + gripper, one per state row
- ``/guard/decision``  std_msgs/msg/String, the decision JSON, one per guard.decision
- ``/robot_guard/marks`` std_msgs/msg/String, JSON ``{"mark": block|near_miss|violation|estop,
  "incident", "event", "rule"}``, one per matching incident

Camera frames are not in the run's JSONL chains (only in the Rerun recording),
so ``/camera/overview/compressed`` is not written. Timestamps are the run's first
``t_wall`` plus ``t_sim``, so the export is a pure function of the log.
Only the verified prefix of each chain is exported.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from mcap_ros2.writer import Writer

from .incidents import RunLog, extract_log, load_run, num, read_chain
from .schema import canonical, write_json_atomic

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINT_NAMES = (*ARM_JOINTS, "gripper")
TOPICS = {
    "joint_states": "/joint_states",
    "joint_commands": "/joint_commands",
    "decision": "/guard/decision",
    "marks": "/robot_guard/marks",
}
MARKS = {"BLOCK": "block", "NEAR_MISS": "near_miss", "ALLOWED_THEN_VIOLATED": "violation",
         "VIOLATION": "violation", "ESTOP": "estop"}

_HEADER_DEPS = """================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""
JOINT_STATE_DEF = ("std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\n"
                   "float64[] effort\n" + _HEADER_DEPS)
STRING_DEF = "string data"


def _base_ns(log: RunLog) -> int:
    """Unix ns of the run's first event (t_wall), or 0 if it is missing or malformed."""
    first = log.events.lines[0] if log.events.lines else {}
    try:
        t = datetime.fromisoformat(str(first.get("t_wall", "")).replace("Z", "+00:00"))
    except ValueError:
        return 0
    if t.tzinfo is None:
        return 0
    return int(t.timestamp()) * 1_000_000_000 + t.microsecond * 1000


_MAX_NS = 2**63 - 1


def _stamp(base_ns: int, t_sim: Any) -> int:
    """MCAP time (uint64 ns) for a sim time; a missing, non-finite or out-of-range t_sim
    is clamped, so one bad line cannot stop the export."""
    t = num(t_sim) or 0.0
    return min(max(base_ns + round(max(min(t, 1e9), -1e9) * 1e9), 0), _MAX_NS)


def _header(ns: int) -> dict[str, Any]:
    return {"stamp": {"sec": ns // 1_000_000_000, "nanosec": ns % 1_000_000_000}, "frame_id": ""}


def _joints(q: Any, grip: Any) -> list[float]:
    """5 arm joints + gripper as floats; non-finite or missing values become NaN."""
    vals = list(q) if isinstance(q, list) else []
    vals = (vals + [None] * len(ARM_JOINTS))[: len(ARM_JOINTS)] + [grip]
    out = []
    for v in vals:
        out.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float("nan"))
    return out


def _joint_state(ns: int, position: list[float]) -> dict[str, Any]:
    return {"header": _header(ns), "name": list(JOINT_NAMES), "position": position, "velocity": [], "effort": []}


def _mark(inc: Mapping[str, Any]) -> dict[str, Any]:
    facts = inc.get("facts") or {}
    rule = facts.get("near_rule") or facts.get("witness_rule") or facts.get("enforced_rule")
    return {"mark": MARKS[inc["type"]], "incident": inc["id"], "event": inc["anchor"], "rule": rule}


def _ingest_toml(run: str, episode: Mapping[str, Any], counts: Mapping[str, int]) -> str:
    """A small TOML manifest that maps this export's topics for an ingest pipeline.

    Strings are JSON-encoded, which is valid TOML for basic strings."""
    q = json.dumps
    lines = [
        "# robot-guard black-box export (MCAP, ROS 2 profile). Generated; do not edit.",
        "[episode]",
        f"run = {q(run)}",
        f"task = {q(str(episode['task']))}",
        f"mode = {q(episode['mode'])}",
        f"rig_id = {q(str(episode['rig_id']))}",
        f"success = {'true' if episode['success'] else 'false'}",
        "",
        "[source]",
        'file = "run.mcap"',
        'profile = "ros2"',
        "",
        "[topics]",
        *(f"{k} = {q(v)}" for k, v in TOPICS.items()),
        "",
        "[marks]",
        f'topic = {q(TOPICS["marks"])}',
        'labels = ["block", "near_miss", "violation", "estop"]',
        "",
        "[counts]",
        *(f"{k} = {v}" for k, v in sorted(counts.items())),
    ]
    return "\n".join(lines) + "\n"


def export_mcap(run_dir: str | Path) -> Path:
    """Write ``export/run.mcap`` and the sidecars for a run folder; return the MCAP path."""
    run_dir = Path(run_dir)
    log = load_run(run_dir)
    state = read_chain(run_dir / "state.jsonl", "state").lines
    decisions = [e for e in log.events.lines if e.get("kind") == "guard.decision"]
    marks = [i for i in extract_log(log) if i["type"] in MARKS]
    base = _base_ns(log)

    out_dir = run_dir / "export"
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    path = out_dir / "run.mcap"
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        w = Writer(f)
        js = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE_DEF)
        st = w.register_msgdef("std_msgs/msg/String", STRING_DEF)
        for row in state:
            ns = _stamp(base, row.get("t_sim"))
            w.write_message(TOPICS["joint_states"], js, _joint_state(ns, _joints(row.get("q"), row.get("grip_q"))),
                            log_time=ns, publish_time=ns, sequence=int(row["seq"]))
            w.write_message(TOPICS["joint_commands"], js,
                            _joint_state(ns, _joints(row.get("q_cmd"), row.get("grip_cmd"))),
                            log_time=ns, publish_time=ns, sequence=int(row["seq"]))
        for ev in decisions:
            ns = _stamp(base, ev.get("t_sim"))
            w.write_message(TOPICS["decision"], st, {"data": canonical(ev["data"] | {"event": ev["id"]}).decode()},
                            log_time=ns, publish_time=ns, sequence=int(ev["seq"]))
        for inc in sorted(marks, key=lambda i: (log.by_id[i["anchor"]]["seq"], i["id"])):
            ns = _stamp(base, log.by_id[inc["anchor"]].get("t_sim"))
            w.write_message(TOPICS["marks"], st, {"data": canonical(_mark(inc)).decode()},
                            log_time=ns, publish_time=ns)
        w.finish()
    tmp.replace(path)

    start, end = log.run_start(), log.run_end() or {}
    episode = {"run": run_dir.name, "task": start.get("task", ""), "mode": "eval",
               "rig_id": start.get("rig_id", "so101-sim"), "success": end.get("success") is True}
    write_json_atomic(out_dir / "episode.json", episode)
    counts = {"joint_states": len(state), "joint_commands": len(state), "decisions": len(decisions),
              "marks": len(marks)}
    (out_dir / "meta" / "ingest.toml").write_text(_ingest_toml(run_dir.name, episode, counts), encoding="utf-8")
    return path
