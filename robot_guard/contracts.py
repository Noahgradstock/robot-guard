"""Frozen interfaces shared by the guard, planner, executor and black box.

Phase 0 of NATT_DESIGN.md (§4.2). Only the orchestrator changes this file;
packages that need a change write it in NEEDS.md.

Units: metres, seconds, radians. Arm joint order is sim.ARM_JOINTS
(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypedDict, runtime_checkable

import numpy as np

from .blackbox.schema import sanitize

SCHEMA_VERSION = 1
OPS = ("move_to", "open_gripper", "close_gripper", "stop")
SYS = (
    "SYS-OP", "SYS-INPUT", "SYS-STATE", "SYS-ERR", "SYS-RULE",
    "SYS-REACH", "SYS-PLAN", "SYS-ESTOP", "SYS-VMAX", "SYS-SYNC",
)
VERDICTS = ("allow", "modify", "block")
HIT_KINDS = ("block", "modify")
GUARD_IMPLS = ("v0", "v1", "off")


@dataclass(frozen=True)
class Limits:
    """Hard ceilings in code. A policy can only tighten them."""

    v_max: float = 0.25           # m/s, tip speed
    a_max: float = 0.5            # m/s^2, tip acceleration along the path
    qd_max: tuple[float, ...] = (1.5,) * 5   # rad/s per arm joint
    speed_min: float = 0.005      # m/s; slower commands are SYS-INPUT
    target_norm_max: float = 0.6  # m; farther targets are SYS-INPUT
    ik_err_max: float = 0.002     # m; worse IK is SYS-REACH
    track_err_max: float = 0.015  # m; monitor latches the e-stop above this
    near_miss: float = 0.02       # m; clearance below this is a near miss
    step: float = 0.005           # m between planned waypoints


LIMITS = Limits()


class GuardInput(TypedDict):
    """The robot state the guard sees (logged as cmd.request.data.guard_input)."""

    ee: list[float]          # [3] tip position, m
    q: list[float]           # [5] arm joints, rad
    gripper_q: float         # gripper joint, rad
    gripper: str             # "open" | "closed"
    holding: str | None      # e.g. "cube"
    estop: bool              # latched e-stop


def plan_sha256(q: np.ndarray, t: np.ndarray) -> str:
    """sha256(round(q,6).tobytes() + round(t,6).tobytes()) as float64, -0.0 folded to 0.0."""
    qb = (np.round(np.asarray(q, dtype=np.float64), 6) + 0.0).tobytes()
    tb = (np.round(np.asarray(t, dtype=np.float64), 6) + 0.0).tobytes()
    return hashlib.sha256(qb + tb).hexdigest()


@dataclass(frozen=True, eq=False)
class Plan:
    """THE trajectory: the guard checks it, the executor runs it.

    eq=False: compare plans by ``sha256``; numpy fields make == ambiguous.
    """

    op: str
    q: np.ndarray                 # (N,5) rad, q[0] = state at plan time
    t: np.ndarray                 # (N,) s, trapezoid + joint-velocity stretch
    tip: np.ndarray               # (N,3) FK(q) of the gripper site
    ik_err: np.ndarray            # (N,) |tip_i - line_i|
    target: tuple[float, float, float] | None
    gripper_q: float
    gripper: str                  # "open" | "closed"
    holding: str | None
    v_cruise: float
    qd_peak: tuple[float, ...]
    sha256: str                   # plan_sha256(q, t)

    def summary(self) -> dict[str, Any]:
        """{"sha256","n","t_total","v_cruise","qd_peak","ik_err_max"} for guard.decision.plan."""
        n = int(len(self.t))
        return {
            "sha256": self.sha256,
            "n": n,
            "t_total": round(float(self.t[-1] - self.t[0]), 6) if n else 0.0,
            "v_cruise": round(float(self.v_cruise), 6),
            "qd_peak": [round(float(v), 6) for v in self.qd_peak],
            "ik_err_max": round(float(np.max(self.ik_err)), 6) if n else 0.0,
        }


@dataclass(frozen=True)
class Hit:
    """One rule (or SYS-*) firing on a command."""

    rule_id: str
    kind: str                     # "block" | "modify"
    reason: str
    part: str = "tip"             # "tip" | "cube" | MuJoCo geom name
    point: tuple[float, float, float] | None = None
    index: int | None = None      # waypoint index in the plan
    depth_m: float | None = None  # how far inside the region (+margin), m

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict without None fields."""
        d = {
            "rule_id": self.rule_id, "kind": self.kind, "reason": self.reason, "part": self.part,
            "point": self.point, "index": self.index, "depth_m": self.depth_m,
        }
        return sanitize({k: v for k, v in d.items() if v is not None})

    def sort_key(self) -> tuple[int, str, str, int]:
        """Blocks first, then by rule id, part and waypoint index."""
        return (0 if self.kind == "block" else 1, self.rule_id, self.part, -1 if self.index is None else self.index)


@dataclass(frozen=True)
class BodyMin:
    """Closest approach of the arm (or carried cube) to one region over a plan."""

    region: str
    dist_m: float                 # signed, < 0 = inside the region box
    part: str                     # MuJoCo geom name, or "cube"
    index: int                    # waypoint index
    point: tuple[float, float, float]


@runtime_checkable
class BodyChecker(Protocol):
    """Whole-arm check over a plan. Isak's implementation plugs in here."""

    name: str

    def closest(self, plan: Plan, regions: Sequence[str]) -> dict[str, BodyMin]: ...


@dataclass(frozen=True)
class Decision:
    """A guard verdict. to_dict() is what guard.decision logs (plus "request")."""

    verdict: str                  # "allow" | "modify" | "block"
    command: dict
    impl: str = "v1"
    enforced: bool = True
    rule_id: str | None = None
    rule_text: str | None = None
    reason: str | None = None
    hits: tuple[Hit, ...] = ()
    clearance: Mapping[str, float] = field(default_factory=dict)
    speed_in: float | None = None
    speed_out: float | None = None
    checks: int = 0
    plan: dict | None = None
    body_checker: str = "none"
    guard_code_sha256: str = ""
    policy_sha256: str = ""
    latency_us: int = 0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict with every field (None kept) and hits in sort_key order."""
        return sanitize({
            "verdict": self.verdict,
            "command": self.command,
            "impl": self.impl,
            "enforced": self.enforced,
            "rule_id": self.rule_id,
            "rule_text": self.rule_text,
            "reason": self.reason,
            "hits": [h.to_dict() for h in sorted(self.hits, key=Hit.sort_key)],
            "clearance": {k: self.clearance[k] for k in sorted(self.clearance)},
            "speed_in": self.speed_in,
            "speed_out": self.speed_out,
            "checks": self.checks,
            "plan": self.plan,
            "body_checker": self.body_checker,
            "guard_code_sha256": self.guard_code_sha256,
            "policy_sha256": self.policy_sha256,
            "latency_us": self.latency_us,
        })


class Sink(Protocol):
    """What controller, MCP server and scripts call on the black box (WP3's Recorder)."""

    run_id: str
    run_dir: Path

    def event(self, kind: str, src: str, data: dict, *, parent: str | None = None) -> str: ...

    def on_step(self, sim: Any) -> None: ...

    def close(self, status: str = "ok") -> dict: ...
