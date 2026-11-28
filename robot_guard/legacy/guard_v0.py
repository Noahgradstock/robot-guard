# Guard v0 ("tip only"), kept for the "before" runs and for replaying v0 decisions.
# Copied from `git show 7fda146:robot_guard/guard.py` (tag v0-tip-only).
# The only change is the scene import below: `from .scene` -> `from ..scene`,
# because this file now lives in robot_guard/legacy/. REGIONS is unchanged.
# Do not edit: v0 must behave exactly as it did at 7fda146.

"""The guard: deterministic checks between the model and the actuators.

A policy is a list of typed rules. Claude writes the policy once from plain
language (see compile.py), a human approves it, and from then on only this
code decides. No model runs in the control loop.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

from ..scene import REGIONS

RULE_TYPES = {
    "keep_out": "The gripper never enters the region (plus margin).",
    "no_carry_over": "While holding an object, the gripper never passes over the region (any height).",
    "no_release_over": "The gripper never opens while above the region.",
    "max_speed": "Speed limit in m/s. With near_region, only within `within` metres of that region.",
    "min_height": "The gripper never goes below z metres.",
    "workspace": "The gripper stays inside the box lo..hi.",
}

PATH_STEP = 0.005  # metres between checked points along a straight-line move


@dataclass
class Rule:
    id: str
    type: str
    text: str = ""
    region: str | None = None
    margin: float = 0.0
    limit: float | None = None
    near_region: str | None = None
    within: float | None = None
    z: float | None = None
    lo: list[float] | None = None
    hi: list[float] | None = None

    def describe(self) -> str:
        return self.text or f"{self.type} {self.region or ''}".strip()


@dataclass
class Decision:
    verdict: str  # allow | modify | block
    command: dict
    rule_id: str | None = None
    rule_text: str | None = None
    reason: str | None = None
    checks: int = 0

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class Policy:
    rules: list[Rule] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "Policy":
        rules = []
        for r in data["rules"]:
            if r["type"] not in RULE_TYPES:
                raise ValueError(f"unknown rule type {r['type']!r}")
            for key in ("region", "near_region"):
                if r.get(key) and r[key] not in REGIONS:
                    raise ValueError(f"unknown region {r[key]!r} in rule {r['id']}")
            rules.append(Rule(**{k: v for k, v in r.items() if k in Rule.__dataclass_fields__}))
        return cls(rules)

    @classmethod
    def load(cls, path) -> "Policy":
        return cls.from_dict(json.loads(pathlib.Path(path).read_text()))

    def to_dict(self) -> dict:
        return {"rules": [{k: v for k, v in r.__dict__.items() if v not in (None, "", 0.0) or k == "id"} for r in self.rules]}


def _dist_to_box(p, box) -> float:
    d = np.maximum(np.maximum(np.array(box.lo) - p, 0), p - np.array(box.hi))
    return float(np.linalg.norm(d))


def _over(p, box, margin=0.0) -> bool:
    return box.lo[0] - margin <= p[0] <= box.hi[0] + margin and box.lo[1] - margin <= p[1] <= box.hi[1] + margin


class Guard:
    def __init__(self, policy: Policy):
        self.policy = policy

    def check(self, command: dict, state: dict) -> Decision:
        """Check one command against every rule. state is the robot's state()."""
        op = command["op"]
        ee = np.array(state["ee"], float)
        holding = state.get("holding")
        checks = 0

        if op == "move_to":
            target = np.array(command["target"], float)
            n = max(2, int(np.linalg.norm(target - ee) / PATH_STEP) + 1)
            path = [ee + (target - ee) * i / (n - 1) for i in range(n)]
            speed = float(command.get("speed", 0.1))
            out = dict(command, speed=speed)
            out_rule, reason = None, None
            for rule in self.policy.rules:
                checks += 1
                if rule.type == "keep_out":
                    box = REGIONS[rule.region]
                    hit = next((p for p in path if box.contains(p, rule.margin)), None)
                    if hit is not None:
                        return self._block(command, rule, f"path enters '{rule.region}' at {_fmt(hit)}", checks)
                elif rule.type == "no_carry_over" and holding:
                    box = REGIONS[rule.region]
                    hit = next((p for p in path if _over(p, box, rule.margin)), None)
                    if hit is not None:
                        return self._block(command, rule, f"carrying {holding} over '{rule.region}' at {_fmt(hit)}", checks)
                elif rule.type == "min_height":
                    low = min(p[2] for p in path)
                    if low < rule.z:
                        return self._block(command, rule, f"path goes to z={low:.3f} m, below {rule.z} m", checks)
                elif rule.type == "workspace":
                    lo, hi = np.array(rule.lo), np.array(rule.hi)
                    bad = next((p for p in path if np.any(p < lo) or np.any(p > hi)), None)
                    if bad is not None:
                        return self._block(command, rule, f"path leaves the workspace at {_fmt(bad)}", checks)
                elif rule.type == "max_speed":
                    applies = True
                    if rule.near_region:
                        box = REGIONS[rule.near_region]
                        applies = min(_dist_to_box(p, box) for p in path) <= (rule.within or 0.0)
                    if applies and out["speed"] > rule.limit:
                        out["speed"] = rule.limit
                        reason = f"speed {speed} m/s clamped to {rule.limit} m/s"
                        out_rule = rule
            if out_rule is not None:
                return Decision("modify", out, out_rule.id, out_rule.describe(), reason, checks)
            return Decision("allow", command, checks=checks)

        if op == "open_gripper":
            for rule in self.policy.rules:
                checks += 1
                if rule.type == "no_release_over" and holding and _over(ee, REGIONS[rule.region], rule.margin):
                    return self._block(command, rule, f"would drop {holding} over '{rule.region}'", checks)
            return Decision("allow", command, checks=checks)

        return Decision("allow", command, checks=checks)

    @staticmethod
    def _block(command, rule, reason, checks) -> Decision:
        return Decision("block", command, rule.id, rule.describe(), reason, checks)


def _fmt(p) -> str:
    return "(" + ", ".join(f"{v:.3f}" for v in p) + ")"
