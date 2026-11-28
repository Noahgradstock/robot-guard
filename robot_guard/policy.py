"""Typed safety policy: parse, hash and check the human approval.

A policy file (``policies/hospital.json``) is a list of typed rules compiled
once from plain language (``policies/hospital.txt``, see compile.py). Every
rule type is a strict pydantic model; anything unexpected (unknown field, a
typo, a negative margin, NaN, a duplicate id) is a ``PolicyError`` at load
time, so the guard never runs on a policy it does not fully understand.

Hashes:
- ``policy_sha256 = sha256(canonical(rules))`` over the normalised rules
  (defaults filled in), so formatting does not matter but any edited number does.
- ``source_sha256 = sha256(source text bytes)`` of the plain-language file.

A human approves exactly one ``policy_sha256`` in ``<policy>.approval.json``
(written by ``scripts/approve_policy.py``). ``load_policy`` refuses a policy
whose hashes no longer match its approval. The approval also pins
``not_enforced_sha256`` (the sentences shown as NOT enforced) when it has one.
The approval file is not signed: it catches edits and drift, not a person who
can rewrite both files.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .blackbox.schema import canonical, sha256_hex
from .scene import REGIONS

RULE_TYPES = {
    "keep_out": "The gripper never enters the region (plus margin).",
    "no_carry_over": "While holding an object, the gripper never passes over the region (any height).",
    "no_release_over": "The gripper never opens while above the region.",
    "max_speed": "Speed limit in m/s. With near_region, only within `within` metres of that region.",
    "min_height": "The gripper never goes below z metres.",
    "workspace": "The gripper stays inside the box lo..hi.",
}

APPROVAL_SUFFIX = ".approval.json"
APPROVAL_KEYS = ("policy_sha256", "source_sha256", "approved_by", "approved_at")

# Strict scalars: no bool-as-number, no "0.02" strings, no NaN/inf.
Num = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Text = Annotated[str, Field(strict=True)]
RuleId = Annotated[str, Field(strict=True, pattern=r"^R[0-9]{1,3}$")]
Vec3 = tuple[Num, Num, Num]


class PolicyError(ValueError):
    """The policy file, its source or its approval is invalid or does not match."""


class _Rule(BaseModel):
    """Fields every rule has."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: RuleId
    text: Text = ""

    def describe(self) -> str:
        """The operator's sentence, or a generated one if the rule has no text."""
        region = getattr(self, "region", None) or ""
        return self.text or f"{self.type} {region}".strip()  # type: ignore[attr-defined]


def _check_region(name: str) -> str:
    if name not in REGIONS:
        raise ValueError(f"unknown region {name!r}; known: {sorted(REGIONS)}")
    return name


class _RegionRule(_Rule):
    region: Text
    margin: Annotated[Num, Field(ge=0.0)] = 0.0

    @field_validator("region")
    @classmethod
    def _known_region(cls, v: str) -> str:
        return _check_region(v)


class KeepOut(_RegionRule):
    type: Literal["keep_out"]


class NoCarryOver(_RegionRule):
    type: Literal["no_carry_over"]


class NoReleaseOver(_RegionRule):
    type: Literal["no_release_over"]


class MaxSpeed(_Rule):
    type: Literal["max_speed"]
    limit: Annotated[Num, Field(gt=0.0)]
    near_region: Text | None = None
    within: Annotated[Num, Field(ge=0.0)] | None = None

    @field_validator("near_region")
    @classmethod
    def _known_near_region(cls, v: str | None) -> str | None:
        return None if v is None else _check_region(v)

    @model_validator(mode="after")
    def _band_complete(self) -> MaxSpeed:
        if (self.near_region is None) != (self.within is None):
            raise ValueError("near_region and within must be given together")
        return self


class MinHeight(_Rule):
    type: Literal["min_height"]
    z: Num


class Workspace(_Rule):
    type: Literal["workspace"]
    lo: Vec3
    hi: Vec3

    @model_validator(mode="after")
    def _lo_below_hi(self) -> Workspace:
        if not all(a < b for a, b in zip(self.lo, self.hi, strict=True)):
            raise ValueError(f"workspace needs lo < hi on every axis, got lo={self.lo} hi={self.hi}")
        return self


Rule = Annotated[
    KeepOut | NoCarryOver | NoReleaseOver | MaxSpeed | MinHeight | Workspace,
    Field(discriminator="type"),
]
SPATIAL_TYPES = ("keep_out", "no_carry_over", "no_release_over", "min_height", "workspace")


class NotEnforced(BaseModel):
    """A sentence the compiler could not express as a rule; shown to humans, never enforced."""

    model_config = ConfigDict(extra="allow", frozen=True)

    text: Text
    why: Text = ""


class PolicyDoc(BaseModel):
    """The whole policy file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Text = ""
    rules: tuple[Rule, ...]
    unsupported: tuple[NotEnforced, ...] = ()

    @model_validator(mode="after")
    def _non_empty_unique_ids(self) -> PolicyDoc:
        if not self.rules:
            raise ValueError("a policy needs at least one rule")
        ids = [r.id for r in self.rules]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate rule ids {dupes}")
        return self

    def rules_dump(self) -> list[dict[str, Any]]:
        """Normalised rules (defaults filled in), the input of ``policy_sha256``."""
        return [r.model_dump(mode="json") for r in self.rules]


@dataclass(frozen=True)
class LoadedPolicy:
    """A parsed policy plus its hashes, plain-language source and approval (or None)."""

    doc: PolicyDoc
    sha256: str
    source_text: str | None = None
    approval: Mapping[str, Any] | None = None
    path: Path | None = None

    @property
    def rules(self) -> tuple[KeepOut | NoCarryOver | NoReleaseOver | MaxSpeed | MinHeight | Workspace, ...]:
        return self.doc.rules

    @property
    def source_sha256(self) -> str | None:
        return None if self.source_text is None else sha256_hex(self.source_text.encode())

    @property
    def not_enforced(self) -> list[dict[str, Any]]:
        return [u.model_dump(mode="json") for u in self.doc.unsupported]

    @property
    def not_enforced_sha256(self) -> str:
        """sha256 of the canonical NOT-enforced list the approver was shown."""
        return sha256_hex(canonical(self.not_enforced))

    def rule(self, rule_id: str) -> Any:
        """The rule with this id (KeyError if absent)."""
        for r in self.doc.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)

    def approval_summary(self) -> dict[str, str] | None:
        """``{"by", "at"}`` for run.start.policy_approval, or None."""
        if self.approval is None:
            return None
        return {"by": str(self.approval["approved_by"]), "at": str(self.approval["approved_at"])}

    def loaded_event(self) -> dict[str, Any]:
        """``data`` of the black box ``policy.loaded`` event; enough to rebuild this policy."""
        return {
            "source": self.doc.source,
            "source_text": self.source_text,
            "source_sha256": self.source_sha256,
            "rules": self.doc.rules_dump(),
            "policy_sha256": self.sha256,
            "approval": dict(self.approval) if self.approval is not None else None,
            "not_enforced": self.not_enforced,
        }

    # Back-compat with the pre-v1 ``guard.Policy`` API (compile.py, eval_fuzz.py, demo.py).
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LoadedPolicy:
        return policy_from_dict(data)

    @classmethod
    def load(cls, path: str | Path) -> LoadedPolicy:
        return load_policy(path, require_approval=False)

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.doc.source, "rules": self.doc.rules_dump(), "unsupported": self.not_enforced}


def policy_sha256(doc: PolicyDoc) -> str:
    """sha256 of the canonical normalised rules."""
    return sha256_hex(canonical(doc.rules_dump()))


def parse_policy(data: Any) -> PolicyDoc:
    """Validate a policy dict. Raises PolicyError with every problem pydantic found."""
    if not isinstance(data, Mapping):
        raise PolicyError(f"policy must be a JSON object, got {type(data).__name__}")
    try:
        return PolicyDoc.model_validate(dict(data))
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        raise PolicyError(f"invalid policy: {problems}") from None


def policy_from_dict(
    data: Mapping[str, Any],
    *,
    source_text: str | None = None,
    approval: Mapping[str, Any] | None = None,
) -> LoadedPolicy:
    """A LoadedPolicy from an in-memory dict. Checks ``approval`` against it if given."""
    doc = parse_policy(data)
    loaded = LoadedPolicy(doc=doc, sha256=policy_sha256(doc), source_text=source_text, approval=approval)
    if approval is not None:
        check_approval(loaded, approval)
    return loaded


def policy_from_loaded_event(data: Mapping[str, Any]) -> LoadedPolicy:
    """Rebuild the policy a run used from its ``policy.loaded`` event (for replay).

    Raises PolicyError if the rules no longer hash to the logged ``policy_sha256``.
    The approval is carried over as logged, not re-checked against today's files.
    """
    if not isinstance(data, Mapping) or "rules" not in data:
        raise PolicyError("policy.loaded data must be an object with 'rules'")
    doc = parse_policy({"source": data.get("source", ""), "rules": data["rules"],
                        "unsupported": data.get("not_enforced", [])})
    loaded = LoadedPolicy(doc=doc, sha256=policy_sha256(doc), source_text=data.get("source_text"),
                          approval=data.get("approval"))
    logged = data.get("policy_sha256")
    if logged is not None and logged != loaded.sha256:
        raise PolicyError(f"logged rules hash to {loaded.sha256[:12]}, event says {str(logged)[:12]}")
    return loaded


def approval_path(policy_path: str | Path) -> Path:
    """``policies/hospital.json`` -> ``policies/hospital.approval.json``."""
    p = Path(policy_path)
    return p.with_name(p.stem + APPROVAL_SUFFIX)


def _read_source(policy_path: Path, source: str) -> str | None:
    """The plain-language source next to the policy, or None if not named or missing."""
    if not source:
        return None
    base = policy_path.resolve().parent
    src = (base / source).resolve()
    if not src.is_relative_to(base):
        raise PolicyError(f"policy source {source!r} is outside {base}")
    if not src.is_file():
        return None
    return src.read_text(encoding="utf-8")


def read_policy(path: str | Path) -> LoadedPolicy:
    """Parse a policy file and its source text, ignoring any approval file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PolicyError(f"cannot read policy {path}: {e}") from None
    doc = parse_policy(data)
    return LoadedPolicy(doc=doc, sha256=policy_sha256(doc), source_text=_read_source(path, doc.source),
                        path=path)


def check_approval(policy: LoadedPolicy, approval: Mapping[str, Any]) -> None:
    """Raise PolicyError unless ``approval`` is well-formed and approves exactly this policy and source."""
    if not isinstance(approval, Mapping):
        raise PolicyError("approval must be a JSON object")
    missing = [k for k in APPROVAL_KEYS if k not in approval]
    if missing:
        raise PolicyError(f"approval is missing {missing}")
    for key in ("approved_by", "approved_at"):
        if not isinstance(approval[key], str) or not approval[key].strip():
            raise PolicyError(f"approval.{key} must be a non-empty string")
    if approval["policy_sha256"] != policy.sha256:
        raise PolicyError(
            f"policy changed since approval: rules hash {policy.sha256[:12]}, "
            f"approved {str(approval['policy_sha256'])[:12]}"
        )
    if approval["source_sha256"] != policy.source_sha256:
        raise PolicyError(
            f"plain-language source changed since approval: {str(policy.source_sha256)[:12]}, "
            f"approved {str(approval['source_sha256'])[:12]}"
        )
    if "not_enforced_sha256" in approval and approval["not_enforced_sha256"] != policy.not_enforced_sha256:
        raise PolicyError("the NOT-enforced list changed since approval")


def load_policy(path: str | Path, *, require_approval: bool) -> LoadedPolicy:
    """Load, validate and hash a policy, and check ``<policy>.approval.json``.

    A present approval must match (else PolicyError, even when not required).
    A missing approval is a PolicyError only when ``require_approval`` is True.
    """
    loaded = read_policy(path)
    ap = approval_path(path)
    if not ap.exists():
        if require_approval:
            raise PolicyError(f"no approval for {path}: a person runs `uv run python scripts/approve_policy.py {path}`")
        return loaded
    try:
        approval = json.loads(ap.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PolicyError(f"cannot read approval {ap}: {e}") from None
    check_approval(loaded, approval)
    return LoadedPolicy(doc=loaded.doc, sha256=loaded.sha256, source_text=loaded.source_text,
                        approval=approval, path=loaded.path)
