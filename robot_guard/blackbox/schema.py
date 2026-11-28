"""Black-box schema v1: event kinds, canonical JSON and the hash chain.

Changing a kind or the envelope changes what
every recorded run means: the canonical runs in examples/runs must still verify.

Three chained files per run, all JSON lines:
- ``events.jsonl`` ("FDR") and ``claude.jsonl`` ("CVR") use the envelope
  ``ENVELOPE_KEYS`` with ``data`` checked against ``KINDS``.
- ``state.jsonl`` uses the flat row ``STATE_KEYS`` (one per 20 Hz tick).

Every line carries ``seq`` (from 1), ``id`` (prefix + 6-digit seq), ``prev``
(``h`` of the previous line, or ``GENESIS``) and ``h = sha256(canonical(line
without h))``. ``t_wall`` and ``t_mono_ns`` are informational and are never
compared in replay or incident tests.

This module imports only the standard library and numpy.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np

SCHEMA_VERSION = 1
GENESIS = "0" * 64

# Run ids written by the recorder, e.g. 20261128-013012-nurse-v1.
RUN_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9-]{1,40}$")
# Hand-named runs: examples/runs/nurse-v0, tests/fixtures/run_demo.
NAMED_RUN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
INCIDENT_ID_RE = re.compile(r"^I[0-9]{3}$")

CHAINS = ("events", "state", "claude")
CHAIN_FILES = {"events": "events.jsonl", "state": "state.jsonl", "claude": "claude.jsonl"}
CHAIN_PREFIX = {"events": "e", "state": "s", "claude": "c"}

SRCS = ("operator", "llm", "mcp", "script", "guard", "robot", "monitor", "witness", "recorder")

ENVELOPE_KEYS = (
    "v", "run", "seq", "id", "t_wall", "t_mono_ns", "t_sim", "tick",
    "src", "kind", "parent", "data", "prev", "h",
)
STATE_KEYS = (
    "seq", "id", "tick", "t_sim", "q", "q_cmd", "grip_q", "grip_cmd", "qpos",
    "ee", "ee_speed", "links", "holding", "cube", "min_clear", "during", "prev", "h",
)

# Keys of contracts.Decision.to_dict(); guard.decision data = these + "request".
DECISION_KEYS = (
    "verdict", "command", "impl", "enforced", "rule_id", "rule_text", "reason",
    "hits", "clearance", "speed_in", "speed_out", "checks", "plan", "body_checker",
    "guard_code_sha256", "policy_sha256", "latency_us",
)


class KindSpec(NamedTuple):
    """Which chain a kind lives in, who may emit it and which data keys it must have."""

    chain: str
    srcs: tuple[str, ...]
    required: tuple[str, ...]


_ANY_SRC = SRCS

KINDS: dict[str, KindSpec] = {
    "run.start": KindSpec("events", ("recorder",), (
        "schema", "backend", "rig_id", "task", "seed", "model", "guard_impl", "enforced",
        "shadows", "guard_code_sha256", "body_checker", "policy_sha256", "policy_approval",
        "git_sha", "git_dirty", "scene_sha256", "mjcf_sha256", "units", "rate_hz", "limits",
    )),
    "policy.loaded": KindSpec("events", ("recorder",), (
        "source_text", "source_sha256", "rules", "approval", "not_enforced",
    )),
    "operator.instruction": KindSpec("events", ("operator",), ("text",)),
    # arm_session logs tool calls with src "llm" and data.via "arm_session".
    "mcp.call": KindSpec("events", ("mcp", "llm"), ("tool", "args", "call_seq")),
    "mcp.result": KindSpec("events", ("mcp", "llm"), ("call", "is_error")),
    "llm.note": KindSpec("events", ("llm",), ("text",)),
    "cmd.request": KindSpec("events", ("mcp", "script"), ("cmd", "from", "guard_input")),
    "guard.decision": KindSpec("events", ("guard",), DECISION_KEYS + ("request",)),
    "cmd.exec": KindSpec("events", ("robot",), ("request", "tick_start", "tick_end", "result")),
    "robot.event": KindSpec("events", ("robot",), ("event",)),
    "witness.violation": KindSpec("events", ("witness",), (
        "impl", "rule_id", "region", "part", "depth_m", "point", "during",
    )),
    "witness.clear": KindSpec("events", ("witness",), (
        "impl", "rule_id", "region", "part", "depth_m", "point", "during",
    )),
    "monitor.estop": KindSpec("events", ("monitor",), ("reason", "tip", "deviation_m", "q", "during")),
    "estop.reset": KindSpec("events", ("operator",), ("by",)),
    "error": KindSpec("events", _ANY_SRC, ("where", "type", "msg")),
    "run.end": KindSpec("events", ("recorder",), ("status", "counts", "success", "ticks", "heads")),
    # claude.jsonl: stream-json from `claude -p`, wrapped by blackbox/llm.py.
    "llm.message": KindSpec("claude", ("llm",), ("text",)),
    "llm.tool_call": KindSpec("claude", ("llm",), ("tool_use_id", "name", "input")),
    "llm.tool_result": KindSpec("claude", ("llm",), ("tool_use_id", "is_error")),
    "llm.result": KindSpec("claude", ("llm",), ("is_error",)),
}

RUN_END_STATUS = ("ok", "faulted", "signal", "exception")
COUNT_KEYS = ("allow", "modify", "block", "shadow_block", "violation_body", "violation_tip", "estop", "error")


# ---------- canonical JSON ----------

def sanitize(o: Any) -> Any:
    """Return a JSON-safe copy of ``o``.

    NaN -> "NaN", +-inf -> "Infinity"/"-Infinity", numpy scalars/arrays -> Python
    values/lists, tuples -> lists, Paths -> str. Bad inputs must stay loggable:
    anything else becomes ``{"$unserializable": <type>, "repr": <repr[:200]>}``.
    """
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, int):
        return o
    if isinstance(o, float):
        if math.isnan(o):
            return "NaN"
        if math.isinf(o):
            return "Infinity" if o > 0 else "-Infinity"
        return o
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    if isinstance(o, np.generic):
        return sanitize(o.item())
    if isinstance(o, Mapping):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    return {"$unserializable": type(o).__name__, "repr": repr(o)[:200]}


def canonical(o: Any) -> bytes:
    """Canonical UTF-8 JSON bytes: sanitized, sorted keys, no spaces, no NaN."""
    return json.dumps(
        sanitize(o), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_line(prev: str, line: Mapping[str, Any]) -> str:
    """``h`` of a chained line: sha256 of the canonical line with ``prev`` set and ``h`` removed."""
    body = {k: v for k, v in line.items() if k != "h"}
    body["prev"] = prev
    return sha256_hex(canonical(body))


def make_id(chain: str, seq: int) -> str:
    """Line id, e.g. make_id("events", 41) == "e000041"."""
    return f"{CHAIN_PREFIX[chain]}{seq:06d}"


def is_run_id(name: str) -> bool:
    """True for a recorder run id or a hand-named example/fixture run."""
    return bool(RUN_ID_RE.fullmatch(name) or NAMED_RUN_RE.fullmatch(name))


# ---------- building and checking lines ----------

def event_body(
    run: str,
    kind: str,
    src: str,
    data: Mapping[str, Any],
    *,
    tick: int,
    t_sim: float,
    t_wall: str,
    t_mono_ns: int,
    parent: str | None = None,
) -> dict[str, Any]:
    """An envelope without seq/id/prev/h; ChainWriter.append fills those in."""
    return {
        "v": SCHEMA_VERSION, "run": run, "t_wall": t_wall, "t_mono_ns": t_mono_ns,
        "t_sim": t_sim, "tick": tick, "src": src, "kind": kind, "parent": parent,
        "data": dict(data),
    }


def check_event(line: Mapping[str, Any]) -> list[str]:
    """Schema errors for one events/claude line ([] = ok). Does not check the hash."""
    errors = [f"missing envelope key {k!r}" for k in ENVELOPE_KEYS if k not in line]
    extra = set(line) - set(ENVELOPE_KEYS)
    if extra:
        errors.append(f"unknown envelope keys {sorted(extra)}")
    spec = KINDS.get(line.get("kind", ""))
    if spec is None:
        return errors + [f"unknown kind {line.get('kind')!r}"]
    if line.get("src") not in spec.srcs:
        errors.append(f"src {line.get('src')!r} not allowed for {line['kind']}")
    data = line.get("data")
    if not isinstance(data, Mapping):
        return errors + ["data is not an object"]
    errors += [f"{line['kind']}: missing data key {k!r}" for k in spec.required if k not in data]
    return errors


def check_state_row(row: Mapping[str, Any]) -> list[str]:
    """Schema errors for one state.jsonl row ([] = ok). Does not check the hash."""
    errors = [f"missing state key {k!r}" for k in STATE_KEYS if k not in row]
    extra = set(row) - set(STATE_KEYS)
    if extra:
        errors.append(f"unknown state keys {sorted(extra)}")
    return errors


class ChainWriter:
    """Append-only hash-chained JSONL writer (minimal; ``writer.ChainLog`` adds the fsync policy).

    ``append(body)`` sets ``seq``, ``id``, ``prev`` and ``h`` and writes one line.
    """

    def __init__(self, path: str | Path, chain: str):
        if chain not in CHAINS:
            raise ValueError(f"unknown chain {chain!r}")
        self.path = Path(path)
        self.chain = chain
        self.count = 0
        self.head = GENESIS
        self._f: IO[bytes] = open(self.path, "xb")

    def append(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Chain and write one line; returns the full line (with ``h``)."""
        seq = self.count + 1
        line = {k: v for k, v in body.items() if k not in ("seq", "id", "prev", "h")}
        line.update(seq=seq, id=make_id(self.chain, seq), prev=self.head)
        line["h"] = hash_line(self.head, line)
        self._f.write(canonical(line) + b"\n")
        self._f.flush()
        self.count, self.head = seq, line["h"]
        return line

    def fsync(self) -> None:
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        if not self._f.closed:
            self.fsync()
            self._f.close()

    def __enter__(self) -> ChainWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_json_atomic(path: str | Path, obj: Any) -> None:
    """Write canonical-but-indented JSON via tmp + os.replace, so readers never see half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(sanitize(obj), sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
