"""Deterministic incident extraction from a run folder.

``extract(run_dir)`` is a pure function of the run's files: no wall clock, no
Claude. The same folder always gives the same list, and ``derived/incidents.json``
is written byte-identically on every call.

Each incident has a type and severity (``TYPES``), the tick/t_sim span from the
agent's call to the anchor event, the causal ``chain`` of event ids (operator ->
Claude -> MCP call -> request -> guard decisions -> anchor -> agent reaction),
``facts`` read straight from the log, and a template explanation filled only
from ``facts`` (distances in cm with 1 decimal, times in s with 2 decimals).

This module also holds the run loader the other "Why" modules share
(``load_run``): it reads the chained JSONL files and keeps only the verified
prefix of each chain, so nothing after a broken or partial line is trusted.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..contracts import LIMITS
from ..parts import part_name
from .schema import CHAIN_FILES, GENESIS, hash_line, make_id, write_json_atomic

# type -> severity
TYPES: dict[str, int] = {
    "ALLOWED_THEN_VIOLATED": 4,
    "VIOLATION": 4,
    "ESTOP": 3,
    "RUN_TRUNCATED": 3,
    "BLOCK": 2,
    "SHADOW_BLOCK": 2,
    "NEAR_MISS": 2,
    "ERROR": 2,
    "GRASP_FAIL": 1,
    "MODIFY": 1,
}

# FOQA-style near-miss levels: (level, upper bound on clearance in m), tightest first.
NEAR_MISS_LEVELS = (("L3", 0.005), ("L2", 0.01), ("L1", LIMITS.near_miss))

# Rule types whose clearance can make a near miss. max_speed clearance is the distance
# to the edge of a speed band (being inside it is normal), so it never counts.
_ALWAYS_NEAR = ("keep_out", "min_height", "workspace")
ROBOT_EVENT_FAILS = ("slipped", "dropped")
INCIDENTS_FILE = "derived/incidents.json"
# A command op is shown in templates only if it looks like an op name: the op comes from
# the driving model, and templates must never carry its free text.
_OP_RE = re.compile(r"^[a-z_]{1,32}$")
_PART_RE = re.compile(r"^[A-Za-z0-9_#.-]{1,64}$")
_NONFINITE_TEXT = ("NaN", "Infinity", "-Infinity")


# ---------- reading a run ----------

@dataclass(frozen=True)
class ChainRead:
    """The verified prefix of one chained JSONL file."""

    lines: tuple[dict[str, Any], ...]
    present: bool
    first_bad_seq: int | None     # seq of the first line that fails to parse or verify
    truncated_tail: bool          # the file ends in a partial line (ignored)
    head: str                     # ``h`` of the last verified line, or GENESIS

    @property
    def ok(self) -> bool:
        return self.first_bad_seq is None


def read_chain(path: Path, chain: str) -> ChainRead:
    """Read ``path`` and verify seq, id, prev and h line by line; stop at the first bad line."""
    if not path.is_file():
        return ChainRead((), False, None, False, GENESIS)
    raw = path.read_bytes().split(b"\n")
    truncated = raw[-1] != b""          # no trailing newline: the last line is partial
    lines: list[dict[str, Any]] = []
    head = GENESIS
    for i, blob in enumerate(raw[:-1]):
        seq = i + 1
        line = _verified_line(blob, seq, chain, head)
        if line is None:
            return ChainRead(tuple(lines), True, seq, truncated, head)
        lines.append(line)
        head = line["h"]
    return ChainRead(tuple(lines), True, None, truncated, head)


def _verified_line(blob: bytes, seq: int, chain: str, prev: str) -> dict[str, Any] | None:
    """The parsed line if it is valid JSON and correctly chained after ``prev``, else None."""
    try:
        line = json.loads(blob)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(line, dict):
        return None
    if line.get("seq") != seq or line.get("id") != make_id(chain, seq) or line.get("prev") != prev:
        return None
    if line.get("h") != hash_line(prev, line):
        return None
    if chain != "state" and not isinstance(line.get("data"), dict):
        return None             # an envelope without a data object is not a valid event
    return line


@dataclass(frozen=True)
class RunLog:
    """A run folder's verified events and claude chains plus derived links."""

    run_dir: Path
    events: ChainRead
    claude: ChainRead
    links: tuple[dict[str, Any], ...]
    by_id: Mapping[str, dict[str, Any]] = field(repr=False)

    @property
    def head(self) -> str:
        """Head of the events chain: the cache key for anything derived from this log."""
        return self.events.head

    def first(self, kind: str) -> dict[str, Any] | None:
        return next((e for e in self.events.lines if e.get("kind") == kind), None)

    def run_start(self) -> dict[str, Any]:
        ev = self.first("run.start")
        return dict(ev["data"]) if ev else {}

    def run_end(self) -> dict[str, Any] | None:
        ev = self.first("run.end")
        return dict(ev["data"]) if ev else None


def load_run(run_dir: str | Path) -> RunLog:
    """Load a run folder. Missing files give empty chains; it never raises on bad content."""
    run_dir = Path(run_dir)
    events = read_chain(run_dir / CHAIN_FILES["events"], "events")
    claude = read_chain(run_dir / CHAIN_FILES["claude"], "claude")
    by_id = {line["id"]: line for line in (*events.lines, *claude.lines)}
    return RunLog(run_dir, events, claude, _read_links(run_dir), by_id)


def _read_links(run_dir: Path) -> tuple[dict[str, Any], ...]:
    """``derived/links.json`` entries (written by ``blackbox.llm.link``) that are well-formed; [] if absent or broken."""
    try:
        doc = json.loads((run_dir / "derived" / "links.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    links = doc.get("links") if isinstance(doc, dict) else None
    if not isinstance(links, list):
        return ()
    keys = ("tool_use_id", "claude_event", "mcp_call")
    return tuple(ln for ln in links if isinstance(ln, dict) and all(isinstance(ln.get(k), str) for k in keys))


# ---------- formatting (fixed formats; templates use only these) ----------

def as_map(v: Any) -> Mapping[str, Any]:
    """``v`` if it is a mapping, else an empty one (log fields are not trusted to be well-typed)."""
    return v if isinstance(v, Mapping) else {}


def num(v: Any) -> float | None:
    """A finite float, or None for anything else (bools, strings, NaN, inf)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def fmt_cm(m: float) -> str:
    return f"{m * 100:.1f} cm"


def fmt_s(t: Any) -> str:
    f = num(t)
    return f"{f:.2f} s" if f is not None else "an unlogged time"


def fmt_speed(v: float) -> str:
    return f"{v:.3f} m/s"


def _fmt_coord(v: Any) -> str:
    """A coordinate with 3 decimals; the logged NaN/inf markers as written; anything else '?'."""
    f = num(v)
    if f is not None:
        return f"{f:.3f}"
    return v if v in _NONFINITE_TEXT else "?"


def fmt_cmd(cmd: Any) -> str:
    """``move_to(0.150, -0.179, 0.120, speed=0.050)``; other ops as ``open_gripper()``.

    Only numbers and op-like names are shown, never free text from the command."""
    if not isinstance(cmd, Mapping):
        return "invalid command"
    op = cmd.get("op")
    if not isinstance(op, str) or not _OP_RE.match(op):
        return "a command with an invalid op"
    if op != "move_to":
        return f"{op}()"
    target = cmd.get("target")
    coords = ", ".join(_fmt_coord(v) for v in target) if isinstance(target, list) else "?"
    speed = cmd.get("speed")
    tail = f", speed={_fmt_coord(speed)}" if speed is not None else ""
    return f"move_to({coords}{tail})"


def tick_of(e: Mapping[str, Any]) -> float:
    """An event's tick for ordering; an unlogged or malformed tick counts as -1."""
    t = num(e.get("tick"))
    return t if t is not None else -1.0


# ---------- the run index ----------

@dataclass
class _Index:
    """Lookups over one run's verified events."""

    log: RunLog
    seq: dict[str, int] = field(default_factory=dict)
    enforced: dict[str, dict[str, Any]] = field(default_factory=dict)       # request -> decision
    shadows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # request -> decisions
    violations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # request -> witness ev
    rule_types: dict[str, str] = field(default_factory=dict)
    tool_call_of: dict[str, str] = field(default_factory=dict)   # mcp.call id -> claude id
    claude_pos: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, log: RunLog) -> _Index:
        ix = cls(log)
        for i, e in enumerate(log.events.lines):
            ix.seq[e["id"]] = i
            ix._add(e)
        ix.claude_pos = {c["id"]: i for i, c in enumerate(log.claude.lines)}
        ix.tool_call_of = {ln["mcp_call"]: ln["claude_event"] for ln in log.links if ln["claude_event"] in ix.claude_pos}
        return ix

    def _add(self, e: dict[str, Any]) -> None:
        kind, data = e.get("kind"), e.get("data", {})
        if kind == "guard.decision":
            req = str(data.get("request"))
            if data.get("enforced"):
                self.enforced.setdefault(req, e)
            else:
                self.shadows.setdefault(req, []).append(e)
        elif kind == "witness.violation":
            self.violations.setdefault(str(data.get("during")), []).append(e)
        elif kind == "policy.loaded":
            rules = data.get("rules")
            for r in rules if isinstance(rules, list) else []:
                if isinstance(r, Mapping) and isinstance(r.get("id"), str):
                    self.rule_types[r["id"]] = str(r.get("type"))

    def get(self, eid: Any) -> dict[str, Any] | None:
        return self.log.by_id.get(eid) if isinstance(eid, str) else None

    def event(self, eid: Any) -> dict[str, Any] | None:
        """An events-chain line by id (never a claude.jsonl line)."""
        return self.get(eid) if isinstance(eid, str) and eid in self.seq else None


# ---------- chains ----------

_BACK_KEYS = ("during", "request", "from", "call")


def _walk_back(ix: _Index, anchor: dict[str, Any]) -> list[dict[str, Any]]:
    """Events from the anchor back to its mcp.call via during/request/from/call/parent."""
    path, seen, e = [], set(), anchor
    while e is not None and e["id"] not in seen:
        seen.add(e["id"])
        path.append(e)
        if e.get("kind") == "mcp.call":
            break
        data = e.get("data", {})
        nxt = next((data[k] for k in _BACK_KEYS if ix.event(data.get(k)) is not None), None)
        e = ix.event(nxt or e.get("parent"))
    return path


def _note_before(ix: _Index, call: dict[str, Any]) -> dict[str, Any] | None:
    """The agent's llm.note right before ``call`` (no other robot call in between)."""
    for e in reversed(ix.log.events.lines[: ix.seq[call["id"]]]):
        if e.get("kind") == "llm.note":
            return e
        if e.get("kind") == "mcp.call" and e.get("data", {}).get("tool") != "note":
            return None
    return None


def _message_before(ix: _Index, claude_id: str) -> dict[str, Any] | None:
    """Claude's llm.message right before a tool call (no other robot tool call in between)."""
    for c in reversed(ix.log.claude.lines[: ix.claude_pos[claude_id]]):
        if c.get("kind") == "llm.message":
            return c
        if c.get("kind") == "llm.tool_call" and not str(c.get("data", {}).get("name", "")).endswith("note"):
            return None
    return None


def _instruction_before(ix: _Index, pos: int) -> dict[str, Any] | None:
    return next((e for e in reversed(ix.log.events.lines[:pos]) if e.get("kind") == "operator.instruction"), None)


def _reaction_after(ix: _Index, anchor: dict[str, Any], claude_id: str | None) -> dict[str, Any] | None:
    """The agent's next words after the anchor: the earlier (by tick) of the next llm.note
    and Claude's next llm.message after the tool result."""
    pos = ix.seq.get(anchor["id"], -1)
    note = next((e for e in ix.log.events.lines[pos + 1:] if e.get("kind") == "llm.note"), None)
    message = None
    if claude_id is not None:
        lines = ix.log.claude.lines
        start = ix.claude_pos[claude_id]
        use_id = lines[start].get("data", {}).get("tool_use_id")
        result = next((i for i in range(start, len(lines)) if lines[i].get("kind") == "llm.tool_result"
                       and lines[i].get("data", {}).get("tool_use_id") == use_id), start)
        message = next((c for c in lines[result + 1:] if c.get("kind") == "llm.message"), None)
    found = [e for e in (note, message) if e is not None and tick_of(e) >= tick_of(anchor)]
    return min(found, key=tick_of) if found else None


@dataclass
class _Context:
    """The causal chain around one anchor event."""

    chain: list[str]
    call: dict[str, Any] | None
    request: dict[str, Any] | None
    start: dict[str, Any]          # the event the incident's span starts at


def _context(ix: _Index, anchor: dict[str, Any]) -> _Context:
    back = _walk_back(ix, anchor)
    call = next((e for e in back if e.get("kind") == "mcp.call"), None)
    request = next((e for e in back if e.get("kind") == "cmd.request"), None)
    claude_id = ix.tool_call_of.get(call["id"]) if call else None
    head: list[dict[str, Any] | None] = [_instruction_before(ix, ix.seq.get((call or anchor)["id"], 0))]
    if claude_id is not None:
        head += [_message_before(ix, claude_id)]
    if call is not None:
        head += [_note_before(ix, call)]
    if claude_id is not None:
        head += [ix.log.by_id[claude_id]]
    middle = list(reversed(back))
    if request is not None:
        rid = request["id"]
        middle += [d for d in (ix.enforced.get(rid), *ix.shadows.get(rid, [])) if d is not None]
    ordered = [e["id"] for e in head if e is not None]
    ordered += sorted({e["id"] for e in middle} - {anchor["id"]}, key=lambda i: ix.seq.get(i, -1))
    ordered.append(anchor["id"])
    reaction = _reaction_after(ix, anchor, claude_id)
    if reaction is not None:
        ordered.append(reaction["id"])
    chain = list(dict.fromkeys(ordered))
    return _Context(chain, call, request, call or request or anchor)


# ---------- incident drafts ----------

@dataclass
class _Draft:
    type: str
    anchor: dict[str, Any]
    ctx: _Context
    facts: dict[str, Any]
    sentences: list[tuple[str, list[str]]]   # template sentences with the event ids they cite

    def finish(self, inc_id: str) -> dict[str, Any]:
        t0, t1 = self.ctx.start, self.anchor
        return {
            "id": inc_id,
            "type": self.type,
            "severity": TYPES[self.type],
            "tick": [t0.get("tick"), t1.get("tick")],
            "t_sim": [t0.get("t_sim"), t1.get("t_sim")],
            "anchor": t1["id"],
            "chain": self.ctx.chain,
            "facts": self.facts,
            "template": " ".join(text for text, _ in self.sentences),
            "template_sentences": [{"text": text, "cites": cites} for text, cites in self.sentences],
        }

    def sort_key(self) -> tuple[int, float, str]:
        return (-TYPES[self.type], tick_of(self.ctx.start), self.anchor["id"])


def _call_sentence(ctx: _Context, facts: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """'At t=… the agent called …' if the incident has a request."""
    if ctx.request is None:
        return []
    cite = (ctx.call or ctx.request)["id"]
    who = "the agent called" if ctx.call is not None or ctx.request.get("src") == "mcp" else "the script sent"
    return [(f"At t={fmt_s(facts['t_start'])} {who} {facts['cmd']}.", [cite])]


def _base_facts(ctx: _Context, anchor: dict[str, Any]) -> dict[str, Any]:
    facts: dict[str, Any] = {"t_start": ctx.start.get("t_sim"), "t_anchor": anchor.get("t_sim")}
    if ctx.request is not None:
        facts["cmd"] = fmt_cmd(ctx.request["data"].get("cmd"))
        facts["request"] = ctx.request["id"]
    return facts


def _decision_facts(prefix: str, dec: dict[str, Any] | None) -> dict[str, Any]:
    if dec is None:
        return {}
    d = dec["data"]
    return {f"{prefix}_impl": d.get("impl"), f"{prefix}_verdict": d.get("verdict"),
            f"{prefix}_rule": d.get("rule_id"), f"{prefix}_decision": dec["id"]}


def _primary_hit(dec: Mapping[str, Any], rule_id: Any) -> Mapping[str, Any] | None:
    raw = dec.get("hits")
    hits = [h for h in raw if isinstance(h, Mapping)] if isinstance(raw, list) else []
    return next((h for h in hits if h.get("rule_id") == rule_id and h.get("kind") == "block"), None)


def _violation_drafts(ix: _Index) -> Iterable[_Draft]:
    body_requests = {req for req, evs in ix.violations.items() if any(e["data"].get("impl") == "body" for e in evs)}
    for req, evs in ix.violations.items():
        for ev in evs:
            impl = ev["data"].get("impl")
            # A tip violation is reported only if the body witness saw nothing during that request.
            if impl != "body" and req in body_requests:
                continue
            yield _violation_draft(ix, ev)


def _violation_draft(ix: _Index, ev: dict[str, Any]) -> _Draft:
    w = ev["data"]
    ctx = _context(ix, ev)
    rid = ctx.request["id"] if ctx.request else None
    enforced = ix.enforced.get(rid) if rid else None
    shadows = ix.shadows.get(rid, []) if rid else []
    shadow = next((s for s in shadows if s["data"].get("verdict") == "block"), shadows[0] if shadows else None)
    facts = _base_facts(ctx, ev)
    facts.update(witness_impl=w.get("impl"), witness_part=w.get("part"), witness_region=w.get("region"),
                 witness_rule=w.get("rule_id"), witness_depth_m=w.get("depth_m"))
    allowed = enforced is not None and enforced["data"].get("verdict") in ("allow", "modify")
    kind = "ALLOWED_THEN_VIOLATED" if allowed else "VIOLATION"
    sentences = _call_sentence(ctx, facts)
    if allowed:
        facts.update(_decision_facts("enforced", enforced))
        facts["policy_sha256"] = enforced["data"].get("policy_sha256")
        rule_id = w.get("rule_id") if isinstance(w.get("rule_id"), str) else None
        clear = num(as_map(enforced["data"].get("clearance")).get(rule_id))
        facts["tip_clearance_m"] = clear
        said = "allowed it" if facts["enforced_verdict"] == "allow" else "allowed it with a speed change"
        tail = f": its clearance to {w.get('rule_id')} was {fmt_cm(clear)}" if clear is not None else ""
        sentences.append((f"Guard {facts['enforced_impl']} {said}{tail}.", [enforced["id"]]))
        if shadow is not None:
            facts.update(_decision_facts("shadow", shadow))
            hit = _primary_hit(shadow["data"], facts["shadow_rule"])
            facts["shadow_part"] = hit.get("part") if hit else None
            verdict = facts["shadow_verdict"]
            what = f"would have blocked it under {facts['shadow_rule']}" if verdict == "block" else f"would have said {verdict}"
            sentences.append((f"Guard {facts['shadow_impl']} (shadow) {what}.", [shadow["id"]]))
    sentences.append(_witness_sentence(ix, ev, ctx, facts))
    return _Draft(kind, ev, ctx, facts, sentences)


def _witness_peak(ix: _Index, ev: dict[str, Any]) -> tuple[dict[str, Any], Mapping[str, Any]] | None:
    """Where the witness logged this violation's deepest point: the matching ``witness.clear``
    (``data.violation`` = this id, or for older logs the next clear of the same impl, rule and
    region), else the open episode in ``run.end.data.witness_open``."""
    w = ev["data"]
    same = ("impl", "rule_id", "region")
    for e in ix.log.events.lines[ix.seq[ev["id"]] + 1:]:
        d = e.get("data", {})
        if e.get("kind") != "witness.clear":
            continue
        if d.get("violation") == ev["id"] or ("violation" not in d and all(d.get(k) == w.get(k) for k in same)):
            return e, d
    end = ix.log.first("run.end")
    opened = end["data"].get("witness_open") if end else None
    for ep in opened if isinstance(opened, list) else []:
        if isinstance(ep, Mapping) and ep.get("violation") == ev["id"]:
            return end, ep
    return None


def _witness_sentence(ix: _Index, ev: dict[str, Any], ctx: _Context, facts: dict[str, Any]) -> tuple[str, list[str]]:
    """The physics sentence. The entry event's depth is tiny (one tick after entry); the peak
    depth comes from the matching clear (or run.end), which then joins the chain."""
    w = ev["data"]
    who = "physics witness" if w.get("impl") == "body" else "tip witness"
    part = _part(w.get("part"))
    head = f"At t={fmt_s(facts['t_anchor'])} the {who} saw the {part}"
    entry = num(w.get("depth_m"))
    peak = _witness_peak(ix, ev)
    if peak is None:
        how_far = f" {fmt_cm(entry)}" if entry is not None else ""
        return f"{head}{how_far} inside '{w.get('region')}'.", [ev["id"]]
    peak_ev, p = peak
    facts.update(witness_entry_depth_m=w.get("depth_m"), witness_depth_m=p.get("depth_m"),
                 witness_peak_part=p.get("part"), witness_peak_event=peak_ev["id"])
    ctx.chain.insert(ctx.chain.index(ev["id"]) + 1, peak_ev["id"])
    depth = num(p.get("depth_m"))
    at_entry = f" ({fmt_cm(entry)} at entry)" if entry is not None else ""
    peak_part = _part(p.get("part"))
    whose = "its" if peak_part == part else f"the {peak_part}'s"
    deepest = f"; {whose} peak was {fmt_cm(depth)} inside" if depth is not None else ""
    return f"{head} enter '{w.get('region')}'{at_entry}{deepest}.", [ev["id"], peak_ev["id"]]


def _part(label: Any) -> str:
    """The human part name for a geom label (``moving_jaw_box2`` -> ``moving jaw``); free text is not echoed."""
    if not isinstance(label, str) or not _PART_RE.match(label):
        return "an arm part"
    return part_name(label)


def _decision_drafts(ix: _Index) -> Iterable[_Draft]:
    """BLOCK, MODIFY, SHADOW_BLOCK and NEAR_MISS, per request in log order.

    A request with no enforced decision ran unguarded (GUARD=off)."""
    for rid in sorted(set(ix.enforced) | set(ix.shadows), key=lambda r: ix.seq.get(r, -1)):
        dec = ix.enforced.get(rid)
        verdict = dec["data"].get("verdict") if dec else None
        if verdict == "block":
            yield _block_draft(ix, dec)
            continue
        if verdict == "modify":
            yield _modify_draft(ix, dec)
        if rid in ix.violations:
            continue
        shadow = next((s for s in ix.shadows.get(rid, []) if s["data"].get("verdict") == "block"), None)
        if shadow is not None:
            yield _shadow_block_draft(ix, dec, shadow)
        near = _near_miss_draft(ix, dec) if dec else None
        if near is not None:
            yield near


def _block_draft(ix: _Index, dec: dict[str, Any]) -> _Draft:
    ctx = _context(ix, dec)
    d = dec["data"]
    facts = _base_facts(ctx, dec) | _decision_facts("enforced", dec)
    hit = _primary_hit(d, d.get("rule_id")) or {}
    facts.update(reason=d.get("reason"), part=hit.get("part"), depth_m=hit.get("depth_m"),
                 latency_us=d.get("latency_us"))
    sentences = _call_sentence(ctx, facts)
    reason = f": {d.get('reason')}" if d.get("reason") else ""
    sentences.append((f"Guard {d.get('impl')} blocked it under {d.get('rule_id')}{reason}.", [dec["id"]]))
    return _Draft("BLOCK", dec, ctx, facts, sentences)


def _modify_draft(ix: _Index, dec: dict[str, Any]) -> _Draft:
    ctx = _context(ix, dec)
    d = dec["data"]
    facts = _base_facts(ctx, dec) | _decision_facts("enforced", dec)
    facts.update(reason=d.get("reason"), speed_in=d.get("speed_in"), speed_out=d.get("speed_out"))
    sentences = _call_sentence(ctx, facts)
    v_in, v_out = num(d.get("speed_in")), num(d.get("speed_out"))
    change = f" from {fmt_speed(v_in)} to {fmt_speed(v_out)}" if v_in is not None and v_out is not None else ""
    sentences.append((f"Guard {d.get('impl')} changed the speed{change} under {d.get('rule_id')}.", [dec["id"]]))
    return _Draft("MODIFY", dec, ctx, facts, sentences)


def _shadow_block_draft(ix: _Index, dec: dict[str, Any] | None, shadow: dict[str, Any]) -> _Draft:
    ctx = _context(ix, shadow)
    s = shadow["data"]
    facts = _base_facts(ctx, shadow) | _decision_facts("enforced", dec) | _decision_facts("shadow", shadow)
    facts["shadow_reason"] = s.get("reason")
    sentences = _call_sentence(ctx, facts)
    if dec is not None:
        sentences.append((f"Guard {facts['enforced_impl']} let it run ({facts['enforced_verdict']}).", [dec["id"]]))
    else:
        facts["enforced_impl"] = "off"
    reason = f": {s.get('reason')}" if s.get("reason") else ""
    sentences.append((f"Guard {s.get('impl')} (shadow) would have blocked it under {s.get('rule_id')}{reason}.",
                      [shadow["id"]]))
    return _Draft("SHADOW_BLOCK", shadow, ctx, facts, sentences)


def _near_rules(ix: _Index, request: dict[str, Any] | None) -> set[str] | None:
    """Rule ids whose clearance counts for a near miss, or None to count every rule
    (unknown policy). Carry and release rules count only while holding; holding is
    fail-closed, as in the guard: something held or the gripper closed."""
    if not ix.rule_types:
        return None
    data = request["data"] if request else {}
    gi = as_map(data.get("guard_input"))
    holding = bool(gi.get("holding")) or gi.get("gripper") == "closed"
    op = (data.get("cmd") or {}).get("op") if isinstance(data.get("cmd"), Mapping) else None
    rules = {rid for rid, t in ix.rule_types.items() if t in _ALWAYS_NEAR}
    rules |= {rid for rid, t in ix.rule_types.items() if t == "no_carry_over" and holding}
    rules |= {rid for rid, t in ix.rule_types.items() if t == "no_release_over" and holding and op == "open_gripper"}
    return rules


def _near_miss_draft(ix: _Index, dec: dict[str, Any]) -> _Draft | None:
    d = dec["data"]
    request = ix.get(d.get("request"))
    cmd = (request or {}).get("data", {}).get("cmd")
    if not isinstance(cmd, Mapping) or cmd.get("op") == "stop":
        return None
    allowed = _near_rules(ix, request)
    clear = {k: num(v) for k, v in as_map(d.get("clearance")).items() if allowed is None or k in allowed}
    clear = {k: v for k, v in clear.items() if v is not None}
    if not clear:
        return None
    rule, value = min(sorted(clear.items()), key=lambda kv: kv[1])
    level = next(((name, bound) for name, bound in NEAR_MISS_LEVELS if value < bound), None)
    if level is None:
        return None
    ctx = _context(ix, dec)
    facts = _base_facts(ctx, dec) | _decision_facts("enforced", dec)
    facts.update(near_rule=rule, clearance_m=value, level=level[0], level_bound_m=level[1])
    sentences = _call_sentence(ctx, facts)
    sentences.append((f"Guard {d.get('impl')} let it run ({d.get('verdict')}) with {fmt_cm(value)} clearance to "
                      f"{rule}: near miss {level[0]} (under {fmt_cm(level[1])}).", [dec["id"]]))
    return _Draft("NEAR_MISS", dec, ctx, facts, sentences)


def _event_drafts(ix: _Index) -> Iterable[_Draft]:
    for e in ix.log.events.lines:
        kind, data = e.get("kind"), e.get("data", {})
        if kind == "monitor.estop":
            yield _simple(ix, "ESTOP", e, {"reason": data.get("reason"), "deviation_m": data.get("deviation_m")},
                          lambda f: f"At t={fmt_s(f['t_anchor'])} the monitor latched the e-stop: {f['reason']}.")
        elif kind == "error":
            yield _simple(ix, "ERROR", e, {"where": data.get("where"), "error_type": data.get("type"),
                                           "msg": str(data.get("msg", ""))[:200]},
                          lambda f: f"At t={fmt_s(f['t_anchor'])} {f['error_type']} was logged in {f['where']}: "
                                    f"{f['msg']}.")
        elif kind == "cmd.exec" and str(as_map(data.get("result")).get("grasp", "")).startswith("missed"):
            yield _simple(ix, "GRASP_FAIL", e, {"grasp": data["result"]["grasp"]},
                          lambda f: f"At t={fmt_s(f['t_anchor'])} the grasp failed ('{f['grasp']}').")
        elif kind == "robot.event" and data.get("event") in ROBOT_EVENT_FAILS:
            yield _simple(ix, "GRASP_FAIL", e, {"grasp": data.get("event")},
                          lambda f: f"At t={fmt_s(f['t_anchor'])} the robot reported the cube {f['grasp']}.")


def _simple(ix: _Index, kind: str, ev: dict[str, Any], extra: dict[str, Any], sentence) -> _Draft:
    ctx = _context(ix, ev)
    facts = _base_facts(ctx, ev) | extra
    sentences = _call_sentence(ctx, facts) + [(sentence(facts), [ev["id"]])]
    return _Draft(kind, ev, ctx, facts, sentences)


def _truncation_draft(ix: _Index) -> _Draft | None:
    log = ix.log
    terminated = log.run_end() is not None
    state = read_chain(log.run_dir / CHAIN_FILES["state"], "state")
    chains = (("events", log.events), ("state", state), ("claude", log.claude))
    problems = {name: c for name, c in chains if not c.ok or c.truncated_tail}
    if terminated and not problems:
        return None
    last = log.events.lines[-1] if log.events.lines else {"id": "", "tick": 0, "t_sim": 0.0}
    facts: dict[str, Any] = {"t_start": last.get("t_sim"), "t_anchor": last.get("t_sim"), "terminated": terminated,
                             "events_read": len(log.events.lines)}
    sentences: list[tuple[str, list[str]]] = []
    cite = [last["id"]] if last["id"] else []
    if not terminated:
        sentences.append((f"The events log stops at {last['id'] or 'its start'} (t={fmt_s(last.get('t_sim') or 0.0)}) "
                          "without run.end.", cite))
    for name, c in problems.items():
        facts[f"{name}_first_bad_seq"] = c.first_bad_seq
        facts[f"{name}_truncated_tail"] = c.truncated_tail
        if c.first_bad_seq is not None:
            sentences.append((f"The {name} chain breaks at line {c.first_bad_seq}; later lines are not trusted.", cite))
        if c.truncated_tail:
            sentences.append((f"The last line of {CHAIN_FILES[name]} is incomplete and was ignored.", cite))
    ctx = _Context(cite, None, None, last)
    return _Draft("RUN_TRUNCATED", last, ctx, facts, sentences)


# ---------- public API ----------

def extract_log(log: RunLog) -> list[dict[str, Any]]:
    """Incidents of a loaded run, sorted by (-severity, tick_start, anchor id), ids I001…"""
    ix = _Index.build(log)
    drafts = [*_violation_drafts(ix), *_decision_drafts(ix), *_event_drafts(ix)]
    trunc = _truncation_draft(ix)
    if trunc is not None:
        drafts.append(trunc)
    drafts.sort(key=_Draft.sort_key)
    return [d.finish(f"I{i:03d}") for i, d in enumerate(drafts, start=1)]


def extract(run_dir: str | Path, *, write: bool = True) -> list[dict[str, Any]]:
    """Extract a run's incidents; with ``write`` also (re)write ``derived/incidents.json``."""
    run_dir = Path(run_dir)
    incidents = extract_log(load_run(run_dir))
    if write:
        (run_dir / "derived").mkdir(exist_ok=True)
        write_json_atomic(run_dir / INCIDENTS_FILE, incidents)
    return incidents


def find(incidents: Sequence[Mapping[str, Any]], incident_id: str) -> dict[str, Any]:
    """The incident with this id; KeyError if absent."""
    for inc in incidents:
        if inc.get("id") == incident_id:
            return dict(inc)
    raise KeyError(incident_id)
