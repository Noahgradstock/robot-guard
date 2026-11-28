"""The "CVR": what Claude said and did, as a hash-chained ``claude.jsonl`` beside the run.

``ClaudeLog`` wraps the stream-json output of ``claude -p --output-format
stream-json --verbose`` as ``llm.message``, ``llm.tool_call``,
``llm.tool_result`` and ``llm.result`` events (schema v1 envelope, chain
``claude``, ids ``c000001``...). ``link`` then pairs each robot tool call Claude
made with the ``mcp.call`` the MCP server logged and writes ``derived/links.json``.

Claude's text is untrusted. It is stored as data and never interpreted here.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .schema import ChainWriter, canonical, check_event, event_body, write_json_atomic

TOOL_PREFIX = "mcp__robot__"
MAX_TEXT = 20_000          # chars kept of one assistant text block
MAX_RESULT_TEXT = 4_000    # chars kept of one tool result
TAIL_BYTES = 65_536        # how much of events.jsonl to read for the current sim clock

AUTH_RE = re.compile(
    r"failed to authenticate|oauth|/login|invalid api key|authentication_failed|not logged in|401", re.I
)


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_chain(path: Path) -> list[dict[str, Any]]:
    """All complete JSON lines of a chain file ([] if missing). A partial last line is skipped."""
    if not path.exists():
        return []
    out = []
    for raw in path.read_bytes().split(b"\n"):
        if not raw.strip():
            continue
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            continue   # only a torn last line can be partial; verify() reports it
    return out


def sim_clock(run_dir: Path) -> tuple[int, float]:
    """(tick, t_sim) of the last complete line in ``events.jsonl``, or (0, 0.0).

    Claude's events come from another process, so they borrow the robot's clock
    at the moment they are received. That puts them on the same timeline.
    """
    path = run_dir / "events.jsonl"
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - TAIL_BYTES))
            tail = f.read()
    except OSError:
        return 0, 0.0
    for raw in reversed(tail.split(b"\n")[:-1]):   # the piece after the last \n may be torn
        try:
            line = json.loads(raw)
            return int(line["tick"]), float(line["t_sim"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return 0, 0.0


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} chars cut]"


def _result_text(content: Any) -> str:
    """Text of a tool_result content (string or blocks); images become a size note."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif block.get("type") == "image":
            data = (block.get("source") or {}).get("data", "")
            parts.append(f"[image, {len(data)} base64 chars]")
    return "\n".join(parts)


def parse_result(ev: dict[str, Any]) -> dict[str, Any]:
    """The outcome of a stream-json ``result`` event: is_error, auth_failed, the final text and stats."""
    text = str(ev.get("result") or "")
    is_error = bool(ev.get("is_error", False)) or ev.get("subtype") not in (None, "success")
    return {
        "is_error": is_error, "auth_failed": is_error and bool(AUTH_RE.search(text)),
        "subtype": ev.get("subtype"), "result": _truncate(text, MAX_TEXT), "num_turns": ev.get("num_turns"),
        "duration_ms": ev.get("duration_ms"), "total_cost_usd": ev.get("total_cost_usd"),
    }


class ClaudeLog:
    """Writes Claude's stream-json as llm.* events into ``<run_dir>/claude.jsonl``."""

    def __init__(self, run_dir: Path, run_id: str):
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.writer = ChainWriter(self.run_dir / "claude.jsonl", "claude")
        self.tool_events: dict[str, str] = {}   # tool_use_id -> c-id of its llm.tool_call
        self.init: dict[str, Any] = {}
        self.result: dict[str, Any] | None = None
        self.is_error = False
        self.auth_failed = False
        self.skipped = 0                         # non-JSON or unknown lines

    def _emit(self, kind: str, data: dict[str, Any], parent: str | None = None) -> dict[str, Any]:
        tick, t_sim = sim_clock(self.run_dir)
        body = event_body(
            self.run_id, kind, "llm", data, tick=tick, t_sim=t_sim,
            t_wall=utc_now(), t_mono_ns=time.monotonic_ns(), parent=parent,
        )
        errors = check_event({**body, "seq": 0, "id": "", "prev": "", "h": ""})
        if errors:
            raise ValueError(f"bad {kind} event: {errors}")
        return self.writer.append(body)

    def feed(self, line: str) -> list[dict[str, Any]]:
        """Parse one stream-json line and append its events. Returns the lines written."""
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            self.skipped += 1
            return []
        if not isinstance(ev, dict):
            self.skipped += 1
            return []
        if ev.get("error") and AUTH_RE.search(str(ev.get("error"))):
            self.auth_failed = True
        handler = {
            "system": self._system, "assistant": self._assistant, "user": self._user, "result": self._result,
        }.get(str(ev.get("type")))
        if handler is None:
            self.skipped += 1
            return []
        return handler(ev)

    def _system(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        if ev.get("subtype") == "init":
            self.init = {
                "model": ev.get("model"),
                "session_id": ev.get("session_id"),
                "mcp_servers": ev.get("mcp_servers"),
            }
        return []

    def _assistant(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        message = ev.get("message") or {}
        parent = None
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and block.get("text"):
                text = _truncate(str(block["text"]), MAX_TEXT)
                line = self._emit("llm.message", {"text": text, "message_id": message.get("id")})
                parent = line["id"]
                out.append(line)
            elif block.get("type") == "tool_use":
                tool_use_id = str(block.get("id", ""))
                line = self._emit("llm.tool_call", {
                    "tool_use_id": tool_use_id, "name": str(block.get("name", "")),
                    "input": block.get("input", {}),
                }, parent=parent)
                self.tool_events[tool_use_id] = line["id"]
                out.append(line)
        return out

    def _user(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        content = (ev.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_use_id = str(block.get("tool_use_id", ""))
            out.append(self._emit("llm.tool_result", {
                "tool_use_id": tool_use_id, "is_error": bool(block.get("is_error", False)),
                "text": _truncate(_result_text(block.get("content")), MAX_RESULT_TEXT),
            }, parent=self.tool_events.get(tool_use_id)))
        return out

    def _result(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        outcome = parse_result(ev)
        self.is_error = outcome["is_error"]
        self.auth_failed = self.auth_failed or outcome["auth_failed"]
        self.result = {**outcome, "auth_failed": self.auth_failed, **self.init}
        line = self._emit("llm.result", self.result)
        self.writer.fsync()
        return [line]

    def close(self) -> None:
        self.writer.close()


# ---------- links ----------

def _robot_tool_calls(run_dir: Path) -> Iterator[dict[str, Any]]:
    for line in read_chain(run_dir / "claude.jsonl"):
        if line.get("kind") == "llm.tool_call" and str(line["data"].get("name", "")).startswith(TOOL_PREFIX):
            yield line


def _same_args(a: Any, b: Any) -> bool:
    """Equal after canonical JSON (raw args are logged exactly as Claude sent them)."""
    try:
        return canonical(a) == canonical(b)
    except (TypeError, ValueError):
        return False


def link(run_dir: str | Path) -> dict[str, Any]:
    """Pair Claude's robot tool calls with the server's ``mcp.call`` events; write ``derived/links.json``.

    The k-th robot ``tool_use`` maps to the k-th ``mcp.call`` (src ``mcp``) with
    the same tool name (minus ``mcp__robot__``) and the same args. Anything left
    unpaired on either side makes the status ``"mismatch"``.
    """
    run_dir = Path(run_dir)
    calls = [e for e in read_chain(run_dir / "events.jsonl") if e.get("kind") == "mcp.call" and e.get("src") == "mcp"]
    used: set[int] = set()
    links, unpaired_uses = [], []
    for use in _robot_tool_calls(run_dir):
        name = use["data"]["name"].removeprefix(TOOL_PREFIX)
        match = next((i for i, c in enumerate(calls) if i not in used and c["data"].get("tool") == name
                      and _same_args(c["data"].get("args"), use["data"].get("input"))), None)
        if match is None:
            unpaired_uses.append(use["id"])
            continue
        used.add(match)
        links.append({"tool_use_id": use["data"]["tool_use_id"], "claude_event": use["id"],
                      "mcp_call": calls[match]["id"]})
    unpaired_calls = [c["id"] for i, c in enumerate(calls) if i not in used]
    out = {
        "status": "ok" if not unpaired_uses and not unpaired_calls else "mismatch",
        "links": links,
        "unpaired": {"tool_calls": unpaired_uses, "mcp_calls": unpaired_calls},
    }
    (run_dir / "derived").mkdir(exist_ok=True)
    write_json_atomic(run_dir / "derived" / "links.json", out)
    return out

