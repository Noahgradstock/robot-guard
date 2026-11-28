"""Verify a run folder: hash chains, termination, cross-chain heads and the seal.

``verify(run_dir)`` is read-only and never trusts the files it checks:

- Each chain is re-hashed line by line. ``first_bad_seq`` is the 1-based line
  position of the first line that is not valid JSON, not byte-canonical, out
  of sequence (a deleted or swapped line), or whose ``prev``/``h`` do not chain.
- A partial last line (no trailing newline: the writer was killed mid-write)
  is ignored and flagged ``truncated_tail``; it does not make the run invalid.
- ``terminated`` is true only if the last valid event is ``run.end``.
- ``heads_ok`` checks that ``run.end`` agrees with the state chain as it is now.
- If ``seal.json`` exists: ``sig_ok`` (Ed25519 over the seal body),
  ``key_trusted`` (made with this machine's key or a pinned one, see ``seal.trusted_keys_files``)
  and ``files_ok`` (every sealed file still has the sealed sha256, and no chain file was added
  after sealing).
- ``run_id`` is the id in ``run.start``. Every event line and the seal must carry that same
  id, and the folder must be named after it (``<id>`` or ``<stamp>-<name>`` shown as ``<name>``),
  so a genuine run copied under another run's name does not verify as that run.

``chain_ok`` is false on any integrity break: a bad line, a head mismatch, a bad
signature, a seal by another key or a changed or added file.
``ok`` (verified) also needs a trusted seal: the hash chain has no key, so anyone can
edit an unsealed run, re-chain it and it stays ``chain_ok``; likewise anyone can re-sign
a rewritten run with a key of their own. An unsealed run is reported as ``chain_ok`` and
``ok: false`` ("not verified"), never as tampered. A missing ``run.end`` or a truncated tail
is reported, not counted as tampering. Tamper-evident, not tamper-proof.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import CHAIN_FILES, CHAINS, GENESIS, canonical, check_event, check_state_row, hash_line, make_id
from .seal import check_seal
from .writer import read_lines

MAX_SCHEMA_ERRORS = 5


def _line_problem(raw: bytes, pos: int, prev: str, chain: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse and check one line at 1-based position ``pos``; returns (line, problem)."""
    try:
        line = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"not JSON: {e.msg if isinstance(e, json.JSONDecodeError) else e}"
    if not isinstance(line, dict):
        return None, "not an object"
    if line.get("seq") != pos or line.get("id") != make_id(chain, pos):
        return line, f"expected seq {pos}, found {line.get('seq')!r} (line deleted, inserted or swapped)"
    if line.get("prev") != prev:
        return line, "prev does not match the previous line's h"
    if line.get("h") != hash_line(prev, line):
        return line, "h does not match the line content"
    if canonical(line) != raw:
        return line, "line is not byte-canonical"
    return line, None


def verify_chain(path: Path, chain: str) -> dict[str, Any]:
    """Check one chain file. Returns count/head of the valid prefix and the first break."""
    out: dict[str, Any] = {
        "present": path.is_file(), "count": 0, "head": GENESIS, "first_bad_seq": None,
        "problem": None, "truncated_tail": False, "schema_errors": [], "runs": [],
    }
    if not out["present"]:
        return out
    lines, out["truncated_tail"] = read_lines(path)
    head = GENESIS
    checker = check_state_row if chain == "state" else check_event
    for pos, raw in enumerate(lines, start=1):
        line, problem = _line_problem(raw, pos, head, chain)
        if problem is not None:
            out.update(first_bad_seq=pos, problem=problem)
            break
        assert line is not None
        head = line["h"]
        out["count"] = pos
        if "run" in line and line["run"] not in out["runs"] and len(out["runs"]) < MAX_SCHEMA_ERRORS:
            out["runs"].append(line["run"])
        errors = checker(line)
        if errors and len(out["schema_errors"]) < MAX_SCHEMA_ERRORS:
            out["schema_errors"].append({"seq": pos, "errors": errors})
    out["head"] = head
    return out


def _data(line: dict[str, Any]) -> dict[str, Any]:
    """A line's ``data`` object, or {} when it is not one (a hostile but well-chained line)."""
    data = line.get("data")
    return data if isinstance(data, dict) else {}


def _last_valid_event(path: Path, count: int) -> dict[str, Any] | None:
    if count == 0:
        return None
    lines, _ = read_lines(path)
    return json.loads(lines[count - 1])


def _heads_ok(run_end: dict[str, Any] | None, chains: dict[str, dict[str, Any]]) -> bool | None:
    """run.end's recorded state head must equal the state chain as it is now (None: no run.end)."""
    if run_end is None:
        return None
    heads = _data(run_end).get("heads")
    if not isinstance(heads, dict):
        return False
    state = chains["state"]
    if heads.get("state") is None:
        return not state["present"] or state["count"] == 0
    return heads.get("state") == state["head"]


def _first_event(path: Path, count: int) -> dict[str, Any] | None:
    if count == 0:
        return None
    lines, _ = read_lines(path)
    return json.loads(lines[0])


def _identity_problem(run_dir: Path, run_id: Any, chains: dict[str, dict[str, Any]],
                      seal: dict[str, Any]) -> str | None:
    """Why the folder, the events and the seal do not all name the same run (None: they do)."""
    if not isinstance(run_id, str) or not run_id:
        return "no run.start with a run id"
    others = sorted({str(r) for c in chains.values() for r in c["runs"] if r != run_id})
    if others:
        return f"lines from another run ({', '.join(others[:3])}) in a run that starts as {run_id}"
    if seal["sealed"] and seal["sig_ok"] and seal.get("run") != run_id:
        return f"the seal is for run {seal.get('run')!r}, the events for {run_id!r}"
    name = run_dir.name
    if name != run_id and not run_id.endswith("-" + name):
        return f"folder {name!r} holds run {run_id!r}"
    return None


def verify(run_dir: str | Path) -> dict[str, Any]:
    """Verify every chain, termination, the run's identity and the seal of one run folder."""
    run_dir = Path(run_dir)
    chains = {c: verify_chain(run_dir / CHAIN_FILES[c], c) for c in CHAINS}
    events = chains["events"]
    last = _last_valid_event(run_dir / CHAIN_FILES["events"], events["count"])
    run_end = last if last is not None and last.get("kind") == "run.end" else None
    first = _first_event(run_dir / CHAIN_FILES["events"], events["count"])
    run_id = first.get("run") if first is not None and first.get("kind") == "run.start" else None
    seal = check_seal(run_dir)
    heads_ok = _heads_ok(run_end, chains)
    chains_ok = events["present"] and all(c["first_bad_seq"] is None for c in chains.values())
    identity_problem = _identity_problem(run_dir, run_id, chains, seal) if chains_ok else None
    chain_ok = bool(
        chains_ok
        and heads_ok is not False
        and seal["sig_ok"] is not False
        and seal["key_trusted"] is not False
        and all(seal["files_ok"].values())
        and identity_problem is None
    )
    ok = bool(chain_ok and seal["sealed"] and seal["sig_ok"] is True and seal["key_trusted"] is True)
    if not chains_ok:
        why_not = None   # first_bad_seq says it
    elif identity_problem:
        why_not = identity_problem
    elif chain_ok and not seal["sealed"]:
        why_not = "not sealed: the hash chain has no key, so an unsealed run can be edited and re-chained"
    else:
        why_not = None
    return {
        "ok": ok,
        "chain_ok": chain_ok,
        "not_verified": why_not,
        "run": run_dir.name,
        "run_id": run_id,
        "chains": chains,
        "terminated": run_end is not None,
        "status": _data(run_end).get("status") if run_end else None,
        "heads_ok": heads_ok,
        "sealed": seal["sealed"],
        "sig_ok": seal["sig_ok"],
        "key_trusted": seal["key_trusted"],
        "key_source": seal["key_source"],
        "key_fpr": seal["key_fpr"],
        "files_ok": seal["files_ok"],
        "seal_problem": seal["problem"],
    }
