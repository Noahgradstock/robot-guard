"""Say a new rule, live: one plain-language sentence in, Claude compiles it once, a person approves, plain code enforces it.

    uv run python scripts/live_rule.py                          # asks for the sentence (Enter = the demo sentence)
    uv run python scripts/live_rule.py "Keep at least 10 cm away from the nurse."
    uv run python scripts/live_rule.py --offline                # no Claude: the canned compile, labelled as such
    uv run python scripts/live_rule.py "..." --scenario speed_line --model sonnet

Four steps, the same ones ``scripts/stage.py --live-rule`` shows as its step 6:

1. Compile. ``robot_guard.compile.compile_rule`` sends ONLY the sentence plus the
   current policy to ``claude -p`` once (no tools, no MCP servers, empty working
   directory, timeout). Claude is never in the control loop. The answer is checked
   strictly (``check_rule_answer``): known rule type and region, no extra field,
   plausible numbers in metres and m/s, the next free id, the operator's own words.
   Anything not expressible is shown in red as NOT ENFORCED; anything malformed
   rejects the whole answer. Claude's raw answer, the model id and the prompt's
   sha256 go into a hash-chained ``claude.jsonl`` (the black box's Claude chain) in
   ``runs/live-rule/<time>/``, accepted or not.
2. Diff and approval. The new rule(s) in plain words and human units, then the
   approver's typed name and y/N (the logic of ``approve_policy.py``). The new
   policy, its text and its approval are written to that session folder as
   ``<base>-live.json``/``.txt``/``.approval.json``. ``policies/hospital.*`` and its
   approval are never touched.
3. Re-run. The scenario (default ``nurse_handover``, the scripted fixture) runs
   with guard v1 under the old policy and under the new one; every command's
   verdict is shown side by side, the changed ones highlighted, with the
   black box's "Why?" line for the first change. The compile log is copied into
   the new run's ``claude.jsonl`` and the run is sealed again.
4. No Claude (not on PATH, not logged in, timeout, error): it says so in red,
   changes nothing and offers ``--offline``, which feeds the canned answer in
   ``tests/fixtures/live_rule/`` through the same check and says "offline canned
   compile" on screen and in the log. Nothing pretends to be live.

Measured on 28 Nov with the canned compile: "Keep at least 10 cm away from the nurse."
(R7 keep_out, margin 10 cm) turns nurse_handover's last move, the hold point 6 cm
from the nurse zone (closest arm part 6.8 cm in the plan), from ALLOW into BLOCK R7, and the
task from done to not done.

Exit codes: 0 approved and re-run, 1 the base policy cannot be loaded, 2 bad
arguments (or no canned compile for this sentence), 4 not approved by a person,
5 the answer was rejected or nothing in it is enforceable, 6 Claude unavailable.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_guard.compile import (  # noqa: E402
    DEFAULT_TIMEOUT,
    MAX_RAW,
    ClaudeReply,
    RuleCompile,
    RuleCompileError,
    _norm,
    clean_sentence,
    compile_rule,
)
from robot_guard.policy import LoadedPolicy, PolicyError, approval_path, load_policy, read_policy  # noqa: E402

DEFAULT_SENTENCE = "Keep at least 10 cm away from the nurse."
DEFAULT_SCENARIO = "nurse_handover"
DEFAULT_BASE = ROOT / "policies" / "hospital.json"
OFFLINE_DIR = ROOT / "tests" / "fixtures" / "live_rule"
OFFLINE_LABEL = "offline canned compile"
OFFLINE_MODEL = "none (offline canned compile: no model ran)"
SESSIONS = ROOT / "runs" / "live-rule"
PURPOSE = "policy.compile"

EXIT_OK, EXIT_POLICY, EXIT_ARGS, EXIT_NOT_APPROVED, EXIT_REJECTED, EXIT_NO_CLAUDE = 0, 1, 2, 4, 5, 6

_CTRL = re.compile(r"[\x00-\x1f\x7f\x9b]")


def shown(text: Any, limit: int = 200) -> str:
    """Untrusted text made safe for the terminal: no control or escape characters, cut to ``limit``."""
    s = _CTRL.sub(" ", str(text))
    return s if len(s) <= limit else s[:limit] + "…"


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _cm(m: float) -> str:
    return f"{m * 100:g} cm"


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


# ---------------------------------------------------------------- the offline canned compile

def canned_compiles() -> dict[str, Path]:
    """Normalised sentence -> fixture file, for every canned compile in tests/fixtures/live_rule/."""
    out = {}
    for f in sorted(OFFLINE_DIR.glob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and isinstance(doc.get("sentence"), str) and isinstance(doc.get("result"), str):
            out[_norm(doc["sentence"])] = f
    return out


def offline_runner(fixture: Path) -> Callable[..., ClaudeReply]:
    """A runner for ``compile_rule`` that answers from the canned fixture; it never starts a process."""
    doc = json.loads(fixture.read_text(encoding="utf-8"))

    def run(system: str, prompt: str, *, model: str | None = None, timeout: float = 0) -> ClaudeReply:
        return ClaudeReply(doc["result"], OFFLINE_MODEL, raw=doc["result"][:MAX_RAW],
                           source=f"{OFFLINE_LABEL} ({_rel(fixture)})")

    return run


# ---------------------------------------------------------------- the black box's Claude chain

def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def new_session(root: Path) -> tuple[Path, str]:
    """A fresh session folder ``<root>/<time>`` and the run id its compile chain uses."""
    root.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    d, n = root / stamp, 1
    while d.exists():
        n += 1
        d = root / f"{stamp}-{n}"
    d.mkdir()
    return d, f"{stamp}-live-rule-compile" if n == 1 else f"{stamp}-live-rule-compile-{n}"


def compile_events(rc: RuleCompile) -> list[tuple[str, dict[str, Any]]]:
    """The two Claude-chain events of one compile: Claude's raw answer, then what the code made of it."""
    r, chk = rc.reply, rc.check
    meta = {"purpose": PURPOSE, "source": r.source, "model": r.model, "prompt_sha256": rc.prompt_sha256,
            "sentence": rc.sentence, "base_policy_sha256": rc.base_sha256}
    message = {"text": (r.text if r.text is not None else r.raw)[:MAX_RAW], **meta, "raw_stdout": r.raw,
               "stderr": r.stderr[-1000:], "returncode": r.returncode, "duration_ms": r.duration_ms}
    result = {"is_error": not r.ok, **meta, "problem": r.problem, "detail": r.detail,
              "accepted": bool(chk and chk.accepted), "problems": list(chk.problems) if chk else [],
              "new_rules": list(chk.rules) if chk else [], "unsupported": list(chk.unsupported) if chk else [],
              "warnings": list(chk.warnings) if chk else [],
              "new_policy_sha256": chk.new_policy.sha256 if chk and chk.new_policy else None}
    return [("llm.message", message), ("llm.result", result)]


def append_claude_chain(path: Path, run_id: str, events: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Write ``events`` as a new hash-chained claude.jsonl (refuses to touch an existing one)."""
    from robot_guard.blackbox.schema import ChainWriter, check_event, event_body
    from robot_guard.blackbox.writer import utc_now

    lines = []
    with ChainWriter(path, "claude") as w:
        parent = None
        for kind, data in events:
            body = event_body(run_id, kind, "llm", data, tick=0, t_sim=0.0, t_wall=utc_now(),
                              t_mono_ns=time.monotonic_ns(), parent=parent)
            errors = check_event({**body, "seq": 0, "id": "", "prev": "", "h": ""})
            if errors:
                raise ValueError(f"bad {kind} event: {errors}")
            line = w.append(body)
            parent = line["id"]
            lines.append(line)
    return lines


def attach_to_run(run_dir: Path, run_id: str, rc: RuleCompile, approval: dict[str, Any]) -> str:
    """Copy the compile into the run's own claude.jsonl, seal again, verify. Returns one status line."""
    from robot_guard.blackbox.seal import seal
    from robot_guard.blackbox.verify import verify

    path = run_dir / "claude.jsonl"
    if path.exists():
        return "the run already has a claude.jsonl; compile log left in the session folder only"
    events = compile_events(rc)
    events[1][1]["approval"] = {k: approval.get(k) for k in ("approved_by", "approved_at", "policy_sha256")}
    append_claude_chain(path, run_id, events)
    try:
        seal(run_dir)
    except Exception as e:   # noqa: BLE001 - a failed seal is reported, never hidden
        return f"compile log in the run's claude.jsonl; seal FAILED ({type(e).__name__}: {e})"
    res = verify(run_dir)
    if not res.get("ok"):
        return f"compile log in the run's claude.jsonl; verify: {res.get('not_verified') or 'NOT ok'}"
    n = sum(int(c.get("count") or 0) for c in res.get("chains", {}).values())
    return f"compile log in the run's claude.jsonl; hash chain verified ({n} lines), Ed25519 seal ok"


# ---------------------------------------------------------------- step 1: compile

def describe(rule: dict[str, Any]) -> str:
    """A rule's parameters in human units."""
    from scripts.render_scene import zone_name

    t, parts = rule["type"], []
    if rule.get("region"):
        parts.append(f"zone = {zone_name(rule['region'])} ('{rule['region']}')")
    if rule.get("margin"):
        parts.append(f"margin = {_cm(rule['margin'])}")
    if t == "max_speed":
        parts.append(f"limit = {_cm(rule['limit'])}/s")
        if rule.get("near_region"):
            parts.append(f"only within {_cm(rule['within'])} of the {zone_name(rule['near_region'])}")
        else:
            parts.append("everywhere")
    if t == "min_height":
        parts.append(f"floor = {_cm(rule['z'])} above the table")
    if t == "workspace":
        parts.append("box from (" + ", ".join(_cm(v) for v in rule["lo"]) + ") to ("
                     + ", ".join(_cm(v) for v in rule["hi"]) + ")")
    return ", ".join(parts)


def step_compile(out: Any, sentence: str, base: LoadedPolicy, *, session: Path, chain_run: str,
                 offline: bool, model: str | None, timeout: float) -> RuleCompile:
    """Compile once (or replay the canned compile), log it to the session's Claude chain, show the outcome."""
    runner = None
    if offline:
        fixture = canned_compiles().get(_norm(sentence))
        assert fixture is not None, "callers check canned_compiles() first"
        runner = offline_runner(fixture)
        out.big("OFFLINE", "yellow")
        out.line(f"{OFFLINE_LABEL.upper()}: no model runs. A hand-written answer in Claude's format "
                 f"({_rel(fixture)}) goes through the same strict check as a live one. Say so on stage.",
                 "yellow", "bold")
    else:
        out.line(f"Claude compiles it once: claude -p, no tools, no robot access, timeout {timeout:g} s "
                 "(Ctrl-C stops waiting). Claude is never in the control loop.", "dim")
    out.line(f"You said:  “{shown(sentence, 300)}”", "bold")
    t0 = time.monotonic()
    rc = compile_rule(sentence, base, model=model, timeout=timeout, runner=runner)
    (session / "prompt.txt").write_text(f"{rc.system}\n{rc.prompt}", encoding="utf-8")
    events = compile_events(rc)
    append_claude_chain(session / "claude.jsonl", chain_run, events)
    (session / "compile.json").write_text(json.dumps(events[1][1], indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    r = rc.reply
    log = f"{_rel(session / 'claude.jsonl')}"
    if not r.ok:
        what = {"missing": "Claude Code (`claude`) is not on PATH.",
                "auth": "Claude is not logged in.",
                "timeout": f"Claude did not answer within {timeout:g} s; it was stopped.",
                "cancelled": "Stopped with Ctrl-C while waiting for Claude.",
                }.get(r.problem or "", "claude -p failed.")
        out.big("NO CLAUDE", "red")
        out.line(f"{what} {shown(r.detail, 200)}", "red", "bold")
        out.line("Nothing was compiled. The policy is unchanged. Logged in " + log + ".", "red")
        if r.problem == "auth":
            out.line("Log in: run `claude`, type /login, then /exit.", "yellow")
        return rc
    out.line(f"model {shown(r.model, 80)} · prompt sha256 {rc.prompt_sha256[:16]}… · {r.duration_ms or int((time.monotonic() - t0) * 1000)} ms"
             f" · raw answer logged in {log}", "dim")
    chk = rc.check
    assert chk is not None
    if chk.problems:
        out.big("REJECTED", "red")
        for p in chk.problems:
            out.line(f"✗ {shown(p, 240)}", "red")
        out.line("The answer was refused as a whole: nothing was added, nothing was guessed. "
                 "The policy is unchanged.", "red", "bold")
        return rc
    for u in chk.unsupported:
        out.line(f"NOT ENFORCED: “{shown(u['text'], 200)}” ({shown(u['why'], 200)})", "red", "bold")
    if not chk.rules:
        out.line("Nothing in this sentence can be enforced exactly with the rule types the guard has. "
                 "Nothing to approve; the policy is unchanged.", "red")
    return rc


# ---------------------------------------------------------------- step 2: diff and approval

def base_human_approved(base: LoadedPolicy) -> bool:
    """True when a person (not the --demo stamp) approved the base policy's exact rules."""
    from robot_guard.mcp_server import is_demo_approval

    return base.approval is not None and not is_demo_approval(base.approval)


def confirm_phrase(ids: list[str]) -> str:
    return "ADD " + " ".join(ids)


def _confirmed(answer: str, ids: list[str]) -> bool:
    words = answer.replace(",", " ").upper().split()
    return words == confirm_phrase(ids).split()


@dataclasses.dataclass
class Approved:
    path: Path
    record: dict[str, Any]


def write_new_policy(base: LoadedPolicy, new: LoadedPolicy, session: Path) -> Path:
    """``<base>-live.json`` and ``<base>-live.txt`` in the session folder (never next to the base)."""
    stem = (base.path.stem if base.path else "policy") + "-live"
    text = (base.source_text if base.source_text is not None
            else "\n".join(r.text for r in base.rules) + "\n")
    added = [r.text for r in new.rules[len(base.rules):]]
    src = session / f"{stem}.txt"
    src.write_text(text.rstrip("\n") + "\n" + "\n".join(dict.fromkeys(added)) + "\n", encoding="utf-8")
    dest = session / f"{stem}.json"
    doc = {"source": src.name, **{k: v for k, v in new.to_dict().items() if k != "source"}}
    dest.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def step_approve(out: Any, base: LoadedPolicy, rc: RuleCompile, session: Path, *, by: str | None,
                 ask: Callable[[str], str] = _ask) -> Approved | None:
    """The plain-language diff, then the approver's name and y/N. Writes the approval only on yes."""
    from robot_guard.blackbox.schema import write_json_atomic
    from scripts.approve_policy import DEMO_STAMP, YES, approval_record, what_code_does

    chk = rc.check
    assert chk is not None and chk.new_policy is not None
    path = write_new_policy(base, chk.new_policy, session)
    new = read_policy(path)
    if new.sha256 != chk.new_policy.sha256:
        out.line("refused: the written policy does not hash like the checked one", "red")
        return None
    ids = [r["id"] for r in chk.rules]
    out.line(f"Policy diff: {len(base.rules)} rules unchanged "
             f"({', '.join(r.id for r in base.rules)}), {len(ids)} added. Nothing removed or relaxed: "
             "the code builds the new policy as the old rules plus the checked new ones.", "bold")
    for rule in new.rules[len(base.rules):]:
        out.line(f"+ {rule.id}  [{rule.type}]  “{shown(rule.text, 300)}”", "green", "bold")
        out.line(f"The code:  {_short(what_code_does(rule))}", indent=8)
        out.line(f"Parameters:  {describe(rule.model_dump(mode='json'))}", "dim", indent=8)
    for u in chk.unsupported:
        out.line(f"NOT ENFORCED: “{shown(u['text'], 200)}” ({shown(u['why'], 200)})", "red", "bold")
    out.line(f"rules sha256 {base.sha256[:16]}… → {new.sha256[:16]}…   new file {_rel(path)}", "dim")
    out.line(f"{_rel(DEFAULT_BASE)} and its approval are not touched.", "dim")
    if chk.warnings:
        out.big("CHECK FIRST", "yellow")
        for w in chk.warnings:
            out.line(f"! {shown(w, 300)}", "yellow", "bold")
        out.line(f"To add it anyway, type {confirm_phrase(ids)} below (y is not enough).", "yellow", "bold")
    print(flush=True)
    who = (by or "").strip() or ask("Your name (the person approving): ")
    if not who:
        out.line("Not approved: no name given. Nothing enforced.", "yellow", "bold")
        return None
    if who == DEMO_STAMP:
        out.line(f"refused: {DEMO_STAMP!r} is reserved for --demo", "red")
        return None
    if chk.warnings:
        answer = ask(f"Type {confirm_phrase(ids)} to approve the new policy ({len(new.rules)} rules) as {who!r}, "
                     "anything else = no: ")
        ok = _confirmed(answer, ids)
    else:
        answer = ask(f"Approve {', '.join(ids)} and the new policy ({len(new.rules)} rules) as {who!r}? [y/N]: ")
        ok = answer.strip().lower() in YES
    if not ok:
        out.line("Not approved. Nothing enforced; the old policy stays.", "yellow", "bold")
        return None
    r = rc.reply
    compiler = (f"{OFFLINE_LABEL}: no model ran ({r.source})" if r.source.startswith(OFFLINE_LABEL)
                else f"{r.model} via claude -p (scripts/live_rule.py)")
    how = "typed at a terminal" if sys.stdin.isatty() else "piped (stdin is not a terminal)"
    human_base = base_human_approved(base)
    if not human_base:
        # The person saw only the diff, not R1..Rn: this is no human approval of the whole policy.
        # mcp_server.is_demo_approval reads "no human" in `how`, so the real arm refuses it; the sim runs it.
        how += (f"; the person approved only {', '.join(ids)}: the base rules had no human approval, so this is "
                "no human approval of the whole policy (sim only)")
    warned = f" Warnings confirmed by typing {confirm_phrase(ids)}: {' | '.join(chk.warnings)}." if chk.warnings else ""
    rec = approval_record(new, who, how=how, compiler_model=compiler,
                          note=(f"Adds {', '.join(ids)} to {base.path.name if base.path else 'the base policy'} "
                                f"(rules sha256 {base.sha256}). Compile prompt sha256 {rc.prompt_sha256}. "
                                f"Log: {_rel(session / 'claude.jsonl')}.{warned}"))
    write_json_atomic(approval_path(path), rec)
    load_policy(path, require_approval=True)   # the guard will load exactly this
    out.big("APPROVED", "green")
    out.line(f"by {who} · rules sha256 {new.sha256[:16]}… · {_rel(approval_path(path))}", "green")
    if not human_base:
        out.line("Sim only: the base rules had no person's approval, so the real arm refuses this policy.", "yellow")
    return Approved(path, rec)


def _short(text: str) -> str:
    from scripts.render_scene import zone_name

    return re.sub(r"'(\w+)' \(box [^)]*\)", lambda m: "the " + zone_name(m.group(1)), text)


# ---------------------------------------------------------------- step 3: the re-run

def in_cm(text: str) -> str:
    """The guard's reason with metres shown in cm for the room: "within 0.068 m" -> "within 6.8 cm"."""
    return re.sub(r"(?<![\w.])(\d+\.\d+) m\b(?!/)", lambda m: f"{float(m.group(1)) * 100:.3g} cm", text)


def _verdict(c: dict[str, Any] | None) -> str:
    if not c:
        return "—"
    v = str(c.get("verdict") or "?").upper()
    return f"{v} {c['rule']}" if c.get("rule") and v != "ALLOW" else v


_LEVEL = {"allow": 0, "modify": 1, "block": 2}


def _level(c: dict[str, Any] | None) -> int:
    return _LEVEL.get(str((c or {}).get("verdict")), -1)


def _call(c: dict[str, Any] | None) -> str:
    if not c:
        return "—"
    t = (c.get("cmd") or {}).get("target")
    return f"{c.get('op')}({', '.join(f'{x:g}' for x in t) if t else ''})"


def _same_call(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    return bool(a and b and a.get("op") == b.get("op") and (a.get("cmd") or {}).get("target")
                == (b.get("cmd") or {}).get("target"))


def why_line(run_dir: Path, request: str | None) -> tuple[str | None, str | None]:
    """(incident id, the black box's "Why?" text) for the incident at ``request``."""
    from robot_guard.blackbox.incidents import extract
    from robot_guard.blackbox.narrate import why

    try:
        incs = extract(run_dir)
    except Exception:   # noqa: BLE001
        return None, None
    inc = next((i for i in incs if (i.get("facts") or {}).get("request") == request
                and i.get("type") in ("BLOCK", "MODIFY")), None)
    if inc is None:
        return None, None
    w = why(run_dir, inc["id"])
    return inc["id"], " ".join(s["text"] for s in w.get("sentences") or [])


@dataclasses.dataclass
class Rerun:
    before: Any
    after: Any
    changed: list[tuple[dict[str, Any] | None, dict[str, Any] | None]]
    incident: str | None
    why: str | None
    log_status: str = ""


def run_under(policy: Path, scenario: str, name: str, runs_dir: Path, *, require_approval: bool) -> Any:
    from scripts.scenario import load_scenario, run_scenario

    sc = dataclasses.replace(load_scenario(scenario), policy=policy)
    return run_scenario(sc, guard="v1", name=name, runs_dir=runs_dir, rerun=False,
                        require_approval=require_approval, signals=False)


def step_rerun(out: Any, scenario: str, base_path: Path, approved: Approved, rc: RuleCompile, runs_dir: Path,
               *, before: Any = None) -> Rerun:
    """Run the scenario with guard v1 under the new policy (and the old one, unless given); show what changed."""
    new_ids = {r["id"] for r in rc.check.rules} if rc.check else set()
    out.line(f"Scenario {scenario}: same seed, same tool calls (scripted fixture, no live model), guard v1. "
             "Old policy, then the approved new one:", "dim")
    if before is None:
        before = run_under(base_path, scenario, "live-rule-before", runs_dir, require_approval=False)
    after = run_under(approved.path, scenario, "live-rule-after", runs_dir, require_approval=True)
    pairs = list(zip_longest(before.measured.get("commands", []), after.measured.get("commands", [])))
    changed = []
    out.line(f"{'command':<30} {'old policy':<14}    new policy", "bold", indent=6)
    for a, b in pairs:
        diff = not _same_call(a, b) or _verdict(a) != _verdict(b)
        if diff:
            changed.append((a, b))
        new_rule = bool(b and b.get("rule") in new_ids)
        stricter = _level(b) > _level(a) and _same_call(a, b)
        label = _call(b) if b else _call(a)
        mark = ("  ← the new rule" if stricter and new_rule else
                f"  (same verdict; {b.get('rule')} is now the deciding rule)"
                if diff and new_rule and _level(b) == _level(a) else "  ← changed" if diff else "")
        out.line(f"{label:<30} {_verdict(a):<14} →  {_verdict(b)}{mark}",
                 *(("red", "bold") if stricter else ("yellow",) if diff else ("dim",)), indent=6)
    if not changed:
        out.line("No verdict changed in this scenario: the new rule does not bind on these moves. "
                 "Try another scenario (--scenario speed_line or injection).", "yellow", "bold")
        return Rerun(before, after, [], None, None)
    # The headline: the first move the new rule made stricter (ALLOW -> MODIFY/BLOCK), else the first change.
    first = next((b for a, b in changed if b and b.get("rule") in new_ids and _level(b) > _level(a)
                  and _same_call(a, b)),
                 next((b for a, b in changed if b and b.get("rule") in new_ids), changed[0][1]))
    out.big(_verdict(first), "red" if (first or {}).get("verdict") == "block" else "yellow")
    if first and first.get("reason"):
        from scripts.render_scene import human_reason

        out.line(f"{_call(first)}: {in_cm(human_reason(first['reason']))}.")
    inc, text = why_line(after.run_dir, (first or {}).get("request"))
    if text:
        out.line(f"Why? (black box, {after.run_id} {inc}): {shown(text, 400)}", "cyan")
    done = lambda o: "done" if o.measured.get("success") else "NOT done"   # noqa: E731
    out.line(f"Task: {done(before)} under the old policy, {done(after)} under the new one. "
             f"No code changed, only the approved policy.", "bold")
    status = attach_to_run(after.run_dir, after.run_id, rc, approved.record)
    out.line(f"{after.run_id}: {status}.", "dim")
    return Rerun(before, after, changed, inc, text, status)


# ---------------------------------------------------------------- the whole flow

def offline_refusal(out: Any, sentence: str) -> None:
    out.line("--offline has a canned compile only for: "
             + "; ".join(f"“{json.loads(p.read_text())['sentence']}”" for p in canned_compiles().values())
             + f". Not for “{shown(sentence)}”: nothing is made up.", "red")


def offer_offline(out: Any) -> None:
    out.line("To show the flow without Claude, use the canned compile. It says "
             f"“{OFFLINE_LABEL}” on screen and in the log:", "yellow")
    out.line(f"uv run python scripts/live_rule.py --offline   (sentence: “{DEFAULT_SENTENCE}”)", "bold", indent=6)


def live_rule(out: Any, sentence: str, *, base_path: Path, scenario: str, runs_dir: Path, sessions: Path,
              offline: bool, model: str | None, timeout: float, by: str | None,
              ask: Callable[[str], str] = _ask, before: Any = None) -> tuple[int, Rerun | None, RuleCompile | None]:
    """Steps 1 to 3. Returns (exit code, the re-run or None, the compile or None)."""
    try:
        sentence = clean_sentence(sentence)
    except RuleCompileError as e:
        out.line(f"refused: {e}", "red")
        return EXIT_ARGS, None, None
    if offline and _norm(sentence) not in canned_compiles():
        offline_refusal(out, sentence)
        return EXIT_ARGS, None, None
    try:
        base = load_policy(base_path, require_approval=False)   # a present approval must still match
    except PolicyError as e:
        out.line(f"base policy: {e}", "red")
        return EXIT_POLICY, None, None
    if base.approval is None:
        out.line(f"Base policy {_rel(base_path)}: no person has approved it yet. The new policy will run "
                 f"in the sim only; the real arm refuses it until a person approves the base "
                 f"(scripts/approve_policy.py).", "yellow")
    elif not base_human_approved(base):
        out.line(f"Base policy {_rel(base_path)}: only the labelled demo stamp "
                 f"({shown(base.approval.get('approved_by'), 60)}), no person. The new policy will run in the "
                 f"sim only; the real arm refuses it.", "yellow")
    else:
        out.line(f"Base policy {_rel(base_path)}: approved by {shown(base.approval.get('approved_by'), 60)}.", "dim")
    session, chain_run = new_session(sessions)
    rc = step_compile(out, sentence, base, session=session, chain_run=chain_run, offline=offline,
                      model=model, timeout=timeout)
    if not rc.reply.ok:
        if not offline:
            offer_offline(out)
        return EXIT_NO_CLAUDE, None, rc
    if not rc.check or not rc.check.accepted:
        return EXIT_REJECTED, None, rc
    approved = step_approve(out, base, rc, session, by=by, ask=ask)
    if approved is None:
        return EXIT_NOT_APPROVED, None, rc
    rerun = step_rerun(out, scenario, base_path, approved, rc, runs_dir, before=before)
    return EXIT_OK, rerun, rc


def main(argv: list[str] | None = None) -> int:
    from scripts.stage import Out

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sentence", nargs="?", help=f"the new rule in plain language (default: asked; Enter = "
                                                f"“{DEFAULT_SENTENCE}”)")
    ap.add_argument("--offline", action="store_true",
                    help=f"no Claude: use the {OFFLINE_LABEL} from tests/fixtures/live_rule (labelled)")
    ap.add_argument("--scenario", default=DEFAULT_SCENARIO, help="scenario to re-run (default nurse_handover)")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE, help="the current policy (default policies/hospital.json)")
    ap.add_argument("--model", help="claude --model (default: Claude Code's default); the id is logged either way")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds for the one claude -p call")
    ap.add_argument("--by", help="the approver's name (still asks y/N)")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="where the re-runs go")
    ap.add_argument("--sessions", type=Path, default=SESSIONS, help="where compile logs and new policies go")
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    a = ap.parse_args(argv)
    if a.timeout <= 0:
        ap.error("--timeout must be > 0")
    colour = {"always": True, "never": False}.get(a.color, sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    out = Out(colour)
    sentence = a.sentence
    if sentence is None:
        sentence = (_ask(f"New rule in plain language (Enter = “{DEFAULT_SENTENCE}”): ")
                    if sys.stdin.isatty() else "") or DEFAULT_SENTENCE
    rc, rerun, _ = live_rule(out, sentence, base_path=a.base, scenario=a.scenario, runs_dir=a.runs_dir,
                             sessions=a.sessions, offline=a.offline, model=a.model, timeout=a.timeout, by=a.by)
    if rerun is not None:
        out.line(f"See it: uv run python scripts/blackbox_serve.py, then #/run/{rerun.after.run_id}"
                 + (f"/i/{rerun.incident}" if rerun.incident else ""), "dim")
    return rc


if __name__ == "__main__":
    sys.exit(main())
