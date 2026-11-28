"""robot-guard black box CLI.

    uv run python scripts/blackbox.py list
    uv run python scripts/blackbox.py verify <run>|--all          # exit 1 on any break
    uv run python scripts/blackbox.py seal <run>
    uv run python scripts/blackbox.py incidents <run> [--json]
    uv run python scripts/blackbox.py narrate <run> <incident>|--all   # claude -p; else template
    uv run python scripts/blackbox.py why <run> <incident>        # cached narration or template
    uv run python scripts/blackbox.py replay <run>|--all [--out results/replay.json]
    uv run python scripts/blackbox.py export <run> [--mcap] [--evidence]
    uv run python scripts/blackbox.py links <run>
    uv run python scripts/blackbox.py reset-estop --by <name>     # human only, needs a terminal

``<run>`` is a run id (looked up in runs/ and examples/runs/) or a path to a run folder.
Exit codes: 0 ok, 1 a check failed (broken chain, replay diff), 2 usage or missing input.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_guard.blackbox.schema import is_run_id, write_json_atomic  # noqa: E402

RUN_ROOTS = (ROOT / "runs", ROOT / "examples" / "runs")
ARM_SOCKET = Path.home() / ".robot-guard" / "arm.sock"


class UsageError(Exception):
    """Bad arguments or a missing run: exit 2."""


# ---------- finding runs ----------

def resolve_run(arg: str) -> Path:
    """A run folder from an id or a path. It must contain events.jsonl."""
    path = Path(arg).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path)
    if path.is_dir():
        if not (path / "events.jsonl").is_file():
            raise UsageError(f"{arg}: not a run folder (no events.jsonl)")
        return path.resolve()
    if not is_run_id(arg):
        raise UsageError(f"{arg}: no such folder, and not a valid run id")
    for root in RUN_ROOTS:
        cand = root / arg
        if (cand / "events.jsonl").is_file():
            return cand
    raise UsageError(f"run {arg!r} not found in runs/ or examples/runs/")


def all_runs(roots: Sequence[Path] = RUN_ROOTS) -> Iterator[Path]:
    """Every run folder under ``roots`` (default runs/ and examples/runs/; legacy flat .jsonl files are skipped)."""
    for root in roots:
        if root.is_dir():
            yield from sorted(p for p in root.iterdir()
                              if p.is_dir() and not p.is_symlink() and (p / "events.jsonl").is_file())


def runs_for(args: argparse.Namespace) -> list[Path]:
    if getattr(args, "all", False):
        roots = _roots(getattr(args, "root", None))
        runs = list(all_runs(roots))
        if not runs:
            where = " or ".join(_label(r) + "/" for r in roots)
            raise UsageError(f"--all: no run folders in {where} (nothing to check)")
        return runs
    if getattr(args, "root", None):
        raise UsageError("--root only applies to --all")
    if not args.run:
        raise UsageError("give a run or --all")
    return [resolve_run(args.run)]


def _roots(arg: str | None) -> tuple[Path, ...]:
    """``--root`` narrows ``--all`` to one of the run roots (e.g. examples/runs for the published numbers)."""
    if arg is None:
        return RUN_ROOTS
    want = (ROOT / arg).resolve()
    for root in RUN_ROOTS:
        if root.resolve() == want:
            return (root,)
    raise UsageError(f"--root must be one of: {', '.join(_label(r) for r in RUN_ROOTS)}")


def _label(run: Path) -> str:
    try:
        return str(run.relative_to(ROOT))
    except ValueError:
        return str(run)


def _optional(module: str, name: str) -> Callable[..., Any]:
    """A function from another package, or a clear error if it is not built yet."""
    try:
        mod = __import__(module, fromlist=[name])
        return getattr(mod, name)
    except (ImportError, AttributeError) as e:
        raise UsageError(f"{module}.{name} is not available: {e}") from None


# ---------- commands ----------

def cmd_list(args: argparse.Namespace) -> int:
    from robot_guard.blackbox.incidents import load_run

    for run in all_runs():
        log = load_run(run)
        start, end = log.run_start(), log.run_end()
        status = str(end.get("status")) if end else "unterminated"
        counts = (end or {}).get("counts")
        chips = " ".join(f"{k}={v}" for k, v in sorted(counts.items()) if v) if isinstance(counts, dict) else ""
        synthetic = " SYNTHETIC" if start.get("synthetic") else ""
        print(f"{_label(run):55s} guard={str(start.get('guard_impl', '?')):3s} {status:12s} "
              f"task={start.get('task', '')!r} {chips}{synthetic}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    verify = _optional("robot_guard.blackbox.verify", "verify")
    worst = 0
    for run in runs_for(args):
        res = verify(run)
        bad = {name: c.get("first_bad_seq") for name, c in res.get("chains", {}).items()
               if c.get("first_bad_seq") is not None}
        mark = "ok" if res.get("ok") else "UNVERIFIED" if res.get("chain_ok") else "BROKEN"
        extra = f" first_bad_seq={bad}" if bad else ""
        if not res.get("terminated"):   # with a bad line, verify stops reading there: run.end may be after it
            extra += " no valid run.end" if bad else " not terminated (no run.end)"
        if res.get("not_verified"):
            extra += f" ({res['not_verified']})"
        extra += f" sig_ok={res.get('sig_ok')}"
        if res.get("key_trusted") and res.get("key_fpr"):
            src = "this machine's key" if res.get("key_source") == "local" else "pinned in TRUSTED_KEYS"
            extra += f", signed by {str(res['key_fpr'])[:19]}… ({src})"
        print(f"{mark:6s} {_label(run)}{extra}")
        if args.json:
            print(json.dumps(res, indent=1, sort_keys=True))
        worst = max(worst, 0 if res.get("ok") else 1)
    return worst


def cmd_seal(args: argparse.Namespace) -> int:
    seal = _optional("robot_guard.blackbox.seal", "seal")
    res = seal(resolve_run(args.run))
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0


def cmd_incidents(args: argparse.Namespace) -> int:
    from robot_guard.blackbox.incidents import extract

    incidents = extract(resolve_run(args.run))
    if args.json:
        print(json.dumps(incidents, indent=1, sort_keys=True, ensure_ascii=False))
        return 0
    for inc in incidents:
        print(f"{inc['id']} {inc['type']:22s} sev {inc['severity']}  ticks {inc['tick'][0]}-{inc['tick'][1]}  "
              f"anchor {inc['anchor']}")
        print(f"     {inc['template']}")
    if not incidents:
        print("no incidents")
    return 0


def _print_narration(inc: dict[str, Any], res: dict[str, Any]) -> None:
    from robot_guard.blackbox.incidents import fmt_s

    t0, t1 = inc["t_sim"]
    print(f"{inc['id']} {inc['type']} (severity {inc['severity']}), t={fmt_s(t0)} to {fmt_s(t1)}, "
          f"anchor {inc['anchor']}")
    print(f"Template: {inc['template']}")
    label = {"claude": "Claude, verified against the log", "template": "template"}.get(res["source"], res["source"])
    print(f"Narration [{label}]:")
    for n, s in enumerate(res["sentences"], start=1):
        print(f"  {n}. {s['text']}  [{', '.join(s['cites'])}]")
    if res.get("rejected"):
        print(f"Claude's narration rejected: {res['rejected']}")
    if res.get("error"):
        print(f"Claude not used: {res['error']}")
    print(f"Chain: {' '.join(inc['chain'])}")


def cmd_why(args: argparse.Namespace) -> int:
    from robot_guard.blackbox.incidents import extract, find
    from robot_guard.blackbox.narrate import why

    run = resolve_run(args.run)
    try:
        inc = find(extract(run, write=False), args.incident)
    except KeyError:
        raise UsageError(f"{args.incident}: no such incident in {_label(run)}") from None
    _print_narration(inc, why(run, args.incident))
    _print_words(run, inc)
    return 0


WORD_KINDS = {"operator.instruction": "operator", "llm.note": "agent note", "llm.message": "agent"}


def _print_words(run: Path, inc: dict[str, Any]) -> None:
    """The words in the incident's chain, verbatim from the log: the operator's instruction (with any
    text injected into it) and the agent's note before the call. Display only; the template is unchanged."""
    from robot_guard.blackbox.incidents import load_run

    by_id = load_run(run).by_id
    rows = [(eid, by_id[eid]) for eid in inc["chain"] if eid in by_id and by_id[eid].get("kind") in WORD_KINDS]
    if not rows:
        return
    print("Words in the chain (verbatim from the log):")
    for eid, e in rows:
        text = str((e.get("data") or {}).get("text", ""))
        print(f"  {eid} {WORD_KINDS[e['kind']]}: {json.dumps(text, ensure_ascii=False)}")


def cmd_narrate(args: argparse.Namespace) -> int:
    from robot_guard.blackbox.incidents import extract, find
    from robot_guard.blackbox.narrate import narrate, narrate_all

    run = resolve_run(args.run)
    incidents = extract(run)
    if args.all:
        results = narrate_all(run, model=args.model, timeout=args.timeout)
    elif args.incident:
        try:
            find(incidents, args.incident)
        except KeyError:
            raise UsageError(f"{args.incident}: no such incident in {_label(run)}") from None
        results = [narrate(run, args.incident, model=args.model, timeout=args.timeout)]
    else:
        raise UsageError("give an incident id or --all")
    by_id = {i["id"]: i for i in incidents}
    for res in results:
        _print_narration(by_id[res["incident"]], res)
        print()
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from robot_guard.blackbox.replay import replay

    runs = runs_for(args)
    results = {_label(run): replay(run) for run in runs}
    for label, res in results.items():
        note = f" ({res['error']})" if res.get("error") else ""
        print(f"{res['status']:9s} {label}: {res['identical']}/{res['n']} identical{note}")
        for d in res["diffs"][:5]:
            print(f"          {d['id']} {d['field']}: logged {json.dumps(d['logged'])[:80]} "
                  f"replayed {json.dumps(d['replayed'])[:80]}")
    counted = [r for r in results.values() if r["status"] in ("ok", "diff")]
    total = {"runs": len(counted), "n": sum(r["n"] for r in counted),
             "identical": sum(r["identical"] for r in counted),
             "not_replayed": sorted(k for k, r in results.items() if r["status"] not in ("ok", "diff"))}
    print(f"total: {total['identical']}/{total['n']} decisions identical over {total['runs']} runs"
          + (f"; not replayed: {', '.join(total['not_replayed'])}" if total["not_replayed"] else ""))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out, {"command": "uv run python scripts/blackbox.py " + " ".join(sys.argv[1:]),
                                "total": total, "runs": results})
        print(f"wrote {out}")
    bad = any(r["status"] in ("diff", "error") for r in results.values())
    return 1 if bad else 0


def cmd_export(args: argparse.Namespace) -> int:
    run = resolve_run(args.run)
    want_mcap = args.mcap or not args.evidence
    if want_mcap:
        from robot_guard.blackbox.export_mcap import export_mcap

        print(f"wrote {_label(export_mcap(run))}")
    if args.evidence:
        write_evidence = _optional("robot_guard.blackbox.evidence", "write_evidence")
        print(f"wrote {_label(write_evidence(run))}")
    return 0


def cmd_links(args: argparse.Namespace) -> int:
    link = _optional("robot_guard.blackbox.llm", "link")
    res = link(resolve_run(args.run))
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0 if res.get("status") == "ok" else 1


def cmd_reset_estop(args: argparse.Namespace) -> int:
    """Ask the live arm session to reset its latched e-stop. Human only: needs a terminal
    and the typed word RESET, so an agent's non-interactive shell cannot do it."""
    by = args.by.strip()
    if not by:
        raise UsageError("--by needs the name of the person resetting the e-stop")
    if not sys.stdin.isatty():
        raise UsageError("reset-estop is for a human at a terminal (stdin is not a TTY)")
    if input(f"Reset the e-stop as {by!r}? The arm may move again. Type RESET: ").strip() != "RESET":
        print("not reset")
        return 1
    if not ARM_SOCKET.exists():
        raise UsageError(f"no live arm session at {ARM_SOCKET}; the e-stop lives in the process that runs the arm")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(10)
            s.connect(str(ARM_SOCKET))
            s.sendall(json.dumps({"op": "reset_estop", "by": by}).encode() + b"\n")
            reply = s.makefile("r", encoding="utf-8").readline()
    except OSError as e:
        raise UsageError(f"could not reach the arm session at {ARM_SOCKET}: {e}") from None
    print(reply.strip() or "no reply")
    try:
        ok = json.loads(reply).get("is_error") is False
    except (ValueError, AttributeError):
        ok = False
    return 0 if ok else 1


# ---------- argument parsing ----------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="blackbox.py", description="robot-guard black box tools")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list run folders").set_defaults(fn=cmd_list)

    v = sub.add_parser("verify", help="verify hash chains and seal")
    v.add_argument("run", nargs="?")
    v.add_argument("--all", action="store_true")
    v.add_argument("--root", help="with --all: only this run root (runs or examples/runs)")
    v.add_argument("--json", action="store_true")
    v.set_defaults(fn=cmd_verify)

    s = sub.add_parser("seal", help="sign a run's chain heads")
    s.add_argument("run")
    s.set_defaults(fn=cmd_seal)

    i = sub.add_parser("incidents", help="extract incidents (writes derived/incidents.json)")
    i.add_argument("run")
    i.add_argument("--json", action="store_true")
    i.set_defaults(fn=cmd_incidents)

    n = sub.add_parser("narrate", help="ask Claude to narrate incidents (template if unavailable)")
    n.add_argument("run")
    n.add_argument("incident", nargs="?")
    n.add_argument("--all", action="store_true")
    n.add_argument("--model", default="sonnet")
    n.add_argument("--timeout", type=float, default=60.0)
    n.set_defaults(fn=cmd_narrate)

    w = sub.add_parser("why", help="print the cached narration or the template")
    w.add_argument("run")
    w.add_argument("incident")
    w.set_defaults(fn=cmd_why)

    r = sub.add_parser("replay", help="re-decide every logged guard decision")
    r.add_argument("run", nargs="?")
    r.add_argument("--all", action="store_true")
    r.add_argument("--root", help="with --all: only this run root (runs or examples/runs)")
    r.add_argument("--out")
    r.set_defaults(fn=cmd_replay)

    e = sub.add_parser("export", help="export MCAP (default) and/or the Evidence Pack")
    e.add_argument("run")
    e.add_argument("--mcap", action="store_true")
    e.add_argument("--evidence", action="store_true")
    e.set_defaults(fn=cmd_export)

    lk = sub.add_parser("links", help="link Claude tool calls to MCP calls (derived/links.json)")
    lk.add_argument("run")
    lk.set_defaults(fn=cmd_links)

    rs = sub.add_parser("reset-estop", help="human only: reset the live arm's latched e-stop")
    rs.add_argument("--by", required=True)
    rs.set_defaults(fn=cmd_reset_estop)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.fn(args)
    except UsageError as e:
        print(f"blackbox.py: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
