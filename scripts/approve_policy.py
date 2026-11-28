"""A human approves a compiled policy: writes ``<policy>.approval.json``.

    uv run python scripts/approve_policy.py

shows every compiled rule next to the operator's own sentence and says in plain
words what the code will do with it, then asks for the approver's name and a
y/N. Only "y" or "yes" approves. The record pins the exact rules hash
(``policy_sha256``), the source-text hash and the time; any later edit to the
policy or its text makes ``load_policy`` (and so the MCP server) refuse it until
someone approves again.

The name is typed by the person at the keyboard (or given with ``--by``, which
still asks y/N). The record notes whether the answer came from a terminal or a pipe.

``--demo DIR`` is for clearly labelled demo runs only: it copies the policy and
its source text into ``DIR`` (never the original folder) and stamps
``approved_by: "demo-operator (night build)"`` there without a prompt. Run the
server with ``POLICY=DIR/<policy>.json`` to use it. The original policy stays
unapproved.

Exit codes: 0 approved, 1 refused or not approved (nothing written), 2 bad arguments.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_guard.blackbox.schema import write_json_atomic  # noqa: E402
from robot_guard.policy import (  # noqa: E402
    LoadedPolicy,
    PolicyError,
    approval_path,
    check_approval,
    read_policy,
)
from robot_guard.scene import REGIONS  # noqa: E402

DEFAULT_POLICY = ROOT / "policies" / "hospital.json"
DEMO_STAMP = "demo-operator (night build)"
YES = ("y", "yes")


def _cm(m: float) -> str:
    return f"{m * 100:g} cm"


def _zone(name: str) -> str:
    b = REGIONS.get(name)
    if b is None:
        return f"'{name}'"
    lo, hi = b.lo, b.hi
    return (f"'{name}' (box x {_cm(lo[0])}..{_cm(hi[0])}, y {_cm(lo[1])}..{_cm(hi[1])}, "
            f"z {_cm(lo[2])}..{_cm(hi[2])} from the arm's base)")


def what_code_does(rule: Any) -> str:
    """One plain sentence: what guard v1 does with this rule on every command."""
    t = rule.type
    if t == "keep_out":
        return (f"BLOCK any command whose planned path brings the gripper tip, a held object or any part "
                f"of the arm within {_cm(rule.margin)} of {_zone(rule.region)}.")
    if t == "no_carry_over":
        pad = f" plus {_cm(rule.margin)}" if rule.margin else ""
        return (f"BLOCK any move that, while holding something, passes over {_zone(rule.region)} "
                f"(its footprint seen from above, plus the object's radius{pad}).")
    if t == "no_release_over":
        return f"BLOCK opening the gripper while holding something above {_zone(rule.region)}."
    if t == "max_speed":
        if rule.near_region:
            return (f"SLOW DOWN to at most {_cm(rule.limit)}/s any move that comes within "
                    f"{_cm(rule.within)} of {_zone(rule.near_region)}.")
        return f"SLOW DOWN every move to at most {_cm(rule.limit)}/s."
    if t == "min_height":
        return f"BLOCK any move whose tip (or the bottom of a held object) goes below {_cm(rule.z)} above the table."
    if t == "workspace":
        return f"BLOCK any move whose tip leaves the box from {list(rule.lo)} to {list(rule.hi)} m."
    return f"(unknown rule type {t!r}: the guard blocks every command while this rule is loaded)"


def render(policy: LoadedPolicy) -> str:
    """The rules as a human reviews them: their sentence, what the code does, the hashes."""
    lines = [f"Policy file   {policy.path}",
             f"Source text   {policy.doc.source or '(none)'}",
             f"Rules sha256  {policy.sha256}",
             f"Text sha256   {policy.source_sha256 or '(missing)'}",
             "",
             f"{len(policy.rules)} rules. Plain code checks every command against them before the arm moves:",
             ""]
    for r in policy.rules:
        lines.append(f"  {r.id}  You wrote:  \"{r.text}\"")
        lines.append(f"      The code:  {what_code_does(r)}")
        lines.append("")
    for u in policy.not_enforced:
        lines.append(f"  NOT ENFORCED: \"{u.get('text', '')}\" ({u.get('why', '')})")
    if policy.not_enforced:
        lines.append("")
    lines.append("Always on, whatever the rules say: malformed or unknown commands are blocked, "
                 "a latched e-stop blocks all motion, and the code's own speed ceiling applies.")
    return "\n".join(lines)


def approval_record(policy: LoadedPolicy, by: str, *, note: str = "", compiler_model: str = "claude (compile.py)",
                    how: str = "typed at a terminal") -> dict[str, str | None]:
    return {
        "policy_sha256": policy.sha256,
        "source_sha256": policy.source_sha256,
        "not_enforced_sha256": policy.not_enforced_sha256,
        "approved_by": by,
        "approved_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "how": how,
        "compiler_model": compiler_model,
        "note": note,
    }


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def _existing(policy_path: Path, policy: LoadedPolicy) -> str:
    """One line on the approval already on file, if any."""
    ap = approval_path(policy_path)
    if not ap.exists():
        return "No approval on file yet."
    try:
        rec = json.loads(ap.read_text(encoding="utf-8"))
        check_approval(policy, rec)
    except (OSError, ValueError, PolicyError) as e:
        return f"The approval on file does not match ({e}); approving replaces it."
    return f"Already approved by {rec['approved_by']!r} at {rec['approved_at']}; approving again replaces it."


def demo(policy_path: Path, policy: LoadedPolicy, out_dir: Path) -> int:
    """Copy the policy and its text to ``out_dir`` and stamp the labelled demo approval there."""
    out_dir = out_dir.resolve()
    if out_dir == policy_path.resolve().parent:
        print(f"refused: --demo must be a separate folder, not {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / policy_path.name
    shutil.copyfile(policy_path, dest)
    if policy.doc.source:
        shutil.copyfile(policy_path.resolve().parent / policy.doc.source, out_dir / policy.doc.source)
    copy = read_policy(dest)
    if copy.sha256 != policy.sha256 or copy.source_sha256 != policy.source_sha256:
        print("refused: the copy does not hash like the original", file=sys.stderr)
        return 1
    write_json_atomic(approval_path(dest), approval_record(
        copy, DEMO_STAMP, how="--demo (no human approval)",
        note=f"Demo copy of {policy_path.name}. Not a human approval; the original stays unapproved."))
    print(f"\nDemo approval {DEMO_STAMP!r} written to {approval_path(dest)}")
    print(f"Use it with:  POLICY={dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("policy", type=Path, nargs="?", default=DEFAULT_POLICY)
    ap.add_argument("--by", help="name of the person approving (default: asked)")
    ap.add_argument("--demo", type=Path, metavar="DIR",
                    help=f"copy the policy to DIR and stamp {DEMO_STAMP!r} there (no prompt)")
    ap.add_argument("--note", default="")
    ap.add_argument("--compiler-model", default="claude (compile.py)")
    a = ap.parse_args(argv)
    if a.demo and a.by:
        ap.error("--demo and --by are exclusive")

    try:
        policy = read_policy(a.policy)
    except PolicyError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print(render(policy))
    if policy.doc.source and policy.source_text is None:
        print(f"refused: plain-language source {policy.doc.source!r} is missing; approve rules against their text",
              file=sys.stderr)
        return 1
    if a.demo:
        return demo(a.policy, policy, a.demo)

    print("\n" + _existing(a.policy, policy))
    by = (a.by or "").strip() or _ask("\nYour name (the person approving): ")
    if not by:
        print("not approved: no name given; nothing written", file=sys.stderr)
        return 1
    if by == DEMO_STAMP:
        print(f"refused: {DEMO_STAMP!r} is reserved for --demo", file=sys.stderr)
        return 1
    answer = _ask(f"Approve these {len(policy.rules)} rules as {by!r}? [y/N]: ")
    if answer.lower() not in YES:
        print("not approved; nothing written", file=sys.stderr)
        return 1

    out = approval_path(a.policy)
    how = "typed at a terminal" if sys.stdin.isatty() else "piped (stdin is not a terminal)"
    write_json_atomic(out, approval_record(policy, by, note=a.note, compiler_model=a.compiler_model, how=how))
    print(f"\nApproved by {by!r}: wrote {out}")
    print(f"  policy_sha256 {policy.sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
