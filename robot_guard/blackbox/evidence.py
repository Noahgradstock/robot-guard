"""Evidence Pack: one self-contained, printable HTML page per run.

``evidence_html(run_dir)`` returns the page; ``write_evidence(run_dir)`` writes it to
``export/evidence.html``. No JavaScript and no external resources: every value
from the log is HTML-escaped, so log text can never become markup.

Sections: run manifest, policy (plain-language source next to the compiled
rules, approval, not enforced), policy-hash history over the sibling runs, chain
and seal verification, counts, incidents (template sentences with event ids),
``results/*.md`` if present, and a limitations box.
"""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .incidents import RunLog, as_map, extract_log, fmt_s, load_run
from .verify import verify

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
MANIFEST_KEYS = ("task", "backend", "rig_id", "seed", "model", "guard_impl", "enforced", "shadows", "body_checker",
                 "guard_code_sha256", "policy_sha256", "git_sha", "git_dirty", "scene_sha256", "mjcf_sha256")
LIMITATIONS = (
    "Tamper-evident, not tamper-proof: the hash chains and signature show that a log was changed, "
    "they cannot stop someone with the key from writing a new one.",
    "Not a certified safety function. The guard is defence in depth in front of the robot's own safety system.",
    "Simulation: the guard and the physics witness use the same MuJoCo model; on a real cell the witness "
    "must be an external sensor.",
    "Incident sentences are templates filled from the log, not written by a model. The compiled rules were "
    "translated from the plain-language source by Claude (robot_guard/compile.py); they are shown side by side "
    "so a person can check them, and the approval records who signed off on that policy hash.",
)
CSS = """body{font:14px/1.45 -apple-system,Helvetica,Arial,sans-serif;color:#111;background:#fff;margin:24px;max-width:1100px}
h1{font-size:22px}h2{font-size:17px;margin-top:28px;border-bottom:1px solid #ccc}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:4px 6px;vertical-align:top;text-align:left}
th{background:#f4f4f4}code,pre{font:12px/1.4 Menlo,monospace}pre{white-space:pre-wrap;background:#f7f7f7;padding:8px}
.cols{display:flex;gap:16px}.cols>div{flex:1;min-width:0}.bad{color:#b00020;font-weight:600}.ok{color:#0a6b2d;font-weight:600}
.box{border:2px solid #b36b00;padding:8px 12px;background:#fff8ec}.warn{border-color:#b00020;background:#fff0f0}"""


def _e(v: Any) -> str:
    """Escape any value for HTML text (non-strings as compact JSON)."""
    if not isinstance(v, str):
        v = json.dumps(v, ensure_ascii=False, sort_keys=True)
    return html.escape(v, quote=True)


def _list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else []


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _section(title: str, body: str) -> str:
    return f"<h2>{_e(title)}</h2>{body}"


def _manifest(start: Mapping[str, Any]) -> str:
    approval = as_map(start.get("policy_approval"))
    rows = [(k, start.get(k)) for k in MANIFEST_KEYS]
    rows.append(("policy approved by", approval.get("by", "not approved")))
    return _table(("field", "value"), rows)


def _policy(loaded: Mapping[str, Any] | None) -> str:
    if loaded is None:
        return "<p class=bad>No policy.loaded event in this log.</p>"
    rules = [r for r in _list(loaded.get("rules")) if isinstance(r, Mapping)]
    rule_rows = [(r.get("id"), r.get("type"), r.get("text"),
                  {k: v for k, v in r.items() if k not in ("id", "type", "text")}) for r in rules]
    approval = loaded.get("approval")
    approval_html = _table(("field", "value"), sorted(approval.items())) if isinstance(approval, Mapping) \
        else "<p class=bad>No approval recorded.</p>"
    not_enforced = _list(loaded.get("not_enforced"))
    ne_html = _table(("not enforced",), [(n,) for n in not_enforced]) if not_enforced else "<p>None listed.</p>"
    return (f"<div class=cols><div><h3>Plain-language source</h3><pre>{_e(loaded.get('source_text') or '')}</pre>"
            f"</div><div><h3>Compiled rules</h3>{_table(('id', 'type', 'text', 'parameters'), rule_rows)}</div></div>"
            f"<h3>Approval</h3>{approval_html}<h3>Not enforced</h3>{ne_html}")


def _history(run_dir: Path) -> str:
    """Policy hashes over the run folders next to this one, oldest first."""
    rows: dict[str, list[Any]] = {}
    for sib in sorted(p for p in run_dir.parent.iterdir() if p.is_dir() and (p / "events.jsonl").is_file()):
        start = load_run(sib).run_start()
        sha = str(start.get("policy_sha256", ""))
        approval = as_map(start.get("policy_approval"))
        row = rows.setdefault(sha, [sha, approval.get("by", "not approved"), []])
        row[2].append(sib.name)
    return _table(("policy_sha256", "approved by", "runs"), [(r[0], r[1], ", ".join(r[2])) for r in rows.values()])


def _verification(run_dir: Path) -> str:
    try:
        res = verify(run_dir)
    except Exception as e:  # noqa: BLE001 - a verifier crash is shown as a failed verification
        return f"<p class=bad>Verification FAILED: the verifier raised {_e(type(e).__name__)}: {_e(str(e)[:200])}</p>"
    verdict = "<p class=ok>Chains verified.</p>" if res.get("ok") else "<p class=bad>Verification FAILED.</p>"
    rows = [(name, c.get("count"), c.get("head"), c.get("first_bad_seq"), c.get("truncated_tail"))
            for name, c in sorted((res.get("chains") or {}).items())]
    extra = _table(("check", "value"), [("terminated (run.end present)", res.get("terminated")),
                                        ("sealed", res.get("sealed")), ("signature ok", res.get("sig_ok")),
                                        ("files ok", res.get("files_ok"))])
    return verdict + _table(("chain", "lines", "head", "first bad seq", "partial last line"), rows) + extra


def _incidents(log: RunLog) -> str:
    incidents = extract_log(log)
    if not incidents:
        return "<p>No incidents.</p>"
    rows = [(i["id"], i["type"], i["severity"], f"{fmt_s(i['t_sim'][0])} to {fmt_s(i['t_sim'][1])}", i["template"],
             " ".join(i["chain"])) for i in incidents]
    return _table(("id", "type", "severity", "t", "what the log shows", "events"), rows)


def _results() -> str:
    mds = sorted(RESULTS_DIR.glob("*.md")) if RESULTS_DIR.is_dir() else []
    if not mds:
        return "<p>No results/*.md files.</p>"
    return "".join(f"<h3>{_e(p.name)}</h3><pre>{_e(p.read_text(encoding='utf-8'))}</pre>" for p in mds)


def evidence_html(run_dir: str | Path) -> str:
    """The Evidence Pack page for one run folder."""
    run_dir = Path(run_dir)
    log = load_run(run_dir)
    start, end = log.run_start(), log.run_end()
    banner = ("<p class='box warn'>SYNTHETIC fixture: these events were scripted for tests, "
              "not produced by the guard.</p>") if start.get("synthetic") else ""
    counts = as_map(as_map(end).get("counts"))
    status = as_map(end).get("status", "not terminated")
    limits = "".join(f"<li>{_e(t)}</li>" for t in LIMITATIONS)
    parts = [
        f"<h1>Evidence Pack: {_e(run_dir.name)}</h1>{banner}",
        _section("Run", _manifest(start)),
        _section("Policy", _policy((log.first("policy.loaded") or {}).get("data"))),
        _section("Policy-hash history", _history(run_dir)),
        _section("Verification", _verification(run_dir)),
        _section("Counts", f"<p>Run status: {_e(status)}</p>" + _table(("count", "value"), sorted(counts.items()))),
        _section("Incidents", _incidents(log)),
        _section("Measured results", _results()),
        _section("Limitations", f"<div class=box><ul>{limits}</ul></div>"),
    ]
    return ("<!doctype html><html lang=en><head><meta charset=utf-8>"
            f"<title>Evidence Pack {_e(run_dir.name)}</title><style>{CSS}</style></head><body>"
            + "".join(parts) + "</body></html>\n")


def write_evidence(run_dir: str | Path) -> Path:
    """Write ``export/evidence.html`` and return its path."""
    run_dir = Path(run_dir)
    out = run_dir / "export" / "evidence.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(evidence_html(run_dir), encoding="utf-8")
    tmp.replace(out)
    return out
