"""Incident Review: a local, read-mostly web server over the black-box run folders.

    uv run python scripts/blackbox_serve.py            # http://127.0.0.1:8765
    uv run python scripts/blackbox_serve.py --port 0   # any free port

Serves ``web/`` (static, allow-listed) and a small JSON API over ``runs/``,
``examples/runs/`` and ``tests/fixtures/``. GET never
changes a log; derived files (incidents, narration cache) come from WP5 functions.

Hardening (each asserted in tests/test_serve.py):
- bound to 127.0.0.1 only, and the Host header must name that address (DNS rebinding);
- run ids match the schema's run-id patterns, incident ids ``^I[0-9]{3}$``;
- every path is resolved, must stay under its root, and symlinks are refused;
- static files are an explicit allow-list from ``web/``;
- CSP, nosniff, no-referrer, frame denial, CORP same-origin; never any CORS header;
- POST needs the per-start token in ``X-RG-Token`` and a same-origin ``Origin``,
  a body of at most 4 KB, one request in flight and at most one per 10 s.
"""

from __future__ import annotations

import argparse
import hmac
import importlib
import json
import os
import re
import secrets
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_guard.blackbox.schema import (  # noqa: E402
    CHAIN_FILES, INCIDENT_ID_RE, KINDS, canonical, is_run_id,
)
from robot_guard.scene import HOME, LINK_BODIES, PLACES, REGIONS  # noqa: E402

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
WEB_DIR = ROOT / "web"
DEFAULT_ROOTS = (ROOT / "runs", ROOT / "examples" / "runs", ROOT / "tests" / "fixtures")

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}
RUN_FILES = {"manifest": "manifest.json", "summary": "summary.json"}
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_BODY_BYTES = 4096
NARRATE_MIN_INTERVAL_S = 10.0
KIND_RE = re.compile(r"^[a-z]+(?:\.[a-z_]+)?$")

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}


class NotFound(Exception):
    """Anything that should answer 404 (bad id, missing file, refused path)."""


class HttpError(Exception):
    """An error with an explicit status and a short public message."""

    def __init__(self, status: HTTPStatus, msg: str):
        super().__init__(msg)
        self.status = status
        self.msg = msg


# ---------- safe file access ----------

def safe_child(base: Path, name: str) -> Path:
    """``base/name`` if it exists, is not a symlink (at any level below base) and stays under base."""
    base_r = base.resolve()
    path = base / name
    cur = base
    for part in Path(name).parts:
        if part in ("", ".", ".."):
            raise NotFound(name)
        cur = cur / part
        if cur.is_symlink():
            raise NotFound(name)
    if not path.exists() or not path.resolve().is_relative_to(base_r):
        raise NotFound(name)
    return path


def read_bytes(path: Path, limit: int = MAX_FILE_BYTES) -> bytes:
    """Read a regular file without following a symlink at the last component.

    O_NONBLOCK keeps a FIFO planted in a run folder from hanging the request; the
    regular-file check is on the opened descriptor, so it cannot be raced.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as e:
        raise NotFound(path.name) from e
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise NotFound(path.name)
        return f.read(limit + 1)[:limit]


def as_dict(o: Any) -> dict[str, Any]:
    """``o`` if it is a dict, else {} (log content is untrusted and may be malformed)."""
    return o if isinstance(o, dict) else {}


def read_json(path: Path) -> Any:
    return json.loads(read_bytes(path))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse complete JSON lines; a partial or corrupt line is skipped (verify reports it)."""
    rows: list[dict[str, Any]] = []
    for raw in read_bytes(path).splitlines():
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


# ---------- optional engines (WP3, WP4, WP5) ----------

def _module(name: str) -> ModuleType | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def engine(module: str, func: str) -> Callable[..., Any] | None:
    """A function from another package, or None while that package is not built."""
    mod = _module(module)
    fn = getattr(mod, func, None) if mod else None
    return fn if callable(fn) else None


# ---------- the run store ----------

@dataclass
class RunStore:
    """Finds run folders under the roots and caches derived results by file signature."""

    roots: tuple[Path, ...]
    _cache: dict[tuple[str, str], tuple[tuple, Any]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def run_dir(self, run_id: str) -> Path:
        """The folder of a run id; 404 for a bad id, a symlink or a folder without events."""
        if not is_run_id(run_id):
            raise NotFound(run_id)
        for root in self.roots:
            if not root.is_dir():
                continue
            try:
                d = safe_child(root, run_id)
                safe_child(d, CHAIN_FILES["events"])
            except NotFound:
                continue
            if d.is_dir():
                return d
        raise NotFound(run_id)

    def same_id_elsewhere(self, run_id: str, d: Path) -> list[str]:
        """Other roots that also hold a run folder named ``run_id`` (only the first root's is served)."""
        out = []
        for root in self.roots:
            other = root / run_id
            if other != d and other.is_dir() and not other.is_symlink() and (other / CHAIN_FILES["events"]).is_file():
                out.append(_where(other))
        return out

    def iter_runs(self) -> Iterator[tuple[str, Path]]:
        seen: set[str] = set()
        for root in self.roots:
            if not root.is_dir():
                continue
            for d in sorted(root.iterdir()):
                if d.name in seen or not is_run_id(d.name) or d.is_symlink() or not d.is_dir():
                    continue
                try:
                    safe_child(d, CHAIN_FILES["events"])
                except NotFound:
                    continue
                seen.add(d.name)
                yield d.name, d

    def signature(self, d: Path) -> tuple:
        """Size and mtime of every file a cached result depends on (the seal and sealed files too)."""
        sig = []
        for name in (*CHAIN_FILES.values(), "summary.json", "manifest.json", "recording.rrd", "seal.json",
                     "derived/incidents.json", "derived/narration.json", "derived/links.json"):
            p = d / name
            st = p.stat() if p.exists() and not p.is_symlink() else None
            sig.append((name, st.st_mtime_ns, st.st_size) if st else (name,))
        return tuple(sig)

    def cached(self, d: Path, key: str, compute: Callable[[], Any]) -> Any:
        sig = self.signature(d)
        with self._lock:
            hit = self._cache.get((str(d), key))
            if hit and hit[0] == sig:
                return hit[1]
        value = compute()
        with self._lock:
            self._cache[(str(d), key)] = (sig, value)
        return value

    # --- raw chains ---

    def events(self, d: Path) -> list[dict[str, Any]]:
        return self.cached(d, "events", lambda: read_jsonl(safe_child(d, CHAIN_FILES["events"])))

    def claude(self, d: Path) -> list[dict[str, Any]]:
        def load() -> list[dict[str, Any]]:
            try:
                return read_jsonl(safe_child(d, CHAIN_FILES["claude"]))
            except NotFound:
                return []
        return self.cached(d, "claude", load)

    def state(self, d: Path) -> list[dict[str, Any]]:
        def load() -> list[dict[str, Any]]:
            try:
                return read_jsonl(safe_child(d, CHAIN_FILES["state"]))
            except NotFound:
                return []
        return self.cached(d, "state", load)

    def merged_events(self, d: Path) -> list[dict[str, Any]]:
        """events.jsonl and claude.jsonl in one list, ordered by tick, then logging order."""
        def key(e: dict[str, Any]) -> tuple:
            def i(k: str) -> int:
                v = e.get(k)
                return v if isinstance(v, int) and not isinstance(v, bool) else 0
            return (i("tick"), i("t_mono_ns"), 0 if str(e.get("id", "")).startswith("e") else 1, i("seq"))
        return self.cached(d, "merged", lambda: sorted(self.events(d) + self.claude(d), key=key))

    def run_start(self, d: Path) -> dict[str, Any]:
        return next((as_dict(e.get("data")) for e in self.events(d) if e.get("kind") == "run.start"), {})

    def run_end(self, d: Path) -> dict[str, Any] | None:
        return next((as_dict(e.get("data")) for e in reversed(self.events(d)) if e.get("kind") == "run.end"), None)

    def json_file(self, d: Path, name: str) -> Any:
        return read_json(safe_child(d, name))

    # --- derived (other packages) ---

    def incidents(self, d: Path) -> dict[str, Any]:
        def compute() -> dict[str, Any]:
            extract = engine("robot_guard.blackbox.incidents", "extract")
            if extract is not None:   # read-only: GET never writes derived/incidents.json
                try:
                    return {"available": True, "incidents": extract(d, write=False)}
                except Exception as e:  # noqa: BLE001 - a malformed run must not take the page down
                    return {"available": False, "incidents": [], "reason": f"incident engine error: {_err(e)}"}
            try:
                return {"available": True, "incidents": read_json(safe_child(d, "derived/incidents.json")),
                        "stale_ok": True}
            except NotFound:
                return {"available": False, "incidents": [],
                        "reason": "incident engine (robot_guard.blackbox.incidents) not built yet"}
        return self.cached(d, "incidents", compute)

    def verify(self, d: Path) -> dict[str, Any]:
        def compute() -> dict[str, Any]:
            fn = engine("robot_guard.blackbox.verify", "verify")
            if fn is None:
                return {"available": False, "ok": None, "reason": "verifier (robot_guard.blackbox.verify) not built yet"}
            try:
                result = fn(d)
            except Exception as e:  # noqa: BLE001 - fail closed: a verifier crash is never "verified"
                return {"available": True, "ok": False, "error": f"verifier error: {_err(e)}"}
            return {"available": True, **result}
        return self.cached(d, "verify", compute)

    def links(self, d: Path) -> dict[str, Any]:
        try:
            return self.json_file(d, "derived/links.json")
        except NotFound:
            return {"status": "missing", "links": []}

    def narration(self, d: Path, inc_id: str) -> dict[str, Any]:
        """The cached narration for an incident, else its template (``source: "template"``).

        Uses WP5's read-only ``narrate.why``; never calls Claude.
        """
        why = engine("robot_guard.blackbox.narrate", "why")
        if why is not None:
            try:
                return why(d, inc_id)
            except KeyError as e:
                raise NotFound(inc_id) from e
        incs = {i.get("id"): i for i in self.incidents(d)["incidents"] if isinstance(i, dict)}
        if inc_id not in incs:
            raise NotFound(inc_id)
        return template_narration(incs[inc_id])

    def replay(self, d: Path) -> dict[str, Any]:
        """This run's entry in results/replay.json (written by `blackbox.py replay --all`), if any."""
        try:
            doc = read_json(safe_child(ROOT / "results", "replay.json"))
        except (NotFound, ValueError, OSError):
            return {"available": False, "reason": "no results/replay.json"}
        label = str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d)
        entry = find_run_entry(doc, label, d.name)
        if entry is None:
            return {"available": False, "reason": "run not in results/replay.json"}
        return {"available": True, **entry}

    def safe_summary_row(self, run_id: str, d: Path) -> dict[str, Any]:
        """``summary_row``, or a minimal error row: one unreadable run never hides the others."""
        try:
            return self.summary_row(run_id, d)
        except Exception as e:  # noqa: BLE001 - reported in the row, and the chain is never shown as ok
            return {"id": run_id, "error": f"unreadable run: {_err(e)}", "chain_ok": False, "counts": {},
                    "incident_types": [], "max_severity": 0, "shadows": [], "synthetic": False,
                    "status": "unreadable", "success": None, "where": _where(d)}

    def summary_row(self, run_id: str, d: Path) -> dict[str, Any]:
        start = self.run_start(d)
        end = self.run_end(d) or {}
        try:
            summary = as_dict(self.json_file(d, "summary.json"))
        except (NotFound, ValueError):
            summary = {}
        approval = as_dict(start.get("policy_approval"))
        counts = as_dict(end.get("counts") or summary.get("counts"))
        first = self.events(d)[0] if self.events(d) else {}
        verify = self.verify(d)
        incidents = self.incidents(d)
        types = [i.get("type") for i in incidents["incidents"] if isinstance(i, dict)]
        return {
            "id": run_id,
            "t_wall": first.get("t_wall"),
            "task": start.get("task", ""),
            "model": start.get("model", ""),
            "guard_impl": start.get("guard_impl"),
            "enforced": start.get("enforced"),
            "shadows": start.get("shadows") or [],
            "body_checker": start.get("body_checker"),
            "policy_sha256_12": str(start.get("policy_sha256", ""))[:12],
            "approved_by": approval.get("by") or approval.get("approved_by"),
            "status": end.get("status") if end else "unterminated",
            "success": end.get("success") if end else None,
            "counts": counts,
            "chain_ok": verify.get("ok"),            # verified: intact and sealed with a trusted key
            "chain_intact": verify.get("chain_ok"),  # intact, maybe unsealed (then not verified)
            "not_verified": verify.get("not_verified"),
            "run_id": verify.get("run_id"),
            "same_id_in": self.same_id_elsewhere(run_id, d),   # shadowed: shown as a warning
            "synthetic": bool(start.get("synthetic")),
            "incident_types": types,
            "max_severity": max((i.get("severity", 0) for i in incidents["incidents"] if isinstance(i, dict)),
                                default=0),
            "where": _where(d),
        }

    def info(self, run_id: str, d: Path) -> dict[str, Any]:
        """Header data for one run: manifest, run.start/end, policy, exports and rerun command."""
        start = self.run_start(d)
        policy = next((as_dict(e.get("data")) for e in self.events(d) if e.get("kind") == "policy.loaded"), {})
        rel = d.relative_to(ROOT) if d.is_relative_to(ROOT) else d
        exports = {name: (d / "export" / f).is_file() and not (d / "export" / f).is_symlink()
                   for name, f in (("mcap", "run.mcap"), ("evidence", "evidence.html"))}
        return {
            "id": run_id, "start": start, "end": self.run_end(d), "policy": policy,
            "summary": self.safe_summary_row(run_id, d), "exports": exports,
            "rerun_cmd": f"uv run rerun {rel}/recording.rrd" if (d / "recording.rrd").is_file() else None,
            "replay": self.replay(d),
            "n_state": len(self.state(d)),
        }

    def policy_history(self) -> list[dict[str, Any]]:
        hist: dict[str, dict[str, Any]] = {}
        for run_id, d in self.iter_runs():
            start = self.run_start(d)
            sha = str(start.get("policy_sha256", ""))
            approval = as_dict(start.get("policy_approval"))
            row = hist.setdefault(sha, {"policy_sha256": sha, "approved_by": None, "approved_at": None,
                                        "runs": [], "first_seen": None})
            row["approved_by"] = row["approved_by"] or approval.get("by") or approval.get("approved_by")
            row["approved_at"] = row["approved_at"] or approval.get("at") or approval.get("approved_at")
            row["runs"].append(run_id)
            t = self.events(d)[0].get("t_wall") if self.events(d) else None
            if isinstance(t, str) and t and (row["first_seen"] is None or t < row["first_seen"]):
                row["first_seen"] = t
        return sorted(hist.values(), key=lambda r: (r["first_seen"] or "", r["policy_sha256"]))


def template_narration(inc: dict[str, Any]) -> dict[str, Any]:
    """Fallback while WP5's narrate module is missing: the incident's own template sentences."""
    sentences = inc.get("template_sentences")
    if not isinstance(sentences, list):
        anchor = inc.get("anchor")
        sentences = [{"text": str(inc.get("template", "")), "cites": [anchor] if anchor else []}]
    return {"incident": inc.get("id"), "source": "template", "sentences": sentences, "rejected": None,
            "error": None, "model": None, "cached": False}


def find_run_entry(doc: Any, label: str, run_id: str) -> dict[str, Any] | None:
    """A run's entry in a multi-run results file: {"runs": {label: …}}, {label: …} or a list with "run"/"id".

    ``label`` is the run folder relative to the repo (``examples/runs/nurse-v0``), the key
    ``blackbox.py replay --all --out`` writes. A bare run id is accepted only when exactly one
    entry carries it, so a same-named run under another root never borrows a result.
    """
    runs = doc.get("runs", doc) if isinstance(doc, dict) else doc
    if isinstance(runs, dict):
        items = [(str(k), v) for k, v in runs.items() if isinstance(v, dict)]
    elif isinstance(runs, list):
        items = [(str(e.get("path") or e.get("run") or e.get("id") or ""), e) for e in runs if isinstance(e, dict)]
    else:
        return None
    exact = [v for k, v in items if k == label]
    if exact:
        return exact[0]
    by_name = [v for k, v in items if k == run_id or Path(k).name == run_id]
    return by_name[0] if len(by_name) == 1 else None


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:200]


def _where(d: Path) -> str:
    return str(d.parent.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d.parent)


# ---------- narration POST gate ----------

class NarrateGate:
    """One narration in flight and at most one start per interval."""

    def __init__(self, interval_s: float = NARRATE_MIN_INTERVAL_S):
        self.interval_s = interval_s
        self._busy = threading.Lock()
        self._last = -1e18
        self._meta = threading.Lock()

    def acquire(self) -> bool:
        with self._meta:
            now = time.monotonic()
            if now - self._last < self.interval_s or not self._busy.acquire(blocking=False):
                return False
            self._last = now
            return True

    def release(self) -> None:
        self._busy.release()


# ---------- HTTP ----------

class Handler(BaseHTTPRequestHandler):
    server: ReviewServer
    server_version = "robot-guard-review"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 30   # seconds per socket read: a stalled client cannot pin a thread forever

    # --- plumbing ---

    def log_message(self, fmt: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in {**SECURITY_HEADERS, **(extra or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, canonical(obj), "application/json; charset=utf-8")

    def _error(self, status: HTTPStatus, msg: str) -> None:
        self._json({"error": msg, "status": int(status)}, int(status))

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in self.server.allowed_hosts

    def _segments(self) -> tuple[list[str], dict[str, list[str]]]:
        """Path segments, each percent-decoded after splitting (so %2f cannot add a level)."""
        parts = urlsplit(self.path)
        raw = parts.path.split("/")[1:]
        try:
            query = parse_qs(parts.query, max_num_fields=8)
        except ValueError as e:
            raise HttpError(HTTPStatus.BAD_REQUEST, "too many query fields") from e
        return [unquote(s) for s in raw], query

    def _dispatch(self, fn: Callable[[], None]) -> None:
        try:
            if not self._host_ok():
                raise HttpError(HTTPStatus.FORBIDDEN, "bad Host header")
            fn()
        except NotFound:
            self._error(HTTPStatus.NOT_FOUND, "not found")
        except HttpError as e:
            self._error(e.status, e.msg)
        except Exception as e:  # noqa: BLE001 - any failure becomes a short 500, never a traceback
            self.log_error("internal error: %s: %s", type(e).__name__, e)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"internal error: {type(e).__name__}")

    def do_GET(self) -> None:
        self._dispatch(self._get)

    def do_HEAD(self) -> None:
        self._dispatch(self._get)

    def do_POST(self) -> None:
        self._dispatch(self._post)

    def _not_allowed(self) -> None:
        raise HttpError(HTTPStatus.METHOD_NOT_ALLOWED, "method not allowed")

    def _method_not_allowed(self) -> None:
        self._dispatch(self._not_allowed)

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _method_not_allowed

    # --- GET ---

    def _get(self) -> None:
        path = urlsplit(self.path).path
        if path in STATIC:
            name, ctype = STATIC[path]
            self._send(200, read_bytes(safe_child(self.server.web_dir, name)), ctype)
            return
        seg, query = self._segments()
        if not seg or seg[0] != "api":
            raise NotFound(path)
        self._api_get(seg[1:], query)

    def _api_get(self, seg: list[str], query: dict[str, list[str]]) -> None:
        store = self.server.store
        match seg:
            case ["token"]:
                self._check_same_origin_read()
                self._json({"token": self.server.token})
            case ["scene"]:
                self._json(scene_payload())
            case ["runs"]:
                self._json([store.safe_summary_row(rid, d) for rid, d in store.iter_runs()])
            case ["policy-history"]:
                self._json(store.policy_history())
            case ["runs", run_id]:
                self._json(store.info(run_id, store.run_dir(run_id)))
            case ["runs", run_id, what]:
                self._run_get(run_id, what, query)
            case ["runs", run_id, "narration", inc_id]:
                d = store.run_dir(run_id)
                self._json(store.narration(d, check_incident_id(inc_id)))
            case _:
                raise NotFound("/".join(seg))

    def _run_get(self, run_id: str, what: str, query: dict[str, list[str]]) -> None:
        store = self.server.store
        d = store.run_dir(run_id)
        match what:
            case "manifest" | "summary":
                self._json(store.json_file(d, RUN_FILES[what]))
            case "events":
                events = store.merged_events(d)
                kinds = parse_kinds(query)
                self._json([e for e in events if e.get("kind") in kinds] if kinds else events)
            case "state":
                every = parse_every(query)
                self._json(store.state(d)[::every])
            case "incidents":
                self._json(store.incidents(d))
            case "verify":
                self._json(store.verify(d))
            case "links":
                self._json(store.links(d))
            case "replay":
                self._json(store.replay(d))
            case "evidence.html":
                self._send(200, read_bytes(safe_child(d, "export/evidence.html")), "text/html; charset=utf-8")
            case "run.mcap":
                self._send(200, read_bytes(safe_child(d, "export/run.mcap")), "application/octet-stream",
                           {"Content-Disposition": f'attachment; filename="{run_id}.mcap"'})
            case _:
                raise NotFound(what)

    def _check_same_origin_read(self) -> None:
        """The token is for this page only: refuse cross-site fetches (no CORS headers are ever sent)."""
        site = self.headers.get("Sec-Fetch-Site")
        origin = self.headers.get("Origin")
        if site not in (None, "same-origin", "none") or (origin is not None and origin not in self.server.origins):
            raise HttpError(HTTPStatus.FORBIDDEN, "same-origin only")

    # --- POST ---

    def _post(self) -> None:
        self.close_connection = True   # never reuse a connection after a refused body
        seg, _ = self._segments()
        length = self._content_length()
        if length > MAX_BODY_BYTES:
            raise HttpError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
        if length:
            self.rfile.read(length)
        if self.headers.get("Origin") not in self.server.origins:
            raise HttpError(HTTPStatus.FORBIDDEN, "bad Origin")
        token = self.headers.get("X-RG-Token", "")
        if not hmac.compare_digest(token.encode(), self.server.token.encode()):
            raise HttpError(HTTPStatus.FORBIDDEN, "bad token")
        match seg:
            case ["api", "runs", run_id, "narrate", inc_id]:
                self._narrate(run_id, check_incident_id(inc_id))
            case _:
                raise NotFound("/".join(seg))

    def _content_length(self) -> int:
        raw = self.headers.get("Content-Length", "0")
        if not raw.isdigit():
            raise HttpError(HTTPStatus.BAD_REQUEST, "bad Content-Length")
        return int(raw)

    def _narrate(self, run_id: str, inc_id: str) -> None:
        store = self.server.store
        d = store.run_dir(run_id)
        if inc_id not in {i.get("id") for i in store.incidents(d)["incidents"] if isinstance(i, dict)}:
            raise NotFound(inc_id)
        narrate = self.server.narrate_fn or engine("robot_guard.blackbox.narrate", "narrate")
        if narrate is None:
            raise HttpError(HTTPStatus.SERVICE_UNAVAILABLE, "narration engine not built yet")
        if not self.server.gate.acquire():
            raise HttpError(HTTPStatus.TOO_MANY_REQUESTS, "one narration at a time, at most one per 10 s")
        try:
            result = narrate(d, inc_id)
        except Exception as e:
            raise HttpError(HTTPStatus.BAD_GATEWAY, f"narration failed: {type(e).__name__}") from e
        finally:
            self.server.gate.release()
        self._json(result)


def check_incident_id(inc_id: str) -> str:
    if not INCIDENT_ID_RE.fullmatch(inc_id):
        raise NotFound(inc_id)
    return inc_id


def parse_kinds(query: dict[str, list[str]]) -> set[str]:
    raw = ",".join(query.get("kinds", []))
    kinds = {k for k in raw.split(",") if k}
    if any(not KIND_RE.fullmatch(k) or k not in KINDS for k in kinds):
        raise HttpError(HTTPStatus.BAD_REQUEST, "unknown kind")
    return kinds


def parse_every(query: dict[str, list[str]]) -> int:
    raw = (query.get("every") or ["1"])[0]
    if not raw.isdigit() or not 1 <= int(raw) <= 1000:
        raise HttpError(HTTPStatus.BAD_REQUEST, "every must be 1..1000")
    return int(raw)


def scene_payload() -> dict[str, Any]:
    """Zones and places for the 2D views (from robot_guard/scene.py, the single source of truth)."""
    return {
        "regions": {k: {"lo": list(b.lo), "hi": list(b.hi)} for k, b in REGIONS.items()},
        "places": {k: list(v) for k, v in PLACES.items()},
        "home": list(HOME),
        "links": list(LINK_BODIES),
    }


class ReviewServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with the run store, token, allowed Host/Origin and narration gate."""

    daemon_threads = True

    def __init__(self, port: int = DEFAULT_PORT, *, roots: tuple[Path, ...] = DEFAULT_ROOTS,
                 web_dir: Path = WEB_DIR, quiet: bool = False,
                 narrate_fn: Callable[..., Any] | None = None, gate: NarrateGate | None = None):
        super().__init__((HOST, port), Handler)
        self.port = self.server_address[1]
        self.origin = f"http://{HOST}:{self.port}"
        self.allowed_hosts = {f"{HOST}:{self.port}", f"localhost:{self.port}"}
        self.origins = {f"http://{h}" for h in self.allowed_hosts}   # the page may be opened either way
        self.token = secrets.token_urlsafe(32)
        self.store = RunStore(tuple(Path(r) for r in roots))
        self.web_dir = web_dir
        self.quiet = quiet
        self.narrate_fn = narrate_fn
        self.gate = gate or NarrateGate()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--runs-dir", action="append", type=Path,
                    help="run roots to serve (repeatable; default: runs, examples/runs, tests/fixtures)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    roots = tuple(p.resolve() for p in args.runs_dir) if args.runs_dir else DEFAULT_ROOTS
    srv = ReviewServer(args.port, roots=roots, quiet=args.quiet)
    print(f"Incident Review on {srv.origin}/  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
