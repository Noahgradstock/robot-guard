"""The black box recorder: one run folder per run, hash-chained and crash-safe.

``Recorder`` is the ``contracts.Sink`` that the controller, MCP server and
scripts write to. Per run::

    runs/<run_id>/manifest.json   run.start data + file list, written at start
                  events.jsonl    every instruction, tool call, note, command,
                                  guard decision, execution, witness event, error
                  state.jsonl     one row per control tick: joints, commands, full
                                  qpos, tip xyz and speed, link positions, holding,
                                  cube, whole-body min clearance, running request
                  claude.jsonl    only if llm.* kinds are logged in this process
                  summary.json    rewritten atomically after every cmd.exec
                  recording.rrd   Rerun: timelines tick + sim_time
                  seal.json       Ed25519 seal, written by close()
    runs/<run_id>.summary.json    back-compat copy for globbing scripts

Every control tick ``on_step`` writes a state row and runs two physics
witnesses (whole body and tip only, see witness.py); their entries and exits
become ``witness.*`` events. Logging is strict: an unknown kind or a missing
required key raises ``ValueError``, and a failed write raises
``BlackBoxError``, so callers can refuse to actuate unrecorded. Rerun and the
witnesses are evidence, not the record: if they fail, an ``error`` event is
logged and the run continues.

SIGTERM/SIGINT close every open recorder with ``status:"signal"`` and exit 0;
``atexit`` closes forgotten recorders. A SIGKILL leaves a valid chain up to the
last complete line, a parseable summary and no ``run.end`` (verify reports
``terminated: false``).
"""

from __future__ import annotations

import atexit
import dataclasses
import importlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cache
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any

import numpy as np

from .blackbox.schema import (
    COUNT_KEYS, DECISION_KEYS, KINDS, RUN_END_STATUS, SCHEMA_VERSION, canonical, event_body, is_run_id,
    sanitize, sha256_hex, write_json_atomic,
)
from .blackbox.seal import seal
from .blackbox.writer import BlackBoxError, ChainLog, critical, read_lines, run_outside_critical, utc_now
from .contracts import LIMITS, Limits
from .scene import LINK_BODIES, PLACES, REGIONS
from .witness import TipWitness, WholeBodyWitness, not_witnessed, policy_rules

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
SCENE_XML = ROOT / "assets" / "so101_menagerie" / "scene.xml"
MJCF_XML = ROOT / "assets" / "so101_menagerie" / "so101.xml"
GUARD_V0 = ROOT / "robot_guard" / "legacy" / "guard_v0.py"
FILES = ("manifest.json", "events.jsonl", "state.jsonl", "summary.json", "recording.rrd", "seal.json")
ARM_JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ND = 5           # decimals for positions (10 µm)
NQ = 6           # decimals for joint angles
VERDICT_LEVEL = {"allow": 0, "modify": 1, "block": 2}


# ---------- run metadata ----------

def make_run_id(name: str, when: float | None = None) -> str:
    """``YYYYMMDD-HHMMSS-<slug>`` in local time; the slug is name lowercased to [a-z0-9-]{1,40}."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].strip("-") or "run"
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(when)) + "-" + slug


def _file_sha256(path: Path) -> str | None:
    try:
        return sha256_hex(path.read_bytes())
    except OSError:
        return None


@cache
def _git_state() -> tuple[str, bool | None]:
    """(HEAD sha, dirty) of the repo, or ("unknown", None) without git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=5, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        return sha, bool(dirty)
    except (OSError, subprocess.SubprocessError):
        return "unknown", None


def guard_code_sha256(impl: str) -> str:
    """The code hash of the enforced guard: v1 from guard.CODE_SHA256, v0 from the legacy file."""
    if impl == "v0":
        return _file_sha256(GUARD_V0) or "unavailable"
    if impl == "v1":
        try:
            return str(getattr(importlib.import_module("robot_guard.guard"), "CODE_SHA256", "unavailable"))
        except Exception as e:  # noqa: BLE001 - a broken guard import must not stop the record
            return f"unavailable: {type(e).__name__}"
    return ""


def _rule_dict(rule: Any) -> dict[str, Any]:
    if isinstance(rule, Mapping):
        return dict(rule)
    if hasattr(rule, "model_dump"):
        return rule.model_dump(mode="json")
    if dataclasses.is_dataclass(rule) and not isinstance(rule, type):
        return {k: v for k, v in dataclasses.asdict(rule).items() if v is not None}
    return dict(vars(rule))


def policy_record(policy: Any) -> tuple[str | None, dict[str, Any] | None, dict[str, Any]]:
    """(policy_sha256, approval {by,at} or None, policy.loaded data) for any policy form.

    A ``policy.LoadedPolicy`` describes itself (``loaded_event``); a legacy policy or a dict is
    hashed here as sha256(canonical(rules)).
    """
    if hasattr(policy, "loaded_event"):
        loaded = dict(policy.loaded_event())
        approval = policy.approval_summary() if hasattr(policy, "approval_summary") else None
        sha = policy.sha256
    else:
        rules = [_rule_dict(r) for r in policy_rules(policy)]
        sha = sha256_hex(canonical(rules)) if policy is not None else None
        loaded = {"source_text": None, "source_sha256": None, "rules": rules, "approval": None,
                  "not_enforced": [], "policy_sha256": sha}
        approval = None
    loaded["not_witnessed"] = not_witnessed(policy)
    return sha, approval, loaded


# ---------- process-wide signal / exit handling ----------

_OPEN: list[Recorder] = []
_OPEN_LOCK = threading.Lock()
_PREV_HANDLERS: dict[int, Any] = {}
_HOOKS_INSTALLED = False
_SIGNALS_INSTALLED = False
_UNCAUGHT: list[BaseException] = []
_ORIG_EXCEPTHOOK = sys.excepthook


def _open_recorders() -> list[Recorder]:
    with _OPEN_LOCK:
        return list(_OPEN)


def _shutdown(signum: int) -> None:
    """Close every open recorder with status "signal" and exit 0; else defer to the old handler."""
    open_now = _open_recorders()
    if not open_now:
        prev = _PREV_HANDLERS.get(signum)
        if prev == signal.SIG_IGN:
            return
        if callable(prev):
            prev(signum, None)
            return
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    for rec in open_now:
        try:
            rec.close("signal")
        except Exception:  # noqa: BLE001 - keep closing the others, then exit
            pass
    for stream in (sys.stdout, sys.stderr):    # os._exit skips the buffers (e.g. a printed run id)
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(0)


def _on_signal(signum: int, frame: FrameType | None) -> None:
    run_outside_critical(lambda: _shutdown(signum))


def _on_exit() -> None:
    status = "exception" if _UNCAUGHT else "ok"
    for rec in _open_recorders():
        try:
            rec.close(status, closed_by="atexit")
        except Exception:  # noqa: BLE001 - interpreter is exiting; nothing else to do
            pass


def _excepthook(exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
    _UNCAUGHT.append(exc)
    for rec in _open_recorders():
        rec.log_error("uncaught", exc)
    _ORIG_EXCEPTHOOK(exc_type, exc, tb)


def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
    """An exception that kills a worker thread is logged in every open run, then reported as usual."""
    if args.exc_value is not None:
        for rec in _open_recorders():
            rec.log_error(f"uncaught in thread {getattr(args.thread, 'name', '?')}", args.exc_value)
    _ORIG_THREAD_EXCEPTHOOK(args)


_ORIG_THREAD_EXCEPTHOOK = threading.excepthook


def _install_hooks(signals: bool) -> None:
    """Install atexit and the excepthooks once per process, and the SIGTERM/SIGINT handlers once,
    from the first recorder that asks for them in the main thread (signal.signal only works there)."""
    global _HOOKS_INSTALLED, _SIGNALS_INSTALLED
    if not _HOOKS_INSTALLED:
        _HOOKS_INSTALLED = True
        atexit.register(_on_exit)
        sys.excepthook = _excepthook
        threading.excepthook = _thread_excepthook
    if signals and not _SIGNALS_INSTALLED and threading.current_thread() is threading.main_thread():
        _SIGNALS_INSTALLED = True
        for sig in (signal.SIGTERM, signal.SIGINT):
            _PREV_HANDLERS[sig] = signal.signal(sig, _on_signal)


class _ActiveRules:
    """Back-compat for ``rec._active`` (eval_fuzz.py): ``clear()`` closes open witness episodes."""

    def __init__(self, rec: Recorder):
        self._rec = rec

    def clear(self) -> None:
        self._rec.reset_witness()

    def __contains__(self, rule_id: object) -> bool:
        return rule_id in self._rec.active_violations()

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._rec.active_violations()))

    def __len__(self) -> int:
        return len(self._rec.active_violations())


# ---------- the recorder ----------

class Recorder:
    """The black box for one run. See the module docstring."""

    def __init__(
        self,
        name: str,
        policy: Any = None,
        *,
        backend: str = "sim",
        task: str = "",
        seed: int = 0,
        model: str = "",
        guard_impl: str = "v1",
        enforced: bool = True,
        shadows: Sequence[str] = (),
        body_checker: str = "none",
        rerun: bool = True,
        image_every: int = 5,
        runs_dir: str | Path | None = None,
        run_id: str | None = None,
        spawn: bool = False,
        guard_code: str | None = None,
        limits: Limits = LIMITS,
        rate_hz: int = 20,
        signals: bool = True,
    ):
        self.policy = policy
        self.runs_dir = Path(runs_dir) if runs_dir is not None else RUNS
        self.run_id, self.run_dir = self._make_dir(name, run_id)
        self.base = self.runs_dir / self.run_id          # back-compat: base.with_suffix(".summary.json")
        self.image_every = max(1, int(image_every))
        self.tick = 0
        self.t_sim = 0.0
        self.counts = dict.fromkeys(COUNT_KEYS, 0)
        self.success: bool | None = None
        self.violations: list[dict[str, Any]] = []      # back-compat: body witness entries
        self.status = "running"
        self.rec: Any = None                             # Rerun stream, None when off or failed
        self._t0 = time.monotonic()
        self._t_start = utc_now()
        self._lock = threading.RLock()
        self._closed = False
        self._summary: dict[str, Any] = {}
        self._during: str | None = None
        self._last_time: float | None = None
        self._last_ee: np.ndarray | None = None
        self._legacy_mark = 0
        self._sealed: bool | None = None
        self._seal_error: str | None = None
        self._body: WholeBodyWitness | None = None
        self._body_failed = False
        self._tip = TipWitness(policy)
        self._link_ids: dict[str, int] | None = None
        self._claude: ChainLog | None = None
        self._open_ids: dict[tuple[str, str], str] = {}   # (impl, rule) -> open witness.violation id
        self._active = _ActiveRules(self)

        policy_sha, approval, loaded = policy_record(policy)   # may raise: before any file is opened
        git_sha, git_dirty = _git_state()
        self.start = {
            "schema": SCHEMA_VERSION, "backend": backend, "rig_id": f"so101-{backend}", "task": task,
            "seed": seed, "model": model, "guard_impl": guard_impl, "enforced": enforced,
            "shadows": list(shadows),
            "guard_code_sha256": guard_code if guard_code is not None else guard_code_sha256(guard_impl),
            "body_checker": body_checker, "policy_sha256": policy_sha, "policy_approval": approval,
            "git_sha": git_sha, "git_dirty": git_dirty,
            "scene_sha256": _file_sha256(SCENE_XML), "mjcf_sha256": _file_sha256(MJCF_XML),
            "units": {"len": "m", "angle": "rad"}, "rate_hz": rate_hz, "limits": dataclasses.asdict(limits),
        }
        self.events = ChainLog(self.run_dir / "events.jsonl", "events")
        self.state = ChainLog(self.run_dir / "state.jsonl", "state")
        write_json_atomic(self.run_dir / "manifest.json",
                          {**self.start, "run": self.run_id, "t_wall": self._t_start,
                           "files": [f for f in FILES if rerun or f != "recording.rrd"]})
        self.event("run.start", "recorder", self.start)
        self.event("policy.loaded", "recorder", loaded)
        if rerun:
            self._rerun_open(spawn)
        self._write_summary()
        with _OPEN_LOCK:
            _OPEN.append(self)
        _install_hooks(signals)

    def _make_dir(self, name: str, run_id: str | None) -> tuple[str, Path]:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        if run_id is not None:
            if not is_run_id(run_id):
                raise ValueError(f"bad run id {run_id!r}")
            (self.runs_dir / run_id).mkdir()
            return run_id, self.runs_dir / run_id
        base = make_run_id(name)
        for n in range(1, 1000):
            rid = base if n == 1 else f"{base[:52]}-{n}"
            try:
                (self.runs_dir / rid).mkdir()
                return rid, self.runs_dir / rid
            except FileExistsError:
                continue
        raise BlackBoxError(f"no free run id for {base!r}")

    # ---------- events ----------

    def event(self, kind: str, src: str, data: Mapping[str, Any], *, parent: str | None = None) -> str:
        """Append one event to its chain and return its id. Strict: bad kind/src/keys raise ValueError."""
        spec = KINDS.get(kind)
        if spec is None:
            raise ValueError(f"unknown event kind {kind!r}")
        if src not in spec.srcs:
            raise ValueError(f"src {src!r} not allowed for {kind}")
        missing = [k for k in spec.required if k not in data]
        if missing:
            raise ValueError(f"{kind}: missing data keys {missing}")
        with self._lock, critical():
            if self._closed:
                raise BlackBoxError(f"recorder {self.run_id} is closed")
            body = event_body(self.run_id, kind, src, data, tick=self.tick, t_sim=round(self.t_sim, 6),
                              t_wall=utc_now(), t_mono_ns=time.monotonic_ns(), parent=parent)
            line = self._chain(spec.chain).append(body)
            self._after_event(kind, line)
            return line["id"]

    def _chain(self, chain: str) -> ChainLog:
        if chain == "events":
            return self.events
        if self._claude is None:
            self._claude = ChainLog(self.run_dir / "claude.jsonl", "claude")
        return self._claude

    def _after_event(self, kind: str, line: dict[str, Any]) -> None:
        """Counters, the running request, summary and Rerun text for one written event."""
        data, eid = line["data"], line["id"]
        if kind == "cmd.request":
            self._during = eid
        elif kind == "guard.decision":
            if data.get("enforced", True):
                if data.get("verdict") in VERDICT_LEVEL:
                    self.counts[data["verdict"]] += 1
                if data.get("verdict") == "block" and data.get("request") == self._during:
                    self._during = None
            elif data.get("verdict") == "block":
                self.counts["shadow_block"] += 1
        elif kind == "cmd.exec":
            if data.get("request") == self._during:
                self._during = None
            self._write_summary()
        elif kind == "witness.violation":
            self.counts["violation_body" if data.get("impl") == "body" else "violation_tip"] += 1
        elif kind == "monitor.estop":
            self.counts["estop"] += 1
        elif kind == "error":
            self.counts["error"] += 1
        if self.rec is not None:
            self._rerun(f"rerun.{kind}", lambda rr: _rerun_log_event(self.rec, rr, kind, line))

    def instruction(self, text: str) -> str:
        """The operator's instruction."""
        return self.event("operator.instruction", "operator", {"text": text})

    def note(self, text: str) -> str:
        """A note from the model (untrusted text)."""
        return self.event("llm.note", "llm", {"text": text})

    thought = note  # back-compat

    def log_error(self, where: str, exc: BaseException) -> str | None:
        """Log a caught exception as an ``error`` event; never raises."""
        try:
            return self.event("error", "recorder",
                              {"where": where, "type": type(exc).__name__, "msg": str(exc)[:500]})
        except Exception:  # noqa: BLE001 - the error path must not raise
            return None

    def decision(self, command: dict, decision: Any, result: dict | None) -> str:
        """Back-compat for callers that log after execution: request, decision and exec in one go.

        ``guard_input`` is unknown here (null) and the state rows of that motion have no
        ``during``. New code logs ``cmd.request`` before execution through ``event``.
        """
        req = self.event("cmd.request", "script",
                         {"cmd": command, "from": None, "guard_input": None, "legacy": True})
        dec = {k: None for k in DECISION_KEYS} | {"impl": self.start["guard_impl"], "enforced": True,
                                                   "hits": [], "clearance": {}, "checks": 0,
                                                   "body_checker": "none", "latency_us": 0}
        self.event("guard.decision", "guard", dec | decision.to_dict() | {"request": req}, parent=req)
        if result is not None:
            self.event("cmd.exec", "robot", {"request": req, "tick_start": self._legacy_mark,
                                             "tick_end": self.tick, "result": result}, parent=req)
        self._legacy_mark = self.tick
        return req

    # ---------- every control tick ----------

    def on_step(self, sim: Any) -> None:
        """One control tick: whole-body and tip witnesses, a state row, Rerun."""
        with self._lock, critical():
            if self._closed:
                return
            self.tick = _next_tick(self.tick, getattr(sim, "tick", None))
            dt = self._advance_time(float(sim.d.time))
            events = self._witness_step(sim)
            row = self._state_row(sim, dt)
            self.state.append(row)
            for ev in events:
                self._log_witness(ev, row["ee"])
            if self.rec is not None:
                self._rerun("rerun.step", lambda rr: self._rerun_tick(rr, sim, row))

    def _advance_time(self, now: float) -> float | None:
        """Accumulate sim time monotonically across sim resets. Returns the step, or None after a reset."""
        prev, self._last_time = self._last_time, now
        if prev is None or now < prev:
            self.t_sim += now
            return None
        self.t_sim += now - prev
        return now - prev

    def _witness_step(self, sim: Any) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self._body is None and not self._body_failed:
            try:
                self._body = WholeBodyWitness(sim.m, self.policy)
            except Exception as e:  # noqa: BLE001 - evidence, not control: record and go on
                self._body_failed = True
                self.log_error("witness.body.init", e)
        for name, witness in (("body", self._body), ("tip", self._tip)):
            if witness is None:
                continue
            try:
                events += witness.step(sim)
            except Exception as e:  # noqa: BLE001
                self.log_error(f"witness.{name}", e)
        return events

    def _log_witness(self, ev: dict[str, Any], ee: list[float]) -> None:
        """Log one witness event; a clear links back to its violation (``data.violation``)."""
        kind = ev.pop("kind")
        key = (ev["impl"], ev["rule_id"])
        data = {**ev, "during": self._during}
        if kind == "witness.clear":
            data["violation"] = self._open_ids.pop(key, None)
        eid = self.event(kind, "witness", data)
        if kind == "witness.violation":
            self._open_ids[key] = eid
            if ev["impl"] == "body":
                self.violations.append({"tick": self.tick, "rule": ev["rule_id"], "ee": ee, "part": ev["part"],
                                        "depth_m": ev["depth_m"], "event": eid})

    def open_episodes(self) -> list[dict[str, Any]]:
        """Witness episodes still open (peak depth so far), each with its violation event id."""
        out = []
        for witness in (self._body, self._tip):
            if witness is not None:
                out += [{**ep, "violation": self._open_ids.get((ep["impl"], ep["rule_id"]))}
                        for ep in witness.open_episodes()]
        return out

    def _state_row(self, sim: Any, dt: float | None) -> dict[str, Any]:
        """The state.jsonl row for this tick (``ee_speed`` is 0.0 on the first row and after a reset)."""
        m, d = sim.m, sim.d
        if self._link_ids is None:
            self._link_ids = {k: m.body(b).id for k, b in LINK_BODIES.items()}
        ee = np.asarray(sim.ee_pos(), dtype=float)
        speed = 0.0
        if dt and self._last_ee is not None:
            speed = float(np.linalg.norm(ee - self._last_ee) / dt)
        self._last_ee = ee
        return {
            "tick": self.tick, "t_sim": round(self.t_sim, 6),
            "q": _r(d.qpos[sim.arm_qadr], NQ), "q_cmd": _r(d.ctrl[sim.arm_act], NQ),
            "grip_q": round(float(d.qpos[sim.grip_qadr]), NQ), "grip_cmd": round(float(d.ctrl[sim.grip_act]), NQ),
            "qpos": _r(d.qpos, NQ), "ee": _r(ee, ND), "ee_speed": round(speed, ND),
            "links": {k: _r(d.xpos[i], ND) for k, i in self._link_ids.items()},
            "holding": sim.held, "cube": _r(sim.cube_pos(), ND),
            "min_clear": self._body.min_clear if self._body is not None else {},
            "during": self._during,
        }

    def active_violations(self) -> set[str]:
        """Rule ids with an open body or tip witness episode."""
        out = set(self._tip.active)
        if self._body is not None:
            out |= self._body.active
        return out

    def reset_witness(self) -> None:
        """Close open witness episodes (logs their witness.clear), e.g. before teleporting the sim."""
        with self._lock, critical():
            ee = _r(self._last_ee, ND) if self._last_ee is not None else []
            for witness in (self._body, self._tip):
                if witness is not None:
                    for ev in witness.reset():
                        self._log_witness(ev, ee)

    # ---------- close ----------

    def close(self, status: str = "ok", *, success: bool | None = None, closed_by: str | None = None) -> dict:
        """Write run.end, close the chains and Rerun, seal, write both summaries. Idempotent."""
        if status not in RUN_END_STATUS:
            raise ValueError(f"status must be one of {RUN_END_STATUS}, got {status!r}")
        with self._lock, critical():
            if self._closed:
                return self._summary
            if success is not None:
                self.success = success
            end: dict[str, Any] = {
                "status": status, "counts": dict(self.counts), "success": self.success, "ticks": self.tick,
                "heads": {"events": self.events.head, "state": self.state.head, "claude": self._claude_head()},
                "witness_open": self.open_episodes(),
            }
            if closed_by:
                end["closed_by"] = closed_by
            try:
                self.event("run.end", "recorder", end)
            except BlackBoxError as e:
                self._seal_error = f"run.end not written: {e}"
            self._closed = True
            self.status = status
            with _OPEN_LOCK:
                if self in _OPEN:
                    _OPEN.remove(self)
            for chain in (self.events, self.state, self._claude):
                if chain is not None:
                    try:
                        chain.close()
                    except OSError as e:          # fsync failed: the bytes were written; keep closing
                        self._seal_error = f"{chain.path.name} close failed: {e}"
            self._rerun_close()
            self._seal()
            self._write_summary()
            return self._summary

    def _claude_head(self) -> str | None:
        """Head of claude.jsonl: our own writer, or the last complete line another process wrote."""
        if self._claude is not None:
            return self._claude.head
        path = self.run_dir / "claude.jsonl"
        if not path.is_file():
            return None
        lines, _ = read_lines(path)
        try:
            return json.loads(lines[-1]).get("h") if lines else None
        except (ValueError, AttributeError):
            return None

    def _seal(self) -> None:
        try:
            seal(self.run_dir)
            self._sealed = True
        except Exception as e:  # noqa: BLE001 - an unsealed run is still a valid chained run
            self._sealed = False
            self._seal_error = f"{type(e).__name__}: {e}"

    def _write_summary(self) -> None:
        """summary.json (and the back-compat copy) via tmp + os.replace."""
        rrd = self.run_dir / "recording.rrd"
        self._summary = sanitize({
            "run": self.run_id, "run_dir": _display_path(self.run_dir), "status": self.status,
            "counts": dict(self.counts), "success": self.success, "ticks": self.tick,
            "t_sim": round(self.t_sim, 6), "t_start": self._t_start, "t_wall": utc_now(),
            "seconds": round(time.monotonic() - self._t0, 3), "events": self.events.count,
            "state_rows": self.state.count, "heads": {"events": self.events.head, "state": self.state.head},
            "policy_sha256": self.start["policy_sha256"], "guard_impl": self.start["guard_impl"],
            "violations": self.counts["violation_body"], "violations_tip": self.counts["violation_tip"],
            "violations_open": sorted(self.active_violations()), "witness_open": self.open_episodes(),
            "blocked": self.counts["block"],
            "modified": self.counts["modify"], "rrd": _display_path(rrd) if rrd.exists() else None,
            "sealed": self._sealed, "seal_error": self._seal_error,
        })
        write_json_atomic(self.run_dir / "summary.json", self._summary)
        write_json_atomic(self.base.with_suffix(".summary.json"), self._summary)

    # ---------- Rerun (evidence viewer; failures never stop the run) ----------

    def _rerun_open(self, spawn: bool) -> None:
        try:
            import rerun as rr
            import rerun.blueprint as rrb

            bp = rrb.Blueprint(rrb.Horizontal(
                rrb.Spatial3DView(origin="world"),
                rrb.Vertical(rrb.TimeSeriesView(origin="guard"), rrb.TimeSeriesView(origin="witness"),
                             rrb.TextLogView(origin="events")),
            ))
            self.rec = rr.RecordingStream("robot-guard", recording_id=self.run_id)
            path = str(self.run_dir / "recording.rrd")
            if spawn:
                rr.spawn(connect=False)
                self.rec.set_sinks(rr.GrpcSink(), rr.FileSink(path), default_blueprint=bp)
            else:
                self.rec.save(path, default_blueprint=bp)
            self._rerun_static(rr)
        except Exception as e:  # noqa: BLE001
            self._rerun_fail("rerun.open", e)

    def _rerun_static(self, rr: Any) -> None:
        for name, box in REGIONS.items():
            if name == "table":
                continue
            color = [230, 60, 50, 90] if name == "person" else [120, 120, 120, 60]
            self.rec.log(f"world/regions/{name}", rr.Boxes3D(centers=[box.center()], sizes=[box.size()],
                                                             colors=[color], labels=[name]), static=True)
        for name, p in PLACES.items():
            self.rec.log(f"world/places/{name}", rr.Points3D([p], radii=0.006, labels=[name]), static=True)
        rules = [_rule_dict(r) for r in policy_rules(self.policy)]
        if rules:
            text = "\n".join(f"{r.get('id')}: {r.get('text', '')}" for r in rules)
            self.rec.log("policy", rr.TextDocument(text), static=True)

    def _rerun(self, where: str, fn: Callable[[Any], None]) -> None:
        try:
            import rerun as rr

            self.rec.set_time("tick", sequence=self.tick)
            self.rec.set_time("sim_time", duration=self.t_sim)
            fn(rr)
        except Exception as e:  # noqa: BLE001
            self._rerun_fail(where, e)

    def _rerun_fail(self, where: str, e: Exception) -> None:
        self.rec = None             # disable first so the error event cannot recurse
        self.log_error(where, e)

    def _rerun_tick(self, rr: Any, sim: Any, row: dict[str, Any]) -> None:
        links = [row["links"][k] for k in LINK_BODIES]
        self.rec.log("world/arm", rr.LineStrips3D([links], radii=0.004, colors=[[60, 60, 60]]))
        self.rec.log("world/gripper", rr.Points3D([row["ee"]], radii=0.008, colors=[[30, 30, 30]]))
        self.rec.log("world/cube", rr.Points3D([row["cube"]], radii=0.015, colors=[[40, 110, 220]]))
        for name, v in zip(ARM_JOINT_NAMES, row["q"], strict=True):
            self.rec.log(f"joints/{name}", rr.Scalars(v))
        self.rec.log("joints/gripper", rr.Scalars(row["grip_q"]))
        self.rec.log("robot/ee_speed", rr.Scalars(row["ee_speed"]))
        for region, dist in row["min_clear"].items():
            self.rec.log(f"witness/min_clear/{region}", rr.Scalars(dist))
        if self.tick % self.image_every == 0 and hasattr(sim, "image"):
            img = sim.image()
            if img is not None:
                self.rec.log("camera", rr.Image(img).compress(jpeg_quality=80))

    def _rerun_close(self) -> None:
        if self.rec is None:
            return
        try:
            self.rec.flush()
            self.rec.disconnect()      # writes the .rrd footer; the file is final after this
        except Exception as e:  # noqa: BLE001
            self._seal_error = f"rerun close failed: {type(e).__name__}: {e}"
        self.rec = None


def _next_tick(current: int, robot_tick: Any) -> int:
    """The robot's own tick counter when it has one (so cmd.exec tick ranges match state rows),
    else our count; never goes backwards."""
    if isinstance(robot_tick, int) and not isinstance(robot_tick, bool) and robot_tick > current:
        return robot_tick
    return current + 1


def _display_path(path: Path) -> str:
    """A path for summary.json: repo-relative when inside the repo, so committed example runs
    carry no home directory (user name) of the machine that recorded them."""
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(path)


def _r(v: Any, nd: int) -> list[float]:
    return [round(float(x), nd) for x in v]


def _cmd_text(cmd: Any) -> str:
    if not isinstance(cmd, Mapping):
        return repr(cmd)[:80]
    target = cmd.get("target")
    if cmd.get("op") == "move_to" and isinstance(target, (list, tuple)):
        coords = ", ".join(f"{v:.3f}" if isinstance(v, float) else repr(v) for v in target)
        return f"move_to({coords}, speed={cmd.get('speed')})"
    return f"{cmd.get('op')}()"


def _rerun_log_event(rec: Any, rr: Any, kind: str, line: dict[str, Any]) -> None:
    """One event on the Rerun timeline: text with its event id, plus scalars for guard decisions."""
    data, eid = sanitize(line["data"]), line["id"]
    level, text = "INFO", kind
    if kind == "guard.decision":
        verdict, enforced = data.get("verdict"), data.get("enforced", True)
        level = {"block": "ERROR", "modify": "WARN"}.get(verdict, "INFO")
        text = f"{'' if enforced else 'SHADOW '}{str(verdict).upper()} {data.get('impl')} {_cmd_text(data.get('command'))}"
        if data.get("rule_id"):
            text += f" | {data['rule_id']}: {data.get('reason')}"
        if verdict in VERDICT_LEVEL:
            rec.log("guard/verdict" if enforced else "guard/shadow_verdict", rr.Scalars(VERDICT_LEVEL[verdict]))
        if enforced:
            for rule, value in (data.get("clearance") or {}).items():
                if isinstance(value, (int, float)):
                    rec.log(f"guard/clearance/{rule}", rr.Scalars(value))
            target = (data.get("command") or {}).get("target")
            if verdict == "block" and isinstance(target, list) and all(isinstance(v, float) for v in target):
                rec.log("world/blocked", rr.Points3D([target], radii=0.012, colors=[[230, 40, 40]],
                                                     labels=[str(data.get("rule_id"))]))
    elif kind in ("witness.violation", "witness.clear"):
        level = "CRITICAL" if kind == "witness.violation" else "INFO"
        text = (f"{kind.upper()} {data['impl']} {data['rule_id']} {data['part']} "
                f"{data['depth_m'] * 100:.1f} cm inside '{data['region']}'")
        if kind == "witness.violation":
            rec.log("world/violations", rr.Points3D([data["point"]], radii=0.01, colors=[[255, 0, 0]],
                                                    labels=[data["part"]]))
    elif kind in ("operator.instruction", "llm.note", "llm.message"):
        level = "INFO" if kind == "operator.instruction" else "DEBUG"
        text = f"{'TASK' if kind == 'operator.instruction' else 'CLAUDE'}: {data.get('text')}"
    elif kind == "mcp.call":
        text = f"CALL {data.get('tool')}({data.get('args')})"
    elif kind in ("monitor.estop", "error"):
        level = "CRITICAL" if kind == "monitor.estop" else "ERROR"
        text = f"{kind.upper()}: {data.get('reason') or data.get('msg')}"
    elif kind == "cmd.exec":
        text = f"EXEC {data.get('request')} ok={(data.get('result') or {}).get('ok')}"
    rec.log("events", rr.TextLog(text[:500], level=level), rr.AnyValues(event_id=eid, kind=kind))
