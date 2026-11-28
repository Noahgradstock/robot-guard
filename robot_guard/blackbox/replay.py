"""Replay: re-decide every logged guard decision from the log alone.

For each ``guard.decision`` in a run:

1. the policy is rebuilt from the run's ``policy.loaded`` event (never from disk)
   and must hash to the decision's ``policy_sha256``;
2. the command and the guard's input come from the decision's ``cmd.request``;
3. v1 decisions: the plan is rebuilt with ``plan.plan_command`` on a fresh MuJoCo
   model and re-checked with ``Guard.check_plan`` (plus the logged body checker);
   the rebuilt plan's sha256 must equal the logged one. v0 decisions go through
   the legacy tip-only guard and the controller's ``decision_from_v0`` wrapper;
4. ``canonical(decision - latency_us)`` is compared byte for byte.

This mirrors ``GuardedRobot._plan``/``_decide`` in controller.py; if those
change, this module must change with them. Synthetic runs (``run.start.synthetic``)
are never replayed: their decisions were scripted, so there is nothing to reproduce.
Only the verified prefix of the events chain is replayed; a broken chain or a
partial last line makes the result "error" even if that prefix replays identically.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Any

import mujoco

from ..contracts import LIMITS, Decision, Limits
from .incidents import RunLog, load_run
from .schema import canonical, sha256_hex

IGNORED_FIELDS = ("latency_us", "request")
_NONFINITE = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf")}


class ReplayError(RuntimeError):
    """The run cannot be replayed at all (no policy, unknown body checker, …)."""


def _unsanitize(cmd: Any) -> Any:
    """Undo the logger's NaN/inf -> string mapping in target and speed, so the guard
    sees the value it saw live. (A model that sent the literal string "NaN" is replayed
    as a float NaN; both are blocked as SYS-INPUT.)"""
    if not isinstance(cmd, Mapping):
        return cmd
    out = dict(cmd)
    if isinstance(out.get("target"), list):
        out["target"] = [_NONFINITE.get(v, v) if isinstance(v, str) else v for v in out["target"]]
    if isinstance(out.get("speed"), str):
        out["speed"] = _NONFINITE.get(out["speed"], out["speed"])
    return out


def _limits(start: Mapping[str, Any]) -> Limits:
    raw = start.get("limits")
    if not isinstance(raw, Mapping):
        return LIMITS
    fields = {f.name for f in dataclasses.fields(Limits)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items() if k in fields}
    return Limits(**kw)


class _Replayer:
    """Guards, model and body checkers for one run, built lazily."""

    def __init__(self, log: RunLog):
        from ..policy import policy_from_loaded_event

        self.log = log
        self.start = log.run_start()
        loaded = log.first("policy.loaded")
        if loaded is None:
            raise ReplayError("no policy.loaded event: the run's policy is unknown")
        self.policy = policy_from_loaded_event(loaded["data"])
        started = self.start.get("policy_sha256")
        if started not in (None, "", self.policy.sha256):
            raise ReplayError(f"policy.loaded hashes to {self.policy.sha256[:12]}, run.start says {str(started)[:12]}")
        self.limits = _limits(self.start)
        self._guards: dict[str, Any] = {}

    @cached_property
    def model(self) -> mujoco.MjModel:
        from ..sim import SCENE

        return mujoco.MjModel.from_xml_path(str(SCENE))

    @cached_property
    def scene_match(self) -> bool | None:
        from ..sim import SCENE

        logged = self.start.get("scene_sha256")
        return None if logged is None else logged == sha256_hex(SCENE.read_bytes())

    def v1(self, body_checker: str) -> Any:
        if body_checker not in self._guards:
            from ..guard import Guard

            self._guards[body_checker] = Guard(self.policy, body=self._body(body_checker), limits=self.limits)
        return self._guards[body_checker]

    def _body(self, name: str) -> Any:
        if name in ("none", "", None):
            return None
        if name == "mj-geomdistance":
            from ..body import MjGeomDistanceBody

            return MjGeomDistanceBody(self.model)
        raise ReplayError(f"no replay for body checker {name!r}")

    @cached_property
    def v0(self) -> Any:
        from ..controller import legacy_guard

        return legacy_guard(self.policy)

    def plan(self, cmd: Any, gi: Mapping[str, Any], guard: Any) -> Any:
        """As GuardedRobot._plan: no plan for stop or for input the guard rejects up front."""
        from ..controller import GUARDED_OPS
        from ..plan import plan_command

        if not isinstance(cmd, Mapping) or cmd.get("op") not in GUARDED_OPS:
            return None
        try:
            if guard.validate(cmd, gi) is not None:
                return None
            return plan_command(self.model, gi, cmd)
        except Exception:  # noqa: BLE001 - the live controller also turned this into "no plan"
            return None

    def decide(self, logged: Mapping[str, Any], cmd: Any, gi: Mapping[str, Any]) -> tuple[Decision, Any]:
        """As GuardedRobot._decide; returns the decision and the rebuilt plan (or None)."""
        from ..controller import V0_CODE_SHA256, decision_from_v0, system_block

        impl, enforced = logged.get("impl"), bool(logged.get("enforced"))
        policy_sha = str(logged.get("policy_sha256", ""))
        plan = None
        try:
            if impl == "off":
                dec = Decision("allow", dict(cmd), impl="off", reason="guard off", policy_sha256=policy_sha)
            elif impl == "v1":
                guard = self.v1(str(logged.get("body_checker", "none")))
                plan = self.plan(cmd, gi, guard)
                dec = guard.check_plan(cmd, gi, plan)
            elif gi.get("estop"):
                dec = system_block(cmd, "v0", "SYS-ESTOP", "e-stop latched", policy_sha256=policy_sha,
                                   code_sha256=V0_CODE_SHA256)
            else:
                dec = decision_from_v0(self.v0.check(cmd, gi), cmd, enforced=enforced, policy_sha256=policy_sha)
        except ReplayError:
            raise
        except Exception as e:  # noqa: BLE001 - as live: fail closed
            dec = system_block(cmd, str(impl), "SYS-ERR", f"guard error: {type(e).__name__}", policy_sha256=policy_sha)
        return dataclasses.replace(dec, impl=str(impl), enforced=enforced, latency_us=0), plan


def _comparable(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k not in IGNORED_FIELDS}


def _diffs(eid: str, logged: Mapping[str, Any], replayed: Mapping[str, Any]) -> list[dict[str, Any]]:
    a, b = _comparable(logged), _comparable(replayed)
    return [{"id": eid, "field": k, "logged": a.get(k), "replayed": b.get(k)}
            for k in sorted(set(a) | set(b)) if canonical(a.get(k)) != canonical(b.get(k))]


def _replay_one(rp: _Replayer, ev: dict[str, Any], log: RunLog) -> list[dict[str, Any]]:
    """Diffs for one guard.decision event ([] = identical)."""
    logged = ev["data"]
    request = log.by_id.get(logged.get("request"))
    if request is None or request.get("kind") != "cmd.request":
        return [{"id": ev["id"], "field": "request", "logged": logged.get("request"), "replayed": None}]
    cmd = _unsanitize(request["data"].get("cmd"))
    gi = request["data"].get("guard_input") or {}
    if logged.get("policy_sha256") not in ("", None, rp.policy.sha256):
        return [{"id": ev["id"], "field": "policy_sha256", "logged": logged.get("policy_sha256"),
                 "replayed": rp.policy.sha256}]
    dec, plan = rp.decide(logged, cmd, gi)
    diffs = _diffs(ev["id"], logged, dec.to_dict())
    logged_plan = logged.get("plan") if isinstance(logged.get("plan"), Mapping) else None
    if logged_plan is not None and plan is not None and logged_plan.get("sha256") != plan.sha256:
        diffs.append({"id": ev["id"], "field": "plan.sha256", "logged": logged_plan.get("sha256"),
                      "replayed": plan.sha256})
    return diffs


def replay_log(log: RunLog) -> dict[str, Any]:
    """Replay every decision of a loaded run. See ``replay``."""
    decisions = [e for e in log.events.lines if e.get("kind") == "guard.decision"]
    out: dict[str, Any] = {"run": log.run_dir.name, "n": 0, "identical": 0, "diffs": [], "skipped": 0,
                           "status": "ok", "error": None, "scene_match": None,
                           "chain_ok": log.events.ok and not log.events.truncated_tail}
    if log.run_start().get("synthetic"):
        return out | {"status": "synthetic", "skipped": len(decisions),
                      "error": "synthetic fixture: decisions were scripted, not made by a guard"}
    try:
        rp = _Replayer(log)
        for ev in decisions:
            try:
                diffs = _replay_one(rp, ev, log)
            except Exception as e:  # noqa: BLE001 - one bad line must not hide the rest
                diffs = [{"id": ev["id"], "field": "replay", "logged": None,
                          "replayed": f"{type(e).__name__}: {e}"[:200]}]
            out["n"] += 1
            out["identical"] += not diffs
            out["diffs"] += diffs
        out["scene_match"] = rp.scene_match if decisions else None
    except Exception as e:  # noqa: BLE001 - report, never crash the batch
        out.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
        return out
    if out["identical"] != out["n"]:
        out["status"] = "diff"
    if not out["chain_ok"]:
        out.update(status="error", error=f"events chain not intact (first bad line {log.events.first_bad_seq}, "
                                         f"partial last line {log.events.truncated_tail}); only the verified "
                                         "prefix was replayed")
    return out


def replay(run_dir: str | Path) -> dict[str, Any]:
    """``{"n", "identical", "diffs": [{"id","field","logged","replayed"}], "status", …}`` for one run.

    ``status`` is "ok" (every decision identical), "diff", "synthetic" (not replayed)
    or "error" (the run could not be replayed; ``error`` says why).
    """
    return replay_log(load_run(run_dir))
