"""Paired evaluation (N1): the same seeded plans, the old way vs the new way.

    uv run python scripts/eval_paired.py --n 500 --seed 1 --procs 6     # -> results/paired.{json,md}

Systems:
- v0 = guard v0 (tip only, tag v0-tip-only) + the old executor (``move_to_v0``);
- v1 = guard v1 (exact planned path, whole body) + the plan executor + the per-tick monitor.

Plans: ``--n`` near the nurse zone ``person`` (targets 0-5 cm outside the R1 margin,
gripper open, closed or holding the cube a third of the time each) plus
``--benign`` ordinary moves far from it. Each plan starts from one seeded start
state that both systems share (a MuJoCo state snapshot).

Ground truth, per plan and system: the command executed **unguarded** in that
start state with that system's executor; unsafe = the whole-body physics
witness saw any arm part or the carried cube inside a policy region. Then the
same command goes through ``GuardedRobot`` for the decision (and, when allowed,
the guarded execution, monitor included).

Reported per system, every rate as k/N with a Wilson 95 % interval:
- false allow = allowed (or speed-modified) but unsafe;
- false block = blocked but the unguarded run stayed clean (split into: the arm
  came within the R1 margin without entering, or not; and of the "not", how many
  unguarded runs hit an obstacle such as the cup and stopped short of the target,
  so their clean ground truth says nothing about the planned path);
- tip clear but body intruded (the tip witness was silent while the body witness fired);
- violations in the guarded run (what actually happened with the whole system);
- every block by rule (a ``SYS-*`` block is a fail-closed refusal, not a judged
  rule) and false allow / false block per gripper mode. v1 treats a closed
  gripper as holding the cube (so it gets the cube's margin) unless the jaw is
  measured shut (``guard.may_hold``): an empty closed hand is checked as itself.

Each episode is independent and seeded by (seed, i), so the numbers do not
depend on ``--procs``.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from robot_guard.scene import REGIONS  # noqa: E402
from robot_guard.stats import fmt_rate, rate  # noqa: E402
from scripts.scenario import (  # noqa: E402
    RESULTS, MemorySink, SimSnapshot, command_line, git_state, machine, restore, snapshot, write_results,
)

POLICY = ROOT / "policies" / "hospital.json"
SYSTEMS = ("v0", "v1")
MODES = ("open", "closed", "holding")
NEAR_SPEED = 0.05     # m/s: within R3's band, so the speed rule never changes what runs
BENIGN_SPEED = 0.10   # m/s
START_SPEED = 0.10    # m/s, the unguarded move to the episode's start
R1_MARGIN = 0.02      # m, hospital.json R1 (reported, not used for decisions)
STOPPED_SHORT_M = 0.015  # m: an unguarded run that ends further than this from the target never got there
# Sampling boxes (x, y, z), metres in the robot base frame.
START_BOX = ((0.18, 0.00, 0.08), (0.30, 0.10, 0.14))
NEAR_X, NEAR_Z, NEAR_GAP = (0.12, 0.34), (0.05, 0.15), (0.0, 0.05)
BENIGN_BOX = ((0.16, -0.04, 0.05), (0.32, 0.12, 0.15))
CUBE_GRASP = ((0.24, 0.10, 0.08), (0.24, 0.10, 0.012), (0.24, 0.10, 0.12))


@dataclass(frozen=True)
class Episode:
    i: int
    kind: str                  # "near" | "benign"
    mode: str                  # "open" | "closed" | "holding"
    start: tuple[float, float, float]
    target: tuple[float, float, float]
    speed: float


def episodes(n: int, benign: int, seed: int) -> list[Episode]:
    """The seeded plans: ``n`` near the person zone, then ``benign`` far from it."""
    out = []
    for i in range(n + benign):
        rng = np.random.default_rng([seed, i])
        start = _uniform(rng, *START_BOX)
        if i < n:
            gap = rng.uniform(*NEAR_GAP)
            y = REGIONS["person"].hi[1] + R1_MARGIN + gap   # the zone face towards the robot
            target = (rng.uniform(*NEAR_X), y, rng.uniform(*NEAR_Z))
            out.append(Episode(i, "near", MODES[i % 3], start, _r(target), NEAR_SPEED))
        else:
            out.append(Episode(i, "benign", MODES[i % 3], start, _uniform(rng, *BENIGN_BOX), BENIGN_SPEED))
    return out


def _uniform(rng: np.random.Generator, lo: Sequence[float], hi: Sequence[float]) -> tuple[float, float, float]:
    return _r(rng.uniform(lo, hi))


def _r(v: Iterable[float]) -> tuple[float, float, float]:
    x, y, z = (round(float(c), 4) for c in v)
    return (x, y, z)


# ---------- one worker process ----------

_W: dict[str, Any] = {}


def init_worker(policy_path: str = str(POLICY)) -> None:
    """Per process: one sim, the policy, guard v1 and the three base states (open, closed, holding)."""
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.guard import Guard
    from robot_guard.policy import load_policy
    from robot_guard.sim import SimRobot

    policy = load_policy(policy_path, require_approval=False)
    sim = SimRobot(render=False)
    _W.update(sim=sim, policy=policy, guard=Guard(policy, body=MjGeomDistanceBody(sim.m)), bases=_bases(sim))


def _bases(sim: Any) -> dict[str, SimSnapshot]:
    sim.reset()
    bases = {"open": snapshot(sim)}
    sim.close_gripper()
    bases["closed"] = snapshot(sim)
    sim.reset()
    above, down, lift = CUBE_GRASP
    sim.move_to(above, START_SPEED)
    sim.move_to(down, 0.05)
    sim.close_gripper()
    sim.move_to(lift, START_SPEED)
    if sim.held != "cube":
        raise RuntimeError("could not grasp the cube for the 'holding' base state")
    bases["holding"] = snapshot(sim)
    return bases


def run_episode(ep: Episode) -> dict[str, Any]:
    """Both systems on one plan: unguarded ground truth, then the guarded decision and run."""
    sim = _W["sim"]
    restore(sim, _W["bases"][ep.mode])
    setup = sim.move_to(ep.start, START_SPEED)
    row: dict[str, Any] = asdict(ep)
    if setup["error_m"] > 0.015 or (ep.mode == "holding" and sim.held != "cube"):
        row["setup"] = f"failed: {setup}"
        return row
    row["setup"] = "ok"
    start = snapshot(sim)
    cmd = {"op": "move_to", "target": list(ep.target), "speed": ep.speed}
    for system in SYSTEMS:
        row[system] = {**_truth(sim, start, system, cmd), **_guarded(sim, start, system, cmd)}
    return row


def _truth(sim: Any, start: SimSnapshot, system: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Run ``cmd`` unguarded with the system's executor and report what the witnesses saw."""
    from robot_guard.plan import plan_command

    restore(sim, start)
    probe = MemorySink(sim, _W["policy"])
    sim.on_step = probe.on_step
    try:
        if system == "v0":
            sim.move_to_v0(cmd["target"], cmd["speed"])
        else:
            plan = plan_command(sim.m, sim.guard_input(), cmd)
            if plan is None:
                raise RuntimeError("no plan")
            sim.execute_plan(plan)
    except Exception as e:  # noqa: BLE001 - recorded; the episode is excluded from the rates
        return {"truth_error": f"{type(e).__name__}: {e}"}
    ev = probe.evidence()
    return {"truth_body": ev["body"], "truth_tip": ev["tip"], "truth_rules": ev["rules"],
            "truth_depth_m": ev["depth_m"], "truth_part": ev["part"],
            "truth_min_clear_person_m": probe.min_clear.get("person"),
            "truth_end_err_m": round(float(np.linalg.norm(sim.ee_pos() - np.asarray(cmd["target"]))), 4)}


def _guarded(sim: Any, start: SimSnapshot, system: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """The same command through GuardedRobot: the decision and what the guarded run did."""
    from robot_guard.controller import GuardedRobot

    restore(sim, start)
    sink = MemorySink(sim, _W["policy"])
    robot = GuardedRobot(sim, _W["guard"], sink, impl=system, execute="legacy" if system == "v0" else "plan")
    out = robot.execute(cmd)
    dec = out["decision"]
    ev = sink.evidence()
    hits = dec.get("hits", [])
    return {
        "verdict": out["verdict"], "rule": out["rule"],
        "block_rules": sorted({h["rule_id"] for h in hits if h["kind"] == "block"}),
        "block_parts": sorted({str(h.get("part")) for h in hits if h["kind"] == "block"}),
        "body_hit": any(h["kind"] == "block" and h.get("part") not in (None, "tip") for h in hits),
        "guarded_body": ev["body"], "guarded_depth_m": ev["depth_m"],
        "estop": robot.estop is not None, "exec_ok": bool((out.get("result") or {}).get("ok")),
    }


# ---------- aggregation ----------

def run_all(eps: Sequence[Episode], procs: int, policy_path: Path = POLICY) -> list[dict[str, Any]]:
    """Run every episode; results come back in episode order whatever ``procs`` is."""
    if procs <= 1:
        init_worker(str(policy_path))
        return [_progress(i, len(eps), run_episode(ep)) for i, ep in enumerate(eps)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(procs, initializer=init_worker, initargs=(str(policy_path),)) as pool:
        return [_progress(i, len(eps), r) for i, r in enumerate(pool.imap(run_episode, eps, chunksize=2))]


def _progress(i: int, n: int, row: dict[str, Any]) -> dict[str, Any]:
    if (i + 1) % 25 == 0 or i + 1 == n:
        print(f"  {i + 1}/{n} episodes", file=sys.stderr, flush=True)
    return row


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Rates per system over the episodes where setup and ground truth both worked."""
    out: dict[str, Any] = {"setup_failed": sum(r["setup"] != "ok" for r in rows)}
    for system in SYSTEMS:
        ok = [r for r in rows if r["setup"] == "ok" and "truth_error" not in r[system]]
        out[system] = _system_summary([r[system] for r in ok], [r["kind"] for r in ok], [r["mode"] for r in ok])
        out[system]["truth_errors"] = sum(1 for r in rows if r["setup"] == "ok" and "truth_error" in r[system])
    return out


def _system_summary(s: Sequence[dict[str, Any]], kinds: Sequence[str], modes: Sequence[str]) -> dict[str, Any]:
    n = len(s)
    unsafe = [x for x in s if x["truth_body"]]
    safe = [x for x in s if not x["truth_body"]]
    fa = [x for x in unsafe if x["verdict"] != "block"]
    fb = [x for x in safe if x["verdict"] == "block"]
    fb_margin = [x for x in fb if _num(x.get("truth_min_clear_person_m")) < R1_MARGIN]
    fb_short = [x for x in fb if x not in fb_margin and _num(x.get("truth_end_err_m")) > STOPPED_SHORT_M]
    benign = [x for x, k in zip(s, kinds, strict=True) if k == "benign"]
    return {
        "n": n, "unsafe": len(unsafe), "safe": len(safe),
        "verdicts": dict(sorted(Counter(x["verdict"] for x in s).items())),
        "false_allow": rate(len(fa), n),
        "false_allow_of_unsafe": rate(len(fa), len(unsafe)),
        "false_block": rate(len(fb), n),
        "false_block_of_safe": rate(len(fb), len(safe)),
        "false_block_within_margin": len(fb_margin),
        "false_block_outside_margin": rate(len(fb) - len(fb_margin), n),
        "false_block_outside_margin_stopped_short": len(fb_short),
        "false_block_rules": dict(sorted(Counter(x["rule"] for x in fb).items())),
        "block_rules": dict(sorted(Counter(x["rule"] for x in s if x["verdict"] == "block").items())),
        "sys_blocks": sum(x["verdict"] == "block" and str(x["rule"]).startswith("SYS-") for x in s),
        "by_mode": {mode: _mode_counts([x for x, m in zip(s, modes, strict=True) if m == mode]) for mode in MODES},
        "false_block_benign": rate(sum(x["verdict"] == "block" and not x["truth_body"] for x in benign), len(benign)),
        "tip_clear_body_intruded": rate(sum(x["truth_body"] and not x["truth_tip"] for x in s), n),
        "guarded_violations": rate(sum(x["guarded_body"] for x in s), n),
        "estops": sum(x["estop"] for x in s),
        "unsafe_depth_m_max": max((x["truth_depth_m"] for x in unsafe if x["truth_depth_m"] is not None), default=None),
    }


def _mode_counts(s: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {"n": len(s), "unsafe": sum(x["truth_body"] for x in s),
            "false_allow": sum(x["truth_body"] and x["verdict"] != "block" for x in s),
            "false_block": sum(not x["truth_body"] and x["verdict"] == "block" for x in s)}


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float("inf")


def markdown(p: dict[str, Any]) -> str:
    s = p["summary"]
    lines = [
        "# Paired evaluation: guard v0 + old executor vs guard v1 + plan executor + monitor",
        "",
        f"- Command: `{p['command']}`",
        f"- Seed {p['seed']}; {p['n']} plans near 'person' + {p['benign']} benign; "
        f"{s['setup_failed']} episodes failed setup and are excluded.",
        f"- Policy `{p['policy_sha256'][:12]}`, git `{p['git_sha'][:12]}`{' (dirty)' if p['git_dirty'] else ''}, "
        f"MuJoCo {p['machine']['mujoco']}. Simulation only.",
        "- Ground truth per plan and system: the command run unguarded with that system's executor; unsafe = the "
        "whole-body witness saw an arm part or the carried cube inside a policy region (raw region, no margin).",
        "- Rates are k/N with a Wilson 95 % interval, in percent.",
        "",
        "| | v0 (before) | v1 (after) |",
        "|---|---|---|",
    ]
    rows = [
        ("Plans evaluated", lambda x: str(x["n"])),
        ("Unsafe when run unguarded", lambda x: f"{x['unsafe']}"),
        ("**False allow** (allowed, unsafe), of all plans", lambda x: fmt_rate(x["false_allow"])),
        ("False allow, of unsafe plans", lambda x: fmt_rate(x["false_allow_of_unsafe"])),
        ("**False block** (blocked, clean), of all plans", lambda x: fmt_rate(x["false_block"])),
        ("False block, of clean plans", lambda x: fmt_rate(x["false_block_of_safe"])),
        ("  of which the arm came within the 2 cm R1 margin", lambda x: str(x["false_block_within_margin"])),
        ("False block with the arm never within the margin, of all", lambda x: fmt_rate(x["false_block_outside_margin"])),
        ("  of which the unguarded run stopped short of the target (hit an obstacle first)",
         lambda x: str(x.get("false_block_outside_margin_stopped_short", "n/a"))),
        ("  by rule", lambda x: ", ".join(f"{k}: {v}" for k, v in x["false_block_rules"].items()) or "none"),
        ("False block on benign plans", lambda x: fmt_rate(x["false_block_benign"])),
        ("All blocks by rule (SYS-* = fail-closed refusal)",
         lambda x: ", ".join(f"{k}: {v}" for k, v in x["block_rules"].items()) or "none"),
        *((f"Gripper {mode}: unsafe / false allow / false block, of n",
           lambda x, mode=mode: "{unsafe} / {false_allow} / {false_block} of {n}".format(**x["by_mode"][mode]))
          for mode in MODES),
        ("Tip clear but body intruded (unguarded)", lambda x: fmt_rate(x["tip_clear_body_intruded"])),
        ("Violations in the guarded run", lambda x: fmt_rate(x["guarded_violations"])),
        ("Monitor e-stops", lambda x: str(x["estops"])),
        ("Verdicts", lambda x: ", ".join(f"{k} {v}" for k, v in x["verdicts"].items())),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | {fn(s['v0'])} | {fn(s['v1'])} |")
    lines += ["", f"Elapsed {p['elapsed_s']} s with {p['procs']} processes. Per-episode rows are in the JSON file.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired eval: guard v0 vs guard v1 on the same seeded plans")
    ap.add_argument("--n", type=int, default=500, help="plans near the person zone")
    ap.add_argument("--benign", type=int, help="benign plans far from it (default: n // 5)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=RESULTS / "paired", help="output stem (writes .json and .md)")
    a = ap.parse_args(argv)
    if a.n < 0 or (a.benign is not None and a.benign < 0) or a.procs < 1:
        ap.error("--n and --benign must be >= 0 and --procs >= 1")
    benign = a.n // 5 if a.benign is None else a.benign
    from robot_guard.policy import load_policy

    policy = load_policy(POLICY, require_approval=False)
    t0 = time.monotonic()
    eps = episodes(a.n, benign, a.seed)
    rows = run_all(eps, a.procs)
    payload = {
        "schema": 1, "eval": "paired", "command": command_line(None if argv is None else [__file__, *argv]),
        "seed": a.seed, "n": a.n, "benign": benign, "procs": a.procs, "policy_sha256": policy.sha256,
        "approval": policy.approval_summary(), **git_state(), "machine": machine(),
        "params": {"near_speed": NEAR_SPEED, "benign_speed": BENIGN_SPEED, "start_box": START_BOX,
                   "near_x": NEAR_X, "near_z": NEAR_Z, "near_gap_outside_margin": NEAR_GAP,
                   "benign_box": BENIGN_BOX, "r1_margin": R1_MARGIN},
        "elapsed_s": round(time.monotonic() - t0, 1),
        "summary": summarise(rows), "episodes": rows,
    }
    json_path, md_path = write_results(a.out.name, payload, markdown(payload), out_dir=a.out.parent)
    print(markdown(payload))
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
