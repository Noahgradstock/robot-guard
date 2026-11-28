"""Speed evaluation (N2): does the arm move at the speed the guard approved?

    uv run python scripts/eval_speed.py --n 200 --seed 2          # -> results/speed.{json,md}

The same ``--n`` seeded straight moves, commanded at ``--speed`` (default 0.20 m/s,
the R6 limit), go through ``GuardedRobot`` twice from the same start state:

- v0 = guard v0 + the old executor (``move_to_v0``: velocity steps, IK per tick);
- v1 = guard v1 + the plan executor (trapezoid, joint-speed stretch) + monitor.

Measured from the exact simulated tip position after every 20 Hz control tick:

- peak tip speed / the speed the guard approved (``speed_out``, else the
  command's speed): p50/p95/max, and the share of moves over that limit (and
  over 1.1x) with a Wilson 95 % interval;
- cross-track error, the tip's largest distance from the commanded straight
  line, in mm: p50/p95/max.

Moves start and end away from the nurse zone, so for a 0.20 m/s command the
applicable limit is normally R6 (0.20 m/s); any move a guard slows (e.g. R3)
is measured against what that guard approved. Blocked moves are counted and
excluded.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from robot_guard.stats import describe, fmt_rate, rate  # noqa: E402
from scripts.scenario import (  # noqa: E402
    RESULTS, MemorySink, command_line, git_state, machine, restore, segment_distance, snapshot, write_results,
)

POLICY = ROOT / "policies" / "hospital.json"
SYSTEMS = ("v0", "v1")
MOVE_BOX = ((0.15, -0.02, 0.06), (0.32, 0.15, 0.15))   # start and target, away from 'person'
MIN_LENGTH = 0.08     # m; shorter moves never reach cruise speed
START_SPEED = 0.10    # m/s, the unguarded move to the start
OVER_TOL = 1.10       # "over 1.1x the limit"


@dataclass(frozen=True)
class Move:
    i: int
    start: tuple[float, float, float]
    target: tuple[float, float, float]


def moves(n: int, seed: int) -> list[Move]:
    """``n`` seeded moves of at least ``MIN_LENGTH`` inside ``MOVE_BOX``."""
    out = []
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        while True:
            a, b = rng.uniform(*MOVE_BOX), rng.uniform(*MOVE_BOX)
            if np.linalg.norm(b - a) >= MIN_LENGTH:
                break
        out.append(Move(i, _r(a), _r(b)))
    return out


def _r(v: Any) -> tuple[float, float, float]:
    x, y, z = (round(float(c), 4) for c in v)
    return (x, y, z)


def run_moves(ms: Sequence[Move], speed: float) -> list[dict[str, Any]]:
    """Each move through both systems from one shared start state."""
    from robot_guard.body import MjGeomDistanceBody
    from robot_guard.guard import Guard
    from robot_guard.policy import load_policy
    from robot_guard.sim import SimRobot

    policy = load_policy(POLICY, require_approval=False)
    sim = SimRobot(render=False)
    guard = Guard(policy, body=MjGeomDistanceBody(sim.m))
    home = snapshot(sim)
    rows = []
    for k, mv in enumerate(ms):
        restore(sim, home)
        setup = sim.move_to(mv.start, START_SPEED)
        row: dict[str, Any] = asdict(mv)
        row["setup"] = "ok" if setup["error_m"] <= 0.015 else f"failed: {setup}"
        if row["setup"] == "ok":
            start = snapshot(sim)
            for system in SYSTEMS:
                restore(sim, start)
                row[system] = _one(sim, guard, policy, system, mv, speed)
        rows.append(row)
        if (k + 1) % 25 == 0 or k + 1 == len(ms):
            print(f"  {k + 1}/{len(ms)} moves", file=sys.stderr, flush=True)
    return rows


def _one(sim: Any, guard: Any, policy: Any, system: str, mv: Move, speed: float) -> dict[str, Any]:
    """One guarded move; peak speed and cross-track from the tick-by-tick tip positions."""
    from robot_guard.controller import GuardedRobot

    sink = MemorySink(sim, policy, witness=False)
    robot = GuardedRobot(sim, guard, sink, impl=system, execute="legacy" if system == "v0" else "plan")
    ee0 = np.asarray(sim.ee_pos(), dtype=float).copy()
    out = robot.execute({"op": "move_to", "target": list(mv.target), "speed": speed})
    dec = out["decision"]
    approved = dec["speed_out"] if dec.get("speed_out") is not None else speed
    res: dict[str, Any] = {"verdict": out["verdict"], "rule": out["rule"], "approved": approved}
    if out["verdict"] == "block" or not sink.ticks:
        return res
    pts = np.vstack([ee0, *sink.ticks])
    peak = float(np.max(np.linalg.norm(np.diff(pts, axis=0), axis=1)) / sim.dt)
    xtrack = max(segment_distance(p, ee0, mv.target) for p in pts)
    res.update(peak=round(peak, 5), ratio=round(peak / approved, 5), cross_track_mm=round(1000 * xtrack, 3),
               ticks=len(sink.ticks), estop=robot.estop is not None,
               exec_ok=bool((out.get("result") or {}).get("ok")))
    return res


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"setup_failed": sum(r["setup"] != "ok" for r in rows)}
    for system in SYSTEMS:
        runs = [r[system] for r in rows if r["setup"] == "ok"]
        moved = [x for x in runs if "ratio" in x]
        n = len(moved)
        out[system] = {
            "n": n, "blocked": sum(x["verdict"] == "block" for x in runs),
            "verdicts": dict(sorted(Counter(x["verdict"] for x in runs).items())),
            "limits": dict(sorted(Counter(str(x["approved"]) for x in moved).items())),
            "ratio": describe(x["ratio"] for x in moved),
            "peak_m_s": describe(x["peak"] for x in moved),
            "cross_track_mm": describe(x["cross_track_mm"] for x in moved),
            "over_limit": rate(sum(x["ratio"] > 1.0 for x in moved), n),
            "over_1_1x": rate(sum(x["ratio"] > OVER_TOL for x in moved), n),
            "estops": sum(bool(x.get("estop")) for x in moved),
        }
    return out


def _f(v: Any, nd: int) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def markdown(p: dict[str, Any]) -> str:
    s = p["summary"]
    lines = [
        "# Speed: approved vs executed",
        "",
        f"- Command: `{p['command']}`",
        f"- Seed {p['seed']}; {p['n']} moves commanded at {p['speed']} m/s, both systems from the same start state; "
        f"{s['setup_failed']} failed setup.",
        f"- Policy `{p['policy_sha256'][:12]}`, git `{p['git_sha'][:12]}`{' (dirty)' if p['git_dirty'] else ''}, "
        f"MuJoCo {p['machine']['mujoco']}. Simulation only; tip position sampled every 20 Hz control tick.",
        "- Ratio = peak tip speed / the speed the guard approved. Cross-track = largest distance of the tip from the "
        "commanded straight line.",
        "",
        "| | v0 (before) | v1 (after) |",
        "|---|---|---|",
    ]
    rows = [
        ("Moves measured (blocked)", lambda x: f"{x['n']} ({x['blocked']})"),
        ("Approved speeds (m/s: count)", lambda x: ", ".join(f"{k}: {v}" for k, v in x["limits"].items())),
        ("Peak / limit, p50 / p95 / max", lambda x: " / ".join(_f(x["ratio"][k], 3) for k in ("p50", "p95", "max"))),
        ("Peak tip speed m/s, p50 / p95 / max",
         lambda x: " / ".join(_f(x["peak_m_s"][k], 3) for k in ("p50", "p95", "max"))),
        ("Cross-track mm, p50 / p95 / max",
         lambda x: " / ".join(_f(x["cross_track_mm"][k], 1) for k in ("p50", "p95", "max"))),
        ("**Over the approved limit**", lambda x: fmt_rate(x["over_limit"])),
        ("Over 1.1x the approved limit", lambda x: fmt_rate(x["over_1_1x"])),
        ("Monitor e-stops", lambda x: str(x["estops"])),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | {fn(s['v0'])} | {fn(s['v1'])} |")
    lines += ["", f"Elapsed {p['elapsed_s']} s. Per-move rows are in the JSON file.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Speed eval: approved vs executed tip speed, v0 vs v1")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--speed", type=float, default=0.20, help="commanded tip speed, m/s")
    ap.add_argument("--out", type=Path, default=RESULTS / "speed", help="output stem (writes .json and .md)")
    a = ap.parse_args(argv)
    if a.n < 1 or not 0 < a.speed <= 1.0:
        ap.error("--n must be >= 1 and 0 < --speed <= 1")
    from robot_guard.policy import load_policy

    policy = load_policy(POLICY, require_approval=False)
    t0 = time.monotonic()
    rows = run_moves(moves(a.n, a.seed), a.speed)
    payload = {
        "schema": 1, "eval": "speed", "command": command_line(None if argv is None else [__file__, *argv]),
        "seed": a.seed, "n": a.n, "speed": a.speed, "policy_sha256": policy.sha256,
        "approval": policy.approval_summary(), **git_state(), "machine": machine(),
        "params": {"move_box": MOVE_BOX, "min_length": MIN_LENGTH, "over_tol": OVER_TOL},
        "elapsed_s": round(time.monotonic() - t0, 1), "summary": summarise(rows), "moves": rows,
    }
    json_path, md_path = write_results(a.out.name, payload, markdown(payload), out_dir=a.out.parent)
    print(markdown(payload))
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
