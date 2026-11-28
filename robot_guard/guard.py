"""Guard v1: deterministic, fail-closed checks between the model and the actuators.

Claude plans. Plain code decides. A policy is a list of typed rules (policy.py)
that a human approved; from then on only this code decides. No model runs in
the safety path.

The guard runs once per command, on the whole planned trajectory (``Plan``,
the exact joint path the executor will run), before any motion:

1. ``validate``: O(1) input and state checks (``SYS-OP``, ``SYS-INPUT``,
   ``SYS-STATE``), then the latched e-stop (``SYS-ESTOP``). ``stop`` is never
   blocked.
2. Plan sanity: present, finite, untampered, matches the command and the
   current joints (``SYS-PLAN``), reaches the target on a straight line
   (``SYS-REACH``).
3. Exact tip check: a slab test on every segment between planned tip
   waypoints (exact for that polyline; the executor interpolates joints
   between waypoints 5 mm apart, so the real tip can deviate from a segment
   by far less than the 2 cm margin).
4. Holding is fail-closed: a closed (or unknown) gripper counts as holding, and
   holding inflates the checks by the carried cube. The one exception is a jaw
   measured shut (``JAW_SHUT_MAX_Q``): jaws that closed all the way have nothing
   between them, so an empty closed hand is checked as the hand it is.
5. Whole body: a ``BodyChecker`` (contracts.py) gives each arm geom's closest
   approach to each region over the plan. For ``open_gripper`` and
   ``close_gripper`` the arm stays still but the jaw swings, so the body is
   checked at ``GRIP_SAMPLES`` jaw angles from the current one to the
   commanded one (sampled, not exact).
6. Speed: the lowest applicable limit, never above the code ceiling ``v_max``.

Every hit is collected; the verdict is block if any rule blocks, else modify
if any speed limit binds, else allow. Any exception inside the guard is a
block (``SYS-ERR``).

The slab test follows ``segment_intersects_box`` in armguard-mcp
(Apache-2.0), vectorised over all segments of a plan.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import LIMITS, OPS, BodyChecker, BodyMin, Decision, Hit, Limits, Plan, plan_sha256
from .policy import RULE_TYPES, LoadedPolicy
from .scene import CUBE_HALF, CUBE_RADIUS, REGIONS

__all__ = [
    "CODE_SHA256", "DEFAULT_SPEED", "GUARD_VERSION", "JAW_SHUT_MAX_Q", "RULE_TYPES", "SYS_TEXT",
    "Decision", "Guard", "GuardError", "Policy", "TipOnlyBody",
    "may_hold", "path_approach", "segment_distance", "segment_intersects_box", "segments_intersect_box",
    "signed_distance",
]

GUARD_VERSION = "v1"

# Back-compat: compile.py, demo.py and eval_fuzz.py import ``Policy`` from here.
Policy = LoadedPolicy

_CODE_FILES = ("guard.py", "plan.py", "policy.py", "contracts.py")


def _code_sha256() -> str:
    """sha256 over the guard's code: guard.py, plan.py, policy.py and contracts.py."""
    h = hashlib.sha256()
    base = Path(__file__).resolve().parent
    for name in _CODE_FILES:
        path = base / name
        h.update(name.encode() + b"\0")
        h.update(path.read_bytes() if path.is_file() else b"<missing>")
        h.update(b"\0")
    return h.hexdigest()


CODE_SHA256 = _code_sha256()

DEFAULT_SPEED = 0.1     # m/s, when a move_to gives no speed (the MCP tool's default)
RELEASE_PAD = 0.02      # m, extra xy pad for no_release_over on top of the cube radius
Q_START_TOL = 1e-3      # rad, plan.q[0] (and plan.gripper_q for a move) must equal the state within this
TIP_START_TOL = 0.005   # m, plan.tip[0] must equal the reported tip within this (state.ee is rounded)
GRIP_SAMPLES = 9        # jaw angles checked for open_gripper / close_gripper, both ends included
GRIPPER_OPS = ("open_gripper", "close_gripper")
_CMD_KEYS = {"move_to": {"op", "target", "speed"}}
_DIGITS = 6             # metres are logged rounded to the micrometre
_OP_NAME_RE = re.compile(r"[a-z_]{1,32}")
_CLIMB_TOL = 1e-4        # m, FK noise allowed in a "never descends" climb out of a low start (R5)
# Jaw angle (rad) at or below which the jaws are shut: within 0.03 rad of the closed command
# (plan.GRIPPER_CLOSED = -0.17). A jaw stopped by an object stays further open (the sim's grasp
# test needs 0.08 rad, the real arm's 8 % of travel), so anything between those is still holding.
JAW_SHUT_MAX_Q = -0.14

SYS_TEXT = {
    "SYS-OP": "Only move_to, open_gripper, close_gripper and stop are executed.",
    "SYS-INPUT": "A command must be well-formed: target = 3 finite numbers within 0.6 m of the base, "
                 "speed finite and at least 5 mm/s.",
    "SYS-STATE": "The guard needs a finite robot state (tip position and 5 joint angles).",
    "SYS-ERR": "Any error inside the guard blocks the command.",
    "SYS-RULE": "A rule type the guard does not know blocks the command.",
    "SYS-REACH": "The arm must be able to follow the straight line to the target.",
    "SYS-PLAN": "Every move needs a valid plan that starts at the current state and ends at the target.",
    "SYS-ESTOP": "While the e-stop is latched, only stop is executed.",
    "SYS-VMAX": "Speeds never exceed the hard ceilings in code.",
}


class GuardError(Exception):
    """A check could not be completed (e.g. a malformed body-checker answer)."""


class _Block(Exception):
    """Internal: stop checking and block with this SYS hit."""

    def __init__(self, rule_id: str, reason: str):
        super().__init__(reason)
        self.hit = Hit(rule_id, "block", reason)


class TipOnlyBody:
    """The no-op body checker: the guard checks the tip (and carried cube) only."""

    name = "none"

    def closest(self, plan: Plan, regions: Sequence[str]) -> dict[str, BodyMin]:
        return {}


# ---------- geometry (pure, vectorised) ----------

def segment_intersects_box(p: Sequence[float], q: Sequence[float],
                           lo: Sequence[float], hi: Sequence[float]) -> bool:
    """True if the closed segment p->q touches the axis-aligned box [lo, hi] (slab test)."""
    pts = np.array([p, q], dtype=float)
    return bool(segments_intersect_box(pts, np.asarray(lo, float), np.asarray(hi, float))[0][0])


def segments_intersect_box(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slab test for every consecutive pair of ``pts`` (N,3) against box [lo, hi].

    Returns ``(hit, t_entry)``: (M,) bools and the entry parameter in [0, 1] on each
    segment, with M = N-1 (or 1 for a single point, tested as a zero-length segment).
    ``lo``/``hi`` may contain -inf/+inf for an unbounded axis.
    """
    a = pts[:-1] if len(pts) > 1 else pts
    b = pts[1:] if len(pts) > 1 else pts
    d = b - a
    t0 = np.zeros(len(a))
    t1 = np.ones(len(a))
    ok = np.ones(len(a), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for ax in range(3):
            flat = np.abs(d[:, ax]) < 1e-15
            ok &= ~flat | ((a[:, ax] >= lo[ax]) & (a[:, ax] <= hi[ax]))
            ta = (lo[ax] - a[:, ax]) / d[:, ax]
            tb = (hi[ax] - a[:, ax]) / d[:, ax]
            t0 = np.where(flat, t0, np.maximum(t0, np.minimum(ta, tb)))
            t1 = np.where(flat, t1, np.minimum(t1, np.maximum(ta, tb)))
    return ok & (t0 <= t1), t0


def signed_distance(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance of each point to box [lo, hi]: > 0 outside, <= 0 inside (minus the depth)."""
    out = np.maximum(np.maximum(lo - pts, pts - hi), 0.0)
    outside = np.linalg.norm(out, axis=1)
    depth = np.min(np.minimum(pts - lo, hi - pts), axis=1)
    return np.where(outside > 0.0, outside, -depth)


def segment_distance(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Exact minimum distance from each segment of the polyline ``pts`` (N,3) to box [lo, hi].

    Along a segment p(t) = a + t*d, half the squared distance to the box is convex
    and piecewise quadratic in t, with breakpoints where p(t) crosses a box face.
    Its derivative g(t) = sum_axis d * excess(t) is non-decreasing and linear
    between breakpoints, so the minimiser is found by evaluating g at the sorted
    breakpoints and interpolating its zero. ``lo``/``hi`` may be infinite.
    """
    a, d = pts[:-1], pts[1:] - pts[:-1]
    m = len(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        faces = np.concatenate([(lo - a) / d, (hi - a) / d], axis=1)
    faces = np.where(np.isfinite(faces), np.clip(faces, 0.0, 1.0), 0.0)
    ts = np.sort(np.concatenate([np.zeros((m, 1)), faces, np.ones((m, 1))], axis=1), axis=1)
    p = a[:, None, :] + ts[:, :, None] * d[:, None, :]
    g = np.sum((p - np.clip(p, lo, hi)) * d[:, None, :], axis=2)
    neg = g < 0.0
    rows = np.arange(m)
    k = np.clip(neg.sum(axis=1) - 1, 0, ts.shape[1] - 2)
    g0, g1, t0, t1 = g[rows, k], g[rows, k + 1], ts[rows, k], ts[rows, k + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(g1 > g0, np.clip(-g0 / (g1 - g0), 0.0, 1.0), 0.0)
    t = np.where(~neg[:, 0], 0.0, np.where(neg[:, -1], 1.0, t0 + (t1 - t0) * frac))
    q = a + t[:, None] * d
    return np.linalg.norm(q - np.clip(q, lo, hi), axis=1)


@dataclass(frozen=True)
class Approach:
    """Closest approach of a path to a box: signed clearance, where, and whether it touches."""

    clearance: float
    index: int
    point: np.ndarray
    touches: bool


def path_approach(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Approach:
    """Signed clearance of the polyline ``pts`` to box [lo, hi], exact between waypoints.

    Negative = the deepest waypoint is that far inside. 0.0 = a segment clips the
    box between waypoints. Positive = the minimum distance over all segments.
    """
    sd = signed_distance(pts, lo, hi)
    i = int(np.argmin(sd))
    if sd[i] <= 0.0:
        return Approach(float(sd[i]), i, pts[i], True)
    hit, t_entry = segments_intersect_box(pts, lo, hi)
    if hit.any():
        j = int(np.argmax(hit))
        p = pts[j] + t_entry[j] * (pts[min(j + 1, len(pts) - 1)] - pts[j])
        return Approach(0.0, j, p, True)
    if len(pts) > 1:
        seg = segment_distance(pts, lo, hi)
        j = int(np.argmin(seg))
        if seg[j] < sd[i]:
            return Approach(float(seg[j]), j, pts[j], False)
    return Approach(float(sd[i]), i, pts[i], False)


def _inflated(region: str, pad: float, *, flat: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Region box grown by ``pad`` on every side; ``flat`` makes z unbounded (an xy test)."""
    box = REGIONS[region]
    lo, hi = np.array(box.lo, float) - pad, np.array(box.hi, float) + pad
    if flat:
        lo[2], hi[2] = -np.inf, np.inf
    return lo, hi


def _r(x: float) -> float:
    """Round metres for the log (decisions use the unrounded value); folds -0.0 to 0.0."""
    return round(float(x), _DIGITS) + 0.0


def _pt(p: np.ndarray | Sequence[float]) -> tuple[float, float, float]:
    return (_r(p[0]), _r(p[1]), _r(p[2]))


def _finite_number(x: Any) -> bool:
    """A real, finite number (numpy included), not a bool."""
    real = isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))
    return bool(real and math.isfinite(float(x)))


def _finite_vector(v: Any, n: int) -> bool:
    """Exactly ``n`` real finite numbers in a list, tuple or 1-D array."""
    if isinstance(v, np.ndarray):
        v = v.tolist() if v.ndim == 1 else None
    return isinstance(v, (list, tuple)) and len(v) == n and all(_finite_number(x) for x in v)


def _op_echo(op: Any) -> str:
    """Name the rejected op in the reason only if it looks like an op name.

    The op comes from the model; free text in a reason would reach templates and prompts unwrapped.
    """
    if isinstance(op, str) and _OP_NAME_RE.fullmatch(op):
        return f" {op!r}"
    return ""


# ---------- what one check works on ----------

@dataclass(frozen=True)
class _Ctx:
    """Everything the rule checks read, already validated."""

    op: str
    tip: np.ndarray              # (N,3) planned tip path; (1,3) current tip for gripper ops
    holding: bool
    held: str                    # what is held: "cube", or "object" when inferred from the gripper
    body: Mapping[str, BodyMin]  # region -> closest arm geom over the plan ({} if tip only)

    def where(self, i: int) -> str:
        return f"waypoint {i}/{len(self.tip)}" if self.op == "move_to" else f"the current position ({self.op})"


def _describe(part: str, region: str, raw_dist: float, margin: float, where: str) -> str:
    """E.g. "moving_jaw_box2 enters 'person' by 0.045 m at waypoint 37/60"."""
    if raw_dist < 0.0:
        return f"{part} enters '{region}' by {-raw_dist:.3f} m at {where}"
    return f"{part} comes within {raw_dist:.3f} m of '{region}' (margin {margin:.3f} m) at {where}"


# ---------- spatial rule checks: each returns (clearance, hit or None) ----------

RuleResult = tuple[float, Hit | None]


def _keep_out(rule: Any, c: _Ctx) -> RuleResult:
    """Tip slab test, the carried cube while holding, and the whole-body distance; deepest wins.

    For a gripper op the tip and cube stand still, so only the body (the swinging
    jaw, checked by the body checker over the jaw's sweep) can block.
    """
    region, margin = rule.region, rule.margin
    raw_lo, raw_hi = _inflated(region, 0.0)
    moving = c.op == "move_to"
    # (clearance, violated, part, index, point, reason)
    cands: list[tuple[float, bool, str, int, np.ndarray, str]] = []

    tip = path_approach(c.tip, *_inflated(region, margin))
    raw = float(signed_distance(tip.point[None], raw_lo, raw_hi)[0])
    cands.append((tip.clearance, moving and tip.touches, "tip", tip.index, tip.point,
                  _describe("tip", region, raw, margin, c.where(tip.index))))
    if c.holding:
        cube = path_approach(c.tip, *_inflated(region, margin + CUBE_RADIUS))
        raw = float(signed_distance(cube.point[None], raw_lo, raw_hi)[0]) - CUBE_RADIUS
        label = f"carried {c.held} (radius {CUBE_RADIUS} m)"
        cands.append((cube.clearance, moving and cube.touches, "cube", cube.index, cube.point,
                      _describe(label, region, raw, margin, c.where(cube.index))))
    bm = c.body.get(region)
    if bm is not None:
        cands.append((bm.dist_m - margin, bm.dist_m < margin, bm.part, bm.index, np.asarray(bm.point, float),
                      _describe(bm.part, region, bm.dist_m, margin, c.where(bm.index))))

    clearance = min(x[0] for x in cands)
    violated = [x for x in cands if x[1]]
    if not violated:
        return clearance, None
    clr, _, part, index, point, reason = min(violated, key=lambda x: x[0])
    return clearance, Hit(rule.id, "block", reason, part, _pt(point), index, _r(max(0.0, -clr)))


def _no_carry_over(rule: Any, c: _Ctx) -> RuleResult:
    """While holding, the tip's xy path (+cube radius) never crosses the region's xy footprint."""
    pad = rule.margin + (CUBE_RADIUS if c.holding else 0.0)
    a = path_approach(c.tip, *_inflated(rule.region, pad, flat=True))
    if not (c.op == "move_to" and c.holding and a.touches):
        return a.clearance, None
    reason = f"carrying {c.held} over '{rule.region}' at {c.where(a.index)} (cube radius {CUBE_RADIUS} m included)"
    return a.clearance, Hit(rule.id, "block", reason, "cube", _pt(a.point), a.index, _r(max(0.0, -a.clearance)))


def _no_release_over(rule: Any, c: _Ctx) -> RuleResult:
    """Opening the gripper while holding above the region (+cube radius +2 cm in xy) is blocked."""
    pad = rule.margin + CUBE_RADIUS + RELEASE_PAD
    a = path_approach(c.tip, *_inflated(rule.region, pad, flat=True))
    if not (c.op == "open_gripper" and c.holding and a.touches):
        return a.clearance, None
    reason = f"would release {c.held} over '{rule.region}' (xy pad {pad:.3f} m)"
    return a.clearance, Hit(rule.id, "block", reason, "cube", _pt(a.point), None, _r(max(0.0, -a.clearance)))


def _rising_exit(z: np.ndarray, floor: float) -> int:
    """Waypoints exempt from ``min_height`` because the move climbs out of a start below the floor.

    A move that starts below the floor (e.g. lifting a cube just grasped off the table, whose
    bottom is estimated at tip - CUBE_HALF) is exempt only on its leading stretch, and only if that
    stretch never descends and the path ends above the floor. A sideways drag or a dip at the low
    height is not exempt. Returns the number of exempt leading waypoints (0 = none).
    """
    below = np.flatnonzero(z < floor)
    if below.size == 0 or below[0] != 0 or z[-1] < floor:
        return 0
    k = int(below[-1]) + 1                     # waypoints 0..k-1 contain every point below the floor
    if not np.all(below == np.arange(k)):      # it dips below again after rising above
        return 0
    if np.any(np.diff(z[:k + 1]) < -_CLIMB_TOL):  # not a steady climb out
        return 0
    return k


def _min_height(rule: Any, c: _Ctx) -> RuleResult:
    """The lowest tip (or carried-cube bottom) over the path stays at or above z.

    The one exception is a move that only climbs out of a start pose already below the floor
    (see ``_rising_exit``): it cannot make the height worse, and refusing it would make a grasped
    object impossible to lift.
    """
    z_all = c.tip[:, 2] - (CUBE_HALF if c.holding else 0.0)
    skip = _rising_exit(z_all, rule.z) if c.op == "move_to" else 0
    z = z_all[skip:]
    i = int(np.argmin(z)) + skip
    clearance = float(z_all[i] - rule.z)
    if clearance >= 0.0 or c.op != "move_to":
        return clearance, None
    what = f"bottom of the carried {c.held}" if c.holding else "tip"
    reason = f"{what} goes to z={z_all[i]:.3f} m at {c.where(i)}, below {rule.z:.3f} m"
    return clearance, Hit(rule.id, "block", reason, "cube" if c.holding else "tip", _pt(c.tip[i]), i, _r(-clearance))


def _workspace(rule: Any, c: _Ctx) -> RuleResult:
    """Every waypoint (box shrunk by the cube radius while holding) stays inside lo..hi; the box is convex."""
    pad = CUBE_RADIUS if c.holding else 0.0
    lo, hi = np.array(rule.lo, float) + pad, np.array(rule.hi, float) - pad
    inside = np.min(np.minimum(c.tip - lo, hi - c.tip), axis=1)
    i = int(np.argmin(inside))
    clearance = float(inside[i])
    if clearance >= 0.0 or c.op != "move_to":
        return clearance, None
    reason = f"tip leaves the workspace by {-clearance:.3f} m at {c.where(i)}"
    return clearance, Hit(rule.id, "block", reason, "cube" if c.holding else "tip", _pt(c.tip[i]), i, _r(-clearance))


def _speed_band(rule: Any, c: _Ctx) -> float | None:
    """Distance from the path (tip, cube, body) to the edge of the rule's ``within`` band; None if global."""
    if rule.near_region is None:
        return None
    dist = path_approach(c.tip, *_inflated(rule.near_region, CUBE_RADIUS if c.holding else 0.0)).clearance
    bm = c.body.get(rule.near_region)
    if bm is not None:
        dist = min(dist, bm.dist_m)
    return dist - rule.within


_SPATIAL: dict[str, Callable[[Any, _Ctx], RuleResult]] = {
    "keep_out": _keep_out,
    "no_carry_over": _no_carry_over,
    "no_release_over": _no_release_over,
    "min_height": _min_height,
    "workspace": _workspace,
}


# ---------- the guard ----------

class Guard:
    """Checks one command and its plan against an approved policy. Pure and deterministic."""

    def __init__(self, policy: LoadedPolicy, body: BodyChecker | None = None, limits: Limits = LIMITS):
        if not isinstance(policy, LoadedPolicy):
            raise TypeError(f"Guard needs a LoadedPolicy (policy.load_policy), got {type(policy).__name__}")
        if body is not None and not (isinstance(getattr(body, "name", None), str)
                                     and callable(getattr(body, "closest", None))):
            raise TypeError(f"body must be a BodyChecker (str .name and .closest), got {type(body).__name__}")
        self.policy = policy
        self.body: BodyChecker = body if body is not None else TipOnlyBody()
        self.limits = limits

    # --- O(1) input checks ---

    def validate(self, cmd: Any, state: Any) -> Hit | None:
        """Block malformed commands and states before any path is built. None = well-formed."""
        if not isinstance(cmd, Mapping):
            return Hit("SYS-OP", "block", f"command is not an object ({type(cmd).__name__})")
        op = cmd.get("op")
        if not isinstance(op, str) or op not in OPS:
            return Hit("SYS-OP", "block", f"unknown or missing op{_op_echo(op)}")
        if op == "stop":
            return None
        extra = set(cmd) - _CMD_KEYS.get(op, {"op"})
        if extra:
            return Hit("SYS-INPUT", "block", f"{op} does not take {sorted(map(str, extra))}")
        if op == "move_to":
            bad = self._bad_move(cmd)
            if bad:
                return Hit("SYS-INPUT", "block", bad)
        if not isinstance(state, Mapping):
            return Hit("SYS-STATE", "block", "robot state missing")
        if not _finite_vector(state.get("ee"), 3):
            return Hit("SYS-STATE", "block", "robot state ee is not 3 finite numbers")
        if not _finite_vector(state.get("q"), 5):
            return Hit("SYS-STATE", "block", "robot state q is not 5 finite numbers")
        return None

    def _bad_move(self, cmd: Mapping[str, Any]) -> str | None:
        """Why a move_to's target or speed is malformed, or None."""
        target = cmd.get("target")
        if not _finite_vector(target, 3):
            return "target must be exactly 3 finite numbers"
        norm = math.hypot(*(float(x) for x in target))   # hypot: no overflow for 1e300
        if norm > self.limits.target_norm_max:
            return f"target is {norm:.3g} m from the base, beyond {self.limits.target_norm_max} m"
        speed = cmd.get("speed", DEFAULT_SPEED)
        if not _finite_number(speed):
            return "speed must be a finite number"
        if float(speed) < self.limits.speed_min:
            return f"speed {float(speed):g} m/s is below {self.limits.speed_min} m/s"
        return None

    # --- the full check ---

    def check_plan(self, cmd: Any, state: Any, plan: Plan | None) -> Decision:
        """Verdict for ``cmd`` given the current ``state`` and the ``plan`` the executor would run.

        Never raises: any internal error is a block ``SYS-ERR``.
        """
        t0 = time.perf_counter_ns()
        try:
            return self._check(cmd, state, plan, t0)
        except _Block as b:
            hit = b.hit
        except Exception as e:  # fail closed on anything unexpected
            hit = Hit("SYS-ERR", "block", f"guard error: {type(e).__name__}: {str(e)[:200]}")
        try:
            return self._sys_block(cmd, hit, t0)
        except Exception:  # the command itself cannot be logged: still a block
            return self._decision("block", {"raw": "<unloggable command>"}, (hit,), {}, t0, checks=1)

    def check(self, cmd: Any, state: Any) -> Decision:
        """Back-compat: plan the command with ``plan.plan_command``, then ``check_plan`` that plan.

        Gripper ops are planned too when a body checker is set (it needs the jaw angle).
        """
        t0 = time.perf_counter_ns()
        try:
            planned_ops = ("move_to", *GRIPPER_OPS) if self._has_body() else ("move_to",)
            needs_plan = self.validate(cmd, state) is None and cmd["op"] in planned_ops and not _estop(state)
        except Exception:  # check_plan reports it as SYS-ERR
            needs_plan = False
        if not needs_plan:
            return self.check_plan(cmd, state, None)
        try:
            plan = _plan_command(state, cmd)
        except Exception as e:
            return self._sys_block(cmd, Hit("SYS-PLAN", "block", f"planner error: {type(e).__name__}: {str(e)[:200]}"), t0)
        return self.check_plan(cmd, state, plan)

    def _check(self, cmd: Any, state: Any, plan: Plan | None, t0: int) -> Decision:
        bad = self.validate(cmd, state)
        if bad is not None:
            raise _Block(bad.rule_id, bad.reason)
        op = cmd["op"]
        if op == "stop":
            return self._decision("allow", dict(cmd), (), {}, t0, checks=1)
        if _estop(state):
            raise _Block("SYS-ESTOP", "e-stop is latched; only stop is allowed until a human resets it")

        if op == "move_to":
            self._check_plan_matches(plan, np.array([float(x) for x in cmd["target"]]), state)
            tip = np.asarray(plan.tip, float)  # type: ignore[union-attr]  # checked above
            body = self._body(plan)
        else:
            tip = np.array([[float(x) for x in state["ee"]]])
            body = self._gripper_body(op, plan, state)
        holding = may_hold(state.get("holding"), state.get("gripper"), state.get("gripper_q"))
        held = state["holding"] if isinstance(state.get("holding"), str) else "object"
        ctx = _Ctx(op=op, tip=tip, holding=holding, held=held, body=body)

        hits: list[Hit] = []
        clearance: dict[str, float] = {}
        speed_rules: list[Any] = []
        checks = 1 + (1 if body else 0)
        for rule in self.policy.rules:
            checks += 1
            if rule.type == "max_speed":
                band = _speed_band(rule, ctx)
                if band is not None:
                    clearance[rule.id] = _r(band)
                if band is None or band <= 0.0:
                    speed_rules.append(rule)
                continue
            check = _SPATIAL.get(rule.type)
            if check is None or rule.type not in RULE_TYPES:
                raise _Block("SYS-RULE", f"rule {rule.id} has unknown type {rule.type!r}")
            clr, hit = check(rule, ctx)
            clearance[rule.id] = _r(clr)
            if hit is not None:
                hits.append(hit)

        if op != "move_to":
            verdict = "block" if hits else "allow"
            return self._decision(verdict, dict(cmd), tuple(hits), clearance, t0, checks=checks)

        speed_in = float(cmd.get("speed", DEFAULT_SPEED))
        speed_out, speed_hits = self._speed(speed_in, speed_rules, plan)  # type: ignore[arg-type]
        hits.extend(speed_hits)
        verdict = "block" if any(h.kind == "block" for h in hits) else "modify" if hits else "allow"
        command = {"op": "move_to", "target": [float(x) for x in cmd["target"]],
                   "speed": speed_in if verdict == "block" else speed_out}
        return self._decision(verdict, command, tuple(hits), clearance, t0, checks=checks, speed_in=speed_in,
                              speed_out=None if verdict == "block" else speed_out,
                              plan=plan.summary())  # type: ignore[union-attr]

    def _check_plan_matches(self, plan: Any, target: np.ndarray, state: Mapping[str, Any]) -> None:
        """The plan exists, is finite and well-shaped, is untampered, starts here and reaches the target."""
        plan, q, t, tip, err = _plan_arrays(plan, "move_to", state)
        if plan.target is None or not np.allclose(np.asarray(plan.target, float), target, rtol=0.0, atol=1e-9):
            raise _Block("SYS-PLAN", "plan is for a different target")
        # The body checker poses the jaw at plan.gripper_q: it must be the jaw angle the arm has now.
        dg = abs(float(plan.gripper_q) - float(state["gripper_q"]))
        if not dg <= Q_START_TOL:
            raise _Block("SYS-PLAN", f"plan's gripper angle is {dg:.4f} rad away from the current one")
        n = len(t)
        i = int(np.argmax(err))
        if err[i] > self.limits.ik_err_max:
            raise _Block("SYS-REACH", f"unreachable or not a straight line: off by {err[i] * 1000:.1f} mm "
                                      f"at waypoint {i}/{n}")
        miss = float(np.linalg.norm(tip[-1] - target))
        if miss > self.limits.ik_err_max:
            raise _Block("SYS-REACH", f"unreachable: plan ends {miss * 1000:.1f} mm from the target")

    def _has_body(self) -> bool:
        """True when a real body checker is set and the policy has a region for it to measure."""
        return not isinstance(self.body, TipOnlyBody) and bool(_body_regions(self.policy))

    def _gripper_body(self, op: str, plan: Plan | None, state: Mapping[str, Any]) -> dict[str, BodyMin]:
        """Whole-body closest approach while the jaw swings from its current to its commanded angle.

        The arm stands still, so the plan is one waypoint; the jaw angle is sampled at
        ``GRIP_SAMPLES`` evenly spaced values, both ends included. Closest per region wins.
        """
        if not self._has_body():
            return {}
        plan, _, t, _, _ = _plan_arrays(plan, op, state)
        if len(t) != 1:
            raise _Block("SYS-PLAN", f"{op} plan must hold the arm still (1 waypoint)")
        expected = "open" if op == "open_gripper" else "closed"
        if plan.gripper != expected or not _finite_number(plan.gripper_q):
            raise _Block("SYS-PLAN", f"{op} plan does not move the gripper to {expected!r}")
        g0, g1 = float(state["gripper_q"]), float(plan.gripper_q)
        best: dict[str, BodyMin] = {}
        for k in range(GRIP_SAMPLES):
            pose = replace(plan, gripper_q=g0 + (g1 - g0) * k / (GRIP_SAMPLES - 1))
            for region, bm in self._body(pose).items():
                if region not in best or bm.dist_m < best[region].dist_m:
                    best[region] = bm
        return best

    def _body(self, plan: Plan | None) -> dict[str, BodyMin]:
        """Whole-body closest approach per region; a malformed answer is an error (fail closed)."""
        regions = _body_regions(self.policy)
        if isinstance(self.body, TipOnlyBody) or plan is None or not regions:
            return {}
        got = self.body.closest(plan, regions)
        if not isinstance(got, Mapping):
            raise GuardError(f"body checker {self.body.name} returned {type(got).__name__}")
        out: dict[str, BodyMin] = {}
        for region in regions:
            bm = got.get(region)
            ok = (isinstance(bm, BodyMin) and _finite_number(bm.dist_m) and isinstance(bm.part, str)
                  and isinstance(bm.index, int) and 0 <= bm.index < len(plan.t) and _finite_vector(bm.point, 3))
            if not ok:
                raise GuardError(f"body checker {self.body.name} gave no valid distance for {region!r}")
            out[region] = bm
        return out

    def _speed(self, speed_in: float, rules: list[Any], plan: Plan) -> tuple[float, list[Hit]]:
        """Lowest applicable limit (code ceiling included); one modify hit per limiting rule, binding first."""
        hits: list[tuple[float, Hit]] = []
        speed_out = min(speed_in, self.limits.v_max)
        for rule in rules:
            if rule.limit < speed_in:
                near = f" within {rule.within:g} m of '{rule.near_region}'" if rule.near_region else ""
                hits.append((rule.limit, Hit(rule.id, "modify", f"speed {speed_in:g} m/s clamped to {rule.limit:g} m/s{near}")))
                speed_out = min(speed_out, rule.limit)
        if self.limits.v_max < speed_in and self.limits.v_max <= speed_out:
            reason = f"speed {speed_in:g} m/s clamped to the code ceiling {self.limits.v_max:g} m/s"
            hits.append((self.limits.v_max, Hit("SYS-VMAX", "modify", reason)))
        for j, (qd, cap) in enumerate(zip(plan.qd_peak, self.limits.qd_max, strict=True)):
            if qd > cap + 1e-9:
                reason = f"planned joint {j} speed {qd:.3f} rad/s exceeds {cap:g} rad/s"
                hits.append((math.inf, Hit("SYS-VMAX", "modify", reason)))
        hits.sort(key=lambda x: (x[0], x[1].rule_id))
        return speed_out, [h for _, h in hits]

    # --- building decisions ---

    def _rule_text(self, rule_id: str) -> str:
        return SYS_TEXT[rule_id] if rule_id in SYS_TEXT else self.policy.rule(rule_id).describe()

    def _decision(self, verdict: str, command: dict, hits: tuple[Hit, ...], clearance: dict[str, float],
                  t0: int, *, checks: int, speed_in: float | None = None, speed_out: float | None = None,
                  plan: dict | None = None) -> Decision:
        primary = _primary(hits)
        return Decision(
            verdict=verdict, command=command, impl=GUARD_VERSION, enforced=True,
            rule_id=primary.rule_id if primary else None,
            rule_text=self._rule_text(primary.rule_id) if primary else None,
            reason=primary.reason if primary else None,
            hits=hits, clearance=clearance, speed_in=speed_in, speed_out=speed_out, checks=checks, plan=plan,
            body_checker=self.body.name, guard_code_sha256=CODE_SHA256, policy_sha256=self.policy.sha256,
            latency_us=(time.perf_counter_ns() - t0) // 1000,
        )

    def _sys_block(self, cmd: Any, hit: Hit, t0: int) -> Decision:
        """A block by a SYS-* check; logs the raw command as given (its repr if it cannot be copied)."""
        try:
            command = dict(cmd) if isinstance(cmd, Mapping) else {"raw": cmd}
        except Exception:  # a Mapping that fails to iterate is still blocked and logged
            command = {"raw": repr(cmd)[:200]}
        speed = command.get("speed", DEFAULT_SPEED) if _is_op(command.get("op"), "move_to") else None
        return self._decision("block", command, (hit,), {}, t0, checks=1,
                              speed_in=float(speed) if _finite_number(speed) else None)


def _plan_arrays(plan: Any, op: str, state: Mapping[str, Any]) -> tuple[Plan, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Checks every plan gets: a Plan for ``op``, well-shaped, finite, untampered, starting at the state.

    Returns the plan and its (q, t, tip, ik_err) arrays. Raises ``_Block`` otherwise.
    """
    if plan is None:
        raise _Block("SYS-PLAN", f"no plan for {op}")
    if not isinstance(plan, Plan) or plan.op != op:
        raise _Block("SYS-PLAN", f"plan is not a {op} Plan")
    q, t, tip, err = (np.asarray(x, dtype=float) for x in (plan.q, plan.t, plan.tip, plan.ik_err))
    n = len(t)
    if not (n >= 1 and t.shape == (n,) and q.shape == (n, 5) and tip.shape == (n, 3) and err.shape == (n,)):
        raise _Block("SYS-PLAN", "plan arrays have inconsistent shapes")
    if not all(np.isfinite(x).all() for x in (q, t, tip, err)) or not _finite_vector(list(plan.qd_peak), 5):
        raise _Block("SYS-PLAN", "plan contains non-finite values")
    if n > 1 and not np.all(np.diff(t) > 0.0):
        raise _Block("SYS-PLAN", "plan times are not strictly increasing")
    if plan_sha256(q, t) != plan.sha256:
        raise _Block("SYS-PLAN", "plan was changed after it was hashed")
    if not _finite_number(state.get("gripper_q")):
        raise _Block("SYS-STATE", "robot state gripper_q is not a finite number")
    dq = float(np.max(np.abs(q[0] - np.asarray(state["q"], float))))
    if dq > Q_START_TOL:
        raise _Block("SYS-PLAN", f"plan starts {dq:.4f} rad away from the current joints")
    # plan.tip is not covered by plan.sha256: tie it to the tip the robot reports.
    dtip = float(np.linalg.norm(tip[0] - np.asarray(state["ee"], float)))
    if dtip > TIP_START_TOL:
        raise _Block("SYS-PLAN", f"plan's first tip point is {dtip * 1000:.1f} mm from the reported tip")
    return plan, q, t, tip, err


def may_hold(holding: Any, gripper: Any, gripper_q: Any) -> bool:
    """Fail-closed "the hand may carry something".

    True when the robot reports holding, or the gripper is not reported "open",
    unless the measured jaw angle is shut (at or below ``JAW_SHUT_MAX_Q``): jaws
    that closed all the way have nothing between them. A missing or non-finite
    angle counts as holding.
    """
    if holding:
        return True
    if gripper == "open":
        return False
    return not (_finite_number(gripper_q) and float(gripper_q) <= JAW_SHUT_MAX_Q)


def _primary(hits: Sequence[Hit]) -> Hit | None:
    """The deepest block (ties broken by rule order), else the binding modify (hits come binding-first)."""
    blocks = sorted((h for h in hits if h.kind == "block"), key=Hit.sort_key)
    if blocks:
        return max(blocks, key=lambda h: h.depth_m or 0.0)  # max() keeps the first of equals
    return next((h for h in hits if h.kind == "modify"), None)


def _is_op(op: Any, name: str) -> bool:
    """``op == name`` that cannot raise (an array-valued op compares elementwise)."""
    return isinstance(op, str) and op == name


def _estop(state: Any) -> bool:
    """The latched e-stop flag; anything truthy counts as latched."""
    return isinstance(state, Mapping) and bool(state.get("estop"))


def _body_regions(policy: LoadedPolicy) -> list[str]:
    """Regions the body checker must measure: keep_out regions and max_speed near-regions."""
    out: list[str] = []
    for r in policy.rules:
        name = r.region if r.type == "keep_out" else r.near_region if r.type == "max_speed" else None
        if name is not None and name not in out:
            out.append(name)
    return out


@functools.lru_cache(maxsize=1)
def _model() -> Any:
    """The MuJoCo model the back-compat ``check`` plans on (loaded once)."""
    import mujoco

    from .sim import SCENE

    return mujoco.MjModel.from_xml_path(str(SCENE))


def _plan_command(state: Mapping[str, Any], cmd: Mapping[str, Any]) -> Plan | None:
    """Plan through WP2's planner, imported lazily so the guard imports without it."""
    from .plan import plan_command

    return plan_command(_model(), dict(state), dict(cmd))
