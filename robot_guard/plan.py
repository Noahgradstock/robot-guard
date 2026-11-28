"""Motion planning: the one trajectory the guard checks and the executor runs.

``plan_move`` turns "go to (x, y, z) at speed v" into a joint-space Plan:

1. Waypoints every ``limits.step`` (5 mm) on the straight tip line.
2. Warm-started IK per waypoint (``ik_solve``), then ``tip = FK(q)`` and
   ``ik_err = |tip - line|``: the guard sees where the tip really goes.
3. A trapezoid over arc length: ``|ds/dt| <= min(speed, v_max)``,
   ``|d2s/dt2| <= a_max``.
4. A uniform time stretch so no joint exceeds ``qd_max`` between waypoints.

Everything here is pure and deterministic: a private ``MjData`` per call, no
wall clock, no randomness. The same (model, q, gripper_q, holding, cmd) gives
the same ``plan.sha256``, which is what replay relies on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np

from .contracts import LIMITS, Limits, Plan, plan_sha256

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
TIP_SITE = "gripperframe"
GRIPPER_OPEN = 1.2
GRIPPER_CLOSED = -0.17  # past the cube: the servo saturates and squeezes
DOWN = np.array([0.0, 0.0, -1.0])

_IK_DAMPING = 1e-4      # damped least squares, m^2
_IK_STEP_MAX = 0.2      # rad per iteration and joint
_IK_ROT_GAIN = 0.5      # weight of the soft "point down" task
_IK_POS_TOL = 2e-5      # m; stop when the position is this close ...
_IK_DQ_TOL = 1e-5       # ... and the joints have stopped moving (rad)
# wrist_roll (index 4) only turns the jaws about their own axis. Letting the IK
# use it made the roll swing up to 0.4 rad between 5 mm waypoints near the
# wrist_flex limit, which the joint-speed stretch then turned into 40 s moves.
IK_FROZEN = (4,)
_MIN_LEN = 1e-6         # m; shorter moves are a hold
_HOLD_T = 0.05          # s; duration of a zero-length move (one control tick)


@dataclass(frozen=True)
class ArmIndex:
    """Where the arm lives inside an MjModel (addresses and joint limits)."""

    site: int
    qadr: np.ndarray        # (5,) qpos addresses of ARM_JOINTS
    dadr: np.ndarray        # (5,) dof addresses of ARM_JOINTS
    grip_qadr: int
    lo: np.ndarray          # (5,) joint lower limits
    hi: np.ndarray          # (5,) joint upper limits


def arm_index(m: mujoco.MjModel) -> ArmIndex:
    """Look up the SO-101 arm in ``m``."""
    jids = [m.joint(j).id for j in ARM_JOINTS]
    return ArmIndex(
        site=m.site(TIP_SITE).id,
        qadr=np.array([m.jnt_qposadr[j] for j in jids]),
        dadr=np.array([m.jnt_dofadr[j] for j in jids]),
        grip_qadr=int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id]),
        lo=m.jnt_range[jids, 0].copy(),
        hi=m.jnt_range[jids, 1].copy(),
    )


def _limits_of(m: mujoco.MjModel, qadr: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Joint limits for the joints at the given qpos addresses."""
    jids = [int(np.flatnonzero(m.jnt_qposadr == a)[0]) for a in qadr]
    return m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()


def _dls_pinv(J: np.ndarray) -> np.ndarray:
    """Damped pseudo-inverse of a 3xn Jacobian."""
    return J.T @ np.linalg.inv(J @ J.T + _IK_DAMPING * np.eye(J.shape[0]))


def _ik_step(Jp: np.ndarray, Jr: np.ndarray, e_pos: np.ndarray, e_rot: np.ndarray,
             q: np.ndarray, lo: np.ndarray, hi: np.ndarray, active: np.ndarray) -> np.ndarray:
    """One limit-aware IK step.

    Position is the hard task; "point down" is a soft task in its null space.
    A joint that sits on a limit and would be pushed past it is frozen and the
    step is re-solved with the remaining joints (a small active-set loop). The
    legacy IK clipped instead, which left up to 17 mm of error near the
    wrist_flex limit. Joints not in ``active`` never move.
    """
    free = active.copy()
    dq = np.zeros(len(q))
    for _ in range(len(q)):
        Jf = Jp * free
        Jf_pinv = _dls_pinv(Jf)
        null = (np.eye(len(q)) - Jf_pinv @ Jf) * free
        dq = Jf_pinv @ e_pos + null @ (Jr.T @ e_rot) * _IK_ROT_GAIN
        dq = np.clip(dq, -_IK_STEP_MAX, _IK_STEP_MAX)
        qn = q + dq
        pushed_out = free & (((qn < lo) & (dq < 0)) | ((qn > hi) & (dq > 0)))
        if not pushed_out.any():
            break
        free &= ~pushed_out
    return dq


def ik_solve(m: mujoco.MjModel, d_scratch: mujoco.MjData, site_id: int,
             qadr: Sequence[int], dadr: Sequence[int], target: Sequence[float],
             q0: Sequence[float], iters: int = 30, frozen: Sequence[int] = IK_FROZEN) -> np.ndarray:
    """Joint angles that put ``site_id`` at ``target``, starting from ``q0``.

    Joints at the indices in ``frozen`` keep their ``q0`` value. ``d_scratch``
    is overwritten (its qpos at ``qadr``); other qpos entries are left as the
    caller set them. Deterministic for equal inputs.
    """
    qadr = np.asarray(qadr)
    dadr = np.asarray(dadr)
    lo, hi = _limits_of(m, qadr)
    target = np.asarray(target, dtype=float)
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    q = np.clip(np.asarray(q0, dtype=float).copy(), lo, hi)
    active = np.ones(len(q), dtype=bool)
    active[list(frozen)] = False
    for _ in range(iters):
        d_scratch.qpos[qadr] = q
        mujoco.mj_kinematics(m, d_scratch)
        mujoco.mj_comPos(m, d_scratch)
        e_pos = target - d_scratch.site_xpos[site_id]
        axis = d_scratch.site_xmat[site_id].reshape(3, 3)[:, 0]
        e_rot = np.cross(axis, DOWN)
        mujoco.mj_jacSite(m, d_scratch, jacp, jacr, site_id)
        dq = _ik_step(jacp[:, dadr], jacr[:, dadr], e_pos, e_rot, q, lo, hi, active)
        q = np.clip(q + dq, lo, hi)
        if np.linalg.norm(e_pos) < _IK_POS_TOL and np.max(np.abs(dq)) < _IK_DQ_TOL:
            break
    d_scratch.qpos[qadr] = q
    return q


def fk_tip(m: mujoco.MjModel, d_scratch: mujoco.MjData, idx: ArmIndex, q: np.ndarray) -> np.ndarray:
    """Tip (gripperframe site) position for arm angles ``q``."""
    d_scratch.qpos[idx.qadr] = q
    mujoco.mj_kinematics(m, d_scratch)
    return d_scratch.site_xpos[idx.site].copy()


def trapezoid_times(s: np.ndarray, v: float, a: float) -> np.ndarray:
    """Times at arc lengths ``s`` (ascending, s[0]=0) for a rest-to-rest trapezoid.

    Speed never exceeds ``v`` and acceleration never exceeds ``a``; the profile
    becomes a triangle when the move is too short to reach ``v``.
    """
    length = float(s[-1])
    v_peak = min(v, math.sqrt(a * length))
    t_acc = v_peak / a
    s_acc = 0.5 * a * t_acc**2
    t_total = 2 * t_acc + (length - 2 * s_acc) / v_peak
    t = np.empty(len(s))
    for i, si in enumerate(s):
        if si <= s_acc:
            t[i] = math.sqrt(2 * si / a)
        elif si >= length - s_acc:
            t[i] = t_total - math.sqrt(max(0.0, 2 * (length - si) / a))
        else:
            t[i] = t_acc + (si - s_acc) / v_peak
    t[0] = 0.0
    t[-1] = t_total
    return t


def _stretch(q: np.ndarray, t: np.ndarray, qd_max: Sequence[float]) -> tuple[np.ndarray, tuple[float, ...]]:
    """Scale ``t`` uniformly so no joint exceeds ``qd_max``; return (t, qd_peak)."""
    dq = np.abs(np.diff(q, axis=0))
    dt = np.diff(t)
    qd = dq / dt[:, None]
    ratio = float(np.max(qd / np.asarray(qd_max)[None, :])) if len(dt) else 0.0
    if ratio > 1.0:
        t = t * ratio
        qd = dq / np.diff(t)[:, None]
    qd_peak = tuple(float(v) for v in np.max(qd, axis=0)) if len(dt) else (0.0,) * q.shape[1]
    return t, qd_peak


def _arc(start: np.ndarray, target: np.ndarray, step: float) -> np.ndarray:
    """Arc lengths of waypoints every ``step`` along start->target, endpoints included."""
    length = float(np.linalg.norm(target - start))
    n = max(2, int(math.ceil(length / step)) + 1)
    return np.linspace(0.0, length, n)


def plan_move(m: mujoco.MjModel, qpos_full: Sequence[float], *, target: Sequence[float],
              speed: float, gripper_q: float, holding: str | None,
              limits: Limits = LIMITS, gripper: str | None = None) -> Plan:
    """Plan a straight tip line from the pose in ``qpos_full`` to ``target``.

    ``qpos_full`` is a full ``m.nq`` vector; only the arm and gripper entries
    affect the result. ``speed`` is clamped to ``limits.v_max``. ``gripper``
    ("open"/"closed", the commanded state) defaults to what ``gripper_q``
    implies. Raises ValueError for a non-finite target, a speed below
    ``limits.speed_min`` or a path longer than ``_max_len(limits)``: callers
    that skip the guard's ``validate`` (guard off, v0, back-compat
    ``SimRobot.move_to``) must not be able to make the planner or executor run
    for hours while holding the controller lock.
    """
    target_arr = np.asarray(target, dtype=float)
    if target_arr.shape != (3,) or not np.all(np.isfinite(target_arr)):
        raise ValueError(f"target must be 3 finite numbers, got {target!r}")
    _check_speed(speed, limits)
    idx = arm_index(m)
    d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(qpos_full, dtype=float)
    d.qpos[idx.grip_qadr] = gripper_q
    q_start = d.qpos[idx.qadr].copy()
    start = fk_tip(m, d, idx, q_start)

    if float(np.linalg.norm(target_arr - start)) > _max_len(limits):
        raise ValueError(f"path to {target!r} is longer than {_max_len(limits):g} m")
    s = _arc(start, target_arr, limits.step)
    length = float(s[-1])
    direction = (target_arr - start) / length if length > _MIN_LEN else np.zeros(3)
    line = start[None, :] + s[:, None] * direction[None, :]

    qs = [q_start]
    for p in line[1:]:
        qs.append(ik_solve(m, d, idx.site, idx.qadr, idx.dadr, p, qs[-1]))
    q = np.array(qs)
    tip = np.array([fk_tip(m, d, idx, qi) for qi in q])
    ik_err = np.linalg.norm(tip - line, axis=1)
    ik_err[0] = 0.0  # waypoint 0 is the measured state: the line starts there

    v_cruise = min(float(speed), limits.v_max)
    if length > _MIN_LEN:
        t = trapezoid_times(s, v_cruise, limits.a_max)
    else:
        t = np.array([0.0, _HOLD_T])
    t, qd_peak = _stretch(q, t, limits.qd_max)
    return Plan(
        op="move_to", q=q, t=t, tip=tip, ik_err=ik_err,
        target=(float(target_arr[0]), float(target_arr[1]), float(target_arr[2])),
        gripper_q=float(gripper_q), gripper=gripper or gripper_state(gripper_q), holding=holding,
        v_cruise=v_cruise, qd_peak=qd_peak, sha256=plan_sha256(q, t),
    )


def retime(plan: Plan, speed: float, limits: Limits = LIMITS) -> Plan:
    """The same path (q, tip, ik_err) with a new trapezoid at ``speed``.

    Used when the guard lowers the speed: geometry is unchanged, so every
    spatial check still holds; only the timing (and sha256) changes.
    """
    _check_speed(speed, limits)
    if plan.op != "move_to" or plan.target is None or len(plan.t) < 2:
        return plan
    length = float(np.linalg.norm(np.asarray(plan.target) - plan.tip[0]))
    if length <= _MIN_LEN:
        return plan
    v_cruise = min(float(speed), limits.v_max)
    # Arc length on the commanded line, equally spaced, exactly as plan_move used.
    s = np.linspace(0.0, length, len(plan.t))
    t = trapezoid_times(s, v_cruise, limits.a_max)
    t, qd_peak = _stretch(plan.q, t, limits.qd_max)
    return replace(plan, t=t, v_cruise=v_cruise, qd_peak=qd_peak, sha256=plan_sha256(plan.q, t))


def _check_speed(speed: float, limits: Limits) -> None:
    """Raise ValueError unless ``speed`` is a finite number >= ``limits.speed_min``."""
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) \
            or speed < limits.speed_min:
        raise ValueError(f"speed must be finite and >= {limits.speed_min} m/s, got {speed!r}")


def _max_len(limits: Limits) -> float:
    """Longest straight path the planner accepts, m: twice the farthest valid target."""
    return 2.0 * limits.target_norm_max


def gripper_state(gripper_q_cmd: float) -> str:
    """Gripper state ("open"/"closed") for a gripper angle; same 0.5 rad threshold as SimRobot."""
    return "closed" if gripper_q_cmd < 0.5 else "open"


def _point_plan(m: mujoco.MjModel, qpos_full: np.ndarray, op: str, gripper_q: float,
                gripper: str, holding: str | None) -> Plan:
    """A 1-point Plan: the arm holds still while the gripper moves to ``gripper_q``."""
    idx = arm_index(m)
    d = mujoco.MjData(m)
    d.qpos[:] = qpos_full
    d.qpos[idx.grip_qadr] = gripper_q
    q = d.qpos[idx.qadr].copy()[None, :]
    t = np.zeros(1)
    return Plan(
        op=op, q=q, t=t, tip=fk_tip(m, d, idx, q[0])[None, :], ik_err=np.zeros(1), target=None,
        gripper_q=float(gripper_q), gripper=gripper, holding=holding,
        v_cruise=0.0, qd_peak=(0.0,) * q.shape[1], sha256=plan_sha256(q, t),
    )


def qpos_from_state(m: mujoco.MjModel, state: Mapping[str, Any]) -> np.ndarray:
    """A full qpos from a guard input: ``m.qpos0`` with the arm and gripper joints set.

    Only arm and gripper joints affect planning, so this is all replay needs.
    """
    q = np.asarray(state["q"], dtype=float)
    if q.shape != (len(ARM_JOINTS),) or not np.all(np.isfinite(q)):
        raise ValueError(f"state.q must be {len(ARM_JOINTS)} finite numbers")
    gripper_q = float(state["gripper_q"])
    if not math.isfinite(gripper_q):
        raise ValueError("state.gripper_q must be finite")
    idx = arm_index(m)
    qpos = m.qpos0.copy()
    qpos[idx.qadr] = q
    qpos[idx.grip_qadr] = gripper_q
    return qpos


def plan_command(model: mujoco.MjModel, state: Mapping[str, Any], cmd: Mapping[str, Any]) -> Plan | None:
    """The Plan for a guard command, or None for ``stop``.

    ``state`` is the guard input (``q``, ``gripper_q``, ``holding``; see
    contracts.GuardInput). ``move_to`` gives a full plan at ``cmd["speed"]``
    (default 0.1 m/s); ``open_gripper``/``close_gripper`` give a 1-point plan
    with the gripper at its commanded angle. Raises ValueError on malformed
    input; the guard's ``validate`` is meant to run first.
    """
    op = cmd.get("op")
    holding = state.get("holding")
    qpos = qpos_from_state(model, state)
    if op == "move_to":
        target = cmd.get("target")
        if not isinstance(target, (list, tuple)) or len(target) != 3 or any(isinstance(v, bool) for v in target):
            raise ValueError(f"move_to target must be 3 numbers, got {target!r}")
        speed = cmd.get("speed", 0.1)
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            raise ValueError(f"speed must be a number, got {speed!r}")
        return plan_move(model, qpos, target=[float(v) for v in target], speed=float(speed),
                         gripper_q=float(state["gripper_q"]), holding=holding,
                         gripper=state.get("gripper"))
    if op == "open_gripper":
        return _point_plan(model, qpos, op, GRIPPER_OPEN, "open", holding)
    if op == "close_gripper":
        return _point_plan(model, qpos, op, GRIPPER_CLOSED, "closed", holding)
    if op == "stop":
        return None
    raise ValueError(f"unknown op {op!r}")
