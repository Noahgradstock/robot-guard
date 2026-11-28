"""SO-101 in MuJoCo. The simulated backend for RobotAPI.

Honest notes for the demo:
- The arm model is Menagerie's robotstudio_so101 with its contact settings
  (elliptic cone, impratio 10, condim 6 jaws, servo force limited to 2.94).
- Motion is Cartesian straight lines. The v1 executor runs a Plan from
  robot_guard.plan (the one the guard checked) and never re-solves IK.
  ``move_to_v0`` keeps the executor from tag v0-tip-only verbatim, including
  its IK, for the "before" runs.
- Grasping is physical. The jaws are commanded closed past the cube and the
  servo squeezes. Nothing attaches the cube. A grasp can miss, slip or drop,
  and every command reports what the physics did, so the model can retry.
"""

from __future__ import annotations

import math
import os
import pathlib
import threading
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

from .contracts import Plan
from .plan import GRIPPER_CLOSED, GRIPPER_OPEN, ik_solve, plan_command
from .scene import HOME, LINK_BODIES, PLACES

SCENE = pathlib.Path(__file__).resolve().parent.parent / "assets" / "so101_menagerie" / "scene.xml"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
HOLD_GAP = 0.08  # rad between jaw angle and command: something is between the jaws
DOWN = np.array([0.0, 0.0, -1.0])
JAW_BODIES = ("gripper", "moving_jaw_so101_v1")
CUP_RADIUS = 0.037
SUBSTEPS = 10            # physics steps per control tick
SETTLE_TICKS = 10        # ticks held at the end of a move
ABORT_SETTLE_TICKS = 5   # ticks held at the measured pose after an abort
OK_ERR = 0.015           # m; a move ends "ok" within this of its target
GRASP_REACH = 0.05       # m, tip-to-cube distance within which closing the jaws counts as a grasp attempt

# abort(sim, tick_index) -> reason or None; called after every control tick of a plan.
AbortFn = Callable[["SimRobot", int], "str | None"]


class SimRobot:
    """Physics-backed SO-101. All positions are in metres in the base frame."""

    backend = "sim"

    def __init__(self, render: bool = True, width: int = 640, height: int = 480):
        # ROBOT_GUARD_SCENE swaps in another scene file of the same cell (scene_nurse.xml for the chat demo).
        scene = os.environ.get("ROBOT_GUARD_SCENE") or str(SCENE)
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        self.dt = SUBSTEPS * self.m.opt.timestep  # control tick, s (20 Hz)
        self.tick = 0  # control ticks since construction; never reset
        self.link_bodies = {k: self.m.body(b).id for k, b in LINK_BODIES.items()}
        self.site = self.m.site("gripperframe").id
        self.arm_qadr = [self.m.joint(j).qposadr[0] for j in ARM_JOINTS]
        self.arm_dadr = [self.m.joint(j).dofadr[0] for j in ARM_JOINTS]
        self.arm_act = [self.m.actuator(j).id for j in ARM_JOINTS]
        self.grip_act = self.m.actuator("gripper").id
        self.cube_qadr = self.m.joint("cube").qposadr[0]
        self.cube_body = self.m.body("cube").id
        self.cube_geom = self.m.geom("cube").id
        self.grip_qadr = self.m.joint("gripper").qposadr[0]
        jaw_ids = {self.m.body(b).id for b in JAW_BODIES}
        arm_ids = {self.m.body(b).id for b in ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")}
        self.jaw_geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in jaw_ids}
        self.arm_geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in arm_ids and self.m.geom_contype[g]}
        self.cup_geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.m.body("cup").id}
        self.floor_geom = self.m.geom("floor").id
        self.held: str | None = None
        self.events: list[str] = []  # physical outcomes since the last command
        self._lifted = False  # the held cube has left the table
        self.on_step = None  # callback(sim) every control tick, used by the recorder
        self._renderer = mujoco.Renderer(self.m, height, width) if render else None
        self._render_thread = threading.get_ident()   # a GL context only renders on its own thread
        self.reset()

    # ---------- state ----------
    def reset(self, cube_xy: tuple[float, float] | None = None):
        mujoco.mj_resetData(self.m, self.d)
        cx, cy, cz = PLACES["cube"]
        if cube_xy is not None:
            cx, cy = cube_xy
        self.d.qpos[self.cube_qadr : self.cube_qadr + 7] = [cx, cy, cz, 1, 0, 0, 0]
        self.held = None
        self.events = []
        self._lifted = False
        q = self.ik(np.array(HOME))
        self.d.qpos[self.arm_qadr] = q
        self.d.ctrl[self.arm_act] = q
        self.d.ctrl[self.grip_act] = GRIPPER_OPEN
        self.d.qpos[self.m.joint("gripper").qposadr[0]] = GRIPPER_OPEN
        mujoco.mj_forward(self.m, self.d)

    def ee_pos(self) -> np.ndarray:
        return self.d.site_xpos[self.site].copy()

    def cube_pos(self) -> np.ndarray:
        return self.d.xpos[self.cube_body].copy()

    def joint_positions(self) -> dict[str, float]:
        names = ARM_JOINTS + ["gripper"]
        return {n: float(self.d.qpos[self.m.joint(n).qposadr[0]]) for n in names}

    def gripper_closed(self) -> bool:
        return self.d.ctrl[self.grip_act] < 0.5

    def arm_q(self) -> np.ndarray:
        """Measured arm joint angles (5,), rad."""
        return self.d.qpos[self.arm_qadr].copy()

    def qpos_full(self) -> np.ndarray:
        """A copy of the full qpos (arm, gripper, cube freejoint)."""
        return self.d.qpos.copy()

    def links(self) -> dict[str, list[float]]:
        """World positions of the arm links (LINK_BODIES), rounded to 0.1 mm."""
        return {k: [round(float(v), 4) for v in self.d.xpos[b]] for k, b in self.link_bodies.items()}

    def state(self) -> dict:
        """Robot state. ``ee`` is rounded to 0.1 mm as in v0; ``q``/``gripper_q`` are exact."""
        return {
            "ee": [round(float(v), 4) for v in self.ee_pos()],
            "gripper": "closed" if self.gripper_closed() else "open",
            "holding": self.held,
            "cube": [round(float(v), 4) for v in self.cube_pos()],
            "joints": {k: round(v, 4) for k, v in self.joint_positions().items()},
            "q": [float(v) for v in self.arm_q()],
            "gripper_q": float(self.d.qpos[self.grip_qadr]),
            "links": self.links(),
        }

    # ---------- kinematics ----------
    def ik(self, target: np.ndarray, q0: np.ndarray | None = None, iters: int = 200) -> np.ndarray:
        """Arm angles for a tip position (robot_guard.plan.ik_solve, the one IK)."""
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        start = self.d.qpos[self.arm_qadr] if q0 is None else q0
        return ik_solve(self.m, d, self.site, self.arm_qadr, self.arm_dadr, target, start, iters)

    def _ik_v0(self, target: np.ndarray, q0: np.ndarray | None = None, iters: int = 200) -> np.ndarray:
        """The IK of tag v0-tip-only, verbatim. Used only by move_to_v0 ("before" runs).

        Damped least squares for site position plus 'gripper points down'. It clips
        at joint limits, which leaves up to ~17 mm of error near the wrist_flex limit;
        robot_guard.plan.ik_solve fixes that for everything else.
        """
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        if q0 is not None:
            d.qpos[self.arm_qadr] = q0
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        lo = self.m.jnt_range[[self.m.joint(j).id for j in ARM_JOINTS], 0]
        hi = self.m.jnt_range[[self.m.joint(j).id for j in ARM_JOINTS], 1]
        # Position is the hard task. "Point down" is a soft secondary task in the
        # null space of the position Jacobian: the SO-101 is too short to point
        # straight down everywhere.
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            pos = d.site_xpos[self.site]
            axis = d.site_xmat[self.site].reshape(3, 3)[:, 0]
            e_pos = target - pos
            e_rot = np.cross(axis, DOWN)
            if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 2e-2:
                break
            mujoco.mj_jacSite(self.m, d, jacp, jacr, self.site)
            Jp = jacp[:, self.arm_dadr]
            Jr = jacr[:, self.arm_dadr]
            Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + 1e-4 * np.eye(3))
            dq1 = Jp_pinv @ e_pos
            N = np.eye(5) - Jp_pinv @ Jp
            dq2 = N @ (Jr.T @ e_rot) * 0.5
            q = d.qpos[self.arm_qadr] + np.clip(dq1 + dq2, -0.2, 0.2)
            d.qpos[self.arm_qadr] = np.clip(q, lo, hi)
        return d.qpos[self.arm_qadr].copy()

    def fk(self, q: np.ndarray) -> np.ndarray:
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        d.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return d.site_xpos[self.site].copy()

    def reachable(self, target) -> tuple[bool, float]:
        q = self.ik(np.asarray(target, float), q0=self.d.qpos[self.arm_qadr])
        err = float(np.linalg.norm(self.fk(q) - np.asarray(target)))
        return err < 0.01, err

    # ---------- physics: what actually happened ----------
    def _touching(self, a: set[int], b: set[int]) -> bool:
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if (c.geom1 in a and c.geom2 in b) or (c.geom2 in a and c.geom1 in b):
                return True
        return False

    def _holding_now(self) -> bool:
        """Held means: the jaws stopped short of the command and both jaws touch the cube."""
        if self.d.ctrl[self.grip_act] > 0.5:
            return False
        gap = self.d.qpos[self.grip_qadr] - self.d.ctrl[self.grip_act]
        cube = {self.cube_geom}
        fixed = {g for g in self.jaw_geoms if self.m.geom_bodyid[g] == self.m.body("gripper").id}
        moving = self.jaw_geoms - fixed
        return gap > HOLD_GAP and self._touching(cube, fixed) and self._touching(cube, moving)

    def _arm_collision(self) -> str | None:
        """An arm link (not the jaws closing on the cube) touching the table, the cup or the cube."""
        non_jaw = self.arm_geoms - self.jaw_geoms
        if self._touching(non_jaw, {self.floor_geom}):
            return "table"
        if self._touching(self.arm_geoms, self.cup_geoms):
            return "cup"
        if self._touching(non_jaw, {self.cube_geom}):
            return "cube"
        return None

    def _note(self, event: str):
        if not self.events or self.events[-1] != event:
            self.events.append(event)

    def where_is_cube(self) -> str:
        c = self.cube_pos()
        cx, cy, _ = PLACES["cup"]
        if np.hypot(c[0] - cx, c[1] - cy) < CUP_RADIUS and c[2] < 0.06:
            return "in_cup"
        tx, ty, _ = PLACES["tray"]
        if abs(c[0] - tx) < 0.05 and abs(c[1] - ty) < 0.05 and c[2] < 0.03:
            return "on_tray"
        if c[2] < 0.02:
            return "on_table"
        return "elsewhere"

    # ---------- actuation ----------
    def _tick(self, n: int = SUBSTEPS, ctrl_at: Callable[[int], np.ndarray] | None = None):
        """One control tick: ``n`` physics steps, then physics bookkeeping and ``on_step``.

        ``ctrl_at(j)``, if given, sets the arm command before physics step ``j``.
        """
        for j in range(n):
            if ctrl_at is not None:
                self.d.ctrl[self.arm_act] = ctrl_at(j)
            mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self.tick += 1
        was = self.held
        self.held = "cube" if self._holding_now() else None
        if was and not self.held and self.d.ctrl[self.grip_act] < 0.5:
            self._note("slipped" if self.cube_pos()[2] < 0.025 else "dropped")
        hit = self._arm_collision()
        if hit:
            self._note(f"collided:{hit}")
        if self.held and self.cube_pos()[2] > 0.035:
            self._lifted = True
        if self._lifted and (was or self.held) and self._touching({self.cube_geom}, self.cup_geoms | {self.floor_geom}):
            self._note("carried cube hit " + ("the cup" if self._touching({self.cube_geom}, self.cup_geoms) else "the table"))
        if self.on_step:
            self.on_step(self)

    def _take_events(self) -> list[str]:
        ev, self.events = self.events, []
        return ev

    def move_to_v0(self, target, speed: float = 0.1) -> dict:
        """The executor of tag v0-tip-only, verbatim: velocity steps with IK per tick.

        Kept for the "before" runs. It re-solves IK every tick (the guard never
        saw those joint angles) and overshoots the commanded speed.
        """
        target = np.asarray(target, float)
        start = self.ee_pos()
        dist = float(np.linalg.norm(target - start))
        dt = 10 * self.m.opt.timestep
        steps = max(1, int(dist / max(speed, 1e-3) / dt))
        q = self.d.qpos[self.arm_qadr].copy()
        for i in range(1, steps + 1):
            p = start + (target - start) * i / steps
            q = self._ik_v0(p, q0=q, iters=30)
            self.d.ctrl[self.arm_act] = q
            self._tick()
        for _ in range(10):  # settle
            self._tick()
        err = float(np.linalg.norm(self.ee_pos() - target))
        if err > 0.015 and self._touching(self.arm_geoms, {self.floor_geom}):
            self._note("collided:table")
        events = self._take_events()
        out = {"ok": err < 0.015 and not events, "error_m": round(err, 4), "ee": self.state()["ee"], "holding": self.held}
        if events:
            out["physics"] = events
        return out

    def guard_input(self) -> dict[str, Any]:
        """The state a planner needs: exact q and gripper_q, plus gripper and holding."""
        return {
            "q": [float(v) for v in self.arm_q()],
            "gripper_q": float(self.d.qpos[self.grip_qadr]),
            "gripper": "closed" if self.gripper_closed() else "open",
            "holding": self.held,
        }

    def move_to(self, target, speed: float = 0.1) -> dict:
        """Plan a straight line and execute it, unguarded (back-compat for scripts)."""
        cmd = {"op": "move_to", "target": [float(v) for v in target], "speed": float(speed)}
        plan = plan_command(self.m, self.guard_input(), cmd)
        if plan is None:
            raise RuntimeError("planner returned no plan for move_to")
        return self.execute_plan(plan)

    def execute_plan(self, plan: Plan, abort: AbortFn | None = None) -> dict:
        """Run a move_to Plan exactly: ``plan.q`` interpolated in time, no IK.

        The arm command is interpolated at every physics step (200 Hz) from the
        plan's waypoints. After every control tick ``abort(self, k)`` (k = 1, 2,
        ...) may return a reason; then the arm holds its measured pose for
        ``ABORT_SETTLE_TICKS`` and the result has ``aborted`` set and ``ok``
        false. Returns the move_to keys plus ``plan_sha256``, ``peak_tip_speed``
        (m/s, per tick), ``track_err_max`` (m, distance from the planned tip
        path) and ``aborted``.
        """
        if plan.op != "move_to" or plan.target is None:
            raise ValueError(f"execute_plan runs move_to plans, got {plan.op!r}")
        track = _Tracker(plan, self.ee_pos(), self.dt)
        t_end = float(plan.t[-1])
        n_ticks = math.ceil(t_end / self.dt - 1e-9) + SETTLE_TICKS
        sub = self.m.opt.timestep
        aborted: str | None = None
        for k in range(1, n_ticks + 1):
            t0 = (k - 1) * self.dt
            self._tick(ctrl_at=lambda j, t0=t0: plan_q_at(plan, t0 + (j + 1) * sub))
            track.update(self.ee_pos())
            aborted = abort(self, k) if abort is not None else None
            if aborted:
                break
        if aborted:
            hold = self.arm_q()
            self.d.ctrl[self.arm_act] = hold
            for _ in range(ABORT_SETTLE_TICKS):
                self._tick()
                track.update(self.ee_pos())
        target = np.asarray(plan.target)
        err = float(np.linalg.norm(self.ee_pos() - target))
        events = self._take_events()
        out = {
            "ok": err < OK_ERR and not events and not aborted,
            "error_m": round(err, 4),
            "ee": self.state()["ee"],
            "holding": self.held,
            "plan_sha256": plan.sha256,
            "peak_tip_speed": round(track.peak_speed, 4),
            "track_err_max": round(track.err_max, 4),
            "aborted": aborted,
        }
        if events:
            out["physics"] = events
        return out

    def hold(self, ticks: int = ABORT_SETTLE_TICKS) -> dict:
        """Command the measured arm pose and let it settle (used by stop)."""
        self.d.ctrl[self.arm_act] = self.arm_q()
        for _ in range(ticks):
            self._tick()
        events = self._take_events()
        out = {"ok": True, "ee": self.state()["ee"], "holding": self.held}
        if events:
            out["physics"] = events
        return out

    def close_gripper(self) -> dict:
        before = self.cube_pos()
        in_reach = float(np.linalg.norm(before - self.ee_pos())) <= GRASP_REACH
        self.d.ctrl[self.grip_act] = GRIPPER_CLOSED
        for _ in range(8):  # 0.4 s: let the jaw settle against the cube
            self._tick()
        events = self._take_events()
        if self.held:
            outcome = "grasped"
        elif np.linalg.norm(self.cube_pos() - before) > 0.01:
            outcome = "missed: pushed the cube away"
        elif in_reach:
            outcome = "missed: jaws closed on nothing"
        else:  # closing with no object near the jaws (e.g. to make the hand smaller) is not a grasp attempt
            outcome = "closed empty: no object within reach"
        out = {"ok": self.held is not None, "holding": self.held, "grasp": outcome, "cube": self.state()["cube"]}
        if events:
            out["physics"] = events
        return out

    def open_gripper(self) -> dict:
        was = self.held
        self.d.ctrl[self.grip_act] = GRIPPER_OPEN
        for _ in range(20):  # 1 s: let the object fall and settle
            self._tick()
        self.held = None
        self._lifted = False
        self._take_events()  # a release is not a drop
        out = {"ok": True, "holding": None, "cube": self.state()["cube"]}
        if was:
            out["cube_landed"] = self.where_is_cube()
        return out

    def image(self, camera: str = "overview") -> np.ndarray | None:
        """A camera image. From another thread than the one that built the renderer (the MCP
        server's and arm_session's worker threads) a short-lived renderer is made on that thread:
        on macOS, rendering through another thread's GL context hangs."""
        if self._renderer is None:
            return None
        if threading.get_ident() == self._render_thread:
            self._renderer.update_scene(self.d, camera=camera)
            return self._renderer.render()
        r = mujoco.Renderer(self.m, self._renderer.height, self._renderer.width)
        try:
            r.update_scene(self.d, camera=camera)
            return r.render()
        finally:
            r.close()


def plan_q_at(plan: Plan, t: float) -> np.ndarray:
    """Arm command at time ``t``: ``plan.q`` linearly interpolated, held after the end."""
    t = min(max(t, float(plan.t[0])), float(plan.t[-1]))
    return np.array([np.interp(t, plan.t, plan.q[:, j]) for j in range(plan.q.shape[1])])


def path_deviation(p: np.ndarray, path: np.ndarray) -> float:
    """Distance from point ``p`` to the polyline ``path`` (N,3)."""
    if len(path) == 1:
        return float(np.linalg.norm(p - path[0]))
    a, b = path[:-1], path[1:]
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    u = np.where(denom > 0, np.einsum("ij,ij->i", p - a, ab) / np.where(denom > 0, denom, 1.0), 0.0)
    closest = a + np.clip(u, 0.0, 1.0)[:, None] * ab
    return float(np.min(np.linalg.norm(closest - p, axis=1)))


class _Tracker:
    """Peak tip speed (per control tick) and maximum deviation from the planned tip path."""

    def __init__(self, plan: Plan, ee0: np.ndarray, dt: float) -> None:
        self.path = plan.tip
        self.prev = ee0
        self.dt = dt
        self.peak_speed = 0.0
        self.err_max = 0.0

    def update(self, ee: np.ndarray) -> None:
        self.peak_speed = max(self.peak_speed, float(np.linalg.norm(ee - self.prev)) / self.dt)
        self.err_max = max(self.err_max, path_deviation(ee, self.path))
        self.prev = ee
