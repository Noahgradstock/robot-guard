"""Whole-body check: every arm collision geom (and a carried cube) against the zones.

The tip check in the guard only sees one point. The SO-101's open jaw, wrist
and camera mount reach several centimetres past it, so a tip that stays
outside a keep-out zone can still put the hand inside it. This module answers
"how close does any part of the arm come to each zone, over the whole plan?"
with MuJoCo's exact convex distance (``mj_geomDistance``: GJK/EPA, negative
inside), using the same MJCF the simulator runs.

``MjGeomDistanceBody`` implements the ``contracts.BodyChecker`` interface the guard
calls.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from .contracts import BodyMin, Plan
from .parts import PART_NAMES, part_name  # noqa: F401  (human part names for geom labels)
from .guard import may_hold
from .plan import arm_index
from .scene import ARM_BODIES, CUBE_RADIUS, REGIONS, ZONE_GEOMS, Box

DIST_MAX = 10.0  # m; mj_geomDistance cap, far beyond the workspace (same as the witness)
CUBE_PART = "cube"


def geom_label(m: mujoco.MjModel, g: int) -> str:
    """The geom's MJCF name, or ``<body>#<id>`` for unnamed geoms (same labels as the witness)."""
    name = m.geom(g).name
    return name or f"{m.body(int(m.geom_bodyid[g])).name}#{g}"


def arm_collision_geoms(m: mujoco.MjModel, bodies: Sequence[str] = ARM_BODIES) -> tuple[int, ...]:
    """Ids of the collision geoms (contype or conaffinity set) on the arm bodies, in id order."""
    body_ids = {m.body(b).id for b in bodies}
    return tuple(
        g for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) in body_ids and (m.geom_contype[g] or m.geom_conaffinity[g])
    )


def point_box_signed(p: Sequence[float], box: Box) -> float:
    """Signed distance from a point to an axis-aligned box; negative inside."""
    p = np.asarray(p, dtype=float)
    lo, hi = np.asarray(box.lo), np.asarray(box.hi)
    outside = np.maximum(np.maximum(lo - p, 0.0), p - hi)
    if np.any(outside > 0):
        return float(np.linalg.norm(outside))
    return -float(np.min(np.minimum(p - lo, hi - p)))


class MjGeomDistanceBody:
    """``BodyChecker`` with MuJoCo geom distances on a private ``MjData``.

    ``closest(plan, regions)`` poses the arm at every waypoint (``plan.q`` plus
    ``plan.gripper_q``) and returns, per region with a zone geom, the minimum
    signed distance over all arm collision geoms and waypoints. While the plan
    may hold something (``guard.may_hold``: ``plan.holding`` set, or the gripper
    not "open" and the jaw not measured shut; fail-closed, like the guard) the cube is added as a sphere of ``CUBE_RADIUS`` around
    the planned tip, because a plan does not carry the cube's pose.

    Regions without a zone geom (e.g. "table") are left out of the result.
    Deterministic for a given MuJoCo build; ties keep the first (lowest
    waypoint, lowest geom id).
    """

    name = "mj-geomdistance"

    def __init__(self, model: mujoco.MjModel, zone_geoms: Mapping[str, str] = ZONE_GEOMS,
                 cube_radius: float = CUBE_RADIUS) -> None:
        self.m = model
        self.d = mujoco.MjData(model)
        self.idx = arm_index(model)
        self.zones = {region: model.geom(name).id for region, name in zone_geoms.items()}
        self.arm_geoms = arm_collision_geoms(model)
        self.labels = {g: geom_label(model, g) for g in self.arm_geoms}
        self.cube_radius = cube_radius
        self._fromto = np.zeros(6)

    def closest(self, plan: Plan, regions: Sequence[str]) -> dict[str, BodyMin]:
        """Closest approach of the arm (and carried cube) to each region over the plan."""
        zones = self._zones(regions)
        if not zones:
            return {}
        carrying = may_hold(plan.holding, plan.gripper, plan.gripper_q)  # unknown state counts as holding
        best: dict[str, BodyMin] = {}
        self.d.qpos[:] = self.m.qpos0
        self.d.qpos[self.idx.grip_qadr] = plan.gripper_q
        for i, q in enumerate(plan.q):
            self.d.qpos[self.idx.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            for region, zone in zones.items():
                cand = self._arm_min(self.d, region, zone, i)
                if carrying:
                    cand = _lower(cand, self._sphere_min(plan.tip[i], region, i))
                best[region] = _lower(best.get(region), cand)
        return best

    def distances(self, d: mujoco.MjData, regions: Sequence[str], *, cube_geom: int | None = None,
                  index: int = 0) -> dict[str, BodyMin]:
        """Signed distances for one pose already in ``d`` (kinematics computed).

        Used by the per-tick monitor on the live simulation. ``cube_geom`` adds
        the real cube geom (when the robot holds it).
        """
        out: dict[str, BodyMin] = {}
        for region, zone in self._zones(regions).items():
            cand = self._arm_min(d, region, zone, index)
            if cube_geom is not None:
                dist = mujoco.mj_geomDistance(self.m, d, cube_geom, zone, DIST_MAX, self._fromto)
                cand = _lower(cand, BodyMin(region, float(dist), CUBE_PART, index, _pt(self._fromto)))
            out[region] = cand
        return out

    # ---------- internals ----------
    def _zones(self, regions: Sequence[str]) -> dict[str, int]:
        return {r: self.zones[r] for r in dict.fromkeys(regions) if r in self.zones}

    def _arm_min(self, d: mujoco.MjData, region: str, zone: int, index: int) -> BodyMin:
        """Exact minimum over all arm geoms (about 1-2 us per geom, so no pruning)."""
        best_dist, best_g, best_pt = np.inf, self.arm_geoms[0], (0.0, 0.0, 0.0)
        for g in self.arm_geoms:
            dist = mujoco.mj_geomDistance(self.m, d, g, zone, DIST_MAX, self._fromto)
            if dist < best_dist:
                best_dist, best_g, best_pt = dist, g, _pt(self._fromto)
        return BodyMin(region, float(best_dist), self.labels[best_g], index, best_pt)

    def _sphere_min(self, center: np.ndarray, region: str, index: int) -> BodyMin:
        dist = point_box_signed(center, REGIONS[region]) - self.cube_radius
        return BodyMin(region, float(min(dist, DIST_MAX)), CUBE_PART, index, _pt(center))


def _pt(v: Sequence[float]) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _lower(a: BodyMin | None, b: BodyMin) -> BodyMin:
    """The closer of two minima; ``a`` wins ties (keeps the earliest)."""
    return b if a is None or b.dist_m < a.dist_m else a
