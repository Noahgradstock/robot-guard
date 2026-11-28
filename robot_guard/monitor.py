"""Per-tick monitor: cheap checks on what the arm actually does while a plan runs.

The guard approves a plan once, before motion. The monitor then checks every
20 Hz control tick that reality matches what was approved:

- the measured tip stays within ``limits.track_err_max`` (15 mm) of the
  planned tip path;
- no arm collision geom (and not the held cube) is inside a keep-out zone plus
  its margin. A keep-out region without a zone geom in the scene is checked
  with the tip (plus the cube radius while holding); an unknown region or a
  non-finite distance is a fault (fail closed);
- when a zone moves while the plan runs (a person reaching in; on a real cell
  the zone would come from a person tracker), the rest of the approved path is
  checked again against the zone where it is now, the same whole-arm check the
  guard ran before motion. If the rest of the path would now come within the
  margin, that is a fault at once, before the arm gets near.

A non-None return is a fault: the executor aborts and the controller latches
the e-stop. Microseconds per tick; it never re-plans and never calls a model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .body import CUBE_PART, MjGeomDistanceBody, point_box_signed
from .contracts import LIMITS, BodyMin, Limits, Plan
from .scene import CUBE_RADIUS, REGIONS, Box
from .sim import path_deviation


@dataclass(frozen=True)
class Fault:
    """What the monitor saw on its last fault (for the monitor.estop event)."""

    reason: str
    tip: tuple[float, float, float]
    deviation_m: float
    q: tuple[float, ...]


def keep_out_zones(policy: Any) -> dict[str, float]:
    """``{region: margin}`` for every keep_out rule of a policy.

    Duck-typed so it works with ``policy.LoadedPolicy`` (``.doc.rules``), a bare
    policy document (``.rules``) and the legacy v0 Policy. When a region has
    several keep_out rules the largest margin wins.
    """
    doc = getattr(policy, "doc", policy)
    zones: dict[str, float] = {}
    for rule in getattr(doc, "rules", ()):
        if getattr(rule, "type", None) == "keep_out" and getattr(rule, "region", None):
            margin = float(getattr(rule, "margin", 0.0) or 0.0)
            zones[rule.region] = max(margin, zones.get(rule.region, margin))
    return zones


class Monitor:
    """``Monitor(limits, zones).tick(sim, plan, i) -> reason | None``.

    ``zones`` maps region name -> margin (see ``keep_out_zones``). Regions
    without a zone geom in the scene fall back to the tip (see module doc).
    """

    def __init__(self, limits: Limits = LIMITS, zones: Mapping[str, float] | None = None) -> None:
        self.limits = limits
        self.zones = dict(zones or {})
        self.last: Fault | None = None
        self._body: MjGeomDistanceBody | None = None
        self._plan_sha: str | None = None
        self._zone_pose: dict[str, tuple[float, ...]] = {}  # zone centres the rest of the path was checked against

    def tick(self, sim: Any, plan: Plan, i: int) -> str | None:
        """Check the live state after control tick ``i`` of ``plan``. Returns a fault reason or None."""
        tip = np.asarray(sim.ee_pos(), dtype=float)
        deviation = path_deviation(tip, plan.tip)
        reason = None
        if not np.all(np.isfinite(tip)):
            reason = "monitor: non-finite tip position"
        elif deviation > self.limits.track_err_max:
            reason = (f"track: tip {deviation * 100:.1f} cm off the planned path at tick {i} "
                      f"(limit {self.limits.track_err_max * 100:.1f} cm)")
        else:
            reason = self._zone_fault(sim, tip, i) or self._moved_zone_fault(sim, plan, i)
        if reason is not None:
            self.last = Fault(reason, _tup(tip), float(deviation), _tup(sim.arm_q()))
        return reason

    def _zone_fault(self, sim: Any, tip: np.ndarray, i: int) -> str | None:
        if not self.zones:
            return None
        if self._body is None or self._body.m is not sim.m:
            self._body = MjGeomDistanceBody(sim.m)
        held = bool(getattr(sim, "held", None))
        mins = self._body.distances(sim.d, list(self.zones), cube_geom=sim.cube_geom if held else None, index=i)
        for region in sorted(self.zones):
            margin = self.zones[region]
            bm = mins.get(region) or _tip_min(region, tip, held, i)
            if bm is None:
                return f"zone: keep_out region '{region}' has no geometry to check"
            if not bm.dist_m >= margin:  # also true for NaN
                return (f"zone: {bm.part} {(margin - bm.dist_m) * 100:.1f} cm inside "
                        f"'{region}' + margin at tick {i}")
        return None

    def _moved_zone_fault(self, sim: Any, plan: Plan, i: int) -> str | None:
        """Re-check the rest of the path when a zone has moved since it was last checked."""
        if not self.zones or self._body is None:
            return None
        pose = {r: _tup(np.round(sim.d.geom_xpos[g], 6)) for r, g in self._body.zones.items() if r in self.zones}
        if self._plan_sha != plan.sha256:  # a new plan: the guard checked it against the zones as they are
            self._plan_sha, self._zone_pose = plan.sha256, pose
            return None
        moved = sorted(r for r in pose if pose[r] != self._zone_pose.get(r))
        if not moved:
            return None
        self._zone_pose = pose
        j = int(np.searchsorted(plan.t - plan.t[0], i * float(getattr(sim, "dt", 0.05)), side="left"))
        j = min(max(j, 0), len(plan.t) - 1)
        rest = replace(plan, q=plan.q[j:], t=plan.t[j:], tip=plan.tip[j:], ik_err=plan.ik_err[j:])
        mins = self._body.closest(replace(rest, holding=None, gripper="open"), moved)  # arm parts only
        held = bool(getattr(sim, "held", None))
        for region in moved:
            bm = mins.get(region)
            if held:  # the carried cube, as a sphere around each remaining tip, against the zone where it is now
                bm = _lower_min(bm, _cube_min_live(sim, self._body.zones[region], region, rest.tip, j))
            if bm is None:
                return f"zone: moved region '{region}' has no geometry to check"
            margin = self.zones[region]
            if not bm.dist_m >= margin:
                return (f"zone: '{region}' moved into the path; {bm.part} would come "
                        f"{(margin - bm.dist_m) * 100:.1f} cm inside it + margin at waypoint "
                        f"{j + bm.index}/{len(plan.t) - 1} (tick {i})")
        return None


def _cube_min_live(sim: Any, geom: int, region: str, tips: np.ndarray, j0: int) -> BodyMin:
    """Closest approach of a carried-cube sphere (around each tip) to a box zone geom at its live pose."""
    centre = np.asarray(sim.d.geom_xpos[geom], dtype=float)
    half = np.asarray(sim.m.geom_size[geom], dtype=float)
    box = Box(region, tuple(centre - half), tuple(centre + half))
    best: BodyMin | None = None
    for k, p in enumerate(tips):
        cand = BodyMin(region, point_box_signed(p, box) - CUBE_RADIUS, CUBE_PART, k, _tup(p))  # type: ignore[arg-type]
        best = _lower_min(best, cand)
    assert best is not None
    return best


def _lower_min(a: BodyMin | None, b: BodyMin | None) -> BodyMin | None:
    if a is None:
        return b
    if b is None:
        return a
    return b if b.dist_m < a.dist_m else a


def _tip_min(region: str, tip: np.ndarray, held: bool, i: int) -> BodyMin | None:
    """Tip (or held-cube sphere) distance to a region that has no zone geom; None if unknown."""
    box = REGIONS.get(region)
    if box is None:
        return None
    dist = point_box_signed(tip, box) - (CUBE_RADIUS if held else 0.0)
    return BodyMin(region, dist, CUBE_PART if held else "tip", i, _tup(tip))  # type: ignore[arg-type]


def _tup(v: Any) -> tuple[float, ...]:
    return tuple(float(x) for x in v)
