"""Physics witnesses: what the arm physically did, independent of the guard.

The guard decides before motion; the witness watches the simulated physics
every control tick and records real entries into policy regions. It is
evidence, not control. It shares no code with the guard (imports only
mujoco, numpy and scene) so a guard bug cannot hide itself.

Two witnesses, same event format:

- ``WholeBodyWitness(model, policy)``: every arm collision geom (and the
  carried cube) against the MuJoCo zone geoms with ``mj_geomDistance``.
  Also gives ``min_clear`` (signed distance per zone) for the state rows.
- ``TipWitness(policy)``: only the gripper-tip site, the pre-v1 witness.
  Kept to show what a tip-only check misses.

Witnessed rule types (raw region, no margin: physical entry, not policy buffer):
- ``keep_out``: a part is inside the region box (3D).
- ``no_carry_over``: while holding, the cube (tip, for TipWitness) is over the region in x-y.
- ``no_release_over``: the cube rests low (z < 5 cm), not held, over the region in x-y.
Other rule types (speed, min_height, workspace) are not witnessed; see ``not_witnessed``.

Events are edge-triggered per rule: one ``witness.violation`` on entry (depth
at that tick, usually small) and one ``witness.clear`` on exit, whose
``depth_m``/``part``/``point`` are the *peak* of that episode. An episode still
open at the end is reported by ``open_episodes`` (the recorder puts it in
``run.end.data.witness_open``). ``step`` returns dicts with ``kind`` plus the
event data; the recorder adds ``during``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import mujoco
import numpy as np

from .scene import ARM_BODIES, REGIONS, ZONE_GEOMS

WITNESSED_TYPES = ("keep_out", "no_carry_over", "no_release_over")
RESTING_Z = 0.05        # m; a released cube below this has landed
DIST_MAX = 10.0         # m; mj_geomDistance cap, far beyond the workspace
ND = 5                  # decimals in logged distances and points (10 µm)


class Closest(NamedTuple):
    """Closest approach of the checked parts to one region: signed, < 0 = inside."""

    dist_m: float
    part: str
    point: tuple[float, float, float]


@dataclass(frozen=True)
class WRule:
    """The fields of a policy rule a witness needs."""

    id: str
    type: str
    region: str


def _field(rule: Any, key: str) -> Any:
    return rule.get(key) if isinstance(rule, Mapping) else getattr(rule, key, None)


def policy_rules(policy: Any) -> list[Any]:
    """Rules from a LoadedPolicy, a legacy guard.Policy, a policy dict or a list of rules."""
    if policy is None:
        return []
    if isinstance(policy, Mapping):
        return list(policy.get("rules", []))
    if isinstance(policy, Sequence) and not isinstance(policy, str):
        return list(policy)
    return list(getattr(policy, "rules", []))


def witnessed_rules(policy: Any) -> list[WRule]:
    """The policy's rules that a witness checks, in policy order."""
    out = []
    for r in policy_rules(policy):
        rtype, region = _field(r, "type"), _field(r, "region")
        if rtype in WITNESSED_TYPES and region in REGIONS:
            out.append(WRule(str(_field(r, "id")), rtype, region))
    return out


def not_witnessed(policy: Any) -> list[str]:
    """Ids of rules no witness checks (e.g. speed limits), for the run record."""
    seen = {r.id for r in witnessed_rules(policy)}
    return [str(_field(r, "id")) for r in policy_rules(policy) if str(_field(r, "id")) not in seen]


# ---------- geometry ----------

def box_signed_distance(p: Iterable[float], lo: Iterable[float], hi: Iterable[float]) -> float:
    """Signed distance from point p to an axis-aligned box (any dimension). < 0 inside."""
    q, lo_, hi_ = (np.asarray(v, dtype=float) for v in (p, lo, hi))
    outside = np.maximum(np.maximum(lo_ - q, 0.0), q - hi_)
    if np.any(outside > 0):
        return float(np.linalg.norm(outside))
    return -float(np.min(np.minimum(q - lo_, hi_ - q)))


def rect_signed_distance(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: Sequence[float], hi_b: Sequence[float]) -> float:
    """Signed distance between two axis-aligned rectangles. < 0 = overlap (smallest overlap depth)."""
    sep = np.maximum(np.asarray(lo_b) - hi_a, lo_a - np.asarray(hi_b))
    if np.any(sep > 0):
        return float(np.linalg.norm(np.maximum(sep, 0.0)))
    return float(np.max(sep))


def geom_label(m: mujoco.MjModel, g: int) -> str:
    """A geom's name, or ``<body>#<id>`` for unnamed geoms (Menagerie's collision meshes)."""
    name = m.geom(g).name
    return name or f"{m.body(m.geom_bodyid[g]).name}#{g}"


def _rnd(v: Iterable[float]) -> tuple[float, float, float]:
    x, y, z = (round(float(c), ND) for c in v)
    return (x, y, z)


# ---------- edge-triggered episodes ----------

class _Witness:
    """Shared edge-trigger logic: one violation per entry, one clear per exit."""

    impl = ""

    def __init__(self, policy: Any):
        self.rules = witnessed_rules(policy)
        self._active: dict[str, dict[str, Any]] = {}   # rule id -> peak of the open episode

    @property
    def active(self) -> set[str]:
        """Rule ids currently violated."""
        return set(self._active)

    def step(self, sim: Any) -> list[dict[str, Any]]:
        """Check the current physical state; returns witness events for entries and exits."""
        self._prepare(sim)
        out: list[dict[str, Any]] = []
        for rule in self.rules:
            probe = self._probe(sim, rule)
            inside = probe is not None and probe.dist_m < 0
            peak = self._active.get(rule.id)
            if inside and peak is None:
                assert probe is not None
                event = self._event(rule, probe)
                self._active[rule.id] = dict(event)
                out.append({"kind": "witness.violation", **event})
            elif inside and peak is not None:
                assert probe is not None
                if -probe.dist_m > peak["depth_m"]:
                    peak.update(depth_m=round(-probe.dist_m, ND), part=probe.part, point=_rnd(probe.point))
            elif peak is not None:
                out.append(self._clear(rule.id))
        return out

    def open_episodes(self) -> list[dict[str, Any]]:
        """The peak of every episode still open (the arm is still inside), in rule order."""
        return [dict(self._active[r.id]) for r in self.rules if r.id in self._active]

    def reset(self) -> list[dict[str, Any]]:
        """Close every open episode (e.g. before the sim is teleported); returns the clear events."""
        return [self._clear(rid, reset=True) for rid in list(self._active)]

    def _clear(self, rule_id: str, *, reset: bool = False) -> dict[str, Any]:
        out = {"kind": "witness.clear", **self._active.pop(rule_id)}
        if reset:
            out["reset"] = True
        return out

    def _event(self, rule: WRule, probe: Closest) -> dict[str, Any]:
        return {"impl": self.impl, "rule_id": rule.id, "region": rule.region, "part": probe.part,
                "depth_m": round(-probe.dist_m, ND), "point": _rnd(probe.point)}

    def _prepare(self, sim: Any) -> None:
        """Per-tick precomputation (none by default)."""

    def _probe(self, sim: Any, rule: WRule) -> Closest | None:
        raise NotImplementedError


# ---------- whole body ----------

class WholeBodyWitness(_Witness):
    """Every arm collision geom, plus the cube while it is held, against the zone geoms."""

    impl = "body"

    def __init__(self, model: mujoco.MjModel, policy: Any):
        super().__init__(policy)
        self.m = model
        self.arm_geoms = [
            g for g in range(model.ngeom)
            if model.body(model.geom_bodyid[g]).name in ARM_BODIES
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        self.cube_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        self.zones = {
            region: gid for region, name in ZONE_GEOMS.items()
            if (gid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
        }
        missing = {r.region for r in self.rules if r.type == "keep_out"} - set(self.zones)
        if missing:
            raise ValueError(f"no zone geom for witnessed regions {sorted(missing)}")
        self._labels = {g: geom_label(model, g) for g in [*self.arm_geoms, self.cube_geom] if g >= 0}
        self._fromto = np.zeros(6)
        self.closest: dict[str, Closest] = {}

    @property
    def min_clear(self) -> dict[str, float]:
        """Signed distance per zone from the last step, for state rows (< 0 = inside)."""
        return {region: round(c.dist_m, ND) for region, c in self.closest.items()}

    def parts(self, held: bool) -> list[int]:
        """Geoms checked this tick: the arm, plus the cube while it is held."""
        return self.arm_geoms + ([self.cube_geom] if held and self.cube_geom >= 0 else [])

    def closest_to(self, d: mujoco.MjData, region: str, geoms: Sequence[int]) -> Closest:
        """Exact signed distance from ``geoms`` to a zone; skips geoms that provably cannot win.

        A geom's distance to the zone is at least (distance from its centre to a box containing
        the zone geom) minus its bounding radius, so geoms whose bound is positive and above the
        best so far are skipped. The box comes from the zone geom itself, not from REGIONS, so a
        scene edit cannot make the pruning skip a geom that is actually inside.
        """
        zone = self.zones[region]
        lo, hi = self._zone_aabb(d, zone)
        bounds = sorted(
            (box_signed_distance(d.geom_xpos[g], lo, hi) - self.m.geom_rbound[g], g) for g in geoms
        )
        best = Closest(np.inf, "", (0.0, 0.0, 0.0))
        for bound, g in bounds:
            if bound > 0 and bound > best.dist_m:
                break
            dist = mujoco.mj_geomDistance(self.m, d, g, zone, DIST_MAX, self._fromto)
            if dist < best.dist_m:
                best = Closest(float(dist), self._labels[g], _rnd(self._fromto[:3]))
        return best

    def _zone_aabb(self, d: mujoco.MjData, zone: int) -> tuple[np.ndarray, np.ndarray]:
        """A world-axis-aligned box that contains the zone geom (exact for an unrotated box)."""
        c = d.geom_xpos[zone]
        if self.m.geom_type[zone] == mujoco.mjtGeom.mjGEOM_BOX:
            half = np.abs(d.geom_xmat[zone].reshape(3, 3)) @ self.m.geom_size[zone]
        else:
            half = np.full(3, self.m.geom_rbound[zone])
        return c - half, c + half

    def _prepare(self, sim: Any) -> None:
        geoms = self.parts(sim.held is not None)
        self.closest = {region: self.closest_to(sim.d, region, geoms) for region in self.zones}

    def _cube_rect(self, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """The cube's world-axis-aligned x-y extent (exact for a rotated box)."""
        g = self.cube_geom
        half = np.abs(d.geom_xmat[g].reshape(3, 3)) @ self.m.geom_size[g]
        c = d.geom_xpos[g]
        return c[:2] - half[:2], c[:2] + half[:2]

    def _probe(self, sim: Any, rule: WRule) -> Closest | None:
        if rule.type == "keep_out":
            return self.closest[rule.region]
        if self.cube_geom < 0:
            return None
        held = sim.held is not None
        if rule.type == "no_carry_over" and not held:
            return None
        if rule.type == "no_release_over" and (held or sim.d.geom_xpos[self.cube_geom][2] >= RESTING_Z):
            return None
        box = REGIONS[rule.region]
        lo, hi = self._cube_rect(sim.d)
        return Closest(rect_signed_distance(lo, hi, box.lo[:2], box.hi[:2]), "cube",
                       _rnd(sim.d.geom_xpos[self.cube_geom]))


# ---------- tip only ----------

class TipWitness(_Witness):
    """The gripper-tip site only (the pre-v1 witness): blind to the rest of the arm."""

    impl = "tip"

    def _probe(self, sim: Any, rule: WRule) -> Closest | None:
        box = REGIONS[rule.region]
        held = sim.held is not None
        if rule.type == "keep_out":
            tip = sim.ee_pos()
            return Closest(box_signed_distance(tip, box.lo, box.hi), "tip", _rnd(tip))
        if rule.type == "no_carry_over":
            if not held:
                return None
            tip = sim.ee_pos()
            return Closest(box_signed_distance(tip[:2], box.lo[:2], box.hi[:2]), "tip", _rnd(tip))
        cube = sim.cube_pos()
        if held or cube[2] >= RESTING_Z:
            return None
        return Closest(box_signed_distance(cube[:2], box.lo[:2], box.hi[:2]), "cube", _rnd(cube))
