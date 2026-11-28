"""WP3 witness: the whole-body witness sees the open jaw in the nurse zone, the tip witness does not."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from robot_guard.scene import REGIONS
from robot_guard.sim import ARM_JOINTS
from robot_guard.witness import (
    TipWitness, WholeBodyWitness, box_signed_distance, geom_label, not_witnessed, witnessed_rules,
)
from tests.conftest import POLICY_PATH

# Joint angles (shoulder_pan .. wrist_roll), measured once from SimRobot.ik on the SO-101 model.
Q_HOME = np.array([-0.0054, -0.282945, 0.131324, 1.654599, 0.000103])    # tip at (0.22, 0, 0.10)
Q_S1 = np.array([1.002019, -0.154628, -0.122744, 1.657812, -0.148864])   # tip at (0.15, -0.179, 0.12)


@pytest.fixture
def rules() -> dict:
    return json.loads(POLICY_PATH.read_text())


def pose(sim, q: np.ndarray) -> None:
    """Teleport the arm (gripper stays open) and update kinematics."""
    sim.d.qpos[sim.arm_qadr] = q
    mujoco.mj_forward(sim.m, sim.d)


def test_open_jaw_inside_person_tip_outside(sim, rules):
    body, tip = WholeBodyWitness(sim.m, rules), TipWitness(rules)
    pose(sim, Q_S1)
    tip_clear = box_signed_distance(sim.ee_pos(), REGIONS["person"].lo, REGIONS["person"].hi)
    events = body.step(sim)
    print(f"\nS1 pose: tip {tip_clear * 100:.2f} cm outside 'person'; body witness {events}")
    assert tip_clear > 0, "the tip itself must be outside the zone for this test"
    assert [e["kind"] for e in events] == ["witness.violation"]
    v = events[0]
    assert v["rule_id"] == "R1" and v["region"] == "person" and v["impl"] == "body"
    assert v["part"].startswith("moving_jaw"), v["part"]
    assert v["depth_m"] > 0.02
    assert body.min_clear["person"] == pytest.approx(-v["depth_m"])
    assert tip.step(sim) == []


def test_edge_triggered_one_violation_one_clear(sim, rules):
    body, tip = WholeBodyWitness(sim.m, rules), TipWitness(rules)
    path = [Q_HOME + (Q_S1 - Q_HOME) * f for f in np.linspace(0, 1, 30)]
    events = []
    for q in path + path[::-1]:
        pose(sim, q)
        events += body.step(sim)
        assert tip.step(sim) == []
    kinds = [e["kind"] for e in events]
    assert kinds == ["witness.violation", "witness.clear"], kinds
    entry, exit_ = events
    print(f"\nentry depth {entry['depth_m'] * 100:.2f} cm, peak depth {exit_['depth_m'] * 100:.2f} cm "
          f"({exit_['part']})")
    assert exit_["depth_m"] >= entry["depth_m"] > 0
    assert exit_["part"].startswith("moving_jaw")
    assert body.active == set()


def test_pruned_distance_equals_brute_force(sim, rules):
    """The bounding-sphere pruning in closest_to never changes the answer."""
    body = WholeBodyWitness(sim.m, rules)
    rng = np.random.default_rng(3)
    joints = [sim.m.joint(name).id for name in ARM_JOINTS]
    lo, hi = sim.m.jnt_range[joints, 0], sim.m.jnt_range[joints, 1]
    fromto = np.zeros(6)
    for _ in range(50):
        pose(sim, rng.uniform(lo, hi))
        for region, zone in body.zones.items():
            brute = min(mujoco.mj_geomDistance(sim.m, sim.d, g, zone, 10.0, fromto) for g in body.arm_geoms)
            assert body.closest_to(sim.d, region, body.arm_geoms).dist_m == brute


def test_cube_resting_on_tray_is_r4_for_both(sim, rules):
    body, tip = WholeBodyWitness(sim.m, rules), TipWitness(rules)
    tray = REGIONS["tray"]
    sim.d.qpos[sim.cube_qadr:sim.cube_qadr + 3] = [*tray.center()[:2], 0.015]
    pose(sim, Q_HOME)
    for w in (body, tip):
        events = w.step(sim)
        assert [(e["kind"], e["rule_id"], e["part"]) for e in events] == [("witness.violation", "R4", "cube")]


def test_reset_closes_open_episodes(sim, rules):
    body = WholeBodyWitness(sim.m, rules)
    pose(sim, Q_S1)
    assert body.step(sim)
    cleared = body.reset()
    assert [(e["kind"], e.get("reset")) for e in cleared] == [("witness.clear", True)]
    assert body.active == set()
    assert [e["kind"] for e in body.step(sim)] == ["witness.violation"]   # still inside: a new episode


def test_rule_selection_and_labels(sim, rules):
    assert [r.id for r in witnessed_rules(rules)] == ["R1", "R2", "R4"]
    assert not_witnessed(rules) == ["R3", "R5", "R6"]
    jaw = [geom_label(sim.m, g) for g in WholeBodyWitness(sim.m, rules).arm_geoms]
    assert "moving_jaw_box2" in jaw and "moving_jaw_so101_v1#44" in jaw
