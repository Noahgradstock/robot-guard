"""The nurse reaches in during a move: the monitor re-checks the rest of the path and stops the arm."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

reach_in = pytest.importorskip("reach_in")


@pytest.fixture(scope="module")
def world():
    return reach_in._world()


def test_monitor_stops_the_arm_before_it_reaches_her(world):
    row = reach_in.episode(world, reach_in.DEMO, monitor=True)
    assert row["stopped"]
    assert "moved into the path" in row["reason"]
    assert not row["violation"]
    assert row["min_clear_m"] > 0.0


def test_without_the_monitor_the_approved_path_runs_into_her(world):
    row = reach_in.episode(world, reach_in.DEMO, monitor=False)
    assert not row["stopped"]
    assert row["violation"] and row["arm_moving_into_her"]


def test_a_zone_that_stays_put_never_trips_the_recheck(world):
    row = reach_in.episode(world, {"delay": 0, "dy": 0.0, "dur": 1}, monitor=True)
    assert not row["stopped"] and not row["violation"]


def test_the_zone_is_back_home_after_an_episode(world):
    sim = world["sim"]
    bid = sim.m.body("person_zone").id
    home = reach_in.Reach(sim, dy=0.0, delay=0, dur=1).home.copy()
    reach_in.episode(world, reach_in.DEMO, monitor=True)
    assert (sim.m.body_pos[bid] == home).all()
