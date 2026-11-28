"""Shared test fixtures: a headless sim, the hospital policy, a scratch runs dir, the demo run."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "policies" / "hospital.json"
RUN_DEMO = Path(__file__).resolve().parent / "fixtures" / "run_demo"


@pytest.fixture
def sim():
    """A fresh SimRobot without a renderer (works headless)."""
    from robot_guard.sim import SimRobot

    return SimRobot(render=False)


@pytest.fixture
def policy_path() -> Path:
    return POLICY_PATH


@pytest.fixture
def policy(policy_path):
    """The hospital policy as a WP1 LoadedPolicy (approval not required in tests).

    Skips until robot_guard/policy.py (WP1) exists, so other packages' tests still collect.
    """
    if importlib.util.find_spec("robot_guard.policy") is None:
        pytest.skip("robot_guard.policy (WP1) not built yet")
    from robot_guard.policy import load_policy

    return load_policy(policy_path, require_approval=False)


@pytest.fixture
def tmp_runs(tmp_path) -> Path:
    """An empty runs/ directory for Recorder(runs_dir=...)."""
    d = tmp_path / "runs"
    d.mkdir()
    return d


@pytest.fixture
def run_demo() -> Path:
    """The synthetic black-box fixture run (tests/fixtures/make_fixture.py)."""
    if not (RUN_DEMO / "events.jsonl").exists():
        pytest.fail("tests/fixtures/run_demo missing: run `uv run python tests/fixtures/make_fixture.py`")
    return RUN_DEMO
