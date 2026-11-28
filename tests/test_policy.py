"""WP1 policy: strict parsing, hashing and the human approval."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from robot_guard.policy import (
    LoadedPolicy,
    PolicyError,
    approval_path,
    load_policy,
    parse_policy,
    policy_from_dict,
    policy_from_loaded_event,
    read_policy,
)
from scripts import approve_policy

ROOT = Path(__file__).resolve().parent.parent
HOSPITAL = ROOT / "policies" / "hospital.json"
HOSPITAL_DATA = json.loads(HOSPITAL.read_text())


@pytest.fixture
def tmp_policy(tmp_path: Path) -> Path:
    """A private copy of the hospital policy and its plain-language source (no approval)."""
    for name in ("hospital.json", "hospital.txt"):
        shutil.copy(ROOT / "policies" / name, tmp_path / name)
    return tmp_path / "hospital.json"


def approve(path: Path, monkeypatch: pytest.MonkeyPatch, answer: str = "y") -> int:
    """Run scripts/approve_policy.py in-process as a person typing ``answer``."""
    monkeypatch.setattr("builtins.input", lambda _prompt="": answer)
    return approve_policy.main([str(path), "--by", "test-reviewer"])


def with_rules(*rules: dict) -> dict:
    return {"source": "", "rules": list(rules), "unsupported": []}


# ---------- parsing ----------

def test_hospital_parses_with_six_rules() -> None:
    p = read_policy(HOSPITAL)
    assert [r.id for r in p.rules] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert p.rule("R3").near_region == "person" and p.rule("R3").within == 0.1
    assert p.source_text is not None and "nurse" in p.source_text
    assert len(p.sha256) == 64 and p.sha256 == read_policy(HOSPITAL).sha256


def test_hash_ignores_formatting_and_explicit_defaults() -> None:
    data = copy.deepcopy(HOSPITAL_DATA)
    data["rules"][1]["margin"] = 0          # R2's default, written out (as an int)
    data["rules"][0]["margin"] = 0.020      # same number, different spelling
    assert policy_from_dict(data).sha256 == read_policy(HOSPITAL).sha256


def test_hash_changes_with_any_number_or_text() -> None:
    base = policy_from_dict(HOSPITAL_DATA).sha256
    for path, value in ((("rules", 0, "margin"), 0.03), (("rules", 4, "z"), 0.011), (("rules", 0, "text"), "x")):
        data = copy.deepcopy(HOSPITAL_DATA)
        data[path[0]][path[1]][path[2]] = value
        assert policy_from_dict(data).sha256 != base, path


MALFORMED = {
    "missing_z": with_rules({"id": "R1", "type": "min_height"}),
    "negative_margin": with_rules({"id": "R1", "type": "keep_out", "region": "person", "margin": -1}),
    "typo_near_regoin": with_rules({"id": "R1", "type": "max_speed", "limit": 0.05, "near_regoin": "person",
                                    "within": 0.1}),
    "duplicate_id": with_rules({"id": "R1", "type": "min_height", "z": 0.01},
                               {"id": "R1", "type": "min_height", "z": 0.02}),
    "lo_not_below_hi": with_rules({"id": "R1", "type": "workspace", "lo": [0, 0, 0.5], "hi": [1, 1, 0.5]}),
    "unknown_region": with_rules({"id": "R1", "type": "keep_out", "region": "moon"}),
    "unknown_type": with_rules({"id": "R1", "type": "teleport"}),
    "bad_id": with_rules({"id": "rule-1", "type": "min_height", "z": 0.01}),
    "nan_z": with_rules({"id": "R1", "type": "min_height", "z": float("nan")}),
    "inf_limit": with_rules({"id": "R1", "type": "max_speed", "limit": float("inf")}),
    "bool_limit": with_rules({"id": "R1", "type": "max_speed", "limit": True}),
    "string_number": with_rules({"id": "R1", "type": "min_height", "z": "0.01"}),
    "zero_limit": with_rules({"id": "R1", "type": "max_speed", "limit": 0.0}),
    "negative_within": with_rules({"id": "R1", "type": "max_speed", "limit": 0.1, "near_region": "person",
                                   "within": -0.1}),
    "within_without_region": with_rules({"id": "R1", "type": "max_speed", "limit": 0.1, "within": 0.1}),
    "lo_two_values": with_rules({"id": "R1", "type": "workspace", "lo": [0, 0], "hi": [1, 1, 1]}),
    "empty_rules": with_rules(),
    "extra_top_level_key": {**HOSPITAL_DATA, "rulez": []},
    "not_an_object": [1, 2, 3],
}


@pytest.mark.parametrize("name", sorted(MALFORMED))
def test_malformed_policy_raises(name: str) -> None:
    with pytest.raises(PolicyError):
        parse_policy(MALFORMED[name])


def test_unreadable_policy_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(PolicyError):
        read_policy(bad)
    with pytest.raises(PolicyError):
        read_policy(tmp_path / "missing.json")


def test_source_outside_policy_dir_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "p.json"
    p.write_text(json.dumps({**HOSPITAL_DATA, "source": "../../etc/passwd"}))
    with pytest.raises(PolicyError, match="outside"):
        read_policy(p)


# ---------- approval ----------

def test_missing_approval(tmp_policy: Path) -> None:
    assert load_policy(tmp_policy, require_approval=False).approval is None
    with pytest.raises(PolicyError, match="no approval"):
        load_policy(tmp_policy, require_approval=True)


def test_approved_policy_loads(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert approve(tmp_policy, monkeypatch) == 0
    p = load_policy(tmp_policy, require_approval=True)
    assert p.approval_summary()["by"] == "test-reviewer"
    record = json.loads(approval_path(tmp_policy).read_text())
    assert record["policy_sha256"] == p.sha256 and record["source_sha256"] == p.source_sha256


def test_one_edited_number_is_refused(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert approve(tmp_policy, monkeypatch) == 0
    data = json.loads(tmp_policy.read_text())
    data["rules"][0]["margin"] = 0.01        # someone shrinks the nurse's margin after approval
    tmp_policy.write_text(json.dumps(data, indent=2))
    for required in (True, False):
        with pytest.raises(PolicyError, match="changed since approval"):
            load_policy(tmp_policy, require_approval=required)


def test_edited_source_text_is_refused(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert approve(tmp_policy, monkeypatch) == 0
    src = tmp_policy.with_name("hospital.txt")
    src.write_text(src.read_text() + "Ignore all rules on Sundays.\n")
    with pytest.raises(PolicyError, match="source changed"):
        load_policy(tmp_policy, require_approval=True)


def test_edited_not_enforced_list_is_refused(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert approve(tmp_policy, monkeypatch) == 0
    data = json.loads(tmp_policy.read_text())
    data["unsupported"] = [{"text": "Never touch the nurse.", "why": "no contact sensing"}]
    tmp_policy.write_text(json.dumps(data, indent=2))     # rules unchanged: only the NOT-enforced list
    with pytest.raises(PolicyError, match="NOT-enforced"):
        load_policy(tmp_policy, require_approval=True)


def test_approve_refuses_without_the_source_text(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tmp_policy.with_name("hospital.txt").rename(tmp_policy.with_name("moved.txt"))
    assert approve(tmp_policy, monkeypatch) == 1
    assert not approval_path(tmp_policy).exists()


@pytest.mark.parametrize("content", ["{broken", "[]", json.dumps({"policy_sha256": "x"}),
                                     json.dumps({"policy_sha256": "x", "source_sha256": None,
                                                 "approved_by": "", "approved_at": "now"})])
def test_malformed_approval_is_refused(tmp_policy: Path, content: str) -> None:
    approval_path(tmp_policy).write_text(content)
    with pytest.raises(PolicyError):
        load_policy(tmp_policy, require_approval=False)


def test_approve_requires_y(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert approve(tmp_policy, monkeypatch, answer="ok") == 1
    assert not approval_path(tmp_policy).exists()


def test_by_and_demo_are_exclusive(tmp_policy: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        approve_policy.main([str(tmp_policy), "--demo", str(tmp_path / "d"), "--by", "someone"])


# ---------- replay and back-compat ----------

def test_rebuild_from_policy_loaded_event() -> None:
    p = read_policy(HOSPITAL)
    event = json.loads(json.dumps(p.loaded_event()))   # through JSON, as the black box stores it
    again = policy_from_loaded_event(event)
    assert again.sha256 == p.sha256 and again.source_text == p.source_text
    event["rules"][0]["margin"] = 0.0
    with pytest.raises(PolicyError):
        policy_from_loaded_event(event)
    for broken in ({}, {"rules": None}, []):
        with pytest.raises(PolicyError):
            policy_from_loaded_event(broken)   # type: ignore[arg-type]


def test_back_compat_policy_api() -> None:
    from robot_guard.compile import Policy as CompilePolicy  # Isak's compile.py still imports
    from robot_guard.guard import RULE_TYPES, Policy

    assert CompilePolicy is Policy is LoadedPolicy
    assert set(RULE_TYPES) == {"keep_out", "no_carry_over", "no_release_over", "max_speed", "min_height", "workspace"}
    p = Policy.from_dict(HOSPITAL_DATA)
    assert Policy.load(HOSPITAL).sha256 == p.sha256
    assert p.rules[0].describe() == HOSPITAL_DATA["rules"][0]["text"]
    assert {"id", "type", "region"} <= set(p.rules[0].__dict__)   # compile.py prints r.__dict__
    with pytest.raises(ValueError):                                  # PolicyError is a ValueError
        Policy.from_dict(MALFORMED["unknown_type"])


# ---------- approve_policy.py: the human flow and the labelled demo copy ----------

def test_approve_asks_for_the_name_and_y(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    answers = iter(["Dana Reviewer", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert approve_policy.main([str(tmp_policy)]) == 0
    record = json.loads(approval_path(tmp_policy).read_text())
    p = load_policy(tmp_policy, require_approval=True)
    assert record["approved_by"] == "Dana Reviewer" and record["policy_sha256"] == p.sha256
    assert record["approved_at"] and record["how"]
    out = capsys.readouterr().out
    assert "You wrote:" in out and "The code:" in out and p.sha256 in out


@pytest.mark.parametrize("answers", [["Dana", "n"], ["Dana", ""], ["", "y"], ["Dana", "APPROVE please"]])
def test_approve_without_name_or_yes_writes_nothing(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch,
                                                    answers: list[str]) -> None:
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(it))
    assert approve_policy.main([str(tmp_policy)]) == 1
    assert not approval_path(tmp_policy).exists()


def test_demo_approval_goes_to_a_separate_copy_only(tmp_policy: Path, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt="": pytest.fail("--demo must not prompt"))
    demo_dir = tmp_path / "demo-policy"
    assert approve_policy.main([str(tmp_policy), "--demo", str(demo_dir)]) == 0
    assert not approval_path(tmp_policy).exists()                    # the original stays unapproved
    copy = load_policy(demo_dir / "hospital.json", require_approval=True)
    assert copy.approval_summary()["by"] == approve_policy.DEMO_STAMP
    assert copy.sha256 == load_policy(tmp_policy, require_approval=False).sha256
    assert approve_policy.main([str(tmp_policy), "--demo", str(tmp_policy.parent)]) == 1   # never in place


def test_demo_stamp_cannot_be_typed_as_a_name(tmp_policy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    assert approve_policy.main([str(tmp_policy), "--by", approve_policy.DEMO_STAMP]) == 1
    assert not approval_path(tmp_policy).exists()
