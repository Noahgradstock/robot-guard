"""scripts/stage.py: the one-command finalist demo runs end to end with no Claude, no arm, no viewer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import stage  # noqa: E402


def test_big_letters_and_fallback(capsys):
    out = stage.Out(colour=False)
    out.big("BLOCK R1")
    rows = [r for r in capsys.readouterr().out.splitlines() if r.strip()]
    assert len(rows) == 5 and all("█" in r for r in rows)
    out.big("why?")   # no glyph for '?': plain capitals instead
    assert ">>> WHY? <<<" in capsys.readouterr().out


def test_short_zones():
    text = "BLOCK ... within 2 cm of 'person' (box x 10 cm..40 cm, y -40 cm..-20 cm, z 0 cm..35 cm from the arm's base)."
    assert stage._short_zones(text) == "BLOCK ... within 2 cm of the nurse zone."


def test_stage_auto_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage, "DEMO_DIR", tmp_path / "demo-policy")   # never touch runs/demo-policy here
    rc = stage.main(["--auto", "--delay", "0", "--no-viewer", "--no-browser", "--color", "never",
                     "--runs-dir", str(tmp_path / "runs")])
    text = capsys.readouterr().out
    assert rc == stage.EXIT_OK, text
    for want in ("STEP 1/5", "STEP 5/5", "R1  “Never move into the space where the nurse is standing.”",
                 "INSIDE the nurse zone", "Task done, 0 violations.", "hash chain verified",
                 "/i/I001", "Claude plans. Plain code decides."):
        assert want in text, want
    # either a person's approval, or the hint plus the labelled demo approval; never silent
    flat = " ".join(text.split())   # long lines wrap at the terminal width
    human = "Any edit to the rules or their text voids it." in flat
    assert human or ("No person has approved these rules yet." in flat and "approve_policy.py" in flat
                     and "demo-operator (night build)" in flat)
    runs = sorted(p.name for p in (tmp_path / "runs").iterdir() if p.is_dir())
    assert [r.rsplit("-", 2)[-2:] for r in runs] == [["stage", "v0"], ["stage", "v1"]]


def test_stage_auto_with_a_person_approval_and_without(tmp_path, monkeypatch, capsys):
    """RUNBOOK order: section 1 approves the policy, then section 2 runs the tests. Both states must pass."""
    import shutil

    from robot_guard.blackbox.schema import write_json_atomic
    from robot_guard.policy import approval_path, read_policy
    from scripts.approve_policy import approval_record

    pol = tmp_path / "pol"
    pol.mkdir()
    for n in ("hospital.json", "hospital.txt"):
        shutil.copy(ROOT / "policies" / n, pol / n)
    monkeypatch.setattr(stage, "POLICY", pol / "hospital.json")
    monkeypatch.setattr(stage, "DEMO_DIR", tmp_path / "demo-policy")
    args = ["--auto", "--delay", "0", "--no-viewer", "--no-browser", "--color", "never"]
    assert stage.main([*args, "--runs-dir", str(tmp_path / "r1")]) == stage.EXIT_OK
    assert "demo-operator (night build)" in " ".join(capsys.readouterr().out.split())
    write_json_atomic(approval_path(pol / "hospital.json"), approval_record(read_policy(pol / "hospital.json"), "Noa"))
    assert stage.main([*args, "--runs-dir", str(tmp_path / "r2")]) == stage.EXIT_OK
    flat = " ".join(capsys.readouterr().out.split())
    assert "Any edit to the rules or their text voids it." in flat and "demo-operator" not in flat


def test_strict_approval_refuses_without_a_person(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage, "POLICY", tmp_path / "hospital.json")
    for name in ("hospital.json", "hospital.txt"):
        (tmp_path / name).write_bytes((ROOT / "policies" / name).read_bytes())
    rc = stage.main(["--auto", "--delay", "0", "--no-viewer", "--no-browser", "--color", "never",
                     "--strict-approval", "--runs-dir", str(tmp_path / "runs")])
    text = capsys.readouterr().out
    assert rc == stage.EXIT_POLICY
    assert "No person has approved these rules yet." in text and "uv run python scripts/approve_policy.py" in text
    assert not (tmp_path / "runs").exists()
