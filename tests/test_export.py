"""WP5: MCAP export and the Evidence Pack."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

import pytest
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from robot_guard.blackbox.evidence import evidence_html, write_evidence
from robot_guard.blackbox.export_mcap import JOINT_NAMES, MARKS, TOPICS, export_mcap
from robot_guard.blackbox.incidents import extract, load_run, read_chain

ROOT = Path(__file__).resolve().parent.parent
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

FIXTURE_CACHES = shutil.ignore_patterns("incidents.json", "narration.json", "export")


@pytest.fixture
def demo_copy(run_demo, tmp_path) -> Path:
    # Only the tracked fixture files: a derived/ cache left in the repo copy by a manual CLI run
    # (incidents.json, narration.json, export/) must not leak into the test.
    return Path(shutil.copytree(run_demo, tmp_path / "run_demo", ignore=FIXTURE_CACHES))


def test_mcap_round_trip(demo_copy):
    path = export_mcap(demo_copy)
    assert path == demo_copy / "export" / "run.mcap"
    counts: Counter[str] = Counter()
    first_js = None
    marks = []
    with open(path, "rb") as f:
        for _, channel, _, ros_msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            counts[channel.topic] += 1
            if channel.topic == TOPICS["joint_states"] and first_js is None:
                first_js = ros_msg
            if channel.topic == TOPICS["marks"]:
                marks.append(json.loads(ros_msg.data))
    n_state = len(read_chain(demo_copy / "state.jsonl", "state").lines)
    log = load_run(demo_copy)
    n_dec = sum(1 for e in log.events.lines if e["kind"] == "guard.decision")
    assert counts[TOPICS["joint_states"]] == n_state == 120
    assert counts[TOPICS["joint_commands"]] == n_state
    assert counts[TOPICS["decision"]] == n_dec
    assert list(first_js.name) == [*ARM, "gripper"] == list(JOINT_NAMES)
    assert len(first_js.position) == 6
    expected = [i for i in extract(demo_copy, write=False) if i["type"] in MARKS]
    assert counts[TOPICS["marks"]] == len(expected)
    assert {m["mark"] for m in marks} == {"violation", "near_miss", "block", "estop"}
    assert all(log.by_id[m["event"]] for m in marks)


def test_sidecars(demo_copy):
    export_mcap(demo_copy)
    episode = json.loads((demo_copy / "export" / "episode.json").read_text())
    assert episode == {"run": "run_demo", "task": "nurse hand-over (synthetic fixture)", "mode": "eval",
                       "rig_id": "so101-sim", "success": False}
    meta = tomllib.loads((demo_copy / "export" / "meta" / "ingest.toml").read_text())
    assert meta["episode"]["mode"] == "eval" and meta["topics"]["marks"] == "/robot_guard/marks"
    assert meta["counts"]["joint_states"] == 120


def test_export_is_deterministic(demo_copy):
    a = export_mcap(demo_copy).read_bytes()
    b = export_mcap(demo_copy).read_bytes()
    assert a == b


def test_rerun_mcap_check(demo_copy):
    rerun = Path(sys.executable).parent / "rerun"
    if not rerun.exists():
        pytest.skip("rerun CLI not installed in this venv")
    probe = subprocess.run([str(rerun), "mcap", "--help"], capture_output=True, text=True, timeout=60)
    if probe.returncode != 0 or "check" not in probe.stdout:
        pytest.skip("this rerun has no `mcap check`")
    res = subprocess.run([str(rerun), "mcap", "check", str(export_mcap(demo_copy))],
                         capture_output=True, text=True, timeout=120)
    print("\n" + res.stdout[-600:])
    assert res.returncode == 0, res.stderr


def test_evidence_pack_is_static_and_escaped(demo_copy):
    page = evidence_html(demo_copy)
    start = load_run(demo_copy).run_start()
    assert "<script" not in page.lower()
    assert start["policy_sha256"] in page
    assert "SYNTHETIC" in page and "Tamper-evident, not tamper-proof" in page
    assert "Never move into the space where the nurse is standing." in page
    out = write_evidence(demo_copy)
    assert out == demo_copy / "export" / "evidence.html" and out.read_text() == page


def test_evidence_escapes_log_text(demo_copy):
    """An incident template carrying markup from the log (an error message) is escaped."""
    from robot_guard.blackbox.schema import ChainWriter

    path = demo_copy / "events.jsonl"
    lines = [json.loads(ln) for ln in path.read_text().splitlines()]
    err = next(ln for ln in lines if ln["kind"] == "error")
    err["data"]["msg"] = "<script>alert(1)</script>"
    path.replace(demo_copy / "events.orig.jsonl")
    with ChainWriter(path, "events") as w:
        for line in lines:
            w.append(line)
    page = evidence_html(demo_copy)
    assert "<script" not in page.lower() and "&lt;script&gt;alert(1)" in page


def test_cli_export(demo_copy):
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "blackbox.py"), "export", str(demo_copy),
                          "--mcap", "--evidence"], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert (demo_copy / "export" / "run.mcap").is_file() and (demo_copy / "export" / "evidence.html").is_file()
