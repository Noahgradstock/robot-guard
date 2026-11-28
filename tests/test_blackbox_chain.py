"""WP3 black box: hash chains, seal, verify, schema strictness and back-compat."""

from __future__ import annotations

import base64
import json
import stat
import threading
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_guard.blackbox import seal as seal_mod
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from robot_guard.blackbox.schema import ChainWriter, canonical, event_body
from robot_guard.blackbox.seal import SealError, fingerprint, key_path, load_or_create_key, seal, seal_body
from robot_guard.blackbox.verify import verify
from robot_guard.blackbox.writer import BlackBoxError, critical, run_outside_critical
from robot_guard.contracts import Decision
from robot_guard.recorder import ROOT as REPO_ROOT
from robot_guard.recorder import Recorder, _display_path
from tests.conftest import POLICY_PATH, ROOT

POLICY = json.loads(POLICY_PATH.read_text())


@pytest.fixture(autouse=True)
def key_home(tmp_path, monkeypatch) -> Path:
    """Every test signs with a throwaway key outside the repo."""
    home = tmp_path / "keyhome"
    monkeypatch.setenv("ROBOT_GUARD_HOME", str(home))
    return home


def recorder(tmp_runs: Path, name: str = "chain") -> Recorder:
    return Recorder(name, POLICY, runs_dir=tmp_runs, rerun=False, signals=False)


def run_with(tmp_runs: Path, n_events: int) -> Path:
    """A closed, sealed run with exactly n_events lines in events.jsonl."""
    rec = recorder(tmp_runs)
    for i in range(n_events - 3):          # + run.start, policy.loaded, run.end
        rec.note(f"note {i}")
    rec.close()
    return rec.run_dir


def lines(path: Path) -> list[bytes]:
    return path.read_bytes().splitlines(keepends=True)


@pytest.fixture
def run1000(tmp_runs) -> Path:
    return run_with(tmp_runs, 1000)


def test_1000_events_verify(run1000):
    v = verify(run1000)
    assert v["ok"] and v["terminated"] and v["status"] == "ok"
    assert v["chains"]["events"]["count"] == 1000
    assert v["sealed"] and v["sig_ok"] and v["key_trusted"] and all(v["files_ok"].values())
    assert v["heads_ok"] is True


def test_flip_one_byte_in_line_500(run1000):
    path = run1000 / "events.jsonl"
    ls = lines(path)
    i = ls[499].index(b"note ") + 1
    ls[499] = ls[499][:i] + bytes([ls[499][i] ^ 0x01]) + ls[499][i + 1:]
    path.write_bytes(b"".join(ls))
    v = verify(run1000)
    assert v["chains"]["events"]["first_bad_seq"] == 500
    assert not v["ok"]


@pytest.mark.parametrize("edit", ["delete", "swap"])
def test_deleted_or_swapped_line(run1000, edit):
    path = run1000 / "events.jsonl"
    ls = lines(path)
    if edit == "delete":
        del ls[499]
    else:
        ls[499], ls[500] = ls[500], ls[499]
    path.write_bytes(b"".join(ls))
    v = verify(run1000)
    assert v["chains"]["events"]["first_bad_seq"] == 500
    assert not v["ok"]


def test_wrong_signature(run1000):
    path = run1000 / "seal.json"
    body = json.loads(path.read_text())
    sig = bytearray(base64.b64decode(body["sig"]))
    sig[0] ^= 0xFF
    body["sig"] = base64.b64encode(bytes(sig)).decode()
    path.write_text(json.dumps(body))
    v = verify(run1000)
    assert v["sig_ok"] is False and not v["ok"]


def test_rechained_forgery_is_caught_by_seal(run1000):
    """Rewrite one note and re-hash the whole chain: every line chains, but the seal no longer matches."""
    path = run1000 / "events.jsonl"
    old = [json.loads(raw) for raw in lines(path)]
    old[499]["data"]["text"] = "nothing happened"
    path.unlink()
    with ChainWriter(path, "events") as w:
        for line in old:
            w.append(line)
    v = verify(run1000)
    assert v["chains"]["events"]["first_bad_seq"] is None
    assert v["files_ok"]["events.jsonl"] is False and not v["ok"]


def test_state_tamper_breaks_heads(tmp_runs, sim):
    rec = recorder(tmp_runs)
    for _ in range(5):
        mujoco.mj_step(sim.m, sim.d)
        rec.on_step(sim)
    rec.close()
    path = rec.run_dir / "state.jsonl"
    path.write_bytes(b"".join(lines(path)[:-1]))           # drop the last state row
    v = verify(rec.run_dir)
    assert v["chains"]["state"]["first_bad_seq"] is None
    assert v["heads_ok"] is False and not v["ok"]


def test_partial_last_line_is_flagged_not_fatal(run1000):
    with open(run1000 / "events.jsonl", "ab") as f:
        f.write(b'{"data":{"text":"half a li')
    (run1000 / "seal.json").unlink()                      # an unsealed crashed run
    v = verify(run1000)
    assert v["chains"]["events"]["truncated_tail"] and v["chains"]["events"]["count"] == 1000
    assert v["chain_ok"] and v["sealed"] is False and v["sig_ok"] is None
    assert not v["ok"] and "not sealed" in v["not_verified"]   # intact, but nothing proves it


def test_key_is_private_and_outside_repo(run1000, key_home):
    path = key_path()
    assert path.parent == key_home and path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not path.resolve().is_relative_to(ROOT)


def test_key_in_repo_or_world_readable_is_refused(monkeypatch, key_home):
    monkeypatch.setenv("ROBOT_GUARD_HOME", str(ROOT / "never-created"))
    with pytest.raises(SealError, match="inside the repository"):
        load_or_create_key()
    assert not (ROOT / "never-created").exists()
    monkeypatch.setenv("ROBOT_GUARD_HOME", str(key_home))
    load_or_create_key()
    key_path().chmod(0o644)
    with pytest.raises(SealError, match="readable by others"):
        load_or_create_key()


def test_unsealable_run_still_closes(tmp_runs, monkeypatch):
    monkeypatch.setattr(seal_mod, "load_or_create_key", lambda: (_ for _ in ()).throw(SealError("no key")))
    rec = recorder(tmp_runs)
    summary = rec.close()
    assert summary["sealed"] is False and "no key" in summary["seal_error"]
    v = verify(rec.run_dir)
    assert v["chain_ok"] and v["terminated"] and not v["sealed"] and not v["ok"]


def test_fixture_run_verifies(run_demo):
    v = verify(run_demo)
    assert v["chain_ok"] and v["terminated"] and v["heads_ok"] and not v["sealed"] and not v["ok"]
    assert v["chains"]["claude"]["count"] > 0
    assert all(not c["schema_errors"] for c in v["chains"].values())


def test_schema_is_strict_and_nan_is_loggable(tmp_runs):
    rec = recorder(tmp_runs)
    with pytest.raises(ValueError, match="unknown event kind"):
        rec.event("robot.teleport", "robot", {})
    with pytest.raises(ValueError, match="missing data keys"):
        rec.event("cmd.exec", "robot", {"request": "e000001"})
    with pytest.raises(ValueError, match="not allowed"):
        rec.event("guard.decision", "llm", {})
    eid = rec.event("cmd.request", "mcp", {"cmd": {"op": "move_to", "target": [float("nan"), np.inf, 0.1]},
                                          "from": None, "guard_input": None})
    rec.close()
    with pytest.raises(BlackBoxError):
        rec.note("after close")
    line = json.loads(lines(rec.run_dir / "events.jsonl")[int(eid[1:]) - 1])
    assert line["data"]["cmd"]["target"] == ["NaN", "Infinity", 0.1]
    assert verify(rec.run_dir)["ok"]


def test_threads_keep_one_chain(tmp_runs):
    rec = recorder(tmp_runs)
    threads = [threading.Thread(target=lambda k=k: [rec.note(f"t{k}-{i}") for i in range(100)]) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rec.close()
    v = verify(rec.run_dir)
    assert v["ok"] and v["chains"]["events"]["count"] == 2 + 800 + 1


def test_signal_work_is_deferred_out_of_an_append():
    order: list[str] = []
    with critical():
        run_outside_critical(lambda: order.append("deferred"))
        order.append("append done")
    assert order == ["append done", "deferred"]


def test_recorder_events_and_state_rows(tmp_runs, sim):
    """A guarded-looking command: request, decision, motion ticks, witness, exec, all linked."""
    rec = recorder(tmp_runs)
    rec.instruction("Wait next to the nurse.")
    req = rec.event("cmd.request", "script", {"cmd": {"op": "move_to", "target": [0.15, -0.179, 0.12]},
                                             "from": None, "guard_input": None})
    dec = Decision("allow", {"op": "move_to", "target": [0.15, -0.179, 0.12]}, impl="v0")
    rec.event("guard.decision", "guard", dec.to_dict() | {"request": req}, parent=req)
    q0 = sim.d.qpos[sim.arm_qadr].copy()
    q1 = np.array([1.002019, -0.154628, -0.122744, 1.657812, -0.148864])
    for f in np.linspace(0, 1, 20):
        sim.d.qpos[sim.arm_qadr] = q0 + (q1 - q0) * f
        sim.d.time += 0.05
        mujoco.mj_forward(sim.m, sim.d)
        rec.on_step(sim)
    rec.event("cmd.exec", "robot", {"request": req, "tick_start": 0, "tick_end": rec.tick, "result": {"ok": True}})
    summary = json.loads((rec.run_dir / "summary.json").read_text())
    assert summary["status"] == "running" and summary["counts"]["allow"] == 1
    out = rec.close()
    events = [json.loads(raw) for raw in lines(rec.run_dir / "events.jsonl")]
    rows = [json.loads(raw) for raw in lines(rec.run_dir / "state.jsonl")]
    violation = next(e for e in events if e["kind"] == "witness.violation")
    assert violation["data"]["during"] == req and violation["data"]["part"].startswith("moving_jaw")
    assert len(rows) == 20 and rows[-1]["min_clear"]["person"] < 0 and rows[-1]["during"] == req
    assert rows[-1]["t_sim"] == pytest.approx(1.0) and rows[-1]["ee_speed"] > 0
    assert set(rows[-1]["links"]) == {"base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw"}
    assert out["violations"] == 1 and out["violations_open"] == ["R1"] and out["counts"]["violation_tip"] == 0
    assert json.loads((tmp_runs / f"{rec.run_id}.summary.json").read_text()) == out
    end = events[-1]
    assert end["kind"] == "run.end" and end["data"]["heads"]["state"] == rows[-1]["h"]
    [open_ep] = end["data"]["witness_open"]           # still inside at the end: peak kept in run.end
    assert open_ep["violation"] == violation["id"] and open_ep["depth_m"] == -min(r["min_clear"]["person"] for r in rows)
    assert verify(rec.run_dir)["ok"]


def test_backcompat_api(tmp_runs, sim):
    """What demo.py, mcp_server.py and eval_fuzz.py use: base, thought, decision, _active, violations."""
    rec = recorder(tmp_runs, "fuzz-on")
    rec.thought("hello")
    sim.d.qpos[sim.arm_qadr] = [1.002019, -0.154628, -0.122744, 1.657812, -0.148864]
    mujoco.mj_forward(sim.m, sim.d)
    rec.on_step(sim)
    assert "R1" in rec._active and rec.violations[0]["rule"] == "R1"
    rec._active.clear()
    assert len(rec._active) == 0
    rec.decision({"op": "open_gripper"}, Decision("allow", {"op": "open_gripper"}), {"ok": True})
    summary = rec.close()
    assert rec.base.with_suffix(".summary.json").is_file()
    assert summary["violations"] == 1
    events = [json.loads(raw) for raw in lines(rec.run_dir / "events.jsonl")]
    [clear] = [e for e in events if e["kind"] == "witness.clear"]
    assert clear["data"]["reset"] is True and clear["data"]["violation"] == rec.violations[0]["event"]
    assert "cmd.exec" in [e["kind"] for e in events]
    assert verify(rec.run_dir)["ok"]


def test_run_ids(tmp_runs):
    a, b = recorder(tmp_runs, "Nurse V1!"), recorder(tmp_runs, "Nurse V1!")
    assert a.run_id.endswith("-nurse-v1") and a.run_id != b.run_id
    with pytest.raises(ValueError):
        Recorder("x", POLICY, runs_dir=tmp_runs, rerun=False, run_id="../evil", signals=False)
    a.close()
    b.close()
    manifest = json.loads((a.run_dir / "manifest.json").read_text())
    assert manifest["run"] == a.run_id and manifest["policy_sha256"] == a.start["policy_sha256"]


def test_rerun_recording_is_sealed(tmp_runs, sim):
    rec = Recorder("rr", POLICY, runs_dir=tmp_runs, rerun=True, signals=False)
    mujoco.mj_step(sim.m, sim.d)
    rec.on_step(sim)
    rec.note("with rerun")
    rec.close()
    v = verify(rec.run_dir)
    assert v["ok"] and v["files_ok"]["recording.rrd"] and (rec.run_dir / "recording.rrd").stat().st_size > 0
    with open(rec.run_dir / "recording.rrd", "ab") as f:
        f.write(b"x")
    assert verify(rec.run_dir)["files_ok"]["recording.rrd"] is False
    seal(rec.run_dir)                                       # re-sealing accepts the current bytes
    assert verify(rec.run_dir)["ok"]


def _rechain(path: Path, lines_: list[dict]) -> None:
    path.unlink()
    with ChainWriter(path, "events") as w:
        for line in lines_:
            w.append(line)


def test_chain_file_added_after_sealing_is_caught(tmp_runs):
    """A fabricated claude.jsonl ("CVR") dropped into a sealed run must not verify."""
    rec = recorder(tmp_runs)
    rec.close()
    with ChainWriter(rec.run_dir / "claude.jsonl", "claude") as w:
        w.append(event_body(rec.run_id, "llm.message", "llm", {"text": "made up"}, tick=0, t_sim=0.0,
                            t_wall="", t_mono_ns=0))
    v = verify(rec.run_dir)
    assert v["files_ok"]["claude.jsonl"] is False and not v["ok"]


def test_reseal_with_another_key_is_not_ok(run1000):
    """Rewrite, re-chain and re-sign with a fresh key: the signature checks, but not by our key."""
    path = run1000 / "events.jsonl"
    old = [json.loads(raw) for raw in lines(path)]
    old[499]["data"]["text"] = "nothing happened"
    _rechain(path, old)
    seal(run1000, key=Ed25519PrivateKey.generate())
    v = verify(run1000)
    assert v["sig_ok"] and all(v["files_ok"].values())
    assert v["key_trusted"] is False and not v["ok"] and "another key" in v["seal_problem"]


def test_pinned_key_is_trusted_on_another_machine(run1000):
    """A run sealed elsewhere verifies when its key is pinned in ../TRUSTED_KEYS (the repo's examples)."""
    other = Ed25519PrivateKey.generate()
    body = seal(run1000, key=other)
    assert verify(run1000)["key_trusted"] is False
    (key_path().parent / "TRUSTED_KEYS").write_text(f"# pinned\n{body['pubkey_fpr']}  # examples\n")
    v = verify(run1000)
    assert v["ok"] and v["key_trusted"] and v["key_source"] == "pinned" and v["key_fpr"] == body["pubkey_fpr"]


def test_pin_does_not_trust_a_different_key(run1000):
    """A pin for one key does not make a re-signed (rewritten) run with another key verify."""
    (key_path().parent / "TRUSTED_KEYS").write_text(fingerprint(b"x" * 32) + "\n")
    seal(run1000, key=Ed25519PrivateKey.generate())
    v = verify(run1000)
    assert v["key_trusted"] is False and not v["ok"] and "TRUSTED_KEYS" in v["seal_problem"]


def test_examples_are_pinned():
    """Every committed canonical run is sealed with a key pinned in examples/runs/TRUSTED_KEYS."""
    root = ROOT / "examples" / "runs"
    pins = seal_mod.pinned_fprs()
    for run in sorted(p for p in root.iterdir() if (p / "seal.json").is_file()):
        assert json.loads((run / "seal.json").read_text())["pubkey_fpr"] in pins, run.name


def _sign(run_dir: Path, body: dict) -> None:
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes_raw()
    body.update(pubkey=base64.b64encode(pub).decode(), pubkey_fpr=fingerprint(pub))
    body["sig"] = base64.b64encode(key.sign(canonical(body))).decode()
    (run_dir / "seal.json").write_text(json.dumps(body))


@pytest.mark.parametrize("files", [
    {"../../../etc/passwd": {"sha256": "0"}, "/etc/hosts": {"sha256": "0"}},
    ["events.jsonl"],
    {"events.jsonl": "not an object"},
])
def test_hostile_seal_never_crashes_or_opens_foreign_paths(tmp_runs, files):
    rec = recorder(tmp_runs)
    rec.close()
    body = seal_body(rec.run_dir)
    body["files"] = files if not isinstance(files, dict) else {**body["files"], **files}
    _sign(rec.run_dir, body)
    v = verify(rec.run_dir)
    assert not v["ok"]
    assert all(v["files_ok"].get(n) is not True for n in ("../../../etc/passwd", "/etc/hosts"))


def test_hostile_run_end_never_crashes(tmp_runs):
    """A re-chained, unsealed run whose run.end data is not an object: reported, not a crash."""
    rec = recorder(tmp_runs)
    rec.close()
    (rec.run_dir / "seal.json").unlink()
    path = rec.run_dir / "events.jsonl"
    old = [json.loads(raw) for raw in lines(path)]
    old[-1]["data"] = "boom"
    _rechain(path, old)
    v = verify(rec.run_dir)
    assert v["terminated"] and v["status"] is None and v["heads_ok"] is False and not v["ok"]


def test_summary_paths_carry_no_home_directory(tmp_path):
    inside = REPO_ROOT / "runs" / "x" / "recording.rrd"
    assert _display_path(inside) == "runs/x/recording.rrd"
    assert _display_path(tmp_path / "a") == str(tmp_path / "a")


# ---------- forged runs (security review, 28 Nov) ----------

def _forge(run_dir: Path) -> None:
    """Edit one note and re-chain: every line still hashes, only a trusted seal can tell."""
    path = run_dir / "events.jsonl"
    old = [json.loads(raw) for raw in lines(path)]
    old[5]["data"]["text"] = "nothing happened"
    _rechain(path, old)


def test_edited_run_with_seal_deleted_is_not_verified(run1000):
    _forge(run1000)
    (run1000 / "seal.json").unlink()
    v = verify(run1000)
    assert v["chain_ok"] and not v["ok"] and "not sealed" in v["not_verified"]


def test_self_signed_seal_is_not_trusted_without_a_local_key_or_pin(run1000, monkeypatch, tmp_path):
    _forge(run1000)
    seal(run1000, key=Ed25519PrivateKey.generate())
    monkeypatch.setenv("ROBOT_GUARD_HOME", str(tmp_path / "empty-home"))   # this machine has no key
    monkeypatch.setattr(seal_mod, "trusted_keys_files", lambda: (tmp_path / "no-pins",))
    v = verify(run1000)
    assert v["sig_ok"] and v["key_trusted"] is False and not v["ok"] and not v["chain_ok"]


def test_trusted_keys_beside_the_run_is_ignored(run1000):
    """A forger ships their own TRUSTED_KEYS next to the run: it must not pin their key."""
    _forge(run1000)
    body = seal(run1000, key=Ed25519PrivateKey.generate())
    (run1000.parent / "TRUSTED_KEYS").write_text(body["pubkey_fpr"] + "\n")
    v = verify(run1000)
    assert v["key_trusted"] is False and not v["ok"]


def test_run_copied_under_another_name_is_not_verified(run1000):
    import shutil

    other = run1000.parent / "nurse-v1"
    shutil.copytree(run1000, other)
    v = verify(other)
    assert v["sig_ok"] and v["key_trusted"] and not v["ok"] and "holds run" in v["not_verified"]
    assert v["run_id"] == verify(run1000)["run_id"]


def test_canonical_folder_name_is_the_run_id_suffix(run1000):
    """examples/runs/nurse-v1 holds run <stamp>-nurse-v1: that naming verifies."""
    import shutil

    short = run1000.parent / run1000.name.split("-", 2)[2]
    shutil.copytree(run1000, short)
    assert verify(short)["ok"]


def test_seal_for_another_run_is_not_verified(tmp_runs):
    a, b = recorder(tmp_runs, "a"), recorder(tmp_runs, "b")
    a.close(), b.close()
    for name in ("events.jsonl", "state.jsonl"):           # b's chains under a's (valid) seal
        if (b.run_dir / name).exists():
            (a.run_dir / name).write_bytes((b.run_dir / name).read_bytes())
    seal(a.run_dir)
    body = json.loads((a.run_dir / "seal.json").read_text())
    assert body["run"] == a.run_dir.name
    v = verify(a.run_dir)
    assert not v["ok"] and v["not_verified"]


def test_failed_write_never_corrupts_the_middle_of_the_chain(tmp_path):
    """A short write then ENOSPC: the partial line is cut off and later appends are refused,
    so the file keeps a valid chain instead of a broken line with good lines glued after it."""
    import errno
    import os
    from unittest import mock

    from robot_guard.blackbox import writer
    from robot_guard.blackbox.verify import verify_chain
    from robot_guard.blackbox.writer import ChainLog

    log = ChainLog(tmp_path / "events.jsonl", "events")
    log.append({"kind": "note", "data": {"a": 1}})
    real_write, calls = os.write, {"n": 0}

    def flaky(fd, view):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_write(fd, bytes(view[:20]))      # short write
        raise OSError(errno.ENOSPC, "No space left on device")

    with mock.patch.object(writer.os, "write", flaky), pytest.raises(BlackBoxError):
        log.append({"kind": "note", "data": {"a": 2}})
    with pytest.raises(BlackBoxError, match="failed write"):
        log.append({"kind": "note", "data": {"a": 3}})   # disk freed: still refused
    log.close()
    c = verify_chain(tmp_path / "events.jsonl", "events")
    assert c["count"] == 1 and c["first_bad_seq"] is None and not c["truncated_tail"]
