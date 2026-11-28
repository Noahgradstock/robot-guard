"""render_scene replays a run folder's logged qpos into MuJoCo and writes frames, deterministically."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
RUN_DEMO = Path(__file__).resolve().parent / "fixtures" / "run_demo"

rs = pytest.importorskip("scripts.render_scene")


@pytest.fixture(scope="module")
def view():
    try:
        return rs.SceneView(480, 320, "nurse")
    except Exception as e:  # no OpenGL context on this machine
        pytest.skip(f"offscreen MuJoCo rendering unavailable: {e}")


def test_runlog_reads_witness_and_decisions():
    log = rs.RunLog.load(RUN_DEMO)
    assert log.episodes and log.episodes[0].region == "person"
    kinds = {f.kind for f in log.feed}
    assert {"decision", "witness"} <= kinds
    st = log.state(log.episodes[0].start_tick)
    assert st["open_episodes"], "the witness episode is open at its own entry tick"
    assert st["arm_clear"] == log.row_at(st["tick"])["min_clear"]["person"]


def test_human_reason_converts_units_without_changing_numbers():
    assert (rs.human_reason("moving_jaw_so101_v1#44 enters 'person' by 0.043 m at waypoint 55/56")
            == "moving jaw would enter the nurse zone by 4.3 cm at waypoint 55/56")


def test_frames_are_deterministic_and_paint_the_violating_part(view):
    log = rs.RunLog.load(RUN_DEMO)
    tick = log.episodes[0].start_tick
    opts = rs.Opts(hud=True, highlight=True, trail=True, trail_from=log.first_tick, panel=False)
    st = log.state(tick, math.inf)
    ov = rs.overlay_for(view, log, st, opts)
    jaw = view.m.body("moving_jaw_so101_v1").id
    assert jaw in ov.paint_bodies
    a = np.asarray(rs.single_frame(view, log, tick, math.inf, opts, log.first_tick, log.last_tick, size=(480, 320)))
    b = np.asarray(rs.single_frame(view, log, tick, math.inf, opts, log.first_tick, log.last_tick, size=(480, 320)))
    assert a.shape == (320, 480, 3)
    assert np.array_equal(a, b)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_cli_renders_a_few_frames_and_a_compare(tmp_path, view):
    out = tmp_path / "demo.mp4"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_scene.py"), str(RUN_DEMO), "--out", str(out),
                        "--hud", "--highlight-violations", "--trail", "--from", "20", "--to", "40",
                        "--max-frames", "4", "--size", "640x360", "--no-panel"], capture_output=True, text=True,
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert out.stat().st_size > 0
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                            "stream=width,height,pix_fmt,nb_read_frames", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert probe == "640,360,yuv420p,4"
    cmp_out = tmp_path / "cmp.png"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_scene.py"), str(RUN_DEMO), "--compare",
                        str(RUN_DEMO), "--still", "30", "--out", str(cmp_out), "--hud"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert cmp_out.stat().st_size > 0
