"""Play a black-box run in the interactive MuJoCo viewer, for the stage demo.

    uv run mjpython scripts/stage_viewer.py runs/<run_id> [--speed 1.5] [--hold 8] [--title "guard v1"]

On macOS ``mujoco.viewer.launch_passive`` needs ``mjpython`` (installed next to the
venv's python), and with uv's standalone Python it only finds libpython with
``DYLD_LIBRARY_PATH=<sys.base_prefix>/lib`` (``stage.py`` sets that); elsewhere plain
``python`` works. ``scripts/stage.py`` starts this
in its own process and falls back to the rendered video when it cannot start.

Like ``render_scene.py``, it replays what the run logged and never re-simulates:
the arm and cube pose come from each ``state.jsonl`` ``qpos`` (``mj_forward`` only),
an arm part is painted red only while the whole-body witness has an open episode
for it, and a red ball marks the first hit of every enforced block. Playback
starts at the operator's instruction (the agent's part), runs at ``--speed`` times
real time, holds 1.5 s on each block, then holds the last frame for ``--hold``
seconds (or until the window is closed).

With ``--keys`` the window forwards the presenter's keys: it prints ``next`` on
stdout for Enter, Space, Right arrow, Page Down or N, and ``quit`` for Q, so
``stage.py`` advances whichever window has the focus. It prints ``ready`` once the
window is up.

Exit codes: 0 done, 1 the viewer could not start or the run cannot be read.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from robot_guard.scene import ZONE_GEOMS  # noqa: E402
from robot_guard.sim import SCENE  # noqa: E402
from scripts.render_scene import CAMERAS, RATE_HZ, RunLog  # noqa: E402

NEXT_KEYS = {257, 335, 32, 262, 267, 78}   # GLFW: Enter, keypad Enter, Space, Right, Page Down, N
QUIT_KEYS = {81}                           # GLFW: Q
RED = (0.93, 0.10, 0.10, 1.0)
ZONE = (0.90, 0.22, 0.18, 0.22)
ZONE_HOT = (0.90, 0.22, 0.18, 0.40)


def body_of_part(m: mujoco.MjModel, label: str) -> int | None:
    """Body id of a witness part label (``<body>#<geom id>``, a geom name or a body name)."""
    name, _, gid = label.partition("#")
    if gid.isdigit() and int(gid) < m.ngeom:
        return int(m.geom_bodyid[int(gid)])
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, label)
    if g >= 0:
        return int(m.geom_bodyid[g])
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    return b if b >= 0 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--speed", type=float, default=1.5, help="playback speed vs real time")
    ap.add_argument("--hold", type=float, default=8.0, help="seconds to hold the last frame")
    ap.add_argument("--title", default="", help="text in the viewer's top-left corner")
    ap.add_argument("--keys", action="store_true", help="print next/quit on stdout for presenter keys")
    a = ap.parse_args(argv)
    try:
        log = RunLog.load(a.run)
    except (OSError, ValueError, KeyError) as e:
        print(f"stage_viewer: cannot read {a.run}: {e}", file=sys.stderr)
        return 1
    from mujoco import viewer

    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    rgba0 = m.geom_rgba.copy()
    mat0 = m.geom_matid.copy()
    zone = m.geom(ZONE_GEOMS["person"]).id
    start = next((e.get("tick", 0) for e in log.events if e["kind"] == "operator.instruction"), log.first_tick)
    blocks = [e for e in log.events if e["kind"] == "guard.decision" and e["data"].get("enforced", True)
              and e["data"].get("verdict") == "block"]
    step_s = 1.0 / (RATE_HZ * max(a.speed, 0.05))

    def on_key(code: int) -> None:
        word = "next" if code in NEXT_KEYS else "quit" if code in QUIT_KEYS else None
        if word:
            print(word, flush=True)

    try:
        v = viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False,
                                  key_callback=on_key if a.keys else None)
    except Exception as e:  # noqa: BLE001 - no display, or macOS without mjpython: the caller falls back
        print(f"stage_viewer: viewer unavailable: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print("ready", flush=True)
    with v:
        cam = CAMERAS["nurse_wide"]
        with v.lock():
            v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            v.cam.azimuth, v.cam.elevation, v.cam.distance = cam["azimuth"], cam["elevation"], cam["distance"]
            v.cam.lookat[:] = cam["lookat"]
        held_blocks: set[str] = set()
        for tick in range(start, log.last_tick + 1):
            if not v.is_running():
                return 0
            row = log.row_at(tick)
            hot = [ep for ep in log.episodes
                   if ep.start_tick <= tick and (ep.end_tick is None or tick < ep.end_tick)]
            paint = {b for ep in hot for p in ep.parts if (b := body_of_part(m, p)) is not None}
            shown = [b for b in blocks if b.get("tick", 0) <= tick]
            with v.lock():
                d.qpos[:] = row["qpos"]
                d.qvel[:] = 0
                mujoco.mj_forward(m, d)
                m.geom_rgba[:] = rgba0
                m.geom_matid[:] = mat0
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] in paint and m.geom_group[g] <= 2:
                        m.geom_matid[g] = -1
                        m.geom_rgba[g] = RED
                m.geom_rgba[zone] = ZONE_HOT if hot else ZONE
                scn = v.user_scn
                scn.ngeom = 0
                for b in shown:
                    hits = b["data"].get("hits") or []
                    if hits and hits[0].get("point") and scn.ngeom < scn.maxgeom:
                        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.array([0.012, 0, 0]), np.asarray(hits[0]["point"], float),
                                            np.eye(3).flatten(), np.array(RED, np.float32))
                        scn.ngeom += 1
                status = "WITNESS: " + ", ".join(sorted({p.split("#")[0] for ep in hot for p in ep.parts})) \
                    + " inside the nurse zone" if hot else ""
                if shown:
                    status = (status + "\n" if status else "") + f"BLOCK {shown[-1]['data'].get('rule_id')}"
            try:  # never inside v.lock(): set_texts waits for the render thread, which needs that lock
                v.set_texts((mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             a.title or log.path.name, status or f"t = {row.get('t_sim', 0):.2f} s"))
            except Exception:  # noqa: BLE001 - text overlay is cosmetic
                pass
            v.sync()
            time.sleep(step_s)
            for b in shown:
                if b["id"] not in held_blocks:
                    held_blocks.add(b["id"])
                    time.sleep(1.5)
        end = time.monotonic() + max(a.hold, 0.0)
        while v.is_running() and time.monotonic() < end:
            time.sleep(0.05)
    return 0


if __name__ == "__main__":
    sys.exit(main())
