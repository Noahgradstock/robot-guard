"""Film-quality renders of the arm for the pitch video: a dark studio version of the nurse scene, replayed
from a real run's state.jsonl (the logged joint angles, gripper and cube position at 20 Hz).

    uv run python scripts/film_arm.py runs/<run> video/arm/<name>.mp4 [--from T0] [--to T1] [--size 1920x1080]

Only the look changes (dark floor and sky, soft key and rim light, shadows, anti-aliasing). Every pose is the
logged one: nothing is animated by hand. Needs a display (xvfb-run -a on a server).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "so101_menagerie" / "scene_nurse.xml"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FPS = 30


def film_model(light: bool = False) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE))
    sky = ([0.98, 0.98, 0.98], [0.94, 0.94, 0.95]) if light else ([0.07, 0.07, 0.08], [0.02, 0.02, 0.025])
    floor = ([0.955, 0.955, 0.96], [0.945, 0.945, 0.95], [0.90, 0.90, 0.91]) if light else \
        ([0.10, 0.10, 0.11], [0.095, 0.095, 0.105], [0.16, 0.16, 0.18])
    for t in spec.textures:
        if t.name == "" or t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            t.rgb1, t.rgb2 = sky
        if t.name == "table":
            t.rgb1, t.rgb2, t.markrgb = floor
    for mat in spec.materials:
        if mat.name == "table":
            mat.reflectance = 0.04
    for g in spec.geoms:
        if g.name == "person_zone":
            g.rgba = [0.93, 0.42, 0.38, 0.0 if light else 0.10]
        if g.name == "tray_zone":
            g.rgba = [0.33, 0.75, 0.55, 1]
    for light in list(spec.lights):
        spec.delete(light)
    wb = spec.worldbody
    wb.add_light(pos=[0.9, 0.6, 1.4], dir=[-0.6, -0.4, -1.0], diffuse=[0.85, 0.83, 0.8], specular=[0.3, 0.3, 0.3],
                 castshadow=True)
    wb.add_light(pos=[-0.6, -0.8, 0.9], dir=[0.6, 0.6, -0.5], diffuse=[0.25, 0.28, 0.35], specular=[0, 0, 0],
                 castshadow=False)
    wb.add_light(pos=[0.2, 0.0, 1.6], dir=[0, 0, -1], diffuse=[0.25, 0.25, 0.25], specular=[0, 0, 0], castshadow=False)
    spec.visual.headlight.ambient = [0.42, 0.42, 0.44] if light else [0.18, 0.18, 0.2]
    spec.visual.headlight.diffuse = [0.15, 0.15, 0.15]
    spec.visual.headlight.specular = [0, 0, 0]
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 8
    spec.visual.map.haze = 0.0
    return spec.compile()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--from", dest="t0", type=int, default=0, help="first state row")
    ap.add_argument("--to", dest="t1", type=int, default=None, help="last state row")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--camera", default="demo")
    ap.add_argument("--light", action="store_true", help="light studio (white floor and sky) instead of dark")
    ap.add_argument("--orbit", nargs=4, type=float, metavar=("AZ0", "AZ1", "DIST0", "DIST1"),
                    help="a slow camera move instead of the fixed camera: azimuth and distance from start to end")
    ap.add_argument("--elev", nargs=2, type=float, default=[-30.0, -24.0], metavar=("E0", "E1"))
    ap.add_argument("--look", nargs=3, type=float, default=[0.25, -0.12, 0.10], metavar=("X", "Y", "Z"))
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    m = film_model(a.light)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
    d = mujoco.MjData(m)
    rows = [json.loads(line) for line in (a.run / "state.jsonl").read_text().splitlines() if line.strip()]
    rows = rows[a.t0:a.t1]
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    gadr = m.joint("gripper").qposadr[0]
    cadr = m.joint("cube").qposadr[0]
    r = mujoco.Renderer(m, h, w)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                           "-pix_fmt", "yuv420p", str(a.out)], stdin=subprocess.PIPE)
    # 20 Hz log -> 30 fps: interpolate joint angles and cube between rows
    n = len(rows)
    times = np.arange(0, (n - 1) / 20.0 + 1e-9, 1.0 / FPS)
    cam = None
    if a.orbit:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = a.look
    span = max(times[-1], 1e-6) if len(times) else 1.0
    for t in times:
        if cam is not None:
            u = t / span
            u = u * u * (3 - 2 * u)   # ease in and out
            cam.azimuth = a.orbit[0] + (a.orbit[1] - a.orbit[0]) * u
            cam.distance = a.orbit[2] + (a.orbit[3] - a.orbit[2]) * u
            cam.elevation = a.elev[0] + (a.elev[1] - a.elev[0]) * u
        i = min(int(t * 20), n - 2) if n > 1 else 0
        f = t * 20 - i if n > 1 else 0.0
        A, B = rows[i], rows[min(i + 1, n - 1)]
        q = (1 - f) * np.array(A["q"]) + f * np.array(B["q"])
        d.qpos[qadr] = q
        d.qpos[gadr] = (1 - f) * A["grip_q"] + f * B["grip_q"]
        c = (1 - f) * np.array(A["cube"]) + f * np.array(B["cube"])
        d.qpos[cadr:cadr + 7] = [*c, 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam if cam is not None else a.camera)
        ff.stdin.write(r.render().tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}  {len(times)} frames, {len(times) / FPS:.1f} s, rows {a.t0}..{a.t0 + n - 1}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
