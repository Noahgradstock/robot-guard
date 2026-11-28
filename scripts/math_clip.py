"""The guard as one line of math: a short clip and a still, from the logged nurse-v1 block.

    uv run --with matplotlib python scripts/math_clip.py            # -> docs/media/math/guard_math.mp4 and .png

Every number comes from the run: the plan is rebuilt from the logged guard input of
the blocked move in ``examples/runs/nurse-v1`` (same plan sha256 as the logged
decision), then every arm collision geom is posed at every waypoint and its exact
signed distance to the nurse zone is measured with ``mj_geomDistance``, as the guard
does. The clip shows the formula, the min-reduction (all distances -> one number per
waypoint -> one number) and the clearance along the path, tip vs whole arm.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RUN = ROOT / "examples" / "runs" / "nurse-v1"
OUT = ROOT / "docs" / "media" / "math"
TARGET = [0.15, -0.179, 0.12]

INK, GREY, LIGHT = "#111214", "#8a8982", "#d9d8d2"
GREEN, RED, AMBER = "#1f8a4c", "#d0342c", "#e3a008"


def data() -> dict:
    import mujoco

    from robot_guard.body import DIST_MAX, MjGeomDistanceBody, point_box_signed
    from robot_guard.parts import part_name
    from robot_guard.plan import plan_command
    from robot_guard.scene import REGIONS
    from robot_guard.sim import SimRobot

    ev = [json.loads(line) for line in (RUN / "events.jsonl").open()]
    req = next(e for e in ev if e["kind"] == "cmd.request" and e["data"]["cmd"].get("target") == TARGET)
    dec = next(e for e in ev if e["kind"] == "guard.decision" and e["data"].get("request") == req["id"])
    sim = SimRobot(render=False)
    plan = plan_command(sim.m, req["data"]["guard_input"], req["data"]["cmd"])
    if plan.sha256 != dec["data"]["plan"]["sha256"]:
        raise SystemExit("rebuilt plan differs from the logged one")
    body = MjGeomDistanceBody(sim.m)
    zone = body.zones["person"]
    fromto = np.zeros(6)
    dist = np.zeros((len(body.arm_geoms), len(plan.q)))
    for i, q in enumerate(plan.q):
        body.d.qpos[:] = sim.m.qpos0
        body.d.qpos[body.idx.grip_qadr] = plan.gripper_q
        body.d.qpos[body.idx.qadr] = q
        mujoco.mj_kinematics(sim.m, body.d)
        for k, g in enumerate(body.arm_geoms):
            dist[k, i] = mujoco.mj_geomDistance(sim.m, body.d, g, zone, DIST_MAX, fromto)
    tip = np.array([point_box_signed(p, REGIONS["person"]) for p in plan.tip])
    order = np.argsort(dist.min(axis=1))  # closest parts on top
    k_min, i_min = np.unravel_index(np.argmin(dist), dist.shape)
    return {
        "dist": dist[order] * 100, "tip": tip * 100, "arm": dist.min(axis=0) * 100,
        "n_wp": len(plan.q), "n_geom": len(body.arm_geoms), "margin": 2.0,
        "i_min": int(i_min), "d_min": float(dist[k_min, i_min] * 100),
        "part": part_name(body.labels[body.arm_geoms[k_min]]) if callable(part_name) else body.labels[body.arm_geoms[k_min]],
        "tip_min": float(tip.min() * 100), "ms": dec["data"]["latency_us"] / 1000,
        "sha": plan.sha256[:12],
    }


def cm(x: float) -> str:
    """Signed centimetres with a real minus sign."""
    return f"{x:+.1f} cm".replace("-", "\u2212")


def render(d: dict, out_dir: Path, fps: int = 30, seconds: float = 12.0) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    for f in ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "cm",
                         "axes.edgecolor": LIGHT, "axes.labelcolor": GREY, "xtick.color": GREY,
                         "ytick.color": GREY, "axes.linewidth": 1.0})
    cmap = LinearSegmentedColormap.from_list("clear", [(0, RED), (0.35, "#f3b0a8"), (0.5, AMBER),
                                                       (0.62, "#f3efe2"), (1, "#e7e6e1")])
    norm = TwoSlopeNorm(vmin=-5, vcenter=d["margin"], vmax=20)
    n_wp, n_geom = d["n_wp"], d["n_geom"]
    total = n_wp * n_geom
    wp = np.arange(n_wp)
    frames = int(fps * seconds)
    tmp = Path(tempfile.mkdtemp())

    def ease(x: float) -> float:
        x = min(max(x, 0.0), 1.0)
        return x * x * (3 - 2 * x)

    def frame(t: float, path: Path) -> None:
        fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
        a_title = ease(t / 0.8)
        fig.text(0.06, 0.885, "The guard is one line of math.", fontsize=46, weight="bold", color=INK, alpha=a_title)
        fig.text(0.06, 0.80,
                 r"$\mathrm{safe}\;\Leftrightarrow\;\min_{i\,\in\,\mathrm{waypoints}}\;\min_{g\,\in\,\mathrm{arm\ parts}}"
                 r"\;d\left(g(q_i),\,Z_{\mathrm{nurse}}\right)\;\geq\;m$",
                 fontsize=40, color=INK, alpha=ease((t - 0.6) / 0.8))

        # left: every distance the guard measures, then the min over parts
        p1 = ease((t - 1.6) / 2.0)          # heat map fills in, waypoint by waypoint
        p2 = ease((t - 4.0) / 1.2)          # collapse to the min row
        ax = fig.add_axes((0.06, 0.30, 0.40, 0.40))
        shown = np.full_like(d["dist"], np.nan)
        upto = int(round(p1 * n_wp))
        shown[:, :upto] = d["dist"][:, :upto]
        ax.imshow(shown, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest", alpha=1 - 0.35 * p2)
        ax.set_xticks([0, n_wp - 1], ["1", str(n_wp)])
        ax.set_yticks([])
        ax.set_xlabel("waypoint along the path (5 mm apart)", fontsize=15)
        ax.set_ylabel(f"{n_geom} arm parts", fontsize=15)
        for s in ax.spines.values():
            s.set_visible(False)
        if p1 > 0:
            fig.text(0.06, 0.725, f"{min(int(p1 * total), total):,} exact distances",
                     fontsize=26, weight="bold", color=INK)
        if p2 > 0:
            ax2 = fig.add_axes((0.06, 0.20, 0.40, 0.045))
            row = d["arm"][None, :]
            ax2.imshow(row, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest", alpha=p2)
            ax2.set_xticks([])
            ax2.set_yticks([])
            for s in ax2.spines.values():
                s.set_visible(False)
            fig.text(0.06, 0.155, r"$\min_g$" + "  over parts  " + r"$\rightarrow$" + f"  {n_wp} numbers", fontsize=20,
                     color=INK, alpha=p2)
        p3 = ease((t - 9.2) / 0.8)
        if p3 > 0:
            fig.text(0.06, 0.085, r"$\min_i$" + "  over waypoints  " + r"$\rightarrow$" + "  one number: ", fontsize=20,
                     color=INK, alpha=p3)
            fig.text(0.33, 0.083, cm(d["d_min"]), fontsize=26, weight="bold", color=RED, alpha=p3)

        # right: clearance along the path, tip vs whole arm
        p4 = ease((t - 5.4) / 3.4)
        bx = fig.add_axes((0.54, 0.17, 0.36, 0.48))
        bx.axhspan(-6, d["margin"], color="#fbeceb", zorder=0)
        bx.axhline(d["margin"], color=GREEN, lw=2, ls=(0, (6, 4)), zorder=1)
        bx.axhline(0, color=RED, lw=1, alpha=0.5, zorder=1)
        bx.text(1, d["margin"] + 0.7, "margin  m = 2 cm", fontsize=15, color=GREEN)
        bx.text(1, -5.2, "inside the nurse's zone", fontsize=14, color=RED, alpha=0.8)
        k = max(int(round(p4 * n_wp)), 1)
        bx.plot(wp[:k], d["tip"][:k], color=GREY, lw=3, label="fingertip only")
        bx.plot(wp[:k], d["arm"][:k], color=INK, lw=4, label="whole arm")
        bx.set_xlim(0, n_wp - 1)
        bx.set_ylim(-6, 26)
        bx.set_xlabel("waypoint along the path", fontsize=15)
        bx.set_ylabel("closest distance to her (cm)", fontsize=15)
        bx.tick_params(labelsize=13)
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)
        if p4 > 0:
            bx.legend(loc="upper right", frameon=False, fontsize=15)
        p5 = ease((t - 8.6) / 0.6)
        if p5 > 0:
            i = d["i_min"]
            bx.scatter([i], [d["d_min"]], s=160, color=RED, zorder=5, alpha=p5, clip_on=False)
            bx.annotate(f"{d['part']}  " + cm(d["d_min"]), (i, d["d_min"]), xytext=(i - 2, d["d_min"] + 0.2),
                        fontsize=17, color=RED, weight="bold", alpha=p5, va="center", ha="right")
            j = int(np.argmin(d["tip"]))
            bx.scatter([j], [d["tip_min"]], s=90, color=GREY, zorder=5, alpha=p5, clip_on=False)
            bx.annotate("fingertip  " + cm(d["tip_min"]), (j, d["tip_min"]), xytext=(j - 3, d["tip_min"] + 5.8),
                        fontsize=15, color=GREY, alpha=p5, va="center", ha="right")

        # verdict
        p6 = ease((t - 9.8) / 0.7)
        if p6 > 0:
            fig.text(0.54, 0.735, "fingertip only:   " + cm(d["tip_min"]) + "  \u2265  2 cm   \u2192   allow",
                     fontsize=22, color=GREY, alpha=p6)
            fig.text(0.54, 0.690, "whole arm:        " + cm(d["d_min"]) + "  <  2 cm   \u2192", fontsize=22,
                     color=INK, alpha=p6)
            fig.text(0.81, 0.686, "BLOCK", fontsize=26, weight="bold", color=GREEN, alpha=p6)
        fig.savefig(path, dpi=100, facecolor="white")
        plt.close(fig)

    for n in range(frames):
        frame(n / fps, tmp / f"f{n:04d}.png")
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4, png = out_dir / "guard_math.mp4", out_dir / "guard_math.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
                    "-vf", "tpad=stop_mode=clone:stop_duration=2", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)],
                   check=True)
    shutil.copy(tmp / f"f{frames - 1:04d}.png", png)
    shutil.rmtree(tmp)
    return mp4, png


def main() -> int:
    d = data()
    print(f"plan {d['sha']}: {d['n_wp']} waypoints x {d['n_geom']} parts; tip min {d['tip_min']:+.2f} cm, "
          f"arm min {d['d_min']:+.2f} cm ({d['part']}, waypoint {d['i_min'] + 1}); decision {d['ms']:.2f} ms")
    for p in render(d, OUT):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
