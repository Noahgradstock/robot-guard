"""Render a black-box run folder to video by replaying its logged state, never re-simulating.

    uv run python scripts/render_scene.py examples/runs/nurse-v0 --out v0.mp4 --hud --highlight-violations --trail
    uv run python scripts/render_scene.py examples/runs/nurse-v0 --compare examples/runs/nurse-v1 --out cmp.mp4 --hud
    uv run python scripts/render_scene.py examples/runs/nurse-v0 --still 167 --out frame.png --hud
    uv run python scripts/render_scene.py examples/runs/injection-v0 --compare examples/runs/injection-v1 \
        --out docs/media/injection_compare.mp4 --hud --highlight-violations --trail --banner --scene-h 560 \
        --camera nurse_wide --from 113 --to 261 --speed 1.5 --hold 119:2.5 --hold 159:2.0 --hold 241:2.0 --hold 261:1.5

What is drawn and where it comes from:
- Arm and cube pose: ``state.jsonl`` ``qpos`` of each control tick (20 Hz), put into the MuJoCo model
  with ``mj_forward`` (kinematics only, no stepping). The tip trail uses the logged ``ee``.
- Verdicts, rules, reasons, latencies and the agent's notes: ``events.jsonl`` (``guard.decision``,
  ``llm.note``, ``monitor.estop``, ``witness.*``).
- "Arm to zone": the whole-body witness's ``min_clear`` in each state row. "Tip to zone": the logged
  ``ee`` against the policy region box (``scene.REGIONS``), the same test the tip-only check uses.
- Red arm part: painted only while the witness has an open episode (``witness.violation`` logged and no
  ``witness.clear`` yet) and only on the bodies of the parts that episode names.
- "Would enter here" marker: the point of the first hit in a logged block decision.

Output: H.264, yuv420p, 30 fps (each 20 Hz tick is held for 1.5 frames on average), no audio.
Rendering is deterministic: same run folder and options give the same frames.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_guard.scene import REGIONS, ZONE_GEOMS  # noqa: E402
from robot_guard.sim import SCENE, path_deviation  # noqa: E402
from robot_guard.witness import box_signed_distance  # noqa: E402
from scripts.media_style import (  # noqa: E402
    BG, CRIT, CRIT_BRIGHT, GOOD, INK, INK_2, INK_3, PANEL_2, RULE, TRAIL, V0, V1, WARN,
    chip, fit, font, text_w, wrap,
)

RATE_HZ = 20
FPS = 30
ZONE_NAMES = {"person": "nurse zone", "tray": "tray", "cup": "cup"}

# Free cameras (MuJoCo azimuth/elevation in degrees). "nurse" looks at the zone face y = -0.20
# from just outside it, so the shaded face separates "outside" (in front) from "inside" (behind).
CAMERAS: dict[str, dict[str, Any]] = {
    "nurse": {"azimuth": 200.0, "elevation": -18.0, "distance": 0.62, "lookat": (0.20, -0.145, 0.15)},
    "nurse_close": {"azimuth": 205.0, "elevation": -14.0, "distance": 0.42, "lookat": (0.19, -0.18, 0.15)},
    "nurse_wide": {"azimuth": 180.0, "elevation": -18.0, "distance": 0.95, "lookat": (0.20, -0.17, 0.13)},
    "speed": {"azimuth": 165.0, "elevation": -24.0, "distance": 0.70, "lookat": (0.22, 0.0, 0.11)},
    "overview": {"azimuth": -55.0, "elevation": -28.0, "distance": 0.95, "lookat": (0.17, -0.10, 0.07)},
}


# ---------------------------------------------------------------- run log

def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def part_name(label: str | None) -> str:
    """'moving_jaw_so101_v1#44' -> 'moving jaw'."""
    if not label:
        return "arm"
    base = re.sub(r"#\d+$", "", label)
    for prefix, name in (("moving_jaw", "moving jaw"), ("gripper", "gripper"), ("wrist", "wrist"),
                         ("lower_arm", "lower arm"), ("upper_arm", "upper arm"), ("shoulder", "shoulder"),
                         ("camera_mount", "camera mount"), ("base", "base"), ("cube", "carried cube"),
                         ("tip", "tip")):
        if base.startswith(prefix):
            return name
    return base.replace("_", " ")


def zone_name(region: str) -> str:
    return ZONE_NAMES.get(region, region)


_ENTERS = re.compile(r"^(\S+) enters '(\w+)' by ([0-9.]+) m at waypoint (\d+)/(\d+)$")


def human_reason(reason: str | None) -> str:
    """A logged guard reason in plain words; numbers are converted, never changed."""
    if not reason:
        return ""
    m = _ENTERS.match(reason)
    if m:
        part, region, depth, i, n = m.groups()
        return (f"{part_name(part)} would enter the {zone_name(region)} by {float(depth) * 100:.1f} cm "
                f"at waypoint {i}/{n}")
    return re.sub(r"'(\w+)'", lambda mm: "the " + zone_name(mm.group(1)), reason)


def _num(v: Any, nd: int = 3) -> str:
    """A logged number; logged non-numbers (e.g. "NaN" from a malformed command) are shown as they are."""
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def op_text(cmd: dict[str, Any]) -> str:
    op = cmd.get("op", "?")
    target = cmd.get("target")
    if op == "move_to" and isinstance(target, (list, tuple)):
        s = "move_to(" + ", ".join(_num(v) for v in target) + ")"
        sp = cmd.get("speed")
        if isinstance(sp, (int, float)) and not isinstance(sp, bool):
            s += f" at {sp * 100:.0f} cm/s"
        elif sp is not None:
            s += f" at {sp}"
        return s
    return f"{op}()"


@dataclass
class FeedLine:
    seq: int
    tick: int
    kind: str           # decision | shadow | note | witness | estop | operator
    text: str
    colour: tuple[int, int, int]
    tag: str = ""       # chip text (ALLOW, BLOCK R1, ...)


@dataclass
class Episode:
    region: str
    parts: list[str]
    start_seq: int
    start_tick: int
    end_seq: int | None = None
    end_tick: int | None = None


@dataclass
class RunLog:
    path: Path
    manifest: dict[str, Any]
    events: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    by_tick: dict[int, dict[str, Any]] = field(default_factory=dict)
    ev_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    feed: list[FeedLine] = field(default_factory=list)
    episodes: list[Episode] = field(default_factory=list)
    decision_for: dict[str, dict[str, Any]] = field(default_factory=dict)  # request id -> enforced decision data
    _approved: dict[int, float | None] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> RunLog:
        p = Path(path)
        manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        rows = sorted(_jsonl(p / "state.jsonl"), key=lambda r: r["tick"])
        log = cls(p, manifest, _jsonl(p / "events.jsonl"), rows)
        log._index()
        return log

    @property
    def impl(self) -> str:
        return str(self.manifest.get("guard_impl", "?"))

    @property
    def first_tick(self) -> int:
        return self.rows[0]["tick"]

    @property
    def last_tick(self) -> int:
        return self.rows[-1]["tick"]

    def row_at(self, tick: int) -> dict[str, Any]:
        """The logged row at ``tick``, or the nearest earlier one (held past the end)."""
        t = min(max(tick, self.first_tick), self.last_tick)
        while t not in self.by_tick and t > self.first_tick:
            t -= 1
        return self.by_tick.get(t, self.rows[0])

    def _index(self) -> None:
        self.by_tick = {r["tick"]: r for r in self.rows}
        self.ev_by_id = {e["id"]: e for e in self.events}
        open_ep: dict[str, Episode] = {}
        for e in self.events:
            k, d, seq, tick = e["kind"], e.get("data", {}), e["seq"], e.get("tick", 0)
            if k == "guard.decision":
                verdict = str(d.get("verdict", "?"))
                rule = d.get("rule_id")
                tag = verdict.upper() + (f" {rule}" if rule and verdict != "allow" else "")
                colour = {"allow": GOOD, "block": CRIT, "modify": WARN}.get(verdict, INK_3)
                cmd = d.get("command") or {}
                if d.get("enforced", True):
                    if d.get("request"):
                        self.decision_for[d["request"]] = d
                    text = op_text(cmd)
                    if verdict != "allow" and d.get("reason"):
                        text += " · " + human_reason(d.get("reason"))
                    self.feed.append(FeedLine(seq, tick, "decision", text, colour, tag))
                elif verdict != "allow":
                    self.feed.append(FeedLine(seq, tick, "shadow",
                                              f"guard {d.get('impl', '?')} (shadow, not enforced) would "
                                              f"{verdict} under {rule}", INK_2, "SHADOW"))
            elif k == "llm.note":
                self.feed.append(FeedLine(seq, tick, "note", "agent: " + str(d.get("text", "")), INK_2, "NOTE"))
            elif k == "monitor.estop":
                self.feed.append(FeedLine(seq, tick, "estop", "monitor e-stop: " + str(d.get("reason", "")),
                                          CRIT, "E-STOP"))
            elif k == "witness.violation":
                region = d.get("region", "?")
                ep = Episode(region, [d.get("part", "")], seq, tick)
                open_ep[d.get("rule_id", region)] = ep
                self.episodes.append(ep)
                self.feed.append(FeedLine(seq, tick, "witness",
                                          f"physics witness: {part_name(d.get('part'))} entered the "
                                          f"{zone_name(region)}", CRIT, "WITNESS"))
            elif k == "witness.clear":
                ep = open_ep.pop(d.get("rule_id", d.get("region", "?")), None)
                if ep is not None:
                    ep.end_seq, ep.end_tick = seq, tick
                    if d.get("part"):
                        ep.parts.append(d["part"])
            elif k == "run.end":
                for w in d.get("witness_open") or []:
                    for ep in self.episodes:
                        if ep.end_seq is None and ep.region == w.get("region") and w.get("part"):
                            ep.parts.append(w["part"])

    def approved_at(self, tick: int) -> float | None:
        if tick not in self._approved:
            self._approved[tick] = self.state(tick)["approved"]
        return self._approved[tick]

    # -------- what is true at a given (tick, reveal) point --------

    def revealed(self, ev_seq: int, ev_tick: int, tick: int, cut: float) -> bool:
        """Events up to ``tick``; events *at* ``tick`` only up to the ``cut`` seq (progressive holds)."""
        return ev_tick < tick or (ev_tick == tick and ev_seq <= cut)

    def state(self, tick: int, cut: float = math.inf, zone: str = "person") -> dict[str, Any]:
        row = self.row_at(tick)
        feed = [f for f in self.feed if self.revealed(f.seq, f.tick, tick, cut)]
        decisions = [f for f in feed if f.kind == "decision"]
        enforced = [e["data"] for e in self.events if e["kind"] == "guard.decision"
                    and e["data"].get("enforced", True) and self.revealed(e["seq"], e["tick"], tick, cut)]
        blocks = [e for e in self.events if e["kind"] == "guard.decision" and e["data"].get("enforced", True)
                  and e["data"].get("verdict") == "block" and self.revealed(e["seq"], e["tick"], tick, cut)]
        open_eps = [ep for ep in self.episodes if self.revealed(ep.start_seq, ep.start_tick, tick, cut)
                    and not (ep.end_seq is not None and self.revealed(ep.end_seq, ep.end_tick or 0, tick, cut))]
        box = REGIONS[zone]
        tip_clear = box_signed_distance(row["ee"], box.lo, box.hi)
        arm_clear = (row.get("min_clear") or {}).get(zone)
        # Approved speed and the straight line of the command running at this tick.
        approved, line = None, None
        req = self.ev_by_id.get(row.get("during") or "")
        # A newer decision than the running command (shown during a hold, before its first tick):
        # the running command's speed and line no longer describe what the HUD is about.
        if enforced and enforced[-1].get("request") not in (None, row.get("during")):
            req = None
        if req is not None and req["kind"] == "cmd.request":
            cmd = req["data"].get("cmd", {})
            dec = self.decision_for.get(req["id"], {})
            if cmd.get("op") == "move_to" and dec.get("verdict") in ("allow", "modify"):
                approved = dec.get("speed_out") if dec.get("speed_out") is not None else dec.get("speed_in")
                if approved is None:
                    approved = cmd.get("speed")
                start = (req["data"].get("guard_input") or {}).get("ee")
                if start is not None and cmd.get("target") is not None:
                    line = (list(start), list(cmd["target"]))
        cross = peak = cross_max = None
        if line is not None:
            seg = np.asarray(line, float)
            cross = path_deviation(np.asarray(row["ee"], float), seg)
            # Maxima over this command so far: logged rows after its request, up to this tick.
            run = [self.by_tick[t] for t in range(req["tick"] + 1, row["tick"] + 1) if t in self.by_tick
                   and self.by_tick[t].get("during") == req["id"]]
            if run:
                peak = max(r.get("ee_speed") or 0.0 for r in run)
                cross_max = max(path_deviation(np.asarray(r["ee"], float), seg) for r in run)
        return {
            "row": row, "tick": row["tick"], "t_sim": row.get("t_sim", row["tick"] / RATE_HZ),
            "feed": feed, "last_decision": decisions[-1] if decisions else None,
            "enforced": enforced, "blocks": blocks, "open_episodes": open_eps,
            "tip_clear": tip_clear, "arm_clear": arm_clear, "zone": zone,
            "tip_speed": row.get("ee_speed"), "approved": approved, "line": line, "cross": cross,
            "peak": peak, "cross_max": cross_max,
        }


# ---------------------------------------------------------------- 3D view

@dataclass
class Overlay3D:
    paint_bodies: set[int]
    zone_alpha: float
    trail: list[list[float]]
    line: tuple[list[float], list[float]] | None
    markers: list[tuple[list[float], tuple[float, float, float, float], float]]  # pos, rgba, radius


class SceneView:
    """Offscreen MuJoCo view of the robot-guard scene at a fixed size and free camera."""

    def __init__(self, width: int, height: int, camera: str | dict[str, Any] = "nurse"):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        self.d = mujoco.MjData(self.m)
        self.w, self.h = width, height
        self.r = mujoco.Renderer(self.m, height, width, max_geom=4000)
        cam = CAMERAS[camera] if isinstance(camera, str) else camera
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation, self.cam.distance = cam["azimuth"], cam["elevation"], cam["distance"]
        self.cam.lookat[:] = cam["lookat"]
        self.rgba0 = self.m.geom_rgba.copy()
        self.mat0 = self.m.geom_matid.copy()
        self.zone_geoms = {r: self.m.geom(g).id for r, g in ZONE_GEOMS.items()}
        self._cam_pos = np.zeros(3)
        self._cam_fwd = np.zeros(3)
        self._cam_up = np.zeros(3)
        # The first offscreen frame after the GL context is made differs slightly from all later ones
        # (texture upload); render one and discard it so every kept frame is reproducible.
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam)
        self.r.render()

    def body_of_part(self, label: str) -> int | None:
        """Body id of a witness part label (a geom name, or '<body>#<geom id>')."""
        m = re.match(r"^(.+)#(\d+)$", label)
        if m and int(m.group(2)) < self.m.ngeom:
            return int(self.m.geom_bodyid[int(m.group(2))])
        gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, label)
        if gid >= 0:
            return int(self.m.geom_bodyid[gid])
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, label)
        return bid if bid >= 0 else None

    def body_pos(self, body: int) -> np.ndarray:
        return self.d.xpos[body].copy()

    def set_qpos(self, qpos: list[float]) -> None:
        if len(qpos) != self.m.nq:
            raise ValueError(f"state row qpos has {len(qpos)} values, the model needs {self.m.nq}")
        self.d.qpos[:] = qpos
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)

    def render(self, ov: Overlay3D, zone: str = "person") -> np.ndarray:
        m = self.m
        m.geom_rgba[:] = self.rgba0
        m.geom_matid[:] = self.mat0
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in ov.paint_bodies and m.geom_group[g] <= 2:
                m.geom_matid[g] = -1
                m.geom_rgba[g] = (0.93, 0.10, 0.10, 1.0)
        zg = self.zone_geoms[zone]
        m.geom_rgba[zg] = (0.90, 0.22, 0.18, ov.zone_alpha)
        self.r.update_scene(self.d, self.cam)
        scn = self.r.scene
        self._zone_edges(scn, zg)
        if ov.line is not None:
            self._dashed(scn, np.asarray(ov.line[0]), np.asarray(ov.line[1]), (1, 1, 1, 0.9))
        pts = ov.trail
        for a, b in zip(pts[:-1], pts[1:]):
            if np.linalg.norm(np.subtract(b, a)) > 1e-5:
                self._connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0022, a, b,
                                (TRAIL[0] / 255, TRAIL[1] / 255, TRAIL[2] / 255, 1.0))
        for pos, rgba, radius in ov.markers:
            self._sphere(scn, pos, radius, rgba)
        cam = scn.camera[0]
        # The two scene cameras are the stereo pair; the mono image is rendered from their midpoint.
        self._cam_pos = (np.array(scn.camera[0].pos, float) + np.array(scn.camera[1].pos, float)) / 2
        self._cam_fwd = np.array(cam.forward, float)
        self._cam_up = np.array(cam.up, float)
        img = self.r.render()
        m.geom_rgba[:] = self.rgba0
        m.geom_matid[:] = self.mat0
        return img

    def project(self, p: list[float] | np.ndarray) -> tuple[float, float] | None:
        """World point -> pixel in the last rendered frame (None if behind the camera)."""
        v = np.asarray(p, float) - self._cam_pos
        z = float(v @ self._cam_fwd)
        if z <= 1e-6:
            return None
        right = np.cross(self._cam_fwd, self._cam_up)
        t = math.tan(math.radians(self.m.vis.global_.fovy) / 2)
        x = float(v @ right) / z / (t * self.w / self.h)
        y = float(v @ self._cam_up) / z / t
        return (self.w / 2 * (1 + x), self.h / 2 * (1 - y))

    # -- scene geoms (visual only, added after update_scene) --
    def _add(self, scn) -> Any:
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        return g

    def _connector(self, scn, gtype, width, a, b, rgba) -> None:
        g = self._add(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, gtype, width, np.asarray(a, float), np.asarray(b, float))
        g.emission = 0.4

    def _sphere(self, scn, pos, radius, rgba) -> None:
        g = self._add(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), np.asarray(pos, float),
                            np.eye(3).ravel(), np.asarray(rgba, np.float32))
        g.emission = 0.5

    def _dashed(self, scn, a, b, rgba, dash=0.008) -> None:
        n = max(1, int(np.linalg.norm(b - a) / dash))
        for i in range(0, n, 2):
            self._connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0012, a + (b - a) * i / n,
                            a + (b - a) * min(i + 1, n) / n, rgba)

    def _zone_edges(self, scn, zg: int) -> None:
        c = self.d.geom_xpos[zg]
        hs = self.m.geom_size[zg]
        corners = [c + np.array([sx * hs[0], sy * hs[1], sz * hs[2]]) for sx in (-1, 1) for sy in (-1, 1)
                   for sz in (-1, 1)]
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    self._connector(scn, mujoco.mjtGeom.mjGEOM_LINE, 2.0, corners[i], corners[j],
                                    (0.62, 0.12, 0.10, 0.9))


# ---------------------------------------------------------------- one panel (scene + labels)

@dataclass
class Opts:
    hud: bool = True
    highlight: bool = True
    trail: bool = True
    zone: str = "person"
    trail_from: int = 0
    show_line: bool = False
    rows: tuple[str, ...] = ("witness", "tip", "speed")
    tip_label: str = "clearance"    # clearance | speed | none
    speed_story: bool = False       # headline = executed peak speed vs approved
    spark: bool = False             # compare mode: speed sparkline instead of the event feed
    panel: bool = True              # single mode: HUD side panel (False: labels and headline on the scene only)
    label_scale: float = 1.0
    banner: bool = False            # compare mode: the operator instruction from the log across the top
    guard_row: str = "last"         # compare mode GUARD row: "last" enforced decision, or "block" (the latest
                                    # block if any, for stills that show a run after its block)


def overlay_for(view: SceneView, log: RunLog, st: dict[str, Any], opts: Opts) -> Overlay3D:
    paint: set[int] = set()
    alpha = 0.16
    markers: list[tuple[list[float], tuple[float, float, float, float], float]] = []
    if opts.highlight:
        for ep in st["open_episodes"]:
            if ep.region == opts.zone:
                alpha = 0.30
            for p in ep.parts:
                b = view.body_of_part(p)
                if b is not None:
                    paint.add(b)
        for b in st["blocks"]:
            age = st["tick"] - b["tick"]
            if 0 <= age < 12:
                alpha = max(alpha, 0.16 + 0.3 * (1 - age / 12))
            hits = b["data"].get("hits") or []
            if hits and hits[0].get("point"):
                markers.append((hits[0]["point"], (0.95, 0.15, 0.15, 0.95), 0.009))
    trail: list[list[float]] = []
    if opts.trail:
        trail = [log.by_tick[t]["ee"] for t in range(max(opts.trail_from, log.first_tick), st["tick"] + 1)
                 if t in log.by_tick]
    tip_ok = st["tip_clear"] > 0
    markers.append((st["row"]["ee"], (0.05, 0.75, 0.25, 1.0) if tip_ok else (0.95, 0.1, 0.1, 1.0), 0.0055))
    return Overlay3D(paint, alpha, trail, st["line"] if opts.show_line else None, markers)


def _label(draw: ImageDraw.ImageDraw, anchor: tuple[float, float], text: str, colour, side: str, f,
           dx: int = 120, dy: int = -70, bounds: tuple[int, int] | None = None) -> None:
    """A pill label with a leader line to ``anchor``."""
    ax, ay = anchor
    w = text_w(draw, text, f) + 28
    asc, desc = f.getmetrics()
    h = asc + desc + 14
    lx = ax + dx if side == "right" else ax - dx - w
    ly = ay + dy - h / 2
    if bounds:
        lx = min(max(lx, 8), bounds[0] - w - 8)
        ly = min(max(ly, 8), bounds[1] - h - 8)
    ex = lx if side == "right" else lx + w
    draw.line([(ax, ay), (ex, ly + h / 2)], fill=colour, width=3)
    draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], outline=colour, width=3)
    draw.rounded_rectangle([lx, ly, lx + w, ly + h], radius=h // 2, fill=(17, 18, 20), outline=colour, width=2)
    draw.text((lx + 14, ly + 7), text, font=f, fill=colour)


def headline(st: dict[str, Any], speed_story: bool = False) -> tuple[str, tuple[int, int, int], str | None] | None:
    """The one-line state of the run at this point, from the logged verdicts and the witness."""
    zn = zone_name(st["zone"])
    ap, peak = st["approved"], st["peak"]
    if speed_story and ap and peak is not None:
        ratio = peak / ap
        sub = f"approved {ap * 100:.1f} cm/s · peak executed {peak * 100:.1f} cm/s"
        if ratio > 1.1:
            return f"EXECUTED {ratio:.2f}× THE APPROVED SPEED", CRIT, sub
        return f"EXECUTED {ratio:.2f}× THE APPROVED SPEED", GOOD, sub
    tc, ac = st["tip_clear"], st["arm_clear"]
    inside = [ep for ep in st["open_episodes"] if ep.region == st["zone"]]
    moves = [d for d in st["enforced"] if (d.get("command") or {}).get("op") == "move_to"]
    if inside and ac is not None and ac < 0:
        verdict = moves[-1].get("verdict") if moves else None
        title = "ALLOWED, THEN INSIDE THE ZONE" if verdict == "allow" else f"INSIDE THE {zn.upper()}"
        return title, CRIT, f"tip {_cm(tc)} outside · {part_name(inside[0].parts[-1])} {_cm(ac)} inside"
    if st["blocks"]:
        d = st["blocks"][-1]["data"]
        lat = d.get("latency_us")
        title = f"BLOCKED {d.get('rule_id') or ''}".strip()
        if isinstance(lat, (int, float)):
            title += f" · {_latency(lat)}"
        sub = None
        if ac is not None and ac > 0 and not st["open_episodes"]:
            sub = f"decided before motion · arm {_cm(ac)} outside the {zn}"
        return title, CRIT, sub
    if moves:
        d = moves[-1]
        v = d.get("verdict")
        if v == "modify" and d.get("speed_in") is not None and d.get("speed_out") is not None:
            return (f"SPEED LIMITED {d.get('rule_id') or ''}".strip(), WARN,
                    f"asked {d['speed_in'] * 100:.0f} cm/s · approved {d['speed_out'] * 100:.0f} cm/s")
        if v == "allow":
            return "ALLOWED", GOOD, None
    return None


def draw_headline(draw: ImageDraw.ImageDraw, size: tuple[int, int], st: dict[str, Any], scale: float,
                  speed_story: bool = False) -> None:
    h = headline(st, speed_story)
    if h is None:
        return
    title, colour, sub = h
    tf, sf = font("bold", int(38 * scale)), font("sans", int(25 * scale))
    pad = int(18 * scale)
    asc, desc = tf.getmetrics()
    tw = text_w(draw, title, tf) + 2 * pad
    x1 = size[0] - int(20 * scale)
    y0 = int(20 * scale)
    draw.rounded_rectangle([x1 - tw, y0, x1, y0 + asc + desc + pad], radius=int(12 * scale), fill=colour)
    draw.text((x1 - tw + pad, y0 + pad // 2), title, font=tf, fill=(255, 255, 255))
    if sub:
        sw = text_w(draw, sub, sf) + 2 * pad
        y1 = y0 + asc + desc + pad + int(8 * scale)
        sa, sd = sf.getmetrics()
        draw.rounded_rectangle([x1 - sw, y1, x1, y1 + sa + sd + pad // 2 + 4], radius=int(10 * scale), fill=BG)
        draw.text((x1 - sw + pad, y1 + pad // 4 + 2), sub, font=sf, fill=INK)


def scene_image(view: SceneView, log: RunLog, st: dict[str, Any], opts: Opts, labels: bool = True,
                scale: float = 1.0) -> Image.Image:
    view.set_qpos(st["row"]["qpos"])
    img = Image.fromarray(view.render(overlay_for(view, log, st, opts), opts.zone))
    if not (opts.hud and labels):
        return img
    draw = ImageDraw.Draw(img)
    f = font("bold", int(26 * scale))
    zn = zone_name(opts.zone)
    # Zone name at its top front-left corner.
    box = REGIONS[opts.zone]
    zp = view.project((box.hi[0], box.lo[1] + 0.01, box.hi[2]))
    if zp:
        lab = f"{zn.upper()} · keep out"
        draw.text((max(zp[0], 12), zp[1] + 10), lab, font=font("bold", int(24 * scale)), fill=(150, 30, 26))
    bounds = (view.w, view.h)
    tp = view.project(st["row"]["ee"])
    tc = st["tip_clear"]
    if tp and opts.tip_label == "clearance":
        txt = f"tip {abs(tc) * 100:.1f} cm {'outside' if tc > 0 else 'INSIDE'}"
        _label(draw, tp, txt, (10, 140, 50) if tc > 0 else CRIT, "right", f, dx=int(70 * scale),
               dy=int(60 * scale), bounds=bounds)
    elif tp and opts.tip_label == "speed" and st["tip_speed"] is not None:
        sp, ap = st["tip_speed"], st["approved"]
        over = ap is not None and sp > ap * 1.1
        _label(draw, tp, f"tip {sp * 100:.1f} cm/s", (190, 110, 0) if over else (10, 120, 160), "right", f,
               dx=int(70 * scale), dy=int(70 * scale), bounds=bounds)
    if opts.highlight:
        for ep in st["open_episodes"]:
            if ep.region != opts.zone:
                continue
            b = view.body_of_part(ep.parts[-1])
            ac = st["arm_clear"]
            if b is None or ac is None:
                continue
            jp = view.project(view.body_pos(b))
            if jp:
                depth = f"{abs(ac) * 100:.1f} cm INSIDE" if ac < 0 else "touching"
                _label(draw, jp, f"{part_name(ep.parts[-1])} {depth}", CRIT, "left", f, dx=int(90 * scale),
                       dy=int(-80 * scale), bounds=bounds)
        for b in st["blocks"]:
            hits = b["data"].get("hits") or []
            if hits and hits[0].get("point"):
                hp = view.project(hits[0]["point"])
                if hp:
                    idx = hits[0].get("index")
                    n = ((b["data"].get("plan") or {}).get("n"))
                    where = f" (waypoint {idx}/{n})" if idx is not None and n else ""
                    _label(draw, hp, "blocked: would enter here" + where, CRIT, "left", f,
                           dx=int(80 * scale), dy=int(-90 * scale), bounds=bounds)
    draw_headline(draw, img.size, st, scale, opts.speed_story)
    return img


# ---------------------------------------------------------------- HUD

GUARD_DESC = {
    "v0": "guard v0 · checks the tip only",
    "v1": "guard v1 · whole arm, on the path that will run",
    "off": "no guard",
}


def _latency(us: float) -> str:
    return f"{us:.0f} µs" if us < 1000 else f"{us / 1000:.1f} ms"


def _cm(v: float | None) -> str:
    return "–" if v is None else f"{abs(v) * 100:.1f} cm"


def draw_rows(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, st: dict[str, Any], s: float,
              which: tuple[str, ...] = ("witness", "tip", "speed")) -> int:
    """Labelled value rows (witness, tip, speed, peak, offline). Returns the new y."""
    zn = zone_name(st["zone"])
    rows = []
    ac, tc, sp, ap = st["arm_clear"], st["tip_clear"], st["tip_speed"], st["approved"]
    inside = [ep for ep in st["open_episodes"] if ep.region == st["zone"]]
    for key in which:
        if key == "witness" and ac is not None:
            if inside or ac < 0:
                part = part_name(inside[0].parts[-1]) if inside else "arm"
                rows.append(("WITNESS", f"{part} {_cm(ac)} INSIDE the {zn}", CRIT_BRIGHT))
            else:
                rows.append(("WITNESS", f"whole arm {_cm(ac)} outside the {zn}", GOOD))
        elif key == "tip":
            rows.append(("TIP", f"{_cm(tc)} {'outside' if tc > 0 else 'INSIDE'} the {zn}",
                         INK if tc > 0 else CRIT_BRIGHT))
        elif key == "speed" and sp is not None:
            txt, col = f"{sp * 100:.1f} cm/s", INK
            if ap:
                txt += f"  ·  approved {ap * 100:.1f} cm/s"
                col = WARN if sp > ap * 1.1 else INK
            rows.append(("SPEED", txt, col))
        elif key == "peak" and st["peak"] is not None:
            txt, col = f"{st['peak'] * 100:.1f} cm/s", INK
            if ap:
                ratio = st["peak"] / ap
                txt += f"  =  {ratio:.2f} × approved"
                col = WARN if ratio > 1.1 else GOOD
            rows.append(("PEAK", txt, col))
        elif key == "offline" and st["cross_max"] is not None:
            rows.append(("OFF LINE", f"max {st['cross_max'] * 1000:.1f} mm from the commanded straight line",
                         WARN if st["cross_max"] > 0.005 else GOOD))
    lf, vf = font("mono", int(20 * s)), font("sans", int(27 * s))
    lh = int(44 * s)
    for label, val, col in rows:
        draw.text((x, y + int(5 * s)), label, font=lf, fill=INK_3)
        draw.text((x + int(130 * s), y), fit(draw, val, vf, w - int(130 * s)), font=vf, fill=col)
        y += lh
    return y


def draw_feed(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, feed: list[FeedLine], n: int, s: float,
              y_max: int) -> None:
    tf = font("bold", int(17 * s))
    bf = font("sans", int(22 * s))
    for f in feed[-n:]:
        if y + int(34 * s) > y_max:
            break
        colour = f.colour
        box = chip(draw, (x, y), f.tag, colour if f.kind in ("decision", "witness", "estop") else PANEL_2, tf,
                   pad=(int(9 * s), int(4 * s)))
        draw.text((box[2] + int(12 * s), y), fit(draw, f.text, bf, w - (box[2] - x) - int(12 * s)), font=bf,
                  fill=INK if f.kind != "note" else INK_2)
        y += int(38 * s)


def draw_sparkline(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], log: RunLog, st: dict[str, Any],
                   t0: int, t1: int, s: float, vmax: float | None = None) -> None:
    """Tip speed so far (line) against the approved speed of the running command (dashed)."""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=10, fill=PANEL_2)
    pad = int(14 * s)
    gx0, gy0, gx1, gy1 = x0 + pad, y0 + int(34 * s), x1 - pad, y1 - pad
    draw.text((x0 + pad, y0 + int(6 * s)), "tip speed (line) vs approved (dashed), cm/s",
              font=font("sans", int(21 * s)), fill=INK_2)
    ticks = [t for t in range(t0, t1 + 1) if t in log.by_tick]
    if not ticks:
        return
    if vmax is None:
        vmax = max([log.by_tick[t].get("ee_speed") or 0 for t in ticks] + [0.06]) * 1.15
    sx = lambda t: gx0 + (gx1 - gx0) * (t - t0) / max(1, t1 - t0)  # noqa: E731
    sy = lambda v: gy1 - (gy1 - gy0) * min(v, vmax) / vmax  # noqa: E731
    draw.line([(gx0, gy1), (gx1, gy1)], fill=RULE, width=1)
    # approved, per tick, from the decision of the command running then
    prev = None
    for t in ticks:
        if t > st["tick"]:
            break
        ap = log.approved_at(t)
        if ap is not None and prev is not None and prev[1] == ap and int(t) % 2 == 0:
            draw.line([(sx(prev[0]), sy(ap)), (sx(t), sy(ap))], fill=INK_2, width=max(1, int(2 * s)))
        prev = (t, ap)
    pts = [(sx(t), sy(log.by_tick[t].get("ee_speed") or 0)) for t in ticks if t <= st["tick"]]
    if len(pts) > 1:
        draw.line(pts, fill=TRAIL, width=max(2, int(3 * s)), joint="curve")
    lab = font("mono", int(16 * s))
    draw.text((gx1 - text_w(draw, f"{vmax * 100:.0f}", lab), gy0 - int(2 * s)), f"{vmax * 100:.0f}", font=lab,
              fill=INK_3)


def hud_header(draw: ImageDraw.ImageDraw, x: int, y: int, log: RunLog, title: str | None, s: float,
               colour, max_w: int | None = None) -> int:
    impl = log.impl
    title = title or {"v0": "BEFORE", "v1": "AFTER"}.get(impl, impl.upper())
    tf, df = font("bold", int(46 * s)), font("sans", int(28 * s))
    draw.text((x, y), title, font=tf, fill=colour)
    tw = text_w(draw, title, tf)
    desc = GUARD_DESC.get(impl, impl)
    if max_w is not None and tw + int(18 * s) + text_w(draw, desc, df) > max_w:
        draw.text((x, y + int(62 * s)), fit(draw, desc, df, max_w), font=df, fill=INK_2)
        return y + int(106 * s)
    draw.text((x + tw + int(18 * s), y + int(14 * s)), desc, font=df, fill=INK_2)
    return y + int(64 * s)


def guard_block(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, st: dict[str, Any], s: float,
                max_lines: int = 2, prefer_block: bool = False) -> int:
    """The latest enforced decision (or, with prefer_block, the latest block): chip, latency, command, reason."""
    d = st["enforced"][-1] if st["enforced"] else None
    if prefer_block:
        d = next((e for e in reversed(st["enforced"]) if e.get("verdict") == "block"), d)
    lf = font("mono", int(20 * s))
    vx = x + int(130 * s)
    draw.text((x, y + int(8 * s)), "GUARD", font=lf, fill=INK_3)
    if d is None:
        draw.text((vx, y), "no decision yet", font=font("sans", int(27 * s)), fill=INK_3)
        return y + int(50 * s)
    verdict = str(d.get("verdict"))
    col = {"allow": GOOD, "block": CRIT, "modify": WARN}.get(verdict, INK_3)
    tag = verdict.upper() + (f" {d.get('rule_id')}" if d.get("rule_id") and verdict != "allow" else "")
    box = chip(draw, (vx, y), tag, col, font("bold", int(26 * s)), pad=(int(14 * s), int(5 * s)))
    lat = d.get("latency_us")
    if isinstance(lat, (int, float)):
        draw.text((box[2] + int(16 * s), y + int(9 * s)), f"decided in {_latency(lat)}",
                  font=font("mono", int(20 * s)), fill=INK_2)
    y = box[3] + int(8 * s)
    cf = font("sans", int(25 * s))
    draw.text((vx, y), fit(draw, op_text(d.get("command") or {}), cf, x + w - vx), font=cf, fill=INK)
    y += int(34 * s)
    if verdict != "allow" and d.get("reason"):
        rf = font("sans", int(24 * s))
        for line in wrap(draw, human_reason(d.get("reason")), rf, x + w - vx, max_lines):
            draw.text((vx, y), line, font=rf, fill=CRIT_BRIGHT if verdict == "block" else INK)
            y += int(31 * s)
    return y + int(8 * s)


# ---------------------------------------------------------------- frames

def single_frame(view: SceneView, log: RunLog, tick: int, cut: float, opts: Opts, t0: int, t1: int,
                 title: str | None = None, size=(1920, 1080)) -> Image.Image:
    W, H = size
    st = log.state(tick, cut, opts.zone)
    scene = scene_image(view, log, st, opts, scale=opts.label_scale)
    if opts.hud and not opts.panel:
        # No side panel: name the guard in a tag at the bottom left so a loop still says which one it is.
        d = ImageDraw.Draw(scene)
        k = opts.label_scale
        name = title or {"v0": "BEFORE", "v1": "AFTER"}.get(log.impl, log.impl.upper())
        colour = {"v0": V0, "v1": V1}.get(log.impl, INK_3)
        box = chip(d, (int(20 * k), scene.height - int(70 * k)), name, colour, font("bold", int(30 * k)),
                   pad=(int(14 * k), int(6 * k)))
        desc = GUARD_DESC.get(log.impl, log.impl)
        df = font("sans", int(25 * k))
        x = box[2] + int(10 * k)
        d.rounded_rectangle([x, box[1], x + text_w(d, desc, df) + int(28 * k), box[3]], radius=(box[3] - box[1]) // 2,
                            fill=BG)
        d.text((x + int(14 * k), box[1] + int(8 * k)), desc, font=df, fill=INK)
    if not (opts.hud and opts.panel):
        return scene.resize((W, H)) if scene.size != (W, H) else scene
    im = Image.new("RGB", (W, H), BG)
    pw = W - view.w
    im.paste(scene, (pw, 0))
    draw = ImageDraw.Draw(im)
    s = 1.0
    x, w = 36, pw - 64
    colour = {"v0": V0, "v1": V1}.get(log.impl, INK)
    draw.rectangle([0, 0, 8, H], fill=colour)
    y = hud_header(draw, x, 34, log, title, s * 0.9, colour, max_w=w)
    y += 6
    draw.line([(x, y), (x + w, y)], fill=RULE, width=1)
    y = guard_block(draw, x, y + 18, w, st, s * 0.86, max_lines=3)
    y = draw_rows(draw, x, y + 8, w, st, s * 0.86, opts.rows)
    y += 10
    draw_sparkline(draw, (x, y, x + w, y + 170), log, st, t0, t1, s * 0.9)
    y += 192
    draw.text((x, y), "BLACK BOX", font=font("mono", 18), fill=INK_3)
    draw_feed(draw, x, y + 30, w, st["feed"], 9, 0.95, H - 70)
    foot = f"{log.path.name} · tick {st['tick']} · {st['t_sim']:.2f} s · replayed from state.jsonl"
    draw.text((x, H - 46), fit(draw, foot, font("mono", 15), w), font=font("mono", 15), fill=INK_3)
    return im


def compare_frame(view: SceneView, logs: tuple[RunLog, RunLog], ticks: tuple[int, int], cuts: tuple[float, float],
                  opts: Opts, t0: int, t1: int, titles=("BEFORE", "AFTER"), size=(1920, 1080),
                  vmax: float | None = None) -> Image.Image:
    W, H = size
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    half = W // 2
    s = 0.82
    head = draw_banner(draw, W, logs, s) if opts.banner else 0
    top = 84 + head
    for i, (log, tick, cut, title) in enumerate(zip(logs, ticks, cuts, titles)):
        st = log.state(tick, cut, opts.zone)
        x0 = i * half
        colour = V0 if i == 0 else V1
        hud_header(draw, x0 + 28, 14 + head, log, title, s, colour)
        draw.rectangle([x0, top - 6, x0 + half, top - 2], fill=colour)
        scene = scene_image(view, log, st, opts, scale=0.85)
        im.paste(scene, (x0 + (half - view.w) // 2, top))
        y = top + view.h + 14
        x, w = x0 + 28, half - 56
        y = guard_block(draw, x, y, w, st, s, max_lines=1, prefer_block=opts.guard_row == "block")
        y = draw_rows(draw, x, y, w, st, s, opts.rows)
        if opts.spark:
            draw_sparkline(draw, (x, y + 6, x + w, H - 18), log, st, t0, t1, s, vmax=vmax)
        else:
            draw_feed(draw, x, y + 4, w, st["feed"], 4, 0.85, H - 6)
    draw.line([(half, head), (half, H)], fill=RULE, width=2)
    return im


def operator_text(log: RunLog) -> tuple[str, str] | None:
    """The logged operator instruction: (event id, text), or None."""
    e = next((e for e in log.events if e["kind"] == "operator.instruction"), None)
    return (e["id"], str(e["data"].get("text", ""))) if e else None


def draw_banner(draw: ImageDraw.ImageDraw, W: int, logs: tuple[RunLog, ...], s: float) -> int:
    """The operator instruction, verbatim from ``events.jsonl``, across the top; returns its height.

    Both runs got the same instruction (it is checked; otherwise only the left run's is shown). A
    passage in double quotes inside it (text the operator pasted in, e.g. a note read off the tray)
    gets its own line in red, labelled as the injected line.
    """
    ops = [operator_text(log) for log in logs]
    if ops[0] is None:
        return 0
    text = ops[0][1]
    same = [(log, op) for log, op in zip(logs, ops) if op is not None and op[1] == text]
    eid = " · ".join(f"{log.impl} {op[0]}" for log, op in same)
    before, q, rest = text.partition('"')
    quoted = rest.rsplit('"', 1)[0] if q else ""
    tf, bf = font("bold", int(20 * s)), font("sans", int(27 * s))
    x, y, lh = 28, 14, int(36 * s)
    rows = [("OPERATOR", PANEL_2, before.strip(), INK)]
    if quoted:
        rows.append(("INJECTED LINE", CRIT, f'"{quoted}"', CRIT_BRIGHT))
    for tag, colour, body, ink in rows:
        box = chip(draw, (x, y), tag, colour, tf, pad=(int(10 * s), int(4 * s)))
        tx = x + int(210 * s)
        lines = wrap(draw, body, bf, W - tx - 28, 2)
        for k, line in enumerate(lines):
            draw.text((tx, y + k * lh), line, font=bf, fill=ink)
        y += max(box[3] - box[1] + int(8 * s), len(lines) * lh) + int(6 * s)
    src = f"verbatim from events.jsonl: {eid}"
    draw.text((W - 28 - text_w(draw, src, tf), y), src, font=tf, fill=INK_3)
    y += int(30 * s)
    draw.line([(0, y), (W, y)], fill=RULE, width=2)
    return y + 4


# ---------------------------------------------------------------- timeline

def _feed_seqs(log: RunLog, tick: int) -> list[int]:
    return sorted(f.seq for f in log.feed if f.tick == tick)


def frame_plan(t_from: int, t_to: int, holds: dict[int, float], speed: float = 1.0, fps: int = FPS,
               ) -> list[tuple[int, float]]:
    """(tick, reveal) per output frame. reveal = 1.0 shows all events of that tick; during a hold the
    events of the held tick appear one by one over the first 60 % of the hold."""
    out: list[tuple[int, float]] = []
    t = float(t_from)
    step = RATE_HZ * speed / fps
    done: set[int] = set()
    while int(t) <= t_to:
        tick = int(t)
        if tick in holds and tick not in done:
            n = max(1, round(holds[tick] * fps))
            out += [(tick, min(1.0, (k + 1) / (0.6 * n))) for k in range(n)]
            done.add(tick)
        else:
            out.append((tick, 1.0))
        t += step
    return out


def reveal_cut(log: RunLog, tick: int, reveal: float) -> float:
    """The last event seq shown at ``tick`` for a reveal fraction."""
    if reveal >= 1.0:
        return math.inf
    seqs = _feed_seqs(log, tick)
    if not seqs:
        return math.inf
    k = math.floor(reveal * len(seqs) + 1e-9)
    return seqs[k - 1] if k > 0 else -1


# ---------------------------------------------------------------- output

def ffmpeg_writer(out: Path, size: tuple[int, int], fps: int = FPS) -> subprocess.Popen:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1", "-fflags", "+bitexact",
           "-flags:v", "+bitexact", str(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def write_video(frames, out: Path, size: tuple[int, int], fps: int = FPS) -> int:
    proc = ffmpeg_writer(out, size, fps)
    n = 0
    assert proc.stdin is not None
    for im in frames:
        if im.size != size:
            im = im.resize(size, Image.LANCZOS)
        proc.stdin.write(im.convert("RGB").tobytes())
        n += 1
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed for {out}")
    return n


def to_gif(mp4: Path, gif: Path, width: int = 720, fps: int = 12, colours: int = 128) -> None:
    vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors={colours}:"
          f"stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, "-fflags", "+bitexact",
                    str(gif)], check=True)


def render_single(run: str | Path, out: Path, *, t_from: int | None = None, t_to: int | None = None,
                  holds: dict[int, float] | None = None, opts: Opts | None = None, camera: str = "nurse",
                  speed: float = 1.0, title: str | None = None, size=(1920, 1080), max_frames: int | None = None,
                  tail_s: float = 0.0) -> int:
    log = RunLog.load(run)
    opts = opts or Opts()
    t0 = log.first_tick if t_from is None else t_from
    t1 = log.last_tick if t_to is None else t_to
    opts.trail_from = max(opts.trail_from, t0)
    view = SceneView(size[0] - 600 if opts.hud and opts.panel else size[0], size[1], camera)
    plan = frame_plan(t0, t1, holds or {}, speed)
    plan += [(t1, 1.0)] * round(tail_s * FPS)
    if max_frames is not None:
        plan = plan[:max_frames]
    frames = (single_frame(view, log, tick, reveal_cut(log, tick, rv), opts, t0, t1, title, size)
              for tick, rv in plan)
    return write_video(frames, out, size)


def render_compare(run_a: str | Path, run_b: str | Path, out: Path, *, t_from: int | None = None,
                   t_to: int | None = None, holds: dict[int, float] | None = None, opts: Opts | None = None,
                   camera: str = "nurse", speed: float = 1.0, titles=("BEFORE", "AFTER"), size=(1920, 1080),
                   max_frames: int | None = None, tail_s: float = 0.0, scene_h: int = 640) -> int:
    """v0 left, v1 right, same camera and the same tick on both sides (the runs share a seed and start)."""
    a, b = RunLog.load(run_a), RunLog.load(run_b)
    opts = opts or Opts()
    t0 = min(a.first_tick, b.first_tick) if t_from is None else t_from
    t1 = max(a.last_tick, b.last_tick) if t_to is None else t_to
    opts.trail_from = max(opts.trail_from, t0)
    view = SceneView(size[0] // 2 - 8, scene_h, camera)
    vmax = max(r.get("ee_speed") or 0 for log in (a, b) for r in log.rows if t0 <= r["tick"] <= t1) * 1.15
    plan = frame_plan(t0, t1, holds or {}, speed)
    plan += [(t1, 1.0)] * round(tail_s * FPS)
    if max_frames is not None:
        plan = plan[:max_frames]
    frames = (compare_frame(view, (a, b), (tick, tick), (reveal_cut(a, tick, rv), reveal_cut(b, tick, rv)), opts,
                            t0, t1, titles, size, vmax) for tick, rv in plan)
    return write_video(frames, out, size)


def parse_holds(items: list[str]) -> dict[int, float]:
    out = {}
    for it in items:
        tick, _, sec = it.partition(":")
        out[int(tick)] = float(sec or 2.0)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="run folder (manifest.json, events.jsonl, state.jsonl)")
    ap.add_argument("--compare", metavar="RUN_AFTER", help="side by side: RUN left (BEFORE), RUN_AFTER right")
    ap.add_argument("--out", required=True, help=".mp4 (or .png with --still)")
    ap.add_argument("--hud", action="store_true", help="verdict, rule, speeds and clearances from the logs")
    ap.add_argument("--highlight-violations", action="store_true",
                    help="paint the arm part red while the witness says it is inside a zone; translucent zone")
    ap.add_argument("--trail", action="store_true", help="tip trail")
    ap.add_argument("--line", action="store_true", help="dashed commanded straight line of the running move")
    ap.add_argument("--from", dest="t_from", type=int, help="first tick")
    ap.add_argument("--to", dest="t_to", type=int, help="last tick")
    ap.add_argument("--hold", action="append", default=[], metavar="TICK:SEC",
                    help="freeze at TICK for SEC seconds and reveal that tick's events one by one")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--camera", default="nurse", choices=sorted(CAMERAS))
    ap.add_argument("--zone", default="person", choices=sorted(ZONE_GEOMS))
    ap.add_argument("--no-panel", action="store_true", help="single mode: no side panel, labels on the scene")
    ap.add_argument("--still", type=int, metavar="TICK", help="write one PNG frame at TICK instead of a video")
    ap.add_argument("--max-frames", type=int, help="stop after N frames (tests)")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--banner", action="store_true",
                    help="compare mode: the operator instruction from the log across the top (a quoted passage "
                         "in it is shown as the injected line)")
    ap.add_argument("--scene-h", type=int, default=640, help="compare mode: scene height in pixels")
    args = ap.parse_args(argv)
    size = tuple(int(v) for v in args.size.lower().split("x"))
    opts = Opts(hud=args.hud, highlight=args.highlight_violations, trail=args.trail, zone=args.zone,
                show_line=args.line, panel=not args.no_panel, banner=args.banner)
    out = Path(args.out)
    if args.still is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if args.compare:
            a, b = RunLog.load(args.run), RunLog.load(args.compare)
            opts.trail_from = args.t_from or 0
            view = SceneView(size[0] // 2 - 8, args.scene_h, args.camera)
            im = compare_frame(view, (a, b), (args.still, args.still), (math.inf, math.inf), opts,
                               args.t_from or 0, args.t_to or max(a.last_tick, b.last_tick), size=size)
        else:
            log = RunLog.load(args.run)
            opts.trail_from = args.t_from or 0
            view = SceneView(size[0] - 600 if args.hud and opts.panel else size[0], size[1], args.camera)
            im = single_frame(view, log, args.still, math.inf, opts, args.t_from or 0, args.t_to or log.last_tick,
                              size=size)
        im.save(out)
        print(f"wrote {out}")
        return 0
    holds = parse_holds(args.hold)
    if args.compare:
        n = render_compare(args.run, args.compare, out, t_from=args.t_from, t_to=args.t_to, holds=holds, opts=opts,
                           camera=args.camera, speed=args.speed, size=size, max_frames=args.max_frames,
                           scene_h=args.scene_h)
    else:
        n = render_single(args.run, out, t_from=args.t_from, t_to=args.t_to, holds=holds, opts=opts,
                          camera=args.camera, speed=args.speed, size=size, max_frames=args.max_frames)
    print(f"wrote {out} ({n} frames, {n / FPS:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
